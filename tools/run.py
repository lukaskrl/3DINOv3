#!/usr/bin/env python3
"""General entry point for pretraining, probing and downstream evaluation.

One script instead of a launcher per experiment: nothing here is tied to a
particular run directory, checkpoint or dataset -- every value comes from a flag,
so the same commands work for any config and any `work_dir/<run>`.


Trailing `key=value` arguments after `--` are forwarded verbatim as OmegaConf
overrides to `dinov3/train/train.py`:

    python tools/run.py pretrain --config <cfg> --out <dir> -- optim.epochs=60 train.num_workers=16

Three pieces of machinery live here because every workflow needs them:
  * `latest_checkpoint()` -- pick the newest COMPLETE DCP checkpoint (a `ckpt/<iter>/`
    directory is only complete once it holds `.metadata`), and extract its teacher
    weights on demand via tools/extract_teacher_checkpoint.py.
  * a multi-GPU longest-processing-time queue -- one job per GPU at a time, each in
    its own process group so a timeout reaps the forked DataLoader workers too
    (a plain kill orphans them and they keep holding GPU memory).
  * a live `status.json` + master log, so a long sweep can be polled without
    touching the running jobs.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[1]))
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

TRAIN_SCRIPT = "dinov3/train/train.py"


# --------------------------------------------------------------------------- #
# interpreter / checkpoint discovery
# --------------------------------------------------------------------------- #
def resolve_python(explicit: str | None) -> str:
    """--python > $PYTHON > the repo's ./env venv > the current interpreter."""
    if explicit:
        return explicit
    if os.environ.get("PYTHON"):
        return os.environ["PYTHON"]
    venv = Path(REPO_ROOT) / "env" / "bin" / "python"
    if venv.is_file():
        return str(venv)
    return sys.executable


def resolve_torchrun(python: str) -> str:
    sibling = Path(python).parent / "torchrun"
    return str(sibling) if sibling.is_file() else "torchrun"


def latest_checkpoint(run_dir: Path) -> tuple[int, Path]:
    """Newest COMPLETE DCP checkpoint under <run_dir>/ckpt/.

    A checkpoint directory is only complete once `.metadata` is written, so a dir
    being flushed right now is skipped rather than half-read. Iteration numbers may
    carry a `_keep` suffix (checkpoints pinned by `keep_every`).
    """
    ckpt_root = run_dir / "ckpt"
    if not ckpt_root.is_dir():
        raise SystemExit(f"no checkpoint directory: {ckpt_root}")
    found = []
    for d in ckpt_root.iterdir():
        if not d.is_dir() or not (d / ".metadata").is_file():
            continue
        stem = d.name.removesuffix("_keep")
        if stem.isdigit():
            found.append((int(stem), d))
    if not found:
        raise SystemExit(f"no complete checkpoint (dir with .metadata) under {ckpt_root}")
    return max(found, key=lambda p: p[0])


def ensure_teacher(python: str, run_dir: Path, iteration: int, dcp_dir: Path) -> Path:
    """Teacher .pth for `iteration`, extracting it from the DCP dir if absent."""
    out = run_dir / "eval" / f"training_{iteration}" / "teacher_checkpoint.pth"
    if out.is_file():
        return out
    print(f"extracting teacher -> {out}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rc = subprocess.call(
        [python, "tools/extract_teacher_checkpoint.py", "--dcp-dir", str(dcp_dir), "--out", str(out)],
        cwd=REPO_ROOT,
        env=job_env(),
    )
    if rc != 0:
        raise SystemExit(f"teacher extraction failed (rc={rc}) for {dcp_dir}")
    return out


def job_env(gpu: str | None = None, no_p2p: bool = False) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    if no_p2p:
        # Some multi-GPU boxes (PCIe peer-to-peer without NVLink) deadlock NCCL on the
        # first collective; routing GPU<->GPU traffic through host shared memory fixes it.
        env["NCCL_P2P_DISABLE"] = "1"
    # margin against fragmentation OOM on long segmentation finetunes
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


# --------------------------------------------------------------------------- #
# multi-GPU job queue
# --------------------------------------------------------------------------- #
class JobQueue:
    """Longest-processing-time queue: one job per GPU at a time, crash tolerant.

    Jobs are consumed top-to-bottom by one worker thread per GPU, so ordering the
    list longest-first keeps the big jobs from landing at the end of the sweep. A
    job that fails or times out is recorded and the sweep continues.
    """

    def __init__(self, gpus: list[str], status_dir: Path, timeout: int, no_p2p: bool):
        self.gpus = gpus
        self.timeout = timeout
        self.no_p2p = no_p2p
        self.status_dir = status_dir
        status_dir.mkdir(parents=True, exist_ok=True)
        self.status_file = status_dir / "status.json"
        self.master_log = status_dir / "master.log"
        self._lock = threading.Lock()
        self._state: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

    def log(self, msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with self._lock:
            with open(self.master_log, "a") as f:
                f.write(line + "\n")
        print(line, flush=True)

    def _set(self, job_id: str, **kw):
        with self._lock:
            self._state["jobs"].setdefault(job_id, {}).update(kw)
            tmp = self.status_file.with_suffix(".tmp")
            with open(tmp, "w") as f:
                json.dump(self._state, f, indent=2)
            tmp.replace(self.status_file)

    def _run_one(self, job: dict, gpu: str):
        self._set(job["id"], state="running", gpu=gpu, start=time.strftime("%H:%M:%S"))
        self.log(f"START  gpu{gpu}  {job['id']}")
        log_path = Path(job["log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(log_path, "w") as lf:
            # start_new_session: the job and its forked DataLoader workers form their own
            # process group, so a timeout can reap the whole tree instead of orphaning
            # workers that keep holding GPU memory.
            proc = subprocess.Popen(
                job["argv"], cwd=REPO_ROOT, env=job_env(gpu, self.no_p2p),
                stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                proc.wait()
                rc = -999
        minutes = (time.time() - t0) / 60
        state = "done" if rc == 0 else ("timeout" if rc == -999 else "failed")
        self._set(job["id"], state=state, rc=rc, minutes=round(minutes, 1))
        self.log(f"{state.upper():7s} gpu{gpu}  {job['id']}  rc={rc}  {minutes:.1f}min")

    def _worker(self, gpu: str, q: queue.Queue):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            try:
                self._run_one(job, gpu)
            except Exception as e:                      # never let one job kill a worker
                self._set(job["id"], state="error", err=str(e))
                self.log(f"ERROR  gpu{gpu}  {job['id']}  {e}")
            finally:
                q.task_done()

    def run(self, jobs: list[dict]):
        q: queue.Queue = queue.Queue()
        for j in jobs:
            self._set(j["id"], state="queued")
            q.put(j)
        self.log(f"===== {len(jobs)} jobs on gpus {','.join(self.gpus)} =====")
        workers = [threading.Thread(target=self._worker, args=(g, q), daemon=True) for g in self.gpus]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        failed = [k for k, v in self._state["jobs"].items() if v.get("state") != "done"]
        self.log(f"===== COMPLETE ({len(jobs) - len(failed)}/{len(jobs)} ok) =====")
        if failed:
            self.log(f"not ok: {', '.join(failed)}")
        return failed


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_pretrain(args, extra: list[str]):
    python = resolve_python(args.python)
    gpus = args.gpus.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    argv = [
        resolve_torchrun(python), "--standalone", f"--nproc_per_node={len(gpus)}",
        TRAIN_SCRIPT, "--config-file", args.config, "--output-dir", str(out),
    ]
    if args.workers is not None:
        argv.append(f"train.num_workers={args.workers}")
    argv += extra
    print(" ".join(argv), flush=True)
    return subprocess.call(argv, cwd=REPO_ROOT, env=job_env(args.gpus, args.no_p2p))


def cmd_probe(args, extra: list[str]):
    """Frozen-backbone probes: label-free feature health, supervised heads, dense patches."""
    python = resolve_python(args.python)
    run_dir = Path(args.run_dir)
    if args.checkpoint == "latest":
        iteration, dcp_dir = latest_checkpoint(run_dir)
        print(f"latest complete checkpoint: iter={iteration}  dir={dcp_dir}", flush=True)
        ensure_teacher(python, run_dir, iteration, dcp_dir)
        checkpoints = str(iteration)
    else:
        checkpoints = args.checkpoint

    common = ["--run_dir", str(run_dir), "--checkpoints", checkpoints,
              "--n_max", str(args.n_max), "--seed", str(args.seed), "--bs", str(args.bs)]
    rc = 0
    if args.label_free:
        rc |= subprocess.call(
            [python, "tools/probe_checkpoints.py", *common, "--label_free",
             "--datalist", args.datalist, "--append", *extra],
            cwd=REPO_ROOT, env=job_env(args.gpus, args.no_p2p))

    if args.dense:
        rc |= subprocess.call(
            [python, "tools/dense_probe.py", *common, *extra],
            cwd=REPO_ROOT, env=job_env(args.gpus, args.no_p2p))
    return rc


def _seg_task_names() -> list[str]:
    """Task ids from the seg registry (imported lazily -- it pulls in torch/monai)."""
    sys.path.insert(0, REPO_ROOT)
    from dinov3.eval.medical.seg.tasks_seg import REGISTRY
    return list(REGISTRY)


def _load_profile(path: str | None) -> dict:
    """Optional per-task overrides: {"totalseg_seg": {"epochs": 500, "cache_num": 72}}.

    Keeps machine- and dataset-specific tuning (RAM caps, epoch budgets) out of the
    code, where it would silently apply to setups it was never measured on.
    """
    return json.loads(Path(path).read_text()) if path else {}


def cmd_downstream(args, extra: list[str]):
    python = resolve_python(args.python)
    run_dir = Path(args.run_dir)
    if args.checkpoint == "latest":
        iteration, dcp_dir = latest_checkpoint(run_dir)
        ensure_teacher(python, run_dir, iteration, dcp_dir)
        checkpoint = str(iteration)
    else:
        checkpoint = args.checkpoint

    seg_tasks = _seg_task_names() if args.seg_tasks == "all" else [
        t for t in args.seg_tasks.split(",") if t]
    modes = [m for m in args.modes.split(",") if m]
    for m in modes:
        if m not in ("frozen", "finetune"):
            raise SystemExit(f"--modes must be frozen and/or finetune, got {m!r}")
    profile = _load_profile(args.profile)

    down = run_dir / "downstream"
    jobs = []
    if args.probe_tasks:
        probe_out = down / "probe"
        jobs.append({
            "id": "probe",
            "log": str(probe_out / "probe.log"),
            "argv": [python, "-m", "dinov3.eval.medical.probe.run",
                     "--run_dir", str(run_dir), "--tasks", args.probe_tasks,
                     "--checkpoints", checkpoint, "--n_max", str(args.probe_n_max),
                     "--out", str(probe_out), *(["--wandb"] if args.wandb else [])],
        })
    for mode in modes:
        for task in seg_tasks:
            p = profile.get(task, {})
            out = down / "seg" / mode / task
            jobs.append({
                "id": f"{task}_{mode}",
                "log": str(out / "train.log"),
                "argv": [python, "-m", "dinov3.eval.medical.seg.run_seg",
                         "--run_dir", str(run_dir), "--task", task,
                         "--checkpoint", checkpoint, "--out", str(out),
                         f"--{'freeze' if mode == 'frozen' else 'finetune'}",
                         "--epochs", str(p.get("epochs", args.epochs)),
                         "--val_every", str(p.get("val_every", args.val_every)),
                         "--patience", str(p.get("patience", args.patience)),
                         "--batch_size", str(p.get("batch_size", args.batch_size)),
                         "--sw_batch_size", str(p.get("sw_batch_size", args.sw_batch_size)),
                         "--num_workers", str(args.num_workers),
                         "--n_max", str(p.get("n_max", args.n_max)),
                         "--cache_num", str(p.get("cache_num", args.cache_num)),
                         "--val_cache_num", str(p.get("val_cache_num", args.val_cache_num)),
                         *(["--wandb"] if args.wandb else []), *extra],
            })

    if args.dry_run:
        for j in jobs:
            print(f"{j['id']}: {' '.join(j['argv'])}")
        return 0

    q = JobQueue(args.gpus.split(","), down / "seg" / "_sweep", args.timeout * 3600, args.no_p2p)
    q.log(f"checkpoint={checkpoint} modes={','.join(modes)} seg_tasks={len(seg_tasks)}")
    return 1 if q.run(jobs) else 0


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # shared flags, attached to each subcommand so they can be written in the natural
    # position (`run.py downstream --gpus 0,1`) rather than only before the subcommand
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--python", default=None, help="interpreter to launch jobs with")
    common.add_argument("--gpus", default="0", help="comma GPU ids, e.g. 0,1")
    common.add_argument("--no-p2p", action="store_true",
                        help="set NCCL_P2P_DISABLE=1 (workaround for boxes where PCIe "
                             "peer-to-peer hangs NCCL at init)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pretrain", parents=[common], help="SSL pretraining via torchrun/FSDP")
    p.add_argument("--config", required=True, help="path to an ssl_*.yaml config")
    p.add_argument("--out", required=True, help="output/run directory")
    p.add_argument("--workers", type=int, default=None, help="dataloader workers per GPU")
    p.set_defaults(fn=cmd_pretrain)

    p = sub.add_parser("probe", parents=[common], help="frozen-backbone probes on a checkpoint")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default="latest", help="'latest' or comma iters")
    p.add_argument("--tasks", default="age,sex", help="supervised probe tasks ('' to skip)")
    p.add_argument("--label-free", action="store_true", default=True,
                   help="RankMe / feat_std feature-health metrics (default on)")
    p.add_argument("--no-label-free", dest="label_free", action="store_false")
    p.add_argument("--dense", action="store_true", help="also run the dense patch probe")
    p.add_argument("--datalist", default=f"{DATA_ROOT}/ssl_train_all.json")
    p.add_argument("--n-max", type=int, default=1500)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("downstream", parents=[common], help="linear probe + segmentation sweep")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default="latest", help="'latest' or an iteration")
    p.add_argument("--seg-tasks", default="all", help="'all' (registry) or comma task ids")
    p.add_argument("--probe-tasks", default="", help="comma probe task ids ('' to skip)")
    p.add_argument("--modes", default="frozen", help="frozen and/or finetune")
    p.add_argument("--profile", default=None, help="JSON of per-task overrides")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--sw-batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--n-max", type=int, default=0, help="cap volumes per task (0=all)")
    p.add_argument("--cache-num", type=int, default=0, help="max cached train volumes (0=all)")
    p.add_argument("--val-cache-num", type=int, default=0)
    p.add_argument("--probe-n-max", type=int, default=2000)
    p.add_argument("--timeout", type=float, default=40, help="per-job cap in hours")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the job commands and exit")
    p.set_defaults(fn=cmd_downstream)

    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    sys.exit(args.fn(args, extra))


if __name__ == "__main__":
    main()
