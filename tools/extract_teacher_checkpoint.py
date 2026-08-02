# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""
Extract a teacher checkpoint (the Gram-anchoring / fine-tuning hand-off format)
from a full DCP training checkpoint.

Background
----------
`train.py` writes two kinds of checkpoints:
  * Full training checkpoints  -> <output_dir>/ckpt/<iter>/   (student + teacher +
    optimizer, sharded DCP). Used to RESUME the same run.
  * Teacher eval dumps         -> <output_dir>/eval/<iter>/teacher_checkpoint.pth
    ({"teacher": {backbone.*, dino_head.*, ibot_head.*}}). Produced by `do_test`
    when `evaluation.eval_period_iterations > 0`. This is what `gram.ckpt` and
    `student.resume_from_teacher_chkpt` consume.

If you trained Stage 1 with `eval_period_iterations: 0` you only have the full DCP
checkpoints, which are NOT loadable by `gram.ckpt`. This script reads ONLY the EMA
teacher tensors out of a DCP checkpoint (no student / optimizer) and writes them in
the teacher_checkpoint.pth format -- exactly what `do_test` would have dumped.

The cleaner long-term fix is to set `evaluation.eval_period_iterations` in the
Stage-1 config so teacher checkpoints are dumped automatically during pretraining.

Usage
-----
    PYTHONPATH=. ./env/bin/python tools/extract_teacher_checkpoint.py \
        --dcp-dir   work_dir/<stage1>/ckpt/99999_keep \
        --out       work_dir/<stage1>/teacher_99999.pth

Then for Stage 2 (gram anchoring):
    ... gram.ckpt=work_dir/<stage1>/teacher_99999.pth \
        student.resume_from_teacher_chkpt=work_dir/<stage1>/teacher_99999.pth
"""

import argparse
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import TensorStorageMetadata


def _pick_prefix(keys):
    """Find the prefix under which the EMA teacher's tensors are stored.

    - Full SSLMetaArch checkpoint:        model.teacher.<backbone|dino_head|ibot_head>.*
    - Sharded teacher-only eval dump:     model.<backbone|dino_head|ibot_head>.*
    """
    for prefix in ("model.teacher.", "model."):
        if any(k.startswith(prefix + "backbone.") for k in keys):
            return prefix
    raise RuntimeError(
        "Could not locate teacher 'backbone.*' tensors in the checkpoint.\n"
        f"Available top-level keys (sample): {sorted(keys)[:10]}"
    )


def extract_teacher(dcp_dir: str, out_path: str) -> None:
    dcp_dir = Path(dcp_dir)
    if not dcp_dir.is_dir():
        raise NotADirectoryError(f"Not a DCP checkpoint directory: {dcp_dir}")

    reader = FileSystemReader(dcp_dir)
    metadata = reader.read_metadata()
    all_keys = list(metadata.state_dict_metadata.keys())
    prefix = _pick_prefix(all_keys)

    # Allocate only the teacher tensors, then let DCP reshard them into a single process.
    sd = {
        k: torch.empty(m.size, dtype=m.properties.dtype)
        for k, m in metadata.state_dict_metadata.items()
        if k.startswith(prefix) and isinstance(m, TensorStorageMetadata)
    }
    if not sd:
        raise RuntimeError(f"No tensors found under prefix '{prefix}'.")

    dcp.load(sd, storage_reader=reader, no_dist=True)

    teacher = {k[len(prefix):]: v for k, v in sd.items()}
    # The loader skips the heads for the gram teacher and the loss centers for the
    # student, so it is fine (and matches do_test) to keep backbone + heads here.
    n_backbone = sum(1 for k in teacher if k.startswith("backbone."))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"teacher": teacher}, out_path)

    print(f"Read prefix      : {prefix}")
    print(f"Teacher tensors  : {len(teacher)} ({n_backbone} backbone.*)")
    print(f"Saved            : {out_path}  ->  {{'teacher': {{...}}}}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dcp-dir", required=True, help="DCP checkpoint dir, e.g. work_dir/<run>/ckpt/99999_keep")
    p.add_argument("--out", required=True, help="Output teacher .pth path")
    args = p.parse_args()
    extract_teacher(args.dcp_dir, args.out)


if __name__ == "__main__":
    main()
