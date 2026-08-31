"""Extract flip-TTA'd layer-19 3^3-pooled features at a given patch-embed stride.

Finer stride is pure token-density: the 16^3 kernel and its receptive field are
unchanged, only the sampling lattice gets denser (stride 8 = 50% overlap,
stride 4 = 75%). Cost is quadratic in token count via attention, but SDPA
dispatches to a memory-efficient kernel so peak memory stays flat (2.2 GiB at
stride 8, 4.3 GiB at stride 4) -- it is compute-bound, not memory-bound.
"""
import sys, time, numpy as np, torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import load_all, LR_AXIS
from fomo26.task3_brainage.extract import _tokens, CONFIG, CKPT

dev = sys.argv[1]
strides = [int(s) for s in sys.argv[2].split(',')]
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'

recs, vols, ages, coh = load_all()
bb, _ = load_backbone(CONFIG, CKPT, dev); bb.eval()
for S in strides:
    acc = np.empty((len(recs), 29160), dtype=np.float32); t0 = time.time()
    for i in range(len(recs)):
        v = torch.from_numpy(np.asarray(vols[i], dtype=np.float32))[None, None].to(dev)
        with torch.no_grad():
            f = _tokens(bb, v, stride=S, tap=19, pool=3)
            f = 0.5 * (f + _tokens(bb, torch.flip(v, dims=[2 + LR_AXIS]), stride=S, tap=19, pool=3))
        acc[i] = f[0].float().cpu().numpy()
        if i % 50 == 0:
            print(f'  s{S} {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
    np.savez(f'{OUT}/t3_s{S}.npz', tta=acc, ages=ages, coh=coh)
    print(f'saved stride {S} in {time.time()-t0:.0f}s', flush=True)
