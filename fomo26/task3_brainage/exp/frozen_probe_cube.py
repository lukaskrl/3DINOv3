"""Frozen 3Dino feature probe for FOMO26 Task 3 (brain age)."""
import sys, glob, numpy as np, torch, nibabel as nib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
import torch.nn.functional as F
from fomo26.common.backbone import load_backbone

ROOT = '/home/lukas/data/FOMO300K-eval/Task_3'
SCR = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 96

def prep(path, size):
    a = np.asanyarray(nib.load(path).dataobj, dtype=np.float32)
    lo, hi = np.percentile(a, [0.05, 99.95])
    a = np.clip((a - lo) / (hi - lo + 1e-6) * 2 - 1, -1, 1).astype(np.float32)
    m = a > -1.0
    sl = []
    for ax in range(3):
        idx = np.where(m.any(axis=tuple(x for x in range(3) if x != ax)))[0]
        sl.append(slice(max(0, idx.min()-2), min(m.shape[ax], idx.max()+3)))
    a = a[tuple(sl)]
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None]
    return F.interpolate(t, size=(size,)*3, mode='trilinear', align_corners=False)[0]

fs = sorted(glob.glob(f'{ROOT}/preprocessed/*/*/t1w.nii.gz'))
subs = [f.split('/')[-3] for f in fs]
model, dt = load_backbone('/home/lukas/projects/3Ddinov3/work_dir/fomo300k/config.yaml',
                          '/home/lukas/projects/3Ddinov3/work_dir/fomo300k/teacher_213799.pth', 'cuda:0')
model.eval()
pool = ThreadPoolExecutor(8)
CLS, MEAN, OCT = [], [], []
bs = 4 if SIZE > 128 else 8
with torch.no_grad():
    for i in range(0, len(fs), bs):
        v = torch.stack(list(pool.map(lambda p: prep(p, SIZE), fs[i:i+bs]))).cuda()
        with torch.autocast('cuda', dtype=dt, enabled=dt is not None):
            o = model.forward_features(v)
        pt = o['x_norm_patchtokens'].float()          # (B, N, C)
        g = round(pt.shape[1] ** (1/3))
        B, N, C = pt.shape
        grid = pt.reshape(B, g, g, g, C).permute(0, 4, 1, 2, 3)
        oct_ = F.adaptive_avg_pool3d(grid, 2).reshape(B, -1)
        CLS.append(o['x_norm_clstoken'].float().cpu().numpy())
        MEAN.append(pt.mean(1).cpu().numpy()); OCT.append(oct_.cpu().numpy())
        if i % 80 == 0: print(f'{i}/{len(fs)}', flush=True)
np.savez(f'{SCR}/t3_feats_{SIZE}.npz', cls=np.concatenate(CLS), mean=np.concatenate(MEAN),
         oct=np.concatenate(OCT), subs=np.array(subs))
print('saved', SIZE, np.concatenate(CLS).shape, np.concatenate(OCT).shape)
