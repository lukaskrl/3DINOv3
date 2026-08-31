"""Native-1mm frozen probe: pad/crop brain bbox to a fixed patch-aligned grid."""
import sys, glob, numpy as np, torch, nibabel as nib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
import torch.nn.functional as F
from fomo26.common.backbone import load_backbone
ROOT='/home/lukas/data/FOMO300K-eval/Task_3'
SCR='/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'
TAG=sys.argv[1]; SHAPE=tuple(int(v) for v in sys.argv[2].split(','))

def prep(path):
    a=np.asanyarray(nib.load(path).dataobj,dtype=np.float32)
    lo,hi=np.percentile(a,[0.05,99.95])
    a=np.clip((a-lo)/(hi-lo+1e-6)*2-1,-1,1).astype(np.float32)
    m=a>-1.0
    sl=[]
    for ax in range(3):
        idx=np.where(m.any(axis=tuple(x for x in range(3) if x!=ax)))[0]
        sl.append((int(idx.min()),int(idx.max())+1))
    # centre the brain bbox in a fixed SHAPE box at NATIVE 1mm (crop if too big, pad with air)
    out=np.full(SHAPE,-1.0,dtype=np.float32); src=[];dst=[]
    for ax,(lo_,hi_) in enumerate(sl):
        n=hi_-lo_; c=(lo_+hi_)//2; want=SHAPE[ax]
        s0=max(0,c-want//2); s1=min(a.shape[ax],s0+want); s0=max(0,s1-want)
        d0=(want-(s1-s0))//2
        src.append(slice(s0,s1)); dst.append(slice(d0,d0+(s1-s0)))
    out[tuple(dst)]=a[tuple(src)]
    return torch.from_numpy(out)[None]

fs=sorted(glob.glob(f'{ROOT}/preprocessed/*/*/t1w.nii.gz')); subs=[f.split('/')[-3] for f in fs]
model,dt=load_backbone('/home/lukas/projects/3Ddinov3/work_dir/fomo300k/config.yaml',
                       '/home/lukas/projects/3Ddinov3/work_dir/fomo300k/teacher_213799.pth','cuda:0')
model.eval(); pool=ThreadPoolExecutor(8); CLS,MEAN,OCT=[],[],[]
bs=2
with torch.no_grad():
    for i in range(0,len(fs),bs):
        v=torch.stack(list(pool.map(prep,fs[i:i+bs]))).cuda()
        with torch.autocast('cuda',dtype=dt,enabled=dt is not None):
            o=model.forward_features(v)
        pt=o['x_norm_patchtokens'].float(); B,N,C=pt.shape
        g=tuple(s//16 for s in SHAPE)
        grid=pt.reshape(B,*g,C).permute(0,4,1,2,3)
        OCT.append(F.adaptive_avg_pool3d(grid,2).reshape(B,-1).cpu().numpy())
        CLS.append(o['x_norm_clstoken'].float().cpu().numpy()); MEAN.append(pt.mean(1).cpu().numpy())
        if i%100==0: print(f'{i}/{len(fs)}',flush=True)
np.savez(f'{SCR}/t3_feats_{TAG}.npz',cls=np.concatenate(CLS),mean=np.concatenate(MEAN),
         oct=np.concatenate(OCT),subs=np.array(subs))
print('saved',TAG,SHAPE,'grid',tuple(s//16 for s in SHAPE))
