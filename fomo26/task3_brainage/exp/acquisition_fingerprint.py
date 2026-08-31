"""Acquisition fingerprint: native through-plane resolution survives 1mm resampling
as an anisotropy in high-frequency gradient energy. 5mm slices -> one very smooth axis."""
import numpy as np, nibabel as nib, glob, json
from multiprocessing import Pool
ROOT='/home/lukas/data/FOMO300K-eval/Task_3'
def f(path):
    sub=path.split('/')[-3]
    d=np.asanyarray(nib.load(path).dataobj,dtype=np.float32)
    m=d>0
    s=np.percentile(d[m],90); d=d/max(s,1e-6)
    g=[]
    for ax in range(3):
        df=np.diff(d,axis=ax)
        mm=m if ax else m
        sl=[slice(None)]*3; sl[ax]=slice(1,None)
        w=m[tuple(sl)] & m[tuple([slice(None) if a!=ax else slice(0,-1) for a in range(3)])]
        g.append(float(np.sqrt((df[w]**2).mean())) if w.any() else 0.0)
    # second difference too (sharper resolution discriminator)
    g2=[]
    for ax in range(3):
        df=np.diff(d,n=2,axis=ax)
        w=[slice(None)]*3; w[ax]=slice(1,-1)
        ww=m[tuple(w)]
        g2.append(float(np.sqrt((df[ww]**2).mean())) if ww.any() else 0.0)
    return dict(sub=sub, gx=g[0],gy=g[1],gz=g[2], g2x=g2[0],g2y=g2[1],g2z=g2[2],
                nvox=int(m.sum()))
if __name__=='__main__':
    fs=sorted(glob.glob(f'{ROOT}/preprocessed/*/*/t1w.nii.gz'))
    with Pool(12) as p: rows=p.map(f,fs)
    json.dump(rows,open('/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad/t3_finger.json','w'))
    print('done',len(rows))
