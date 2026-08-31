"""Frozen probe for ANY backbone/stride/tap combination, so backbones compare like-for-like.

Usage: probe_backbone.py <device> <config> <ckpt> <tap> <stride[,stride...]> <outtag>

Note the patch size is a property of the checkpoint, not a flag: fomo300k is a
16^3-patch ViT-L (1080-d, 24 blocks), alldata_ssl_v2 is an 8^3-patch ViT-B
(720-d, 12 blocks). A given `stride` therefore means different things to each --
what is comparable is the token grid it produces and the mm of anatomy per token.
"""
import sys, time, numpy as np, torch
sys.path.insert(0, '/home/lukas/projects/3Ddinov3')
import torch.nn.functional as F
from fomo26.common.backbone import load_backbone
from fomo26.task3_brainage.data import load_all, LR_AXIS

dev, config, ckpt, tap, strides, tag = (sys.argv[1], sys.argv[2], sys.argv[3],
                                        int(sys.argv[4]), sys.argv[5], sys.argv[6])
POOL = 3
OUT = '/tmp/claude-1000/-home-lukas-projects-3Ddinov3/f9326fa6-18c3-4cb8-9537-9c5c15df9497/scratchpad'

@torch.no_grad()
def tokens(bb, x, stride):
    w, b = bb.patch_embed.proj.weight, bb.patch_embed.proj.bias
    ns = bb.n_storage_tokens
    ac = w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    with torch.autocast('cuda', dtype=ac):
        f = F.conv3d(x, w, b, stride=stride)
        B, C, D, H, W = f.shape
        seq = [(bb.cls_token + 0 * bb.mask_token).expand(B, -1, -1)]
        if ns > 0:
            seq.append(bb.storage_tokens.expand(B, -1, -1))
        xx = torch.cat(seq + [f.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)], 1)
        for i in range(tap + 1):
            rope = bb.rope_embed(D=D, H=H, W=W) if bb.rope_embed is not None else None
            xx = bb.blocks[i](xx, rope)
        p = bb.norm(xx)[:, ns + 1:, :].reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).float()
        return F.adaptive_avg_pool3d(p, POOL).flatten(1), (D, H, W)

recs, vols, ages, coh = load_all()
bb, _ = load_backbone(config, ckpt, dev); bb.eval()
k = bb.patch_embed.proj.weight.shape[-1]
print(f'patch {k}^3, embed {bb.patch_embed.proj.weight.shape[0]}, depth {len(bb.blocks)}, tap {tap}', flush=True)
for S in [int(s) for s in strides.split(',')]:
    acc = None; t0 = time.time()
    for i in range(len(recs)):
        v = torch.from_numpy(np.asarray(vols[i], dtype=np.float32))[None, None].to(dev)
        with torch.no_grad():
            f, g = tokens(bb, v, S)
            f = 0.5 * (f + tokens(bb, torch.flip(v, dims=[2 + LR_AXIS]), S)[0])
        if acc is None:
            acc = np.empty((len(recs), f.shape[1]), dtype=np.float32)
            print(f'  stride {S}: grid {g} = {int(np.prod(g)):,} tokens, dim {f.shape[1]}', flush=True)
        acc[i] = f[0].float().cpu().numpy()
        if i % 150 == 0: print(f'   {i}/{len(recs)} {time.time()-t0:.0f}s', flush=True)
    np.savez(f'{OUT}/t3_{tag}_s{S}.npz', tta=acc, ages=ages, coh=coh)
    print(f'  saved {tag} stride {S} in {time.time()-t0:.0f}s', flush=True)
