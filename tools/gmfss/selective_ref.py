# Références PyTorch de la fusion sélective pour native/check.mjs --select : à partir des tenseurs d'un export
# (img0, img1, flow01, flow10, metric0, metric1, rife, out, t), écrit dans <export>/ref :
#   sel_score : score des tuiles de 64 px ; sel_blend : mélange seul (aucune tuile fusionnée) ;
#   sel_out : image composée au seuil donné (fusion complète de l'export sur les tuiles choisies).
#
#   <DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/selective_ref.py tools/.cache/nakawari-neuflow [--threshold 0.12]
import os, sys, json, argparse
sys.dont_write_bytecode = True
import numpy as np, torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('dir')
ap.add_argument('--threshold', type=float, default=0.12)
args = ap.parse_args()
REF = os.path.join(args.dir, 'ref')
meta = json.load(open(os.path.join(args.dir, 'ref.json')))
load = lambda n: torch.from_numpy(np.fromfile(os.path.join(REF, n + '.bin'), np.float32).reshape(meta['tensors'][n]))
t = meta['t']


def splat_raw(x, flow, metric):
    n, c, h, w = x.shape
    e = metric.exp()
    v = torch.cat((x * e, e), 1).permute(0, 2, 3, 1).reshape(-1, c + 1)
    gx = torch.arange(w).view(1, 1, w) + flow[:, 0]
    gy = torch.arange(h).view(1, h, 1) + flow[:, 1]
    x0, y0 = gx.floor(), gy.floor()
    out = v.new_zeros(n * h * w, c + 1)
    for dx in (0, 1):
        for dy in (0, 1):
            ix, iy = x0 + dx, y0 + dy
            wt = (1 - (gx - ix).abs()) * (1 - (gy - iy).abs())
            inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            idx = (iy.clamp(0, h - 1).long() * w + ix.clamp(0, w - 1).long()).reshape(-1)
            out.index_add_(0, idx, v * (wt * inside).reshape(-1, 1))
    return out.view(n, h, w, c + 1).permute(0, 3, 1, 2)


up = lambda x, s=1: F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False) * s
a, b = load('img0'), load('img1')
s0 = splat_raw(a, t * up(load('flow01'), 2), t * up(load('metric0')))
s1 = splat_raw(b, (1 - t) * up(load('flow10'), 2), (1 - t) * up(load('metric1')))
acc = (1 - t) * s0 + t * s1
blend = torch.where(acc[:, -1:] < 1e-4, up(load('rife')), acc[:, :3] / (acc[:, -1:] + 1e-7)).clamp(0, 1)
w0, w1 = s0[:, :3] / (s0[:, 3:] + 1e-7), s1[:, :3] / (s1[:, 3:] + 1e-7)
miss = ((s0[:, 3:] < 1e-3) | (s1[:, 3:] < 1e-3)).float()
disagree = torch.maximum((w0 - w1).abs().mean(1, True), miss)
score = F.max_pool2d(F.avg_pool2d(disagree, 8, 8), 8, 8)
sel = F.interpolate((score > args.threshold).float(), scale_factor=64, mode='nearest')
out = sel * load('out') + (1 - sel) * blend
for name, x in (('sel_score', score), ('sel_blend', blend), ('sel_out', out)):
    x.float().numpy().tofile(os.path.join(REF, name + '.bin'))
    meta['tensors'][name] = list(x.shape)
meta['select'] = args.threshold
json.dump(meta, open(os.path.join(args.dir, 'ref.json'), 'w'))
print(f'tuiles choisies au seuil {args.threshold} : {int((score > args.threshold).sum())} / {score.numel()}, '
      f'scores {score.min():.3f} … {score.max():.3f}')
