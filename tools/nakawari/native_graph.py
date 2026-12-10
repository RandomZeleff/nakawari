# Nakawari complet en deux graphes ONNX pour le moteur natif (app/kira-bench, TensorRT for RTX) :
#   pair.onnx  : (a, b) → mouvement dans les deux sens (NeuFlow v2), MetricNet, caractéristiques des deux images
#   synth.onnx : sorties de la paire + t → image au temps t (RIFE 4.26 de DRBA à demi-taille, splatting à 3 niveaux,
#                fusion essai5 sur toute l'image ; pas de fusion sélective : TensorRT calcule l'image entière)
# Même chaîne que tools/nakawari/train.py (prepare) et GMFSS union (DRBA, Model.inference). Le splatting s'écrit en
# ScatterElements (addition) : opérateur standard, en f32 ; les réseaux en f16 (TensorRT for RTX suit les types).
#
#   <DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/native_graph.py --drba ../DRBA --ckpt tools/.cache/nakawari-train/essai5/last.pt
#        --out tools/.cache/trt --size 1280x768 [--check]
# --check : compare les graphes ONNX (ONNX Runtime CPU de .venv-trt absent ici : PyTorch contre PyTorch exporté) et
# écrit des entrées/sorties de référence (ref-*.bin) pour vérifier le moteur natif.
import os, sys, argparse
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--drba', required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--size', default='1280x768')
ap.add_argument('--frames', help='deux images PNG (même taille) pour les références ; sinon images aléatoires lissées')
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(args.drba)]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import models.model_gmfss_union.GMFSS as G
from models.rife_426_heavy.IFNet_HDv3 import IFNet
import models.rife_426_heavy.IFNet_HDv3 as RH
_warp = RH.warp
RH.warp = lambda x, f: _warp(x.float(), f.float()).to(x.dtype)   # grille de RIFE en f32, réseau en f16
from student import SlimGridNet
torch.set_grad_enabled(False)
F.l1_loss = lambda x, y, reduction='none': (x - y).abs()   # MetricNet : l1_loss n'a pas d'équivalent ONNX

CUDA = torch.device('cuda')
W, H = map(int, args.size.split('x'))
ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
nf_root, nf_name, nf_iters = ck['neuflow'].rsplit(':', 2)
sys.path.insert(0, nf_root)
from neuflow_glue import load_neuflow

model = G.Model()
model.load_model(os.path.join(args.drba, 'weights', 'train_log_gmfss_union'), -1)
if 'metric' in ck:
    model.metricnet.load_state_dict(ck['metric'])
fusion = SlimGridNet(ck['widths'])
fusion.load_state_dict(ck['student'])
rife = IFNet()
sd = torch.load(os.path.join(args.drba, 'weights', 'train_log_gmfss_union', 'rife.pkl'), map_location='cpu')
rife.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
neuflow = load_neuflow(nf_root, nf_name)   # déjà en f16, BN fusionnées
half = lambda x: F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)


def splat(x, flow, metric):
    """Softmax splatting (avant) : somme de (x·e, e) sur les 4 voisins, puis division. f32."""
    x, flow, e = x.float(), flow.float(), metric.float().exp()
    n, c, h, w = x.shape
    v = torch.cat((x * e, e), 1).reshape(c + 1, h * w)
    gx = torch.arange(w, device=x.device, dtype=torch.float32).view(1, w) + flow[0, 0]
    gy = torch.arange(h, device=x.device, dtype=torch.float32).view(h, 1) + flow[0, 1]
    x0, y0 = gx.floor(), gy.floor()
    out = torch.zeros(c + 1, h * w, device=x.device)
    for dx in (0, 1):
        for dy in (0, 1):
            ix, iy = x0 + dx, y0 + dy
            wt = (1 - (gx - ix).abs()) * (1 - (gy - iy).abs())
            wt = wt * ((ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)).float()
            idx = (iy.clamp(0, h - 1) * w + ix.clamp(0, w - 1)).long().reshape(1, -1).expand(c + 1, -1)
            out = out.scatter_add(1, idx, v * wt.reshape(1, -1))
    out = out.reshape(1, c + 1, h, w)
    return out[:, :-1] / (out[:, -1:] + 1e-7)


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.flow, self.metric, self.feat = neuflow, model.metricnet.half(), model.feat_ext.half()

    def forward(self, a, b):   # a, b : (1, 3, H, W) f16 en 0..1
        h0, h1 = half(a), half(b)
        x0, x1 = torch.cat([h0, h1]) * 255, torch.cat([h1, h0]) * 255
        fl = self.flow(x0, x1, iters_s16=1, iters_s8=int(nf_iters))[-1]
        f01, f10 = fl[:1], fl[1:]
        m0, m1 = self.metric(h0, h1, f01, f10)
        fa, fb = self.feat(a), self.feat(b)
        return (f01, f10, m0, m1, *fa, *fb)


class Synth(nn.Module):
    def __init__(self):
        super().__init__()
        self.rife, self.fusion = rife.half(), fusion.half()

    def forward(self, a, b, t, f01, f10, m0, m1, fa1, fa2, fa3, fb1, fb2, fb3):   # t : (1, 1, 1, 1) f16
        h0, h1 = half(a), half(b)
        mid = self.rife(torch.cat([h0, h1], 1), timestep=t.expand(1, 1, h0.shape[2], h0.shape[3]), scale_list=[16, 8, 4, 2, 1])[0]
        tf = t.float()
        F1, F2, Z1, Z2 = tf * f01.float(), (1 - tf) * f10.float(), tf * m0.float(), (1 - tf) * m1.float()
        d = lambda x, s: F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False)
        F1d, F2d, Z1d, Z2d = d(F1, .5) * .5, d(F2, .5) * .5, d(Z1, .5), d(Z2, .5)
        F1q, F2q, Z1q, Z2q = d(F1, .25) * .25, d(F2, .25) * .25, d(Z1, .25), d(Z2, .25)
        I1, I2 = splat(h0, F1, Z1), splat(h1, F2, Z2)
        g1 = torch.cat([splat(fa1, F1, Z1), splat(fb1, F2, Z2)], 1)
        g2 = torch.cat([splat(fa2, F1d, Z1d), splat(fb2, F2d, Z2d)], 1)
        g3 = torch.cat([splat(fa3, F1q, Z1q), splat(fb3, F2q, Z2q)], 1)
        x = torch.cat([I1, mid.float(), I2], 1)
        out = self.fusion(x.half(), g1.half(), g2.half(), g3.half())
        return out.clamp(0, 1)


pair, synth = Pair().to(CUDA).eval(), Synth().to(CUDA).eval()
neuflow.init_bhwd(2, H // 2, W // 2, CUDA, amp=True)

# images de référence
if args.frames:
    from PIL import Image
    a, b = [torch.from_numpy(np.asarray(Image.open(p).convert('RGB').resize((W, H)), np.float32) / 255).permute(2, 0, 1)[None] for p in args.frames.split(',')]
else:
    g = torch.Generator().manual_seed(1)
    a = F.avg_pool2d(torch.rand(1, 3, H, W, generator=g), 9, 1, 4)
    b = torch.roll(a, (5, 9), (2, 3))
a, b = a.to(CUDA).half(), b.to(CUDA).half()
t = torch.full((1, 1, 1, 1), 0.4, device=CUDA).half()

po = pair(a, b)
out = synth(a, b, t, *po)
os.makedirs(args.out, exist_ok=True)
names_p = ['f01', 'f10', 'm0', 'm1', 'fa1', 'fa2', 'fa3', 'fb1', 'fb2', 'fb3']
torch.onnx.export(pair, (a, b), os.path.join(args.out, f'pair-{W}x{H}.onnx'), input_names=['a', 'b'],
                  output_names=names_p, opset_version=17, dynamo=False)
torch.onnx.export(synth, (a, b, t, *po), os.path.join(args.out, f'synth-{W}x{H}.onnx'),
                  input_names=['a', 'b', 't', *names_p], output_names=['out'], opset_version=17, dynamo=False)
ref = os.path.join(args.out, f'ref-{W}x{H}')
os.makedirs(ref, exist_ok=True)
for n, x in zip(['a', 'b', 't', *names_p, 'out'], [a, b, t, *po, out]):
    x.float().cpu().numpy().astype(np.float32).tofile(os.path.join(ref, n + '.bin'))
    print(n, tuple(x.shape), x.dtype)
print('écrit :', args.out)

# Synthèse en trois graphes pour le moteur natif : TensorRT for RTX ne fait pas l'addition par dispersion du
# splatting ; RIFE et la fusion vont sur TensorRT, le splatting sur CUDA (ONNX Runtime CUDA), données sur la carte.
class RifeG(nn.Module):
    def __init__(self):
        super().__init__(); self.rife = synth.rife
    def forward(self, a, b, t):
        h0, h1 = half(a), half(b)
        return self.rife(torch.cat([h0, h1], 1), timestep=t.expand(1, 1, h0.shape[2], h0.shape[3]), scale_list=[16, 8, 4, 2, 1])[0]


class SplatG(nn.Module):
    def forward(self, a, b, t, f01, f10, m0, m1, fa1, fa2, fa3, fb1, fb2, fb3):
        h0, h1 = half(a), half(b)
        tf = t.float()
        F1, F2, Z1, Z2 = tf * f01.float(), (1 - tf) * f10.float(), tf * m0.float(), (1 - tf) * m1.float()
        d = lambda x, s: F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False)
        F1d, F2d, Z1d, Z2d = d(F1, .5) * .5, d(F2, .5) * .5, d(Z1, .5), d(Z2, .5)
        F1q, F2q, Z1q, Z2q = d(F1, .25) * .25, d(F2, .25) * .25, d(Z1, .25), d(Z2, .25)
        return (splat(h0, F1, Z1).half(), splat(h1, F2, Z2).half(),
                torch.cat([splat(fa1, F1, Z1), splat(fb1, F2, Z2)], 1).half(),
                torch.cat([splat(fa2, F1d, Z1d), splat(fb2, F2d, Z2d)], 1).half(),
                torch.cat([splat(fa3, F1q, Z1q), splat(fb3, F2q, Z2q)], 1).half())


class FuseG(nn.Module):
    def __init__(self):
        super().__init__(); self.fusion = synth.fusion
    def forward(self, i1, mid, i2, g1, g2, g3):
        return self.fusion(torch.cat([i1, mid, i2], 1), g1, g2, g3).clamp(0, 1)


rg, sg, fg = RifeG().eval(), SplatG().eval(), FuseG().eval()
mid = rg(a, b, t)
sp = sg(a, b, t, *po)
out3 = fg(sp[0], mid, sp[1], *sp[2:])
print('trois graphes contre un seul : écart max', (out3.float() - out.float()).abs().max().item())
ex = lambda m, x, i, o, n: torch.onnx.export(m, x, os.path.join(args.out, f'{n}-{W}x{H}.onnx'), input_names=i, output_names=o, opset_version=17, dynamo=False)
ex(rg, (a, b, t), ['a', 'b', 't'], ['mid'], 'rife')
ex(sg, (a, b, t, *po), ['a', 'b', 't', *names_p], ['i1', 'i2', 'g1', 'g2', 'g3'], 'splat')
ex(fg, (sp[0], mid, sp[1], *sp[2:]), ['i1', 'mid', 'i2', 'g1', 'g2', 'g3'], ['out'], 'fuse')
print('rife, splat, fuse écrits')
