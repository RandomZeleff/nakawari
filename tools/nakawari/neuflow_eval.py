# GMFlow remplacé par NeuFlow v2 dans GMFSS, sans réentraîner : qualité sur le banc (63 triplets) et les passages
# de combat, avec la fusion d'origine et une fusion allégée, et temps du mouvement d'une paire en 1920×1152.
#
#   <DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/neuflow_eval.py --drba <DRBA> --neuflow <NeuFlow_v2> \
#       --student tools/.cache/nakawari-train/essai4/last.pt --hard tools/.cache/nakawari-train/hard
import os, sys, argparse, json, math, time
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--drba', required=True)
ap.add_argument('--neuflow', required=True)
ap.add_argument('--student', help='fusion allégée (last.pt d\'un run de train.py)')
ap.add_argument('--hard')
ap.add_argument('--variants', default='gmflow,mixed:8,sintel:8,things:8,mixed:4')
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(args.drba), os.path.abspath(args.neuflow)]
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
import models.model_gmfss_union.GMFSS as G
from models.rife_426_heavy.IFNet_HDv3 import IFNet
from student import SlimGridNet
from neuflow_glue import load_neuflow, NeuFlowPair
torch.set_grad_enabled(False)
CUDA = torch.device('cuda')
BENCH = os.path.join(HERE, '..', '.cache', 'studio-bench')

# même splatting que train.py
def splat(x, flow, metric, strMode='soft'):
    """Softmax splatting (forward warp), same result as the reference operator; no gradient is needed here."""
    n, c, h, w = x.shape
    with torch.autocast('cuda', enabled=False):
        x, flow, e = x.float(), flow.float(), metric.float().exp()
        v = torch.cat((x * e, e), 1).permute(0, 2, 3, 1).reshape(-1, c + 1)
        gx = torch.arange(w, device=x.device).view(1, 1, w) + flow[:, 0]
        gy = torch.arange(h, device=x.device).view(1, h, 1) + flow[:, 1]
        x0, y0 = gx.floor(), gy.floor()
        base = (torch.arange(n, device=x.device) * h * w).view(n, 1, 1)
        out = v.new_zeros(n * h * w, c + 1)
        for dx in (0, 1):
            for dy in (0, 1):
                ix, iy = x0 + dx, y0 + dy
                wt = (1 - (gx - ix).abs()) * (1 - (gy - iy).abs())
                inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
                idx = (base + iy.clamp(0, h - 1).long() * w + ix.clamp(0, w - 1).long()).reshape(-1)
                out.index_add_(0, idx, v * (wt * inside).reshape(-1, 1))
        out = out.view(n, h, w, c + 1).permute(0, 3, 1, 2)
        return out[:, :c] / (out[:, c:] + 1e-7)


G.warp = splat
model = G.Model()
model.load_model(os.path.join(args.drba, 'weights', 'train_log_gmfss_union'), -1)
model.eval()
model.device(CUDA)
gmflow = model.flownet
fusion = model.fusionnet
rife = IFNet().to(CUDA).eval()
sd = torch.load(os.path.join(args.drba, 'weights', 'train_log_gmfss_union', 'rife.pkl'), map_location='cpu')
rife.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
student = None
if args.student:
    ck = torch.load(args.student, map_location='cpu', weights_only=True)
    student = SlimGridNet(ck['widths']).to(CUDA).eval()
    student.load_state_dict(ck['student'])


def png(name):
    return torch.from_numpy(np.array(Image.open(os.path.join(BENCH, name + '.png')).convert('RGB'))).permute(2, 0, 1)


bench = [[png(f'{i}_{k}') for k in range(3)] for i in json.load(open(os.path.join(BENCH, 'index.json')))]
hard = []
if args.hard:
    hf = np.fromfile(os.path.join(args.hard, 'flags.bin'), np.uint8)
    hm = np.fromfile(os.path.join(args.hard, 'motion.bin'), np.float32)
    hs = np.memmap(os.path.join(args.hard, 'samples.bin'), np.uint8, 'r', shape=(len(hf), 3, 384, 384, 3))
    for i in [i for i in np.argsort(-hm) if hf[i]][:64]:
        hard.append([torch.from_numpy(np.array(hs[i, k])).permute(2, 0, 1) for k in range(3)])

grabbed = []


def grab(*inputs):
    grabbed[:] = inputs
    return fusion(*inputs)


model.fusionnet = grab
refs = {}  # sorties avec GMFlow, pour l'écart aux pires zones


def evaluate(tag):
    res = {}
    for name, items in (('bench', bench), ('hard', hard)):
        for j, (a8, gt8, b8) in enumerate(items):
            h, w = gt8.shape[1:]
            pad = (0, -w % 128, 0, -h % 128)
            a, b = [F.pad(x[None].to(CUDA).float() / 255, pad, mode='replicate') for x in (a8, b8)]
            with torch.autocast('cuda'):
                reuse = model.reuse(a, b, 1.0)
                half = [F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False) for x in (a, b)]
                mid = rife(torch.cat(half, 1), timestep=0.5, scale_list=[16, 8, 4, 2, 1])[0]
                outs = {'orig': model.inference(a, b, reuse, timestep0=0.5, timestep1=0.5, rife=mid)}
                if student is not None:
                    outs['slim'] = student(*grabbed)
            gt = gt8.to(CUDA).float()
            for key, o in outs.items():
                o = (o.float()[0, :, :h, :w].clamp(0, 1) * 255).round()
                res.setdefault((name, key), []).append(10 * math.log10(255 ** 2 / ((o - gt) ** 2).mean().item()))
                k = (name, key, j)
                if tag == args.variants.split(',')[0]:   # la première variante sert de référence
                    refs[k] = o
                else:
                    d = (o - refs[k]).abs().mean(0)[None]
                    areas = F.avg_pool2d(d, 16, ceil_mode=True).flatten()
                    res.setdefault((name, key, 'gap'), []).append(areas.topk(max(1, areas.numel() // 100)).values.mean().item())
    return {k: float(np.mean(v)) for k, v in res.items()}


def timing(flow):
    """Mouvement d'une paire (deux sens) pour une image 1920×1152, calculé comme GMFSS à demi-taille."""
    a, b = torch.rand(2, 1, 3, 576, 960, device=CUDA)
    for _ in range(3):
        with torch.autocast('cuda'):
            flow(a, b); flow(b, a)
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(10):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.autocast('cuda'):
            flow(a, b); flow(b, a)
        e.record(); torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e))
    return best


for v in args.variants.split(','):
    if v == 'gmflow':
        model.flownet = gmflow
    else:
        name, iters = v.split(':')
        model.flownet = NeuFlowPair(load_neuflow(args.neuflow, name), int(iters))
    r = evaluate(v)
    ms = timing(model.flownet)
    line = f'{v:10s} mouvement {ms:6.1f} ms | banc : orig {r["bench", "orig"]:.3f} dB'
    if student is not None:
        line += f', slim {r["bench", "slim"]:.3f} dB'
    if hard:
        line += f' | combats : orig {r["hard", "orig"]:.3f} dB' + (f', slim {r["hard", "slim"]:.3f} dB' if student is not None else '')
    if v != args.variants.split(',')[0]:
        line += f' | écart pires zones à GMFlow : banc {r["bench", "orig", "gap"]:.1f}' + (f', combats {r["hard", "orig", "gap"]:.1f}' if hard else '')
    print(line, flush=True)
