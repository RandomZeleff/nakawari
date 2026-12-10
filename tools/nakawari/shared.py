# Pré-test « lourd par paire, léger par image » : la fusion ne tourne qu'à un ou deux instants d'ancrage par paire ;
# sa correction (fusion − mélange) est ramenée sur les pixels des deux images source, puis, pour chaque t, on ne fait
# plus que déplacer « image source + correction » et mélanger (coût d'un splatting au lieu d'une fusion).
#
# Deux mesures :
#   - accord avec la fusion actuelle à t = 0,2 … 0,8 (pas besoin de vérité : écart au moteur d'aujourd'hui) ;
#   - vérité à t = 0,5 sur le banc et les combats, avec des ancrages ailleurs qu'à 0,5 (la correction voyage).
#
#   <DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/shared.py --drba <DRBA> --neuflow <NeuFlow_v2> \
#       --student tools/.cache/nakawari-train/essai5/last.pt --hard tools/.cache/nakawari-train/hard
import os, sys, argparse, json, math
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument('--drba', required=True)
ap.add_argument('--neuflow', required=True)
ap.add_argument('--student', required=True)
ap.add_argument('--hard')
ap.add_argument('--limit', type=int, default=0, help='nombre de triplets (0 : tous)')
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


def splat_raw(x, flow, metric):
    """Softmax splatting sans la division finale : (x·e, e)."""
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
        return out.view(n, h, w, c + 1).permute(0, 3, 1, 2)


def splat(x, flow, metric, strMode='soft'):
    out = splat_raw(x, flow, metric)
    return out[:, :-1] / (out[:, -1:] + 1e-7)


G.warp = splat
model = G.Model()
model.load_model(os.path.join(args.drba, 'weights', 'train_log_gmfss_union'), -1)
model.eval()
model.device(CUDA)
model.flownet = NeuFlowPair(load_neuflow(args.neuflow, 'sintel'), 8)
rife = IFNet().to(CUDA).eval()
sd = torch.load(os.path.join(args.drba, 'weights', 'train_log_gmfss_union', 'rife.pkl'), map_location='cpu')
rife.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
ck = torch.load(args.student, map_location='cpu', weights_only=True)
student = SlimGridNet(ck['widths']).to(CUDA).eval()
student.load_state_dict(ck['student'])
if 'metric' in ck:
    model.metricnet.load_state_dict(ck['metric'])
model.fusionnet = student


def backwarp(x, flow):
    """x échantillonné en p + flow(p) (bilinéaire, bords répliqués)."""
    n, _, h, w = x.shape
    gx = (torch.arange(w, device=x.device).view(1, 1, w) + flow[:, 0]) * (2 / (w - 1)) - 1
    gy = (torch.arange(h, device=x.device).view(1, h, 1) + flow[:, 1]) * (2 / (h - 1)) - 1
    return F.grid_sample(x, torch.stack((gx, gy), -1), mode='bilinear', padding_mode='border', align_corners=True)


class Pair:
    """Tout ce qui est calculé une fois par paire (mouvement, métrique, caractéristiques)."""
    def __init__(self, a, b):
        self.a, self.b = a, b
        with torch.autocast('cuda'):
            self.reuse = model.reuse(a, b, 1.0)
        up = lambda x, s=1: F.interpolate(x.float(), scale_factor=2, mode='bilinear', align_corners=False) * s
        r = self.reuse
        self.f01, self.f10, self.z0, self.z1 = up(r[0], 2), up(r[1], 2), up(r[2]), up(r[3])
        self.half = torch.cat([F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False) for x in (a, b)], 1)

    def mid(self, t):
        """Image RIFE à t (sert de remplissage des trous, comme dans le moteur)."""
        with torch.autocast('cuda'):
            m = rife(self.half, timestep=t, scale_list=[16, 8, 4, 2, 1])[0]
        return F.interpolate(m.float(), scale_factor=2, mode='bilinear', align_corners=False).clamp(0, 1)

    def fusion(self, t, mid):
        m = F.interpolate(mid, scale_factor=0.5, mode='bilinear', align_corners=False)
        with torch.autocast('cuda'):
            return model.inference(self.a, self.b, self.reuse, timestep0=t, timestep1=1 - t, rife=m).float().clamp(0, 1)

    def blend(self, t, mid, x0=None, x1=None):
        """Mélange pleine taille des deux sources déplacées à t (x0/x1 : sources corrigées, sinon les images)."""
        s0 = splat_raw(self.a if x0 is None else x0, t * self.f01, t * self.z0)
        s1 = splat_raw(self.b if x1 is None else x1, (1 - t) * self.f10, (1 - t) * self.z1)
        acc = (1 - t) * s0 + t * s1
        hole = acc[:, -1:] < 1e-4
        out = torch.where(hole, mid, acc[:, :3] / (acc[:, -1:] + 1e-7))
        return out.clamp(0, 1), s0, s1

    def anchor(self, ta):
        """Correction à l'instant ta, ramenée sur les pixels de chaque source, + visibilité de chaque pixel source."""
        mid = self.mid(ta)
        fus = self.fusion(ta, mid)
        bl, s0, s1 = self.blend(ta, mid)
        R = fus - bl
        g0, g1 = ta * self.f01, (1 - ta) * self.f10
        R0, R1 = backwarp(R, g0), backwarp(R, g1)
        # part de chaque source là où ses pixels atterrissent : < 0,5 → pixel caché à ta, sa correction est inconnue
        w0, w1 = (1 - ta) * s0[:, 3:], ta * s1[:, 3:]
        dom0 = backwarp(w0 / (w0 + w1 + 1e-7), g0)
        dom1 = backwarp(w1 / (w0 + w1 + 1e-7), g1)
        return dict(t=ta, R0=R0, R1=R1, v0=(dom0 > 0.5).float(), v1=(dom1 > 0.5).float())

    def shared(self, t, anc, mode):
        if isinstance(anc, list):   # deux ancrages : on prend le plus proche
            anc = min(anc, key=lambda x: abs(x['t'] - t))
        R0, R1 = anc['R0'], anc['R1']
        if 'vis' in mode:
            R0, R1 = R0 * anc['v0'], R1 * anc['v1']
        if 'tent' in mode:   # près des images dessinées, la correction s'efface (à t = 0 l'image est la source)
            k = min(1.0, t * (1 - t) / (anc['t'] * (1 - anc['t'])))
            R0, R1 = R0 * k, R1 * k
        return self.blend(t, self.mid(t), self.a + R0, self.b + R1)[0]


def psnr(x, ref):
    mse = (((x * 255).round() - (ref * 255).round()) ** 2).mean().item()
    return 10 * math.log10(255 ** 2 / max(mse, 1e-10))


MODES = ['plain', 'vis', 'tent', 'vis+tent']
TS = [0.2, 0.4, 0.5, 0.6, 0.8]


def evaluate(items):
    res = {}
    add = lambda k, v: res.setdefault(k, []).append(v)
    for a8, gt8, b8 in items:
        h, w = gt8.shape[1:]
        pad = (0, -w % 128, 0, -h % 128)
        a, b = [F.pad(x[None].to(CUDA).float() / 255, pad, mode='replicate') for x in (a8, b8)]
        gt = gt8.to(CUDA).float()[None] / 255
        crop = lambda x: x[..., :h, :w]
        P = Pair(a, b)
        A5, A3, A7 = P.anchor(0.5), P.anchor(1 / 3), P.anchor(2 / 3)
        anchors = {'0.5': A5, '1/3+2/3': [A3, A7]}
        # accord avec la fusion actuelle, à chaque t
        for t in TS:
            mid = P.mid(t)
            ref = crop(P.fusion(t, mid))
            add(('accord', 'mélange', t), psnr(crop(P.blend(t, mid)[0]), ref))
            for an, A in anchors.items():
                for m in MODES:
                    add(('accord', f'{an} {m}', t), psnr(crop(P.shared(t, A, m)), ref))
        # vérité à t = 0,5 : fusion, mélange, et corrections venues d'ancrages à 1/3 ou 2/3 (elles voyagent)
        mid = P.mid(0.5)
        add(('vérité', 'fusion'), psnr(crop(P.fusion(0.5, mid)), gt))
        add(('vérité', 'mélange'), psnr(crop(P.blend(0.5, mid)[0]), gt))
        for m in MODES:
            add(('vérité', f'ancrage 0.5 {m}'), psnr(crop(P.shared(0.5, A5, m)), gt))
            add(('vérité', f'ancrage 1/3 {m}'), psnr(crop(P.shared(0.5, A3, m)), gt))
            add(('vérité', f'ancrage 2/3 {m}'), psnr(crop(P.shared(0.5, A7, m)), gt))
    return {k: float(np.mean(v)) for k, v in res.items()}


def report(name, r):
    print(f'\n== {name}')
    print('  vérité à t = 0,5 (dB) :')
    for k in sorted(k for k in r if k[0] == 'vérité'):
        print(f'    {k[1]:24s} {r[k]:.3f}')
    print('  accord avec la fusion actuelle (dB, plus haut = plus proche) :')
    rows = sorted({k[1] for k in r if k[0] == 'accord'}, key=lambda s: (s != 'mélange', s))
    print('    ' + ' ' * 22 + ''.join(f't={t:<7}' for t in TS) + 'moyenne')
    for row in rows:
        vals = [r['accord', row, t] for t in TS]
        print(f'    {row:22s}' + ''.join(f'{v:<9.2f}' for v in vals) + f'{np.mean(vals):.2f}')


def png(name):
    return torch.from_numpy(np.array(Image.open(os.path.join(BENCH, name + '.png')).convert('RGB'))).permute(2, 0, 1)


def preview(out_dir, clips, mode='vis+tent'):
    """Ralenti 12 i/s : image dessinée puis t = 0,2 / 0,5 / 0,8 (aucun n'est un ancrage). Gauche : fusion à chaque t ;
    droite : deux fusions par paire (1/3, 2/3), correction partagée."""
    import subprocess
    os.makedirs(out_dir, exist_ok=True)
    W, H = 1920, 1080
    font = "fontfile='C\\:/Windows/Fonts/segoeuib.ttf'"
    lab = lambda t, x: f"drawtext={font}:text='{t}':x={x}:y=14:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=6"
    for spec in clips:
        path, start, name = spec.split('@')
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', start, '-t', '10', '-i', path, '-vf', f'scale={W}:{H},format=rgb24',
                              '-f', 'rawvideo', 'pipe:1'], capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{2 * W}x{H}', '-r', '12',
                                '-i', 'pipe:0', '-vf', f"{lab('Fusion à chaque image', 14)},{lab('Deux fusions par paire, correction partagée', W + 14)}",
                                '-c:v', 'hevc_nvenc', '-cq', '18', '-pix_fmt', 'yuv420p', os.path.join(out_dir, f'{name}-correction-partagee-ralenti.mp4')],
                               stdin=subprocess.PIPE)
        img = lambda x: (x[0, :, :H, :W].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        prev, scores = None, []
        for fr in frames:
            if prev is not None and np.abs(fr.astype(np.int16) - prev).mean() < 0.3:
                continue
            if prev is not None:
                enc.stdin.write(np.concatenate([prev, prev], 1).tobytes())
                a, b = [F.pad(torch.from_numpy(x.copy()).permute(2, 0, 1)[None].to(CUDA).float() / 255, (0, 0, 0, -H % 128), mode='replicate') for x in (prev, fr)]
                P = Pair(a, b)
                A = [P.anchor(1 / 3), P.anchor(2 / 3)]
                for t in (0.2, 0.5, 0.8):
                    ref, sh = img(P.fusion(t, P.mid(t))), img(P.shared(t, A, mode))
                    scores.append(10 * math.log10(255 ** 2 / max(((ref.astype(np.float32) - sh) ** 2).mean(), 1e-10)))
                    enc.stdin.write(np.concatenate([ref, sh], 1).tobytes())
            prev = fr
        enc.stdin.write(np.concatenate([prev, prev], 1).tobytes())
        enc.stdin.close(); enc.wait()
        print(f'{name} : {len(scores) // 3} paires, accord moyen {np.mean(scores):.2f} dB, pire {np.min(scores):.2f} dB', flush=True)


if os.environ.get('PREVIEW'):
    preview(os.environ['PREVIEW'], [c for c in os.environ['CLIPS'].split(',') if c])
    sys.exit(0)
bench = [[png(f'{i}_{k}') for k in range(3)] for i in json.load(open(os.path.join(BENCH, 'index.json')))]
if args.limit:
    bench = bench[:args.limit]
report(f'banc ({len(bench)} triplets)', evaluate(bench))
if args.hard:
    hf = np.fromfile(os.path.join(args.hard, 'flags.bin'), np.uint8)
    hm = np.fromfile(os.path.join(args.hard, 'motion.bin'), np.float32)
    hs = np.memmap(os.path.join(args.hard, 'samples.bin'), np.uint8, 'r', shape=(len(hf), 3, 384, 384, 3))
    idx = [i for i in np.argsort(-hm) if hf[i]][:64]
    hard = [[torch.from_numpy(np.array(hs[i, k])).permute(2, 0, 1) for k in range(3)] for i in idx]
    report(f'combats ({len(hard)} triplets 384×384)', evaluate(hard))
