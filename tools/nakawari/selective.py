# Fusion sélective, mesure préalable : combien de tuiles ont vraiment besoin de la fusion, et que perd-on en
# remplaçant les autres par un simple mélange des deux images déplacées (splatting pleine taille) ?
#
# Pour chaque image : sortie de la fusion allégée (mouvement NeuFlow), repli « mélange » pleine taille, puis
# composition tuile par tuile (fusion sur les tuiles choisies, mélange ailleurs, coupure franche : les coutures ne
# sont pas encore traitées). Deux façons de choisir les tuiles :
#   - oracle : les tuiles où le mélange s'écarte le plus de la fusion (borne haute, non calculable en vrai) ;
#   - indice : désaccord entre les deux images déplacées + trous, calculable sur le GPU pour presque rien.
#
#   <DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/selective.py --drba <DRBA> --neuflow <NeuFlow_v2> \
#       --student tools/.cache/nakawari-train/essai4/last.pt --hard tools/.cache/nakawari-train/hard [--clips a.mp4@12:00,...]
import os, sys, argparse, json, math, subprocess
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument('--drba', required=True)
ap.add_argument('--neuflow', required=True)
ap.add_argument('--student', required=True)
ap.add_argument('--hard')
ap.add_argument('--tile', type=int, default=64, help='côté des tuiles, en pixels d\'une image 1920 de large')
ap.add_argument('--clips', default='', help='vidéos@début (10 s chacune), sans vérité : part de tuiles choisies')
ap.add_argument('--sparse', action='store_true', help='simule la fusion qui saute les tuiles inactives')
ap.add_argument('--preview', help='dossier : ralentis côte à côte (fusion partout | sélective) des --clips, puis fin')
ap.add_argument('--threshold', type=float, default=0.12, help="seuil de l'indice pour --preview")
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
    """Softmax splatting sans la division finale : (x·e, e) accumulés, pour mélanger deux sources ensuite."""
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
if 'metric' in ck:  # MetricNet réapprise avec la fusion (train.py --metric)
    model.metricnet.load_state_dict(ck['metric'])
grabbed, MASK = [], [None]


def grab(*inputs):
    grabbed[:] = inputs
    return student(*inputs)


model.fusionnet = grab


def mask_hook(m, i, o):
    """Moteur : une convolution ne calcule que les tuiles de la zone de calcul, ailleurs elle écrit des zéros."""
    if MASK[0] is None:
        return o
    return o * F.interpolate(MASK[0], size=o.shape[-2:], mode='nearest').to(o.dtype)


for m in student.modules():
    if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
        m.register_forward_hook(mask_hook)


def run(a, b, t=0.5):
    """a, b : 1×3×H×W (0..1, H, W multiples de 128). Sortie de la fusion, repli mélange, indice de difficulté."""
    with torch.autocast('cuda'):
        reuse = model.reuse(a, b, 1.0)
        half = [F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False) for x in (a, b)]
        mid = rife(torch.cat(half, 1), timestep=t, scale_list=[16, 8, 4, 2, 1])[0]
        out = model.inference(a, b, reuse, timestep0=t, timestep1=1 - t, rife=mid).float()
    up = lambda x, s=1: F.interpolate(x.float(), scale_factor=2, mode='bilinear', align_corners=False) * s
    f01, f10, z0, z1 = up(reuse[0], 2), up(reuse[1], 2), up(reuse[2]), up(reuse[3])
    s0, s1 = splat_raw(a, t * f01, t * z0), splat_raw(b, (1 - t) * f10, (1 - t) * z1)
    acc = (1 - t) * s0 + t * s1
    hole = acc[:, -1:] < 1e-4
    blend = torch.where(hole, up(mid).clamp(0, 1), acc[:, :3] / (acc[:, -1:] + 1e-7))
    # indice : les deux images déplacées se contredisent (lissé sur 8 px), ou l'une des deux a un trou
    w0, w1 = s0[:, :3] / (s0[:, 3:] + 1e-7), s1[:, :3] / (s1[:, 3:] + 1e-7)
    miss = ((s0[:, 3:] < 1e-3) | (s1[:, 3:] < 1e-3)).float()
    disagree = torch.maximum((w0 - w1).abs().mean(1, True), miss)
    score = F.avg_pool2d(disagree, 8, 8, ceil_mode=True)
    return out.clamp(0, 1), blend.clamp(0, 1), score


def tiles_of(x, T):
    """Moyenne (ou max pour l'indice) par tuile T×T."""
    return F.avg_pool2d(x, T, T, ceil_mode=True)


def compose(out, blend, sel, T):
    m = F.interpolate(sel.float(), scale_factor=T, mode='nearest')[..., :out.shape[2], :out.shape[3]]
    return m * out + (1 - m) * blend


def psnr(x, gt):
    x = (x * 255).round()
    return 10 * math.log10(255 ** 2 / ((x - gt) ** 2).mean().item())


FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
THRESH = sorted({0.03, 0.05, 0.08, 0.12, 0.18, 0.25, args.threshold})


def evaluate(items):
    res = {}
    for a8, gt8, b8 in items:
        h, w = gt8.shape[1:]
        T = max(8, round(args.tile * w / 1920 / 8) * 8) if w >= 960 else args.tile // 2
        pad = (0, -w % 128, 0, -h % 128)
        a, b = [F.pad(x[None].to(CUDA).float() / 255, pad, mode='replicate') for x in (a8, b8)]
        out, blend, score = run(a, b)
        gt = gt8.to(CUDA).float()[None]
        crop = lambda x: x[..., :h, :w]
        out, blend = crop(out), crop(blend)
        res.setdefault('full', []).append(psnr(out, gt))
        oracle = tiles_of((out - blend).abs().mean(1, True), T)
        hint = F.max_pool2d(crop(F.interpolate(score, scale_factor=8, mode='nearest')), T, T, ceil_mode=True)
        hint_d = F.max_pool2d(hint, 3, 1, 1)   # une tuile de marge autour des tuiles choisies
        n = oracle.numel()
        for f in FRACS:
            k = round(f * n)
            sel = torch.zeros_like(oracle, dtype=torch.bool).flatten()
            if k:
                sel[oracle.flatten().topk(k).indices] = True
            res.setdefault(('oracle', f), []).append(psnr(compose(out, blend, sel.view_as(oracle), T), gt))
        if args.sparse:   # fusion calculée seulement sur la sélection élargie de k tuiles (zéros ailleurs)
            for tag, sel in (('creux', hint_d > args.threshold), ('creux-nm', hint > args.threshold)):
              for k in (0, 1, 2, 3):
                  zone = F.max_pool2d(sel.float(), 2 * k + 1, 1, k) if k else sel.float()
                  full = torch.zeros(1, 1, *[(x + T - 1) // T * T for x in a.shape[-2:]], device=CUDA)
                  zt = F.interpolate(zone, scale_factor=T, mode='nearest')
                  full[..., :zt.shape[2], :zt.shape[3]] = zt[..., :full.shape[2], :full.shape[3]]
                  MASK[0] = full[..., :a.shape[2], :a.shape[3]]
                  with torch.autocast('cuda'):
                      o = crop(student(*grabbed).float().clamp(0, 1))
                  MASK[0] = None
                  res.setdefault((tag, k), []).append(psnr(compose(o, blend, sel, T), gt))
                  res.setdefault((tag, k, 'part'), []).append(zone.mean().item())
        for th in THRESH:
            for tag, hm in (('indice', hint), ('indice+marge', hint_d)):
                sel = hm > th
                res.setdefault((tag, th), []).append(psnr(compose(out, blend, sel, T), gt))
                res.setdefault((tag, th, 'part'), []).append(sel.float().mean().item())
    return {k: float(np.mean(v)) for k, v in res.items()}


def report(name, r):
    print(f'== {name} : fusion partout {r["full"]:.3f} dB', flush=True)
    if args.sparse:
        print(f'  sélective (seuil {args.threshold}, fusion exacte) {r["indice+marge", args.threshold]:.3f} dB | fusion calculée sur la sélection + k tuiles : ' +
              '  '.join(f'k={k} → {100 * r["creux", k, "part"]:.0f} % / {r["creux", k]:.3f}' for k in (0, 1, 2, 3)))
        print(f'  sélection sans marge (exacte {r["indice", args.threshold]:.3f} dB) | fusion calculée sur la sélection + k tuiles : ' +
              '  '.join(f'k={k} → {100 * r["creux-nm", k, "part"]:.0f} % / {r["creux-nm", k]:.3f}' for k in (0, 1, 2, 3)))
    print('  oracle (part fusionnée → dB) : ' + '  '.join(f'{int(f * 100)} % {r["oracle", f]:.3f}' for f in FRACS))
    for tag in ('indice', 'indice+marge'):
        print(f'  {tag:13s}: ' + '  '.join(f'seuil {th} → {100 * r[tag, th, "part"]:.0f} % / {r[tag, th]:.3f}' for th in THRESH))


def png(name):
    return torch.from_numpy(np.array(Image.open(os.path.join(BENCH, name + '.png')).convert('RGB'))).permute(2, 0, 1)


def drawn_pairs(path, start, W, H):
    """Paires d'images dessinées successives (les images tenues sont sautées), 10 s à partir de start (secondes)."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', start, '-t', '10', '-i', path, '-vf', f'scale={W}:{H},format=rgb24',
                          '-f', 'rawvideo', 'pipe:1'], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    prev = None
    for fr in frames:
        if prev is not None and np.abs(fr.astype(np.int16) - prev).mean() < 0.3:
            continue
        if prev is not None:
            yield prev, fr
        prev = fr


def preview():
    """Ralenti à 12 i/s : image dessinée, image ajoutée, image dessinée… Gauche : fusion partout ; droite : sélective.
    Une seconde vidéo montre les tuiles envoyées à la fusion (teinte rouge)."""
    os.makedirs(args.preview, exist_ok=True)
    W, H = 1920, 1080
    T = args.tile
    font = "fontfile='C\:/Windows/Fonts/segoeuib.ttf'"
    lab = lambda t, x: f"drawtext={font}:text='{t}':x={x}:y=14:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=6"
    for spec in [s for s in args.clips.split(',') if s]:
        path, start = spec.rsplit('@', 1)
        name = os.path.splitext(os.path.basename(path))[0].split('_')[0] + (f'-{start}' if start not in ('0', '720') else '')
        enc = lambda out, w, vf: subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{H}',
            '-r', '12', '-i', 'pipe:0', '-vf', vf, '-c:v', 'hevc_nvenc', '-cq', '18', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
        sbs = enc(os.path.join(args.preview, f'{name}-fusion-selective-ralenti.mp4'), 2 * W,
                  f"{lab('Fusion partout', 14)},{lab(f'Fusion sélective (seuil {args.threshold})', W + 14)}")
        mask = enc(os.path.join(args.preview, f'{name}-tuiles-fusionnees-ralenti.mp4'), W, lab('Rouge = tuiles fusionnées', 14))
        parts, first = [], True
        for prev, fr in drawn_pairs(path, start, W, H):
            a, b = [F.pad(torch.from_numpy(x.copy()).permute(2, 0, 1)[None].to(CUDA).float() / 255, (0, -W % 128, 0, -H % 128), mode='replicate') for x in (prev, fr)]
            out, blend, score = run(a, b)
            out, blend = out[..., :H, :W], blend[..., :H, :W]
            hint = F.max_pool2d(F.interpolate(score, scale_factor=8, mode='nearest')[..., :H, :W], T, T, ceil_mode=True)
            sel = F.max_pool2d(hint, 3, 1, 1) > args.threshold
            parts.append(sel.float().mean().item())
            mix = compose(out, blend, sel, T)
            m = F.interpolate(sel.float(), scale_factor=T, mode='nearest')[..., :H, :W]
            tint = mix * (1 - 0.35 * m) + torch.tensor([1., 0, 0], device=CUDA).view(1, 3, 1, 1) * 0.35 * m
            img = lambda x: (x[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            src = prev if first else None
            first = False
            for left, right, single in ([(prev, prev, prev)] if src is not None else []) + [(img(out), img(mix), img(tint)), (fr, fr, fr)]:
                sbs.stdin.write(np.concatenate([left, right], 1).tobytes())
                mask.stdin.write(np.ascontiguousarray(single).tobytes())
        for p in (sbs, mask):
            p.stdin.close(); p.wait()
        print(f'{name} : {len(parts)} images ajoutées, {100 * np.mean(parts):.0f} % de tuiles fusionnées en moyenne', flush=True)


if args.preview:
    preview()
    sys.exit(0)
bench = [[png(f'{i}_{k}') for k in range(3)] for i in json.load(open(os.path.join(BENCH, 'index.json')))]
report(f'banc ({len(bench)} triplets)', evaluate(bench))
if args.hard:
    hf = np.fromfile(os.path.join(args.hard, 'flags.bin'), np.uint8)
    hm = np.fromfile(os.path.join(args.hard, 'motion.bin'), np.float32)
    hs = np.memmap(os.path.join(args.hard, 'samples.bin'), np.uint8, 'r', shape=(len(hf), 3, 384, 384, 3))
    hard = [[torch.from_numpy(np.array(hs[i, k])).permute(2, 0, 1) for k in range(3)] for i in [i for i in np.argsort(-hm) if hf[i]][:64]]
    report(f'combats ({len(hard)} triplets 384×384)', evaluate(hard))

# extraits réels, sans vérité : quelle part des tuiles l'indice enverrait à la fusion (1280×720, tuiles à l'échelle)
for spec in [s for s in args.clips.split(',') if s]:
    path, start = spec.rsplit('@', 1)
    W, H = 1280, 720
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', start, '-t', '10', '-i', path, '-vf', f'scale={W}:{H},format=rgb24',
                          '-f', 'rawvideo', 'pipe:1'], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    T = round(args.tile * W / 1920)
    parts, prev = {th: [] for th in THRESH}, None
    for fr in frames:   # paires d'images dessinées différentes (les images tenues sont sautées)
        if prev is not None and np.abs(fr.astype(np.int16) - prev).mean() < 0.3:
            continue
        if prev is not None:
            a, b = [F.pad(torch.from_numpy(x.copy()).permute(2, 0, 1)[None].to(CUDA).float() / 255, (0, -W % 128, 0, -H % 128), mode='replicate') for x in (prev, fr)]
            _, _, score = run(a, b)
            hint = F.max_pool2d(F.interpolate(score, scale_factor=8, mode='nearest')[..., :H, :W], T, T, ceil_mode=True)
            hint = F.max_pool2d(hint, 3, 1, 1)
            for th in THRESH:
                parts[th].append((hint > th).float().mean().item())
        prev = fr
    n = len(parts[THRESH[0]])
    print(f'== {os.path.basename(path)} @{start} : {n} paires, part de tuiles fusionnées (indice+marge) : ' +
          '  '.join(f'seuil {th} → {100 * np.mean(parts[th]):.0f} % (médiane {100 * np.median(parts[th]):.0f} %)' for th in THRESH), flush=True)
