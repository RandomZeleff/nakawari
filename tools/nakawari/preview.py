# Side-by-side slow motion (4x): original GMFSS on the left, the light fusion of a train.py checkpoint on the right.
# With --neuflow <NeuFlow_v2 dir>:<checkpoint>:<iters>: the light fusion on both sides, GMFlow motion on the left,
# NeuFlow v2 motion on the right.
# PyTorch preview with the RIFE of GMFSS union (the Studio uses its lite RIFE).
#
#   <python> -I -B tools/nakawari/preview.py --drba <DRBA> --ck <last.pt> --video v.mp4 --out cmp.mp4 [--seconds 5]
#
# The window with the most motion between --from and --to is picked. Needs ffmpeg.
import os, sys, argparse, subprocess, shutil, tempfile
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--drba', required=True)
ap.add_argument('--ck', required=True)
ap.add_argument('--video', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--from', dest='start', type=float, default=30)
ap.add_argument('--to', type=float, default=60)
ap.add_argument('--seconds', type=float, default=5)
ap.add_argument('--neuflow', help='<NeuFlow_v2 dir>:<mixed|sintel|things>:<iters>')
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(args.drba)]
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import models.model_gmfss_union.GMFSS as G
from models.rife_426_heavy.IFNet_HDv3 import IFNet
from student import SlimGridNet
NF = None
if args.neuflow:
    nf_root, nf_name, nf_iters = args.neuflow.rsplit(':', 2)
    sys.path.insert(0, os.path.abspath(nf_root))
    from neuflow_glue import load_neuflow, NeuFlowPair
torch.set_grad_enabled(False)
CUDA = torch.device('cuda')
W, H, FPS = 1280, 720, 24000 / 1001


def splat(x, flow, metric, strMode='soft'):
    n, c, h, w = x.shape
    with torch.autocast('cuda', enabled=False):
        x, flow, e = x.float(), flow.float(), metric.float().exp()
        v = torch.cat((x * e, e), 1).permute(0, 2, 3, 1).reshape(-1, c + 1)
        gx = torch.arange(w, device=x.device).view(1, 1, w) + flow[:, 0]
        gy = torch.arange(h, device=x.device).view(1, h, 1) + flow[:, 1]
        x0, y0 = gx.floor(), gy.floor()
        out = v.new_zeros(n * h * w, c + 1)
        for dx in (0, 1):
            for dy in (0, 1):
                ix, iy = x0 + dx, y0 + dy
                wt = (1 - (gx - ix).abs()) * (1 - (gy - iy).abs())
                inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
                idx = (iy.clamp(0, h - 1).long() * w + ix.clamp(0, w - 1).long()).reshape(-1)
                out.index_add_(0, idx, v * (wt * inside).reshape(-1, 1))
        out = out.view(n, h, w, c + 1).permute(0, 3, 1, 2)
        return out[:, :c] / (out[:, c:] + 1e-7)


G.warp = splat
weights = os.path.join(args.drba, 'weights', 'train_log_gmfss_union')
model = G.Model()
model.load_model(weights, -1)
model.eval()
model.device(CUDA)
teacher = model.fusionnet
rife = IFNet().to(CUDA).eval()
sd = torch.load(os.path.join(weights, 'rife.pkl'), map_location='cpu')
rife.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
ck = torch.load(args.ck, map_location='cpu')
student = SlimGridNet(ck['widths'])
student.load_state_dict(ck['student'])
student.to(CUDA).eval()
grabbed = []


def grab(*inputs):
    grabbed[:] = inputs
    return teacher(*inputs)


model.fusionnet = grab
gmflow = model.flownet
if args.neuflow:
    NF = NeuFlowPair(load_neuflow(nf_root, nf_name), int(nf_iters))

raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', str(args.start), '-t', str(args.to - args.start), '-i', args.video,
                               '-vf', f'scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def blocks(a, b):
    d = np.abs(a[::2, ::2].astype(np.int16).sum(2) // 3 - b[::2, ::2].astype(np.int16).sum(2) // 3)
    h, w = d.shape[0] // 16 * 16, d.shape[1] // 16 * 16
    return d[:h, :w].reshape(h // 16, 16, w // 16, 16).mean((1, 3))


new, cut, motion = [True], [True], [0.0]
for i in range(1, len(frames)):
    d = blocks(frames[i - 1], frames[i])
    same = d.max() < 6 and d.mean() < 1.2
    is_cut = not same and (d.mean() > 28 or (d > 30).mean() > 0.45)
    new.append(not same)
    cut.append(bool(is_cut))
    motion.append(0.0 if same or is_cut else float(d.mean()))
n = min(len(frames), round(args.seconds * FPS))
total = np.concatenate(([0], np.cumsum(motion)))
first = int(np.argmax(total[n:] - total[:-n]))
print(f'window: {args.start + first / FPS:.1f} s to {args.start + (first + n) / FPS:.1f} s', flush=True)

# drawings of the window: [first frame index, frames on screen]
drawings = []
for i in range(first, first + n):
    if not drawings or new[i]:
        drawings.append([i, 1])
    else:
        drawings[-1][1] += 1


def tensor(i):
    x = torch.from_numpy(np.array(frames[i])).to(CUDA).permute(2, 0, 1)[None].float() / 255
    return F.pad(x, (0, -W % 128, 0, -H % 128), mode='replicate')


def image(t):
    return (t.float()[0, :, :H, :W].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


font = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 30)
tmp = tempfile.mkdtemp(prefix='kira-preview-')
count = 0


def write(left, right):
    global count
    im = Image.fromarray(np.concatenate((left, right), 1))
    d = ImageDraw.Draw(im)
    labels = ('Mouvement GMFlow', f'Mouvement NeuFlow v2 ({nf_name})') if NF else ('GMFSS d’origine', f'Allégé (pas {ck["it"]})')
    for x, text in ((0, labels[0]), (W, labels[1])):
        d.rectangle((x + 12, 12, x + 28 + d.textlength(text, font=font), 58), fill=(0, 0, 0))
        d.text((x + 20, 16), text, font=font, fill=(255, 255, 255))
    d.line((W, 0, W, H), fill=(255, 255, 255), width=3)
    im.save(os.path.join(tmp, f'{count:05d}.png'), compress_level=1)
    count += 1


for k, (i, hold) in enumerate(drawings):
    a8 = np.array(frames[i])
    nxt = drawings[k + 1][0] if k + 1 < len(drawings) else None
    steps = 4 * hold
    if nxt is None or cut[nxt]:
        for _ in range(steps):
            write(a8, a8)
        continue
    a, b = tensor(i), tensor(nxt)
    with torch.autocast('cuda'):
        model.flownet = gmflow
        reuse = model.reuse(a, b, 1.0)
        if NF:
            model.flownet = NF
            reuse2 = model.reuse(a, b, 1.0)
        half = [F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False) for x in (a, b)]
    write(a8, a8)
    for s in range(1, steps):
        t = s / steps
        with torch.autocast('cuda'):
            mid = rife(torch.cat(half, 1), timestep=t, scale_list=[16, 8, 4, 2, 1])[0]
            orig = model.inference(a, b, reuse, timestep0=t, timestep1=1 - t, rife=mid)
            light = student(*[x.float() for x in grabbed])
            if NF:
                model.inference(a, b, reuse2, timestep0=t, timestep1=1 - t, rife=mid)
                orig, light = light, student(*[x.float() for x in grabbed])
        write(image(orig), image(light))
    if k % 10 == 0:
        print(f'{k}/{len(drawings)} drawings', flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
subprocess.check_call(['ffmpeg', '-v', 'error', '-y', '-framerate', '24', '-i', os.path.join(tmp, '%05d.png'),
                       '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', args.out])
shutil.rmtree(tmp)
print(f'{count} frames -> {args.out}')
