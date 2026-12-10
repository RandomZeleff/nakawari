# Training of Nakawari's light fusion (student.py), derived from the GMFSS union fusion. GMFlow, MetricNet, FeatureNet and RIFE stay frozen; the
# narrow fusion starts from the original's channels and learns from it (distillation) and from real middle drawings.
# Local feasibility trial only: it starts from and copies the GMFSS union weights, whose licence is not stated.
#
#   py -3.13 -B tools/nakawari/train.py --drba <DRBA checkout> [--widths 28,56,96] [--iters 20000] [--name essai]
#
# Samples: tools/.cache/nakawari-train/ (triplets.py). Validation: the 63 triplets of tools/.cache/studio-bench.
# Writes runs in tools/.cache/nakawari-train/<name>/: last.pt (resumed automatically), train.log.
import os, sys, argparse, time, json, math, queue, threading
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--drba', required=True)
ap.add_argument('--widths', default='28,56,96')
ap.add_argument('--iters', type=int, default=20000)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--name', default='essai')
ap.add_argument('--every', type=int, default=1000, help='validation interval')
ap.add_argument('--data', help='folder written by triplets.py (default tools/.cache/nakawari-train)')
ap.add_argument('--hard', help='folder of held-out large-motion samples (triplets.py), validated too')
ap.add_argument('--init', help='checkpoint of an earlier run to start from (same widths)')
ap.add_argument('--prune', help='checkpoint of a wider run: start from its strongest channels instead of the original')
ap.add_argument('--focus', type=float, default=0.0, help='extra loss weight where things move or the student is far off')
ap.add_argument('--neuflow', help='<NeuFlow_v2 dir>:<mixed|sintel|things>:<iters>: NeuFlow v2 motion instead of GMFlow')
ap.add_argument('--metric', action='store_true', help='train MetricNet too (with the fusion)')
ap.add_argument('--select', type=float, help='selective fusion as in the engine: the fusion only on the tiles whose '
                'score is above this threshold (0.12), the full-size blend elsewhere; the loss sees the composite')
ap.add_argument('--tile', type=int, default=64, help='tile side for --select, in pixels')
ap.add_argument('--shared', action='store_true', help='heavy per pair, light per frame (shared.py): the fusion runs '
                'at the anchor (1/3 or 2/3) nearest to t; its correction is carried on the source pixels to t')
ap.add_argument('--compile', action='store_true', help='torch.compile (Triton) the student and the splatting')
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(args.drba)]
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
import models.model_gmfss_union.GMFSS as G
from models.rife_426_heavy.IFNet_HDv3 import IFNet
from student import slim_from, macs, SlimGridNet, FULL
if args.neuflow:
    nf_root, nf_name, nf_iters = args.neuflow.rsplit(':', 2)
    sys.path.insert(0, os.path.abspath(nf_root))
    from neuflow_glue import load_neuflow, NeuFlowPair
torch.set_grad_enabled(True)   # the DRBA softsplat module switches it off on import

DATA = os.path.join(HERE, '..', '.cache', 'nakawari-train')
BENCH = os.path.join(HERE, '..', '.cache', 'studio-bench')
RUN = os.path.join(DATA, args.name)
os.makedirs(RUN, exist_ok=True)
SAMPLES = args.data or DATA
CUDA = torch.device('cuda')
torch.manual_seed(1)
rng = np.random.default_rng(1)


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(RUN, 'train.log'), 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def splat_fwd(v, flow):
    """Bilinear forward splatting of v (N,C,H,W) along flow (no gradient tracking)."""
    n, c, h, w = v.shape
    v = v.permute(0, 2, 3, 1).reshape(-1, c)
    gx = torch.arange(w, device=v.device).view(1, 1, w) + flow[:, 0]
    gy = torch.arange(h, device=v.device).view(1, h, 1) + flow[:, 1]
    x0, y0 = gx.floor(), gy.floor()
    base = (torch.arange(n, device=v.device) * h * w).view(n, 1, 1)
    out = v.new_zeros(n * h * w, c)
    for dx in (0, 1):
        for dy in (0, 1):
            ix, iy = x0 + dx, y0 + dy
            wt = (1 - (gx - ix).abs()) * (1 - (gy - iy).abs())
            inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            idx = (base + iy.clamp(0, h - 1).long() * w + ix.clamp(0, w - 1).long()).reshape(-1)
            out.index_add_(0, idx, v * (wt * inside).reshape(-1, 1))
    return out.view(n, h, w, c).permute(0, 3, 1, 2)


if args.compile:   # the 4 scatter passes fused into one Triton kernel
    splat_fwd = torch.compile(splat_fwd, dynamic=True)


class Splat(torch.autograd.Function):
    """Forward splatting whose gradient (in v only: flows are frozen) is a bilinear sampling of the output gradient at
    p + flow, zeros outside: the very same corner weights, so exact, and far faster than index_add's gather."""
    @staticmethod
    def forward(ctx, v, flow):
        ctx.save_for_backward(flow)
        return splat_fwd(v, flow)

    @staticmethod
    def backward(ctx, g):
        flow, = ctx.saved_tensors
        n, _, h, w = g.shape
        gx = (torch.arange(w, device=g.device).view(1, 1, w) + flow[:, 0]) * (2 / (w - 1)) - 1
        gy = (torch.arange(h, device=g.device).view(1, h, 1) + flow[:, 1]) * (2 / (h - 1)) - 1
        return F.grid_sample(g.contiguous(), torch.stack((gx, gy), -1), mode='bilinear', padding_mode='zeros',
                             align_corners=True), None


def splat_raw(x, flow, metric):
    """Softmax splatting without the final division: (x·e, e) summed. Differentiable in x and metric."""
    with torch.autocast('cuda', enabled=False):
        x, flow, e = x.float(), flow.float().detach(), metric.float().exp()
        return Splat.apply(torch.cat((x * e, e), 1), flow)


def splat(x, flow, metric, strMode='soft'):
    """Softmax splatting (forward warp), same result as the reference operator."""
    out = splat_raw(x, flow, metric)
    return out[:, :-1] / (out[:, -1:] + 1e-7)


G.warp = splat
model = G.Model()
model.load_model(os.path.join(args.drba, 'weights', 'train_log_gmfss_union'), -1)
model.eval()
model.device(CUDA)
teacher = model.fusionnet.requires_grad_(False)
for net in (model.flownet, model.metricnet, model.feat_ext):
    net.requires_grad_(False)
if args.neuflow:
    model.flownet = NeuFlowPair(load_neuflow(nf_root, nf_name).requires_grad_(False), int(nf_iters))
metric = model.metricnet
if args.metric:
    metric.requires_grad_(True)
rife = IFNet().to(CUDA).eval().requires_grad_(False)
sd = torch.load(os.path.join(args.drba, 'weights', 'train_log_gmfss_union', 'rife.pkl'), map_location='cpu')
rife.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)

widths = tuple(int(x) for x in args.widths.split(','))
if args.prune:
    ck = torch.load(args.prune, map_location='cpu')
    wider = SlimGridNet(ck['widths'])
    wider.load_state_dict(ck['student'])
    student = slim_from(wider, widths).to(CUDA)
else:
    student = slim_from(teacher, widths).to(CUDA)
for net in (student, teacher, metric, model.feat_ext):   # NHWC: f16 convolutions go to tensor cores without transposes
    net.to(memory_format=torch.channels_last)
if args.init:
    ck = torch.load(args.init)
    student.load_state_dict(ck['student'])
    if args.metric and 'metric' in ck:
        metric.load_state_dict(ck['metric'])

grabbed, TEACH = [], [True]


def grab(*inputs):
    grabbed[:] = inputs
    if not TEACH[0]:   # teacher output not needed (shared mode, anchor): skip the heavy original fusion
        return inputs[0][:, :3].detach()
    with torch.no_grad():   # the original fusion is a fixed reference (its inputs may carry MetricNet's gradient)
        return teacher(*[x.detach() for x in inputs])


model.fusionnet = grab
CL = torch.channels_last


def get_reuse(a, b, grad=False):
    """Flows, metrics and features of a pair (frozen nets without gradient; MetricNet with it when trained)."""
    with torch.autocast('cuda'):
        with torch.no_grad():
            fl = model.flownet
            h0, h1 = [F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False) for x in (a, b)]
            f01, f10 = fl(h0, h1), fl(h1, h0)
            fe0, fe1 = model.feat_ext(a.contiguous(memory_format=CL)), model.feat_ext(b.contiguous(memory_format=CL))
        with torch.set_grad_enabled(grad and args.metric):
            m0, m1 = metric(h0, h1, f01, f10)
    return [f01, f10, m0, m1, fe0, fe1]


def prepare(a, b, t, grad=False, reuse=None, teach=True):
    """Fusion inputs and teacher output for frames a, b (B,3,H,W in 0..1) at time t. grad: keep MetricNet's gradient.
    reuse: the pair's flows and features when already computed (they do not depend on t). teach=False: no teacher."""
    if reuse is None:
        reuse = get_reuse(a, b, grad)
    TEACH[0] = teach
    with torch.set_grad_enabled(grad and args.metric), torch.autocast('cuda'):
        half = [F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False) for x in (a, b)]
        with torch.no_grad():
            mid = rife(torch.cat(half, 1), timestep=t, scale_list=[16, 8, 4, 2, 1])[0]
        out = model.inference(a, b, reuse, timestep0=t, timestep1=1 - t, rife=mid)
    TEACH[0] = True
    return [x.float().contiguous(memory_format=CL) for x in grabbed], out.float().detach(), (reuse, mid)


def selective(fused, a, b, t, extra):
    """Engine composite (engine/nakawari.js, select): the fusion on the tiles whose score is above --select, elsewhere
    the blend of both source frames splatted at full size (holes: RIFE). Returns the image and the fused share."""
    reuse, mid = extra
    up = lambda x, k=1: F.interpolate(x.float(), scale_factor=2, mode='bilinear', align_corners=False) * k
    f01, f10, z0, z1 = up(reuse[0], 2), up(reuse[1], 2), up(reuse[2]), up(reuse[3])
    s0, s1 = splat_raw(a, t * f01, t * z0), splat_raw(b, (1 - t) * f10, (1 - t) * z1)
    acc = (1 - t) * s0 + t * s1
    blend = torch.where(acc[:, -1:] < 1e-4, up(mid).clamp(0, 1), acc[:, :3] / (acc[:, -1:] + 1e-7))
    with torch.no_grad():
        w0, w1 = s0[:, :3] / (s0[:, 3:] + 1e-7), s1[:, :3] / (s1[:, 3:] + 1e-7)
        miss = ((s0[:, 3:] < 1e-3) | (s1[:, 3:] < 1e-3)).float()
        score = F.max_pool2d(F.avg_pool2d(torch.maximum((w0 - w1).abs().mean(1, True), miss), 8, 8), args.tile // 8)
        sel = (score > args.select).float()
        m = F.interpolate(sel, scale_factor=args.tile, mode='nearest')
    return m * fused + (1 - m) * blend, sel.mean().item()


def backwarp(x, flow):
    """x sampled at p + flow(p) (bilinear, border replicated)."""
    n, _, h, w = x.shape
    gx = (torch.arange(w, device=x.device).view(1, 1, w) + flow[:, 0]) * (2 / (w - 1)) - 1
    gy = (torch.arange(h, device=x.device).view(1, h, 1) + flow[:, 1]) * (2 / (h - 1)) - 1
    return F.grid_sample(x, torch.stack((gx, gy), -1), mode='bilinear', padding_mode='border', align_corners=True)


ANCHORS = (1 / 3, 2 / 3)


def shared(fused, a, b, ta, extra_a, t, mid_t):
    """Image at t from the fusion run at ta (shared.py, mode vis+tent): correction = fusion − full-size blend at ta,
    sampled back onto each source's pixels (zero where that pixel is hidden at ta), faded near the drawings, then
    the corrected sources are splatted to t and blended (holes: RIFE at t)."""
    reuse, mid_a = extra_a
    up = lambda x, k=1: F.interpolate(x.float(), scale_factor=2, mode='bilinear', align_corners=False) * k
    f01, f10, z0, z1 = up(reuse[0], 2), up(reuse[1], 2), up(reuse[2]), up(reuse[3])

    def blend(x0, x1, tt, mid):
        s0, s1 = splat_raw(x0, tt * f01, tt * z0), splat_raw(x1, (1 - tt) * f10, (1 - tt) * z1)
        acc = (1 - tt) * s0 + tt * s1
        return torch.where(acc[:, -1:] < 1e-4, up(mid).clamp(0, 1), acc[:, :3] / (acc[:, -1:] + 1e-7)), s0, s1

    bl, s0, s1 = blend(a, b, ta, mid_a)
    R = fused - bl
    g0, g1 = ta * f01, (1 - ta) * f10
    with torch.no_grad():
        w0, w1 = (1 - ta) * s0[:, 3:], ta * s1[:, 3:]
        v0 = (backwarp(w0 / (w0 + w1 + 1e-7), g0) > 0.5).float()
        v1 = (backwarp(w1 / (w0 + w1 + 1e-7), g1) > 0.5).float()
    k = min(1.0, t * (1 - t) / (ta * (1 - ta)))
    return blend(a + k * v0 * backwarp(R, g0), b + k * v1 * backwarp(R, g1), t, mid_t)[0]


# ---- samples ----
class Joined:
    """Several samples.bin read as one array (--data a,b,c)."""
    def __init__(self, parts):
        self.parts, self.starts = parts, np.cumsum([0] + [len(p) for p in parts])

    def __getitem__(self, idx):
        out = []
        for k, p in enumerate(self.parts):
            local = idx[(idx >= self.starts[k]) & (idx < self.starts[k + 1])] - self.starts[k]
            if len(local):
                out.append(np.array(p[local]))
        return np.concatenate(out)


folders = SAMPLES.split(',')
flag_parts, maps, prob_parts = [], [], []
for k, folder in enumerate(folders):
    f = np.fromfile(os.path.join(folder, 'flags.bin'), np.uint8)
    flag_parts.append(f)
    maps.append(np.memmap(os.path.join(folder, 'samples.bin'), np.uint8, 'r', shape=(len(f), 3, 384, 384, 3)))
    pr = np.ones(len(f)) * (2.0 if k > 0 else 1.0)   # later folders (new, fast fights) count double
    src = os.path.join(folder, 'sources.json')
    if os.path.exists(src):
        at = 0
        for e in json.load(open(src)):
            if 'spring' in e['name']:
                pr[at:at + e['count']] *= 0.3   # the 3D film counts less than the drawn sources
            at += e['count']
    else:   # first trial: TV anime (967), 2D open film (3483), 3D open film
        pr[:967] = 3.0
        pr[967 + 3483:] = 0.3
    prob_parts.append(pr)
flags, prob = np.concatenate(flag_parts), np.concatenate(prob_parts)
samples = Joined(maps) if len(maps) > 1 else maps[0]
sets = [np.flatnonzero(flags == 1), np.arange(len(flags))]
probs = [prob[s] / prob[s].sum() for s in sets]
batches = queue.Queue(8)


def loader():
    while True:
        sup = rng.random() < 0.5
        idx = rng.choice(sets[0 if sup else 1], args.batch, p=probs[0 if sup else 1])
        x = np.array(samples[np.sort(idx)])
        if rng.random() < 0.5:
            x = x[:, :, :, ::-1]
        if rng.random() < 0.5:
            x = x[:, :, ::-1]
        if rng.random() < 0.5:
            x = x.swapaxes(2, 3)
        if rng.random() < 0.5:
            x = x[:, ::-1]
        t = 0.5 if sup else float(rng.uniform(0.15, 0.85))
        batches.put((torch.from_numpy(np.ascontiguousarray(x)).pin_memory(), t, sup))


# ---- validation ----
bench_ids = json.load(open(os.path.join(BENCH, 'index.json')))


def png(name):
    return torch.from_numpy(np.array(Image.open(os.path.join(BENCH, name + '.png')).convert('RGB'))).permute(2, 0, 1)


bench = [[png(f'{i}_{k}') for k in range(3)] for i in bench_ids]
hard = []
if args.hard:
    hf = np.fromfile(os.path.join(args.hard, 'flags.bin'), np.uint8)
    hm = np.fromfile(os.path.join(args.hard, 'motion.bin'), np.float32)
    hs = np.memmap(os.path.join(args.hard, 'samples.bin'), np.uint8, 'r', shape=(len(hf), 3, 384, 384, 3))
    for i in [i for i in np.argsort(-hm) if hf[i]][:64]:
        hard.append([torch.from_numpy(np.array(hs[i, k])).permute(2, 0, 1) for k in range(3)])


@torch.no_grad()
def validate():
    """PSNR of both fusions, and gap: how far the student is from the original on the worst 1 % of 16 x 16 areas.
    The gap is what shows ghosting: against the real frame, a blur often scores better than a sharp shape."""
    student.eval()
    res = {}
    for name, items in (('bench', bench), ('hard', hard)):
        for a8, gt8, b8 in items:
            h, w = gt8.shape[1:]
            pad = (0, -w % 128, 0, -h % 128)
            a, b = [F.pad(x[None].to(CUDA).float() / 255, pad, mode='replicate') for x in (a8, b8)]
            inputs, tout, extra = prepare(a, b, 0.5)
            if args.shared:   # the image at 0.5 comes from an anchor 1/6 away: both anchors, scores averaged below
                outs = []
                for ta in ANCHORS:
                    ia, _, ea = prepare(a, b, ta, reuse=extra[0], teach=False)
                    with torch.autocast('cuda'):
                        fa = student(*ia).float()
                    outs.append(shared(fa, a, b, ta, ea, 0.5, extra[1]))
            else:
                with torch.autocast('cuda'):
                    sout = student(*inputs)
                outs = [sout]
            gt = gt8.to(CUDA).float()
            db = lambda o: 10 * math.log10(255 ** 2 / ((((o.float()[0, :, :h, :w].clamp(0, 1) * 255).round() - gt) ** 2).mean().item()))
            res.setdefault((name, 'teacher', 'db'), []).append(db(tout))
            for sout in outs:
                if args.select is not None:
                    sout, part = selective(sout.float(), a, b, 0.5, extra)
                    res.setdefault((name, 'part'), []).append(part)
                res.setdefault((name, 'student', 'db'), []).append(db(sout))
                d = (sout.float() - tout)[0, :, :h, :w].abs().mean(0)[None] * 255
                areas = F.avg_pool2d(d, 16, ceil_mode=True).flatten()
                res.setdefault((name, 'gap'), []).append(areas.topk(max(1, areas.numel() // 100)).values.mean().item())
    student.train()
    return {k: float(np.mean(v)) for k, v in res.items()}


def report(it):
    v = validate()
    line = f'it {it}: bench student {v["bench", "student", "db"]:.3f} dB, original GMFSS {v["bench", "teacher", "db"]:.3f} dB'
    line += f', gap {v["bench", "gap"]:.2f}'
    if hard:
        line += f' | hard: {v["hard", "student", "db"]:.3f} vs {v["hard", "teacher", "db"]:.3f} dB, gap {v["hard", "gap"]:.2f}'
    if args.select is not None:
        line += f' | fused tiles: bench {100 * v["bench", "part"]:.0f} %' + (f', hard {100 * v["hard", "part"]:.0f} %' if hard else '')
    log(line)


def charb(x):
    return torch.sqrt(x * x + 1e-6).mean()


def edges(x):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def loss_to(out, ref, weight=None):
    flat = 0.5 * sum(charb(p - q) for p, q in zip(edges(out), edges(ref)))
    if weight is None:
        return charb(out - ref) + flat
    return (weight * torch.sqrt((out - ref) ** 2 + 1e-6)).mean() / weight.mean() + flat


def focus(out, ref, a, b):
    """Per-pixel weight: more where the two drawings differ and where the student is far from the teacher."""
    with torch.no_grad():
        moving = F.avg_pool2d((a - b).abs().mean(1, True), 15, 1, 7)
        wrong = F.avg_pool2d((out - ref).abs().mean(1, True), 15, 1, 7)
        return 1 + args.focus * ((moving * 4).clamp(0, 1) + (wrong * 15).clamp(0, 2))


params = list(student.parameters()) + (list(metric.parameters()) if args.metric else [])
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0)
scaler = torch.amp.GradScaler('cuda')
start = 0
last = os.path.join(RUN, 'last.pt')
if os.path.exists(last):
    ck = torch.load(last)
    student.load_state_dict(ck['student'])
    if 'metric' in ck:
        metric.load_state_dict(ck['metric'])
    opt.load_state_dict(ck['opt'])
    start = ck['it']
    log(f'resume at {start}')
else:
    full = SlimGridNet(FULL)
    log(f'widths {widths}: {macs(full) / macs(SlimGridNet(widths)):.2f}x less compute than the original fusion, '
        f'{len(flags)} samples ({int(flags.sum())} with ground truth)')
    report(0)

threading.Thread(target=loader, daemon=True).start()
student_c = torch.compile(student) if args.compile else student   # training only; saved weights keep their names
PROF = None
if os.environ.get('PROFILE'):   # PROFILE=1: profile steps 21-40 (GPU time by operation), then stop
    from torch.profiler import profile, ProfilerActivity, record_function
    PROF = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=torch.profiler.schedule(wait=20, warmup=0, active=20))
    PROF.start()
from contextlib import nullcontext
R = (lambda n: record_function(n)) if PROF else (lambda n: nullcontext())
t0, acc = time.time(), 0.0
for it in range(start + 1, args.iters + 1):
    lr = args.lr * min(1, it / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / args.iters)))
    for g in opt.param_groups:
        g['lr'] = lr
    x, t, sup = batches.get()
    x = x.to(CUDA, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255
    if args.shared:   # fusion at the anchor nearest to t, judged at t (teacher and truth at t)
        ta = min(ANCHORS, key=lambda v: abs(v - t)) if t != 0.5 else ANCHORS[it % 2]
        with R('1 mouvement+caract'): reuse = get_reuse(x[:, 0], x[:, 2], grad=True)   # once per step: flows and features do not depend on t
        with R('2 entrees ancrage'): inputs, _, extra_a = prepare(x[:, 0], x[:, 2], ta, grad=True, reuse=reuse, teach=False)
        with R('3 eleve'), torch.autocast('cuda'):
            fused = student_c(*inputs).float()
        with R('4 maitre a t'): _, tout, extra = prepare(x[:, 0], x[:, 2], t, reuse=reuse)
        with R('5 correction partagee'): out = shared(fused, x[:, 0], x[:, 2], ta, extra_a, t, extra[1])
    else:
        inputs, tout, extra = prepare(x[:, 0], x[:, 2], t, grad=True)
        with torch.autocast('cuda'):
            out = student(*inputs)
    if args.select is not None:   # the loss sees what the engine shows: fusion on the chosen tiles, blend elsewhere
        out, _ = selective(out.float(), x[:, 0], x[:, 2], t, extra)
    weight = focus(out.float().detach(), tout, x[:, 0], x[:, 2]) if args.focus else None
    loss = loss_to(out.float(), tout, weight)
    if sup:
        truth = x[:, 1]
        if args.focus:
            # where even the original is far from the real drawing, the motion cannot be guessed: aiming at the real
            # drawing there only teaches to superimpose, so the original is followed instead
            with torch.no_grad():
                trust = torch.exp(-15 * F.avg_pool2d((tout - truth).abs().mean(1, True), 15, 1, 7))
                truth = trust * truth + (1 - trust) * tout
        loss = 0.5 * loss + 0.5 * loss_to(out.float(), truth, weight)
    opt.zero_grad(set_to_none=True)
    with R('6 retropropagation'): scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()
    acc += loss.item()
    if PROF:
        PROF.step()
        if it - start == 40:
            PROF.stop()
            print(PROF.key_averages().table(sort_by='cuda_time_total', row_limit=30))
            sys.exit(0)
    if it % 100 == 0:
        log(f'it {it}: loss {acc / 100:.4f}, {100 / (time.time() - t0):.2f} it/s')
        t0, acc = time.time(), 0.0
    if it % args.every == 0 or it == args.iters:
        torch.save({'student': student.state_dict(), 'opt': opt.state_dict(), 'it': it, 'widths': widths,
                    **({'metric': metric.state_dict()} if args.metric else {}), 'neuflow': args.neuflow}, last)
        report(it)
        t0 = time.time()
log('done')
