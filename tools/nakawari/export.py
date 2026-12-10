# Export des poids de Nakawari (f16, pour engine/nakawari*.js) et des tenseurs de référence PyTorch. Le point de départ
# reste GMFSS union (DRBA), éventuellement avec le mouvement NeuFlow v2 (--neuflow) et une fusion apprise (--fusion).
#
#   <python with torch> -I tools/nakawari/export.py --drba <DRBA checkout> [--pair a.png b.png]
#
# --drba: checkout of https://github.com/routineLife1/DRBA (models/ + weights/train_log_gmfss_union).
# Writes into tools/.cache/gmfss-origine/ (never committed):
#   weights.bin + weights.json   f16 weights; the RIFE branch is not exported (the Studio uses its lite RIFE);
#   ref/*.bin + ref.json         f32 inputs and intermediate tensors of one run at 512 x 384, when --pair is given.
# Weight layouts (counted in vec4 units in the manifest, one entry per PyTorch module path):
#   conv k x k : [g][ky][kx][c4][j][i] = w[4g+i][4c4+j][ky][kx]   (mat4 columns = input channel j)
#   linear     : a 1 x 1 conv
#   convT 4x4  : [g][ky][kx][c4][j][i] = w[4c4+j][4g+i][ky][kx]
#   norm       : weight vec4s then bias vec4s (LayerNorm)
#   prelu      : the single slope, stored in the manifest
# Input channels of flow.upsampler.0 and fusion.residual_model_head0.1 are reordered (see conv()).
import sys, os, json, argparse
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('--drba', required=True)
ap.add_argument('--pair', nargs=2)
ap.add_argument('--fusion', help='checkpoint of train.py: export its light fusion instead of the original')
ap.add_argument('--out', help='output folder (default tools/.cache/gmfss-origine)')
ap.add_argument('--neuflow', help='<NeuFlow_v2 dir>:<mixed|sintel|things>: NeuFlow v2 in place of GMFlow')
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.drba))
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_grad_enabled(False)
import models.model_gmfss_union.GMFSS as G
from models.gmflow.trident_conv import MultiScaleTridentConv

OUT = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.cache', 'gmfss-origine')
os.makedirs(os.path.join(OUT, 'ref'), exist_ok=True)

model = G.Model()
model.load_model(os.path.join(args.drba, 'weights', 'train_log_gmfss_union'), -1)
if args.fusion:
    from student import SlimGridNet
    ck = torch.load(args.fusion, map_location='cpu')
    model.fusionnet = SlimGridNet(ck['widths'])
    model.fusionnet.load_state_dict(ck['student'])
    if 'metric' in ck:   # MetricNet réentraînée avec la fusion (train.py --metric)
        model.metricnet.load_state_dict(ck['metric'])
model.eval()
if args.neuflow:
    # NeuFlow v2 (github.com/neufieldrobotics/NeuFlow_v2) : BatchNorm fondues dans les convolutions qui les précèdent,
    # celle d'après le transformeur devient une convolution 1 x 1 diagonale (flow.cross_attn_s16.norm).
    nf_root, nf_name = args.neuflow.rsplit(':', 1)
    sys.path.insert(0, os.path.abspath(nf_root))
    from neuflow_glue import NeuFlow, fuse_conv_bn
    from NeuFlow.backbone_v7 import ConvBlock as BBlock
    nf = NeuFlow()
    nf.load_state_dict(torch.load(os.path.join(nf_root, f'neuflow_{nf_name}.pth'), map_location='cpu', weights_only=True)['model'], strict=True)
    nf.eval()
    for m in nf.modules():
        if type(m) is BBlock:
            m.conv1, m.conv2 = fuse_conv_bn(m.conv1, m.norm1), fuse_conv_bn(m.conv2, m.norm2)
            m.norm1 = m.norm2 = nn.Identity()
    for seq in (nf.merge_s8, nf.context_merge_s8):
        seq[2] = fuse_conv_bn(seq[2], seq[3]); seq[3] = nn.Identity()
    bn = nf.cross_attn_s16.norm
    s_ = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    diag = nn.Conv2d(bn.num_features, bn.num_features, 1)
    diag.weight.copy_(torch.diag(s_)[:, :, None, None]); diag.bias.copy_(bn.bias - bn.running_mean * s_)
    nf.cross_attn_s16.norm = diag

    class NeuFlowFlow(nn.Module):
        # flownet(a, b) de GMFSS (images 0..1) -> mouvement a -> b, comme le moteur (un sens à la fois, lot de 1)
        def __init__(self, net):
            super().__init__(); self.net = net; self.size = None
        def forward(self, a, b):
            if self.size != a.shape[-2:]:
                self.net.init_bhwd(a.shape[0], a.shape[2], a.shape[3], a.device, amp=False); self.size = a.shape[-2:]
            return self.net(a * 255, b * 255, iters_s16=1, iters_s8=8)[-1]
    model.flownet = NeuFlowFlow(nf)
nets = {'flow': model.flownet.net if args.neuflow else model.flownet, 'metric': model.metricnet, 'feat': model.feat_ext, 'fusion': model.fusionnet}

chunks, layers, off = [], {}, 0
def emit(a):
    global off
    a = np.ascontiguousarray(a, dtype=np.float32).ravel()
    assert a.size % 4 == 0
    o = off; chunks.append(a); off += a.size // 4
    return o
def r4(n): return (n + 3) // 4 * 4
def vec(b, n):
    v = np.zeros(r4(n), np.float32)
    if b is not None: v[:n] = b.numpy()
    return v

def conv(name, w, b, stride, pad):
    # Two inputs are concatenations that do not fall on vec4 boundaries: reorder their channels so the shaders only
    # have to copy whole planes.
    if name == 'flow.upsampler.0':          # (flow 2, feature 128) -> (feature 128, flow 2)
        w = torch.cat((w[:, 2:], w[:, :2]), 1)
    if name in ('flow.refine_s16.conv1.conv', 'flow.refine_s8.conv1.conv'):
        # (corr 81, context 64, iter 64, flow 2, radius 1) -> (corr 81 + 3 vides, context, iter, flow + radius + 1 vide)
        wide = torch.zeros(w.shape[0], 216, *w.shape[2:])
        wide[:, :81] = w[:, :81]; wide[:, 84:212] = w[:, 81:209]; wide[:, 212:215] = w[:, 209:212]
        w = wide
    if name == 'flow.upsample_s8.conv1':    # (flow 2, feature 128) -> (feature 128, flow 2)
        w = torch.cat((w[:, 2:], w[:, :2]), 1)
    if name == 'fusion.residual_model_head0.1':   # (img 3, rife 3, img 3) -> three padded vec4
        wide = torch.zeros(w.shape[0], 12, *w.shape[2:])
        for n in range(3): wide[:, 4 * n:4 * n + 3] = w[:, 3 * n:3 * n + 3]
        w = wide
    co, ci, k = w.shape[0], w.shape[1], w.shape[2]
    CO, CI = r4(co), r4(ci)
    wp = np.zeros((CO, CI, k, k), np.float32); wp[:co, :ci] = w.numpy()
    t = wp.reshape(CO // 4, 4, CI // 4, 4, k, k).transpose(0, 4, 5, 2, 3, 1)
    layers[name] = dict(kind='conv', k=k, stride=stride, pad=pad, cin=ci, cout=co, w=emit(t), b=emit(vec(b, co)))

for prefix, net in nets.items():
    for path, m in net.named_modules():
        name = f'{prefix}.{path}'
        if isinstance(m, (nn.Conv2d, MultiScaleTridentConv)):
            stride = m.stride[0] if isinstance(m, nn.Conv2d) else 1
            pad = m.padding[0] if isinstance(m, nn.Conv2d) else 1
            conv(name, m.weight, m.bias, stride, pad if isinstance(pad, int) else pad)
        elif isinstance(m, nn.Linear):
            conv(name, m.weight[:, :, None, None], m.bias, 1, 0)
        elif isinstance(m, nn.ConvTranspose2d):
            ci, co = m.weight.shape[:2]; CI, CO = r4(ci), r4(co)
            wp = np.zeros((CI, CO, 4, 4), np.float32); wp[:ci, :co] = m.weight.numpy()
            t = wp.reshape(CI // 4, 4, CO // 4, 4, 4, 4).transpose(2, 4, 5, 0, 1, 3)   # c4 j g i ky kx -> g ky kx c4 j i
            layers[name] = dict(kind='convT', cin=ci, cout=co, w=emit(t), b=emit(vec(m.bias, co)))
        elif isinstance(m, nn.LayerNorm):
            layers[name] = dict(kind='norm', c=m.weight.numel(), w=emit(vec(m.weight, m.weight.numel())), b=emit(vec(m.bias, m.bias.numel())))
        elif isinstance(m, nn.PReLU):
            assert m.weight.numel() == 1
            layers[name] = dict(kind='prelu', a=float(m.weight))
        elif list(m.parameters(recurse=False)):
            raise SystemExit(f'unhandled module {name}: {type(m).__name__}')

data = np.concatenate(chunks)
data.astype(np.float16).tofile(os.path.join(OUT, 'weights.bin'))
json.dump({'model': 'Nakawari (' + ('NeuFlow v2' if args.neuflow else 'GMFlow') + ' + MetricNet + FeatureNet + GridNet)', 'flow': 'neuflow' if args.neuflow else 'gmflow', 'dtype': 'f16', 'units': 'vec4',
           'vec4': off, 'layers': layers}, open(os.path.join(OUT, 'weights.json'), 'w'), separators=(',', ':'))
print(f'weights: {off * 8 / 1e6:.1f} MB (f16), {len(layers)} layers')
if not args.pair: sys.exit(0)

# ---- reference run (cuda, f32; MetricNet builds its grids on cuda) ----
for n in nets.values(): n.cuda()
from PIL import Image
W, H = 512, 384
def load(p):
    im = Image.open(p).convert('RGB')
    x0, y0 = (im.width - W) // 2, (im.height - H) // 2
    return torch.from_numpy(np.array(im.crop((x0, y0, x0 + W, y0 + H)))).permute(2, 0, 1)[None].float().cuda() / 255
a, b = load(args.pair[0]), load(args.pair[1])

ref = {}
def save(name, t):
    t = t.detach().float().contiguous()
    t.cpu().numpy().astype(np.float32).tofile(os.path.join(OUT, 'ref', name + '.bin'))
    ref[name] = list(t.shape)

calls = {}
def hook(name, keep):
    def f(mod, inp, out):
        n = calls.get(name, 0); calls[name] = n + 1
        if n >= keep: return
        outs = out if isinstance(out, (list, tuple)) else [out]
        for k, o in enumerate(outs):
            save(f'{name}_{n}' + (f'_{k}' if len(outs) > 1 else ''), o)
    return f
fl = model.flownet
if args.neuflow:
    fl.net.backbone.register_forward_hook(hook('nf_backbone', 1))
    fl.net.cross_attn_s16.register_forward_hook(hook('nf_attn', 1))
    fl.net.refine_s16.register_forward_hook(hook('nf_refine16', 1))
    fl.net.refine_s8.register_forward_hook(hook('nf_refine8', 8))
    fl.net.upsample_s8.register_forward_hook(hook('nf_up', 1))
    fl.register_forward_hook(hook('nf_flow', 2))
else:
  fl.backbone.register_forward_hook(hook('backbone', 1))
  fl.transformer.register_forward_hook(hook('transformer', 2))
  for i, layer in enumerate(fl.transformer.layers):
      layer.register_forward_hook(hook(f'block{i}', 2))
  fl.feature_flow_attn.register_forward_hook(hook('flowattn', 2))
  fl.upsampler.register_forward_hook(hook('upmask', 1))
  fl.register_forward_hook(hook('gmflow', 2))
model.metricnet.register_forward_hook(hook('metric', 1))
model.feat_ext.register_forward_hook(hook('feat', 2))
model.fusionnet.register_forward_hook(hook('fusion', 1))
warp = G.warp
n_warp = [0]
def logged(*a_, **k_):
    out = warp(*a_, **k_)
    save(f'splat_{n_warp[0]}', out); n_warp[0] += 1
    return out
G.warp = logged

save('img0', a); save('img1', b)
reuse = model.reuse(a, b, 1.0)
save('flow01', reuse[0]); save('flow10', reuse[1]); save('metric0', reuse[2]); save('metric1', reuse[3])
t = 0.4
half = [F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False) for x in (a, b)]
rife = (half[0] * (1 - t) + half[1] * t)   # stands in for the RIFE branch, checked on its own
save('rife', rife)
save('out', model.inference(a, b, reuse, timestep0=t, timestep1=1 - t, rife=rife))
json.dump({'width': W, 'height': H, 't': t, 'tensors': ref}, open(os.path.join(OUT, 'ref.json'), 'w'), indent=1)
print('reference:', len(ref), 'tensors')
