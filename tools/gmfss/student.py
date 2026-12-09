# Lighter GMFSS fusion network (same graph and layer names as the GridNet of GMFSS union, narrower levels), so the
# Studio's WebGPU port runs it as is: only the channel counts in weights.json change.
# slim_from() starts it from the original: at each level the same strongest channels are kept in every layer.
import torch
import torch.nn as nn

FULL = (64, 128, 192)


def _res(cin, cout, stride=1):
    return nn.Sequential(nn.PReLU(), nn.Conv2d(cin, cout, 3, stride, 1), nn.PReLU(), nn.Conv2d(cout, cout, 3, 1, 1))


def _up(cin, cout):
    return nn.Sequential(nn.PReLU(), nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.PReLU(), nn.Conv2d(cout, cout, 3, 1, 1))


class _Tail(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv_before_upsample = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.PReLU())
        self.upsample = nn.Sequential(nn.Conv2d(c, 4 * c, 3, 1, 1), nn.PixelShuffle(2))
        self.conv_last = nn.Conv2d(c, 3, 3, 1, 1)

    def forward(self, x):
        return self.conv_last(self.upsample(self.conv_before_upsample(x)))


class SlimGridNet(nn.Module):
    def __init__(self, widths):
        super().__init__()
        a, b, c = self.widths = tuple(widths)
        self.residual_model_head0 = _res(9, a)
        self.residual_model_head1 = _res(128, a)
        self.residual_model_head2 = _res(256, b)
        self.residual_model_head3 = _res(384, c)
        for n, w in (('0', a), ('1', b), ('2', c)):
            for k in ('1', '4', '5'):
                setattr(self, f'residual_model_{n}{k}', _res(w, w))
        self.residual_model_tail = _Tail(a)
        for k in ('0', '1'):
            setattr(self, f'downsample_model_1{k}', _res(a, b, 2))
            setattr(self, f'downsample_model_2{k}', _res(b, c, 2))
        for k in ('4', '5'):
            setattr(self, f'upsample_model_0{k}', _up(b, a))
            setattr(self, f'upsample_model_1{k}', _up(c, b))

    def forward(self, x, x1, x2, x3):
        r = lambda n, v: getattr(self, 'residual_model_' + n)(v)
        down = lambda n, v: getattr(self, 'downsample_model_' + n)(v)
        up = lambda n, v: getattr(self, 'upsample_model_' + n)(v)
        x00 = r('head0', x) + r('head1', x1)
        x01 = r('01', x00) + x00
        x10 = down('10', x00) + r('head2', x2)
        x20 = down('20', x10) + r('head3', x3)
        x11 = r('11', x10) + x10 + down('11', x01)
        x21 = r('21', x20) + x20 + down('21', x11)
        x24 = r('24', x21) + x21
        x25 = r('25', x24) + x24
        x14 = up('14', x24) + r('14', x11) + x11
        x04 = up('04', x14) + r('04', x01) + x01
        x15 = up('15', x25) + r('15', x14) + x14
        x05 = up('05', x15) + r('05', x04) + x04
        return self.residual_model_tail(x05)


def _levels(name):
    """(input level, output level) of a convolution; None: keep all channels."""
    if name.startswith('residual_model_tail'):
        return 0, (None if name.endswith('conv_last') else 0)
    block, idx = name.rsplit('.', 1)
    kind, key = block.rsplit('_', 1)
    first = idx == '1'
    if key.startswith('head'):
        out = {'0': 0, '1': 0, '2': 1, '3': 2}[key[4]]
        return (None if first else out), out
    level = int(key[0])
    if kind == 'residual_model':
        return level, level
    if kind == 'downsample_model':
        return (level - 1 if first else level), level
    return (level + 1 if first else level), level   # upsample_model


def slim_from(full, widths):
    """SlimGridNet initialised from the original GridNet (its channels, so its licence, too), or from a wider
    SlimGridNet (pruning a trained student keeps what it learnt)."""
    slim = SlimGridNet(widths)
    mods = dict(full.named_modules())
    score = [torch.zeros(w) for w in getattr(full, 'widths', FULL)]
    for name, m in mods.items():
        if isinstance(m, nn.Conv2d) and 'tail' not in name:
            _, out = _levels(name)
            if out is not None:
                score[out] += m.weight.detach().abs().mean((1, 2, 3)).cpu()
    keep = [score[l].topk(widths[l]).indices.sort().values for l in range(3)]
    with torch.no_grad():
        for name, m in slim.named_modules():
            src = mods[name] if name else None
            if isinstance(m, nn.PReLU):
                m.weight.copy_(src.weight)
            if not isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                continue
            li, lo = _levels(name)
            w, b = src.weight.detach().cpu(), src.bias.detach().cpu()
            ki = keep[li] if li is not None else torch.arange(w.shape[0 if isinstance(m, nn.ConvTranspose2d) else 1])
            ko = keep[lo] if lo is not None else torch.arange(3)
            if name.endswith('.upsample.0'):   # 4 sub-pixels per channel
                ko = (keep[0][:, None] * 4 + torch.arange(4)).flatten()
            if isinstance(m, nn.ConvTranspose2d):
                m.weight.copy_(w[ki][:, ko])
            else:
                m.weight.copy_(w[ko][:, ki])
            m.bias.copy_(b[ko])
    return slim


def macs(net, h=384, w=640):
    """Multiply-accumulates of one forward for a h x w frame (the fusion works from half size)."""
    total = [0]

    def hook(m, i, o):
        px = i[0] if isinstance(m, nn.ConvTranspose2d) else o
        total[0] += px.shape[2] * px.shape[3] * m.weight.numel()

    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    with torch.no_grad():
        net(torch.zeros(1, 9, h // 2, w // 2), torch.zeros(1, 128, h // 2, w // 2),
            torch.zeros(1, 256, h // 4, w // 4), torch.zeros(1, 384, h // 8, w // 8))
    for x in hs:
        x.remove()
    return total[0]
