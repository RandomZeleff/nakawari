# NeuFlow v2 (github.com/neufieldrobotics/NeuFlow_v2, Apache-2.0) branché à la place de GMFlow dans GMFSS.
# Le dossier du dépôt NeuFlow_v2 doit être dans sys.path avant l'import de ce module.
import sys, os, types
import torch

class _Mixin:  # huggingface_hub ne sert qu'à publier le modèle : remplacé par un module vide
    def __init_subclass__(cls, **kw):
        super().__init_subclass__()
sys.modules.setdefault('huggingface_hub', types.SimpleNamespace(PyTorchModelHubMixin=_Mixin))
from NeuFlow.neuflow import NeuFlow
from NeuFlow.backbone_v7 import ConvBlock
CUDA = torch.device('cuda')


@torch.no_grad()
def fuse_conv_bn(conv, bn):
    w = conv.weight.view(conv.out_channels, -1)
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    out = torch.nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups, bias=True).to(w.device)
    out.weight.copy_((s[:, None] * w).view_as(conv.weight))
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.bias)
    out.bias.copy_(s * (b - bn.running_mean) + bn.bias)
    return out


@torch.no_grad()
def load_neuflow(root, name):
    net = NeuFlow().to(CUDA)
    ck = torch.load(os.path.join(root, f'neuflow_{name}.pth'), map_location='cuda', weights_only=True)
    net.load_state_dict(ck['model'], strict=True)
    for m in net.modules():
        if type(m) is ConvBlock:
            m.conv1 = fuse_conv_bn(m.conv1, m.norm1)
            m.conv2 = fuse_conv_bn(m.conv2, m.norm2)
            del m.norm1, m.norm2
            m.forward = m.forward_fuse
    return net.eval().half()


class NeuFlowPair:
    """Remplace model.flownet : flownet(a, b) en 0..1 → mouvement a → b. Les deux sens sont calculés ensemble
    (lot de 2) au premier appel, le second appel rend le sens inverse."""
    def __init__(self, net, iters):
        self.net, self.iters, self.size, self.back = net, iters, None, None

    def __call__(self, a, b):
        if self.back is not None:
            out, self.back = self.back, None
            return out
        n, _, h, w = a.shape
        if self.size != (n, h, w):
            self.net.init_bhwd(2 * n, h, w, CUDA, amp=True)
            self.size = (n, h, w)
        x0 = torch.cat([a, b]).half() * 255
        x1 = torch.cat([b, a]).half() * 255
        with torch.autocast('cuda', enabled=False):  # modèle déjà en f16 (comme infer.py)
            flow = self.net(x0, x1, iters_s16=1, iters_s8=self.iters)[-1].float()
        fwd, self.back = flow[:n], flow[n:]
        return fwd
