# Exporte la fusion de Nakawari (SlimGridNet 20/40/64) en ONNX à taille fixe, pour le banc natif (app/kira-bench).
#   <DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/fusion_onnx.py tools/.cache/trt [--ckpt last.pt]
# Sans --ckpt : poids aléatoires (même graphe, même temps de calcul). TensorRT-RTX suit les types du modèle :
# un fichier f32 et un fichier f16 par taille.
import argparse, os, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
from student import SlimGridNet

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--ckpt')
ap.add_argument('--sizes', default='1280x768,1920x1152')
a = ap.parse_args()
net = SlimGridNet((20, 40, 64)).eval()
if a.ckpt:
    sd = torch.load(a.ckpt, map_location='cpu')
    net.load_state_dict(sd.get('fusion', sd), strict=False)
for size in a.sizes.split(','):
    W, H = map(int, size.split('x'))
    ins = [torch.randn(1, c, H // s, W // s) for c, s in ((9, 2), (128, 2), (256, 4), (384, 8))]
    for dt, tag in ((torch.float32, 'f32'), (torch.float16, 'f16')):
        n = net.to('cuda', dt)
        x = tuple(i.to('cuda', dt) for i in ins)
        path = os.path.join(a.out, f'fusion-{W}x{H}-{tag}.onnx')
        torch.onnx.export(n, x, path, input_names=['x', 'x1', 'x2', 'x3'], output_names=['out'], opset_version=17, dynamo=False)
        print(path, os.path.getsize(path) // 1024, 'Ko')
