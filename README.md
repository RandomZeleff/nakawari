<p align="center">
  <img src="assets/banner.svg" alt="Nakawari 中割り: anime frame interpolation in WebGPU" width="720">
</p>

<p align="center">
  <b>English</b> · <a href="README.fr.md">Français</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff8fb8"></a>
  <img alt="WebGPU" src="https://img.shields.io/badge/runs%20on-WebGPU-7dd3fc">
  <img alt="Status: research lab" src="https://img.shields.io/badge/status-research%20lab-b9a2ff">
</p>

**Nakawari** draws the frames *between* two anime drawings, so an episode animated at 24 fps can be watched at
60 fps. The name is the animator's word for it: 中割り (*nakawari*), the in-between drawings that sit between key
frames.

It runs entirely on the GPU through **WebGPU**: in the browser (it is the smoothness engine of
[Kira Studio](https://kiraupscale.com/studio)), and outside it in a Node or native lab renderer. It started as a
WebGPU port of [GMFSS](https://github.com/98mxr/GMFSS_Fortuna) and has since become its own model: lighter motion,
a fusion network retrained on anime, and a fusion that only works where the picture is hard.

> **Status: research lab.** The code is here; the trained weights are not published yet (see
> [Weights](#weights)). Expect fast-moving experiments, numbers measured on one GPU (RTX 4060), and code comments that
> are mostly in French.

## Results

<p align="center"><img src="assets/benchmarks.svg" alt="Quality and cost: Nakawari 21.22 dB at 41 ms per in-between, against GMFSS 20.66 dB at 267 ms and RIFE 4.25 lite 19.15 dB" width="900"></p>

Nakawari scores higher than the model it comes from, while each in-between costs **6.5× less**. Quality is measured
on 63 ground-truth triplets cut from anime episodes: the middle frame is hidden, predicted, then compared.

<p align="center"><img src="assets/speed.svg" alt="10 seconds of anime to 4K 60 fps in Kira Studio: 174 s with the GMFSS port, 81.5 s with the first light fusion, 41.8 s with Nakawari, 25.4 s working at 720p" width="900"></p>

The goal today is raw offline speed: turning a clip into 60 fps should take seconds, not minutes. The native lab app
already runs the same interpolation work **1.6× faster** than Chrome.

## How it works

<p align="center"><img src="assets/pipeline.svg" alt="Pipeline: once per pair, FeatureNet, NeuFlow v2 motion and MetricNet; for each in-between, forward splatting, a RIFE lite guide and the light fusion" width="900"></p>

Anime is drawn "on twos" and "on threes": a drawing is held for 2 or 3 frames. Nakawari detects held drawings and
scene cuts first, so it only interpolates between *different* drawings and never blends across a cut. Then:

1. **Once per pair of drawings**: features of both images (FeatureNet), motion in both directions
   ([NeuFlow v2](https://arxiv.org/abs/2408.10161)), and occlusion weights that say which side is in front (MetricNet).
2. **For every in-between time t**: both images are pushed along their motion to time t (softmax forward splatting),
   a cheap half-resolution RIFE 4.25 lite frame is added as a guide, and a small fusion network (GridNet) repairs
   what splatting could not get right.

At 24 → 60 fps that is about 8 pairs for 56 in-betweens per second, so the per-in-between work is what matters most.

<p align="center"><img src="assets/selective-fusion.svg" alt="Selective fusion: only tiles where the two splatted frames disagree go through the fusion network" width="900"></p>

**Selective fusion** makes that per-frame work smaller: where the two splatted frames already agree, a blend is
enough; only the tiles where they disagree go through the network.

More detail, the reasons behind each choice, what we tried and dropped, and the papers it all comes from:
**[docs/research.md](docs/research.md)**.

## Repository layout

| Path | What it is |
|---|---|
| `engine/nakawari.js` | the network in WebGPU: a "pair" pass list and a "synthesis" pass list per in-between |
| `engine/nakawari-ops.js` | WGSL kernels: convolutions, attention (with a tensor-core path), correlation, splatting, selective fusion |
| `engine/interp.js`, `engine/rife.js` | held-drawing and scene-cut tracking, RIFE 4.25 lite in WGSL (shared with Kira) |
| `native/render.mjs` | **lab renderer**: video in, 60 fps video out, through dawn.node (Vulkan) and ffmpeg |
| `native/check.mjs` | the whole engine under dawn.node: accuracy against PyTorch, per-stage timings |
| `app/kira-bench` | **native app (Rust)**: ONNX Runtime + TensorRT for RTX, splatting as a CUDA kernel (NVRTC) |
| `tools/nakawari/` | PyTorch side: training (`train.py`), the light fusion (`student.py`), export, evaluation, previews |
| `test/nakawari.html` | browser bench: step-by-step comparison with PyTorch, timings, profiles |
| `test/suivi.html` | live dashboard of a training run |
| `tools/figures.py` | the figures of this README, in English and French |

## Getting started

Nakawari is a lab, not a package yet. You need a GPU with WebGPU and `shader-f16` (developed on an NVIDIA RTX 4060).

**Reference model and data (PyTorch).**
- A checkout of [DRBA](https://github.com/routineLife1/DRBA) with its Python environment (PyTorch with CUDA) and its
  `weights/train_log_gmfss_union` weights: the original GMFSS, used as the teacher.
- A checkout of [NeuFlow v2](https://github.com/neufieldrobotics/NeuFlow_v2) with `neuflow_sintel.pth`.
- Your own videos for training triplets (`tools/nakawari/triplets.py`). None are shipped.

**Export weights and check them in the browser.**

```sh
<DRBA>/.venv/Scripts/python -I -B tools/nakawari/export.py --drba <DRBA> --neuflow <NeuFlow_v2>:sintel \
  --fusion <run>/last.pt --out tools/.cache/<export> --pair a.png b.png
python -m http.server 8123 --bind 127.0.0.1
# then open http://127.0.0.1:8123/test/nakawari.html?dir=<export>&size=1920x1152&profile=1 in Chrome
```

**Train the light fusion.**

```sh
<DRBA>/.venv/Scripts/python -I -B tools/nakawari/train.py --drba <DRBA> --widths 20,40,64 --name myrun \
  --data <triplets folder> --hard <held-out fight triplets> --focus 1
```

**Render a video outside the browser** (faster: Vulkan instead of D3D12, and tensor cores for attention).

```sh
npm install --ignore-scripts webgpu      # in a separate folder; on Windows, copy vulkan-1.dll next to dawn.node
node native/render.mjs <that folder> input.mp4 output.mp4 --from 12:00 --to 12:10 --dir <export> --select 0.12
```

`tools/.cache/` (ignored by git) holds data, runs, exports and comparison videos.

## Weights

The trained weights are not released yet. They are distilled from GMFSS (MIT) and use NeuFlow v2 (Apache-2.0), so
the licences allow it; the open question is the training data, which includes commercial anime episodes. Until that
is settled, this repository ships the code and the recipe to train your own.

## Limitations

- **Very fast motion.** Fight scenes plateau around 13.4 dB whatever the fusion: the limit there is motion
  estimation (NeuFlow v2 was trained on Sintel and FlyingThings, not anime). Ghosting can still show on the worst
  frames.
- **Averages hide artefacts.** A change can gain on the average and still break one close-up. Judge on the worst
  frames and by eye, not on dB alone.
- **One machine.** Every number comes from one RTX 4060; tensor cores are only reachable outside Chrome today.

## Roadmap and contributing

What comes next is in **[ROADMAP.md](ROADMAP.md)**; the full lab notebook, with every measurement, is
[docs/lab-notebook.fr.md](docs/lab-notebook.fr.md) (in French). Ideas, measurements on other GPUs and bug reports are
welcome: see **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Credits and license

Nakawari stands on [GMFSS / GMFSS_Fortuna](https://github.com/98mxr/GMFSS_Fortuna) (98mxr, MIT),
[DRBA](https://github.com/routineLife1/DRBA) (routineLife1, MIT), [RIFE](https://github.com/hzwer/Practical-RIFE)
(hzwer, MIT), [NeuFlow v2](https://github.com/neufieldrobotics/NeuFlow_v2) (Apache-2.0) and
[GMFlow](https://github.com/haofeixu/gmflow) (Apache-2.0). Their notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Nakawari's own code is released under the [MIT License](LICENSE).
