# Design notes and research

**English** · [Français](research.fr.md)

Why Nakawari looks the way it does: the problem, each choice with the measurement behind it, what we tried and
dropped, and the work it builds on. Every number comes from one RTX 4060 (f16); the raw notes are in the
[lab notebook](lab-notebook.fr.md) (French).

## 1. Why anime is its own problem

- **Held drawings.** Anime is drawn on 2s and 3s: the same drawing stays on screen for 2 or 3 frames. Interpolating
  naively between identical frames does nothing, and interpolating *across* a hold smears motion. Nakawari first finds
  held drawings and scene cuts, then interpolates only between distinct drawings, at the right times.
- **Large, non-physical motion.** Limbs jump tens of pixels between drawings, smears and impact frames break the
  "pixels move smoothly" assumption most optical-flow models learned on.
- **Line art and flat colours.** A torn or doubled line is obvious to the eye even when the average error is tiny.
  **PSNR is blind to tears**: our first rule-based engine and RIFE scored within 1 dB of each other, yet only RIFE drew
  a clean half-closed eye. We measure, then always judge the worst frames by eye.

## 2. Starting point: GMFSS

On our bench (63 triplets cut from anime, middle frame hidden), in PyTorch:

| Model | PSNR |
|---|---|
| RIFE 4.25 lite (what Kira shipped) | 19.15 dB |
| RIFE 4.25 full / 4.26 heavy | 19.3 to 19.45 dB |
| **GMFSS union** ([GMFSS_Fortuna](https://github.com/98mxr/GMFSS_Fortuna), via [DRBA](https://github.com/routineLife1/DRBA)) | **20.66 dB** |

GMFSS cut the mean error by about 25 % and was visibly cleaner on real clips. It chains motion (GMFlow), occlusion
weights (MetricNet), multi-scale features, softmax forward splatting and a fusion network (GridNet). Its cost was the
problem: 267 ms per in-between and about 290 ms per pair at 1920×1152.

## 3. The choices, one by one

### Hand-written WebGPU instead of an inference runtime
ONNX Runtime Web ran RIFE 10 to 20× below what the GPU can do (29 ms at 640×384). A hand-written WGSL port, tiled
convolutions staging inputs and weights in workgroup memory, ran the same network in 2.6 ms (11×). Nakawari follows
the same path: every layer is a WGSL kernel, checked against PyTorch layer by layer (`test/nakawari.html`,
`native/check.mjs`).

### A light fusion, distilled on anime
Most of the time goes into the per-in-between fusion, because there are about 7 in-betweens per pair. We kept
GridNet's graph and layer names but narrowed it (28/56/96, then 20/40/64 channels: **7.8× less compute**), and trained
it by distillation from the original GMFSS plus the real middle frames, on anime episodes. Fight episodes and a
`--focus` weight on moving areas were what reduced ghosting on fast motion; pruning the previous run gave the next one a
head start.

### NeuFlow v2 instead of GMFlow
GMFlow's transformer made the pair expensive (240 ms of 263, attention alone about 160 ms).
[NeuFlow v2](https://arxiv.org/abs/2408.10161) is built for speed on edge devices. Dropped in without retraining, it
cut motion from 568 to 48 ms in PyTorch **and** raised the bench by 0.46 dB. Ported to WebGPU, a chained pair went from
166 to 75 ms. MetricNet and the fusion were then retrained on NeuFlow's motion (run `essai5`, the current model).

### Selective fusion
Where the two splatted frames agree, the fusion network barely changes anything. We score disagreement per 64 px tile
and run the heavy fusion only above a threshold (0.12): about 55 % of tiles on the bench, 90 % in fights. Inspired by
[UGSP](https://arxiv.org/abs/2307.16555), which skips static regions but loses its FLOP savings to sparse convolution
on GPUs; we use dense tiles and an indirect list instead, so the saving is real: renders 18 to 27 % shorter, same
image to the eye.

### A RIFE lite guide
GMFSS feeds a RIFE 4.26 heavy frame into its fusion. Replacing it with the RIFE 4.25 lite that Kira already runs costs
0.15 dB and looks identical, for a fraction of the time.

### Motion once per pair, cuts and holds first
[M2M](https://arxiv.org/abs/2204.03513) estimates motion once per pair whatever the number of in-betweens; we do the
same and also cache per-image work between chained pairs. Held drawings and scene cuts come from a GPU duplicate test
and a cut detector shared with Kira (`engine/interp.js`), so no work is spent on identical frames and no frame blends
two shots.

### Working at 720p
Most anime is produced between 720p and 900p and upscaled for release. Interpolating at 720p, then upscaling with
Anime4K, renders 10 s to 4K 60 fps in 25.4 s instead of about 45 s, with an image very close to working at full size.
Going below 720p saves little more and starts to show.

### Outside the browser
- **Vulkan through dawn.node** runs the very same kernels much faster than D3D12 (which Chrome uses on Windows): a pair
  went from 350 to 235 ms. `native/render.mjs` is a full video renderer built on it, with ffmpeg on both ends.
- **Tensor cores** (WebGPU's experimental subgroup matrices) are reachable there too. Attention on them is 37 %
  faster. Our narrow convolutions gain little: they are limited by memory, not compute (see
  [ANVIL](https://arxiv.org/abs/2603.26835)).
- **A native app** (`app/kira-bench`, Rust, ONNX Runtime with TensorRT for RTX, splatting as a CUDA kernel compiled
  at run time) replays the exact work of a Kira Studio render: 13.0 s against about 21 s in Chrome, pair 83 → 22.5 ms.

## 4. Tried and dropped

| Idea | What happened |
|---|---|
| Real time (1 s of compute per second of video) | Still 3.2× short after every lever; the fusion dominates. The goal became offline speed. |
| One fusion shared by all in-betweens of a pair | Fine on averages (−0.3 dB at worst), but large ghost strokes on a fast close-up. Rejected by eye. |
| Reusing the previous pair's motion (fewer NeuFlow iterations) | −0.12 to −0.30 dB for at most 5 % of the render. Not built. |
| Training the fusion on the selective composition (`essai6`) | No gain: on fights the limit is motion, not fusion. |
| Retraining the shared correction (`essai7`) | Flat; MetricNet drifted. |
| Tensor cores, WebNN, several GPUs in Chrome | Not available or not usable on this machine today. |
| Codec motion vectors | WebCodecs does not expose them. |

## 5. Where research points next

Ordered in [ROADMAP.md](../ROADMAP.md): a cheaper fusion (half resolution, or narrower), batching the in-betweens of a
pair through one fusion pass, int8 with DP4a, fine-tuning motion on anime to raise the fight-scene ceiling, distance
indexing against ghosting, and a clean model trained from scratch without GMFSS weights.

## References

- **GMFSS / GMFSS_Fortuna**: [github.com/98mxr/GMFSS_Fortuna](https://github.com/98mxr/GMFSS_Fortuna) · **DRBA**: [github.com/routineLife1/DRBA](https://github.com/routineLife1/DRBA)
- **RIFE**: Huang et al., *Real-Time Intermediate Flow Estimation for Video Frame Interpolation*, ECCV 2022 · [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
- **GMFlow**: Xu et al., *Learning Optical Flow via Global Matching*, CVPR 2022 · [github.com/haofeixu/gmflow](https://github.com/haofeixu/gmflow)
- **NeuFlow v2**: Zhang et al., *Push the Limits of Efficient Optical Flow Estimation on Edge Devices* · [arXiv 2408.10161](https://arxiv.org/abs/2408.10161)
- **Softmax splatting**: Niklaus and Liu, *Softmax Splatting for Video Frame Interpolation*, CVPR 2020
- **M2M**: Hu et al., *Many-to-many Splatting for Efficient Video Frame Interpolation*, CVPR 2022 · [arXiv 2204.03513](https://arxiv.org/abs/2204.03513) · **M2M-SSR**: [arXiv 2310.18946](https://arxiv.org/abs/2310.18946)
- **UGSP**: [arXiv 2307.16555](https://arxiv.org/abs/2307.16555) · **ANVIL**: [arXiv 2603.26835](https://arxiv.org/abs/2603.26835)
- **Anime interpolation**: [AnimeInterp](https://github.com/lisiyao21/AnimeInterp) (Li et al., CVPR 2021) · [AnimeRun](https://lisiyao21.github.io/projects/AnimeRun) (NeurIPS 2022) · [TPS-Inbetween](https://arxiv.org/abs/2408.09131) · [ToonCrafter](https://arxiv.org/abs/2405.17933)
- **Large motion and ghosting**: [SGM-VFI](https://arxiv.org/abs/2404.06913) · [BiM-VFI](https://arxiv.org/abs/2412.11365) · [InterpAny-Clearer](https://arxiv.org/abs/2311.08007) · [texture consistency loss](https://arxiv.org/abs/2203.10291)
- **WebGPU tensor cores**: Dawn's subgroup matrix support ([Vulkan](https://dawn.googlesource.com/dawn/+/refs/heads/chromium/7950/src/dawn/native/vulkan/PhysicalDeviceVk.cpp)) · [npm webgpu (dawn.node)](https://www.npmjs.com/package/webgpu)
