# Roadmap

**English** · [Français](ROADMAP.fr.md)

The current goal is **offline speed**: a minute of anime to 60 fps should take seconds of compute, without visible
loss. Real time was explored and set aside (still 3.2× short). Quality work focuses on what averages miss: ghosting
and torn lines on fast motion.

Where the time goes today (720p working size, per in-between): fusion 12.6 ms, splatting 3.3 ms, tile selection
1.8 ms, RIFE lite guide 2.7 ms. Motion is no longer the bottleneck; **the fusion is**.

## Speed

- [ ] **A cheaper fusion**: run it at half resolution and upsample (as RIFE does), or narrower again. Needs retraining.
- [ ] **Batch the in-betweens of a pair** through one fusion pass: the network is narrow and memory-bound, a batch
      fills the GPU better. No quality loss.
- [ ] **Fused kernels**: fold PReLU, residual sums and resizes into the convolutions
      ([ANVIL](https://arxiv.org/abs/2603.26835): convolutions are only ~5 % of RIFE's cycles).
- [ ] **int8 with DP4a** (`dot4I8Packed`, in Chrome since 123): half the memory traffic of f16; needs
      quantization-aware training.
- [ ] **Production resolution**: detect the resolution an anime was drawn at (getnative / descale) once per video,
      interpolate there, upscale after.
- [ ] **Two-pass analysis**: a fast low-resolution pass (cuts, holds, still shots, pans) before the real work; no
      neural motion on near-identical pairs, pans as a simple transform.
- [ ] **Native app**: port the whole synthesis graph (faster splatting, RIFE lite) and the encoder to reach the
      projected ×2 over Chrome.

## Quality

- [ ] **Motion tuned on anime**: fine-tune NeuFlow v2 on anime with more action episodes, to lift the fight-scene
      ceiling (~13.4 dB, set by motion, not fusion).
- [ ] **Distance indexing** against ghosting ([InterpAny-Clearer](https://arxiv.org/abs/2311.08007)), then a
      bidirectional motion field ([BiM-VFI](https://arxiv.org/abs/2412.11365)).
- [ ] **Large motion**: [SGM-VFI](https://arxiv.org/abs/2404.06913), segment matching as in
      [AnimeInterp](https://github.com/lisiyao21/AnimeInterp).
- [ ] **Line-aware evaluation**: weighted Chamfer distance on strokes ([TPS-Inbetween](https://arxiv.org/abs/2408.09131))
      next to PSNR, to catch broken lines automatically.
- [ ] **Training**: texture-consistency loss, realistic t sampling (24 → 60 fps, holds of 2 and 3),
      [AnimeRun](https://lisiyao21.github.io/projects/AnimeRun) for exact anime motion (non-commercial, lab only).

## Openness

- [ ] **A clean model**: fusion, then motion, trained from scratch without GMFSS weights, on data that can be shared.
- [ ] **Weights release** once the training-data question is settled.
- [ ] **Measurements on other GPUs** (AMD, Intel, Apple, older NVIDIA): contributions welcome.
- [ ] English code comments, progressively.

## Last, and wild

- [ ] [ToonCrafter](https://arxiv.org/abs/2405.17933) as an offline teacher on extreme motion (512×320, 16 frames:
      no guarantee it helps).

The full history of experiments, with every measurement, is in the [lab notebook](docs/lab-notebook.fr.md) (French).
