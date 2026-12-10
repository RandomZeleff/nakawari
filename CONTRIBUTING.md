# Contributing to Nakawari

**English** · [Français](CONTRIBUTING.fr.md)

Thanks for your interest. Nakawari is a research lab: the most useful contributions are often a measurement, an
idea backed by a paper, or a clip where the model fails, more than a large pull request.

## Ways to help

- **Measure on your GPU.** Every number so far comes from one RTX 4060. Run `test/nakawari.html?profile=1` (Chrome)
  or `native/check.mjs` and open an issue with your GPU, driver, browser or backend, and the timings.
- **Report a failure case.** Ghosting, torn lines, a wrong blend across a cut: describe the scene (series, episode,
  timestamp) and attach a short side-by-side if you can. Do not upload copyrighted episodes; a few frames for
  illustration are enough.
- **Propose a research lever.** Link the paper, say what it should change (speed or quality) and how we could measure
  it cheaply before building it.
- **Code.** Kernels, training, the native app, tooling, English translations of comments.

## Before a pull request

1. **Open an issue first** for anything bigger than a fix, so we agree on the approach and on how to measure it.
2. **Keep the engine exact.** A change to a kernel or to `engine/nakawari.js` must still match PyTorch: run
   `test/nakawari.html` (browser) or `node native/check.mjs` (dawn.node) and report the error figures.
3. **Measure before and after**, on the same machine, with the GPU idle (a game or another training run distorts
   everything). For speed, give per-stage timings; for quality, give the bench PSNR **and** look at the worst frames.
   Averages hide artefacts.
4. **Never commit data or weights.** Videos, frames, checkpoints and exports live in `tools/.cache/`, which git
   ignores.
5. Keep pull requests focused: one idea, one measurement.

## Conventions

- JavaScript: plain browser JavaScript, no build step, no dependency in `engine/`. WGSL kernels are generated as
  strings in `engine/nakawari-ops.js`.
- Python: run scripts with the DRBA environment and `-I -B` (isolated, no bytecode files).
- Comments and commit messages may be in English or French. New user-facing docs go in both languages
  (`file.md` in English, `file.fr.md` in French).
- Commits: short imperative summary, then what changed and the measurement that justifies it.

## Licence

By contributing, you agree that your contribution is released under the project's [MIT License](LICENSE). Code taken
from other projects must keep its licence and be listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
