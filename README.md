# Nakawari

Modèle labo d'interpolation d'images pour l'anime : il dessine les images intermédiaires (中割り, *nakawari*) entre deux
dessins pour passer un épisode de 24 à 60 i/s, hors ligne, dans le navigateur (WebGPU).

Nakawari est dérivé de GMFSS « union » (GMFlow + MetricNet + FeatureNet + fusion GridNet, d'après GMFSS_Fortuna / DRBA),
porté en WebGPU. Il s'en écarte désormais : mouvement NeuFlow v2 à la place de GMFlow, fusion allégée apprise par
distillation sur des épisodes d'anime, MetricNet réapprise, fusion sélective (la fusion ne travaille que sur les tuiles
difficiles). C'est le moteur de fluidité de Kira Studio ; ce dépôt sert à le pousser aussi loin que possible, sans
contrainte de compatibilité. « GMFSS d'origine » désigne dans les mesures le modèle de départ, qui sert aussi de maître.

## Contenu

| Chemin | Rôle |
|---|---|
| `engine/nakawari-ops.js` | noyaux WebGPU (convolutions, attention, corrélation, splatting, fusion sélective…) et graphe enregistré |
| `engine/nakawari.js` | le réseau : liste « image » (une fois par image), « paire », « synthèse » (une fois par image ajoutée) |
| `test/nakawari.html` | banc : comparaison étape par étape avec PyTorch, chrono, profil (`?profile=1` par étape, `=2` par convolution) |
| `test/suivi.html` | tableau de suivi d'un entraînement (`?run=<nom>`) |
| `tools/nakawari/train.py` | entraînement de la fusion allégée (distillation + vraies images du milieu ; `--select` : sur la composition du moteur) |
| `tools/nakawari/student.py` | fusion allégée (mêmes couches que GridNet, largeurs réduites) et élagage |
| `tools/nakawari/export.py` | export des poids f16 pour le WebGPU (+ tenseurs de référence) |
| `tools/nakawari/triplets.py` | extraction des triplets d'entraînement depuis des vidéos |
| `tools/nakawari/preview.py` | vidéo de comparaison PyTorch (`--neuflow` : GMFlow contre NeuFlow v2) |
| `tools/nakawari/neuflow_eval.py`, `neuflow_glue.py` | NeuFlow v2 à la place de GMFlow : qualité et temps |
| `tools/nakawari/selective.py`, `selective_ref.py` | fusion sélective : mesure, simulation du calcul creux, ralentis ; références pour `check.mjs --select` |
| `tools/nakawari/page.mjs` | ouvre une page de banc dans Chrome sans fenêtre et affiche son journal |
| `tools/nakawari/suivi.py` | serveur du tableau de suivi (téléphone) |
| `native/render.mjs` | **moteur de rendu labo** : vidéo → 60 i/s par Nakawari, ffmpeg + dawn.node (Vulkan, cœurs tensoriels) |
| `engine/interp.js`, `engine/rife.js` | suivi des dessins tenus et des coupes, RIFE lite : copiés de l'extension (src/) |
| `native/check.mjs` | tout le moteur sous dawn.node : exactitude contre PyTorch, chrono paire / image (`--tensor 0/1`, `--select <seuil>`) |
| `native/probe.mjs`, `native/gemm.mjs` | hors navigateur (dawn.node, Vulkan) : sonde et banc des cœurs tensoriels |
| `test/tensor-probe.html` | même sonde dans Chrome |

`tools/.cache/` (ignoré) contient données, runs, poids exportés et vidéos de comparaison. Rien de tout ça n'est publié :
les poids dérivent de ceux de GMFSS, dont la licence n'est pas indiquée, et les épisodes sont protégés.

## Mise en route

- Checkout de [DRBA](https://github.com/routineLife1/DRBA) avec son `.venv` (PyTorch CUDA) et ses poids
  `weights/train_log_gmfss_union`.
- Serveur local à la racine : `python -m http.server 8123 --bind 127.0.0.1`.
- Chrome avec WebGPU et `shader-f16` (le panneau navigateur intégré n'a pas WebGPU).
- Hors navigateur : `npm install --ignore-scripts webgpu` dans un dossier à part, copier `C:/Windows/System32/vulkan-1.dll`
  à côté de `dist/win32-x64/dawn.node` (sinon Dawn n'arrive pas à charger Vulkan, erreur 87), puis
  `node native/gemm.mjs <ce dossier>`.
- Rendu : `tools/.cache/rife/` doit contenir `rife425_lite.json` et `.bin` (models/ de l'extension), puis
  `node native/render.mjs <ce dossier> <vidéo> <sortie.mp4> [--from 12:00 --to 12:10] [--dir nakawari-neuflow] [--select 0.12]`.

```
<DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/train.py --drba <DRBA> --widths 20,40,64 --name essai4 \
  --data tools/.cache/gmfss-train/data2,tools/.cache/gmfss-train/data3 --hard tools/.cache/gmfss-train/hard \
  --focus 1 --prune tools/.cache/gmfss-train/essai3/last.pt
<DRBA>/.venv/Scripts/python.exe -I -B tools/nakawari/export.py --drba <DRBA> --fusion <run>/last.pt --out tools/.cache/gmfss-slim4
node tools/nakawari/page.mjs "test/nakawari.html?half=1&dir=nakawari-neuflow&size=1920x1152&profile=1"
```

La validation de `train.py` utilise les 63 triplets de `tools/.cache/studio-bench/` (banc de Kira Studio).

## Où on en est (RTX 4060, 1920×1152, f16)

| Modèle | Banc (dB) | Écart sur les combats | Image ajoutée | Fusion | Paire |
|---|---|---|---|---|---|
| GMFSS d'origine | 20,66 | – | 267 ms | – | ~290 ms |
| slim3 (28/56/96) | 20,68 | 18,5 | 81 ms | 72 ms | 347 ms |
| slim4 (20/40/64) | 20,66 | 21,2 | 53 ms | 42 ms | 347 ms |

Rendu réel de 10 s en 4K 60 i/s, slim3 → slim4 : One Piece 79,0 → 62,8 s ; Demon Slayer 63,5 → 51,4 s ;
Jujutsu Kaisen 87,6 → 76,9 s. Aucune différence visible à l'œil.

Profil d'une paire : transformer de GMFlow 240 ms (dont ~160 ms d'attention), métrique 22 ms ; par image (en cache
d'une paire à l'autre) 38 ms. En anime, il y a 6 à 7 images ajoutées par paire : la fusion domine le temps total.

Suite : [ROADMAP.md](ROADMAP.md).
