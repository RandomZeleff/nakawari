<p align="center">
  <img src="assets/banner.svg" alt="Nakawari 中割り : interpolation d'images d'anime en WebGPU" width="720">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Français</b>
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence : MIT" src="https://img.shields.io/badge/licence-MIT-ff8fb8"></a>
  <img alt="WebGPU" src="https://img.shields.io/badge/tourne%20sur-WebGPU-7dd3fc">
  <img alt="Statut : labo de recherche" src="https://img.shields.io/badge/statut-labo%20de%20recherche-b9a2ff">
</p>

**Nakawari** dessine les images *entre* deux dessins d'anime, pour regarder à 60 i/s un épisode animé à 24 i/s. Son
nom vient du métier d'animateur : 中割り (*nakawari*), les dessins intermédiaires placés entre les images clés.

Tout se calcule sur la carte graphique avec **WebGPU** : dans le navigateur (c'est le moteur de fluidité de
[Kira Studio](https://kiraupscale.com/studio)), et hors navigateur dans un moteur de rendu labo en Node ou en natif. Au
départ, c'était un port WebGPU de [GMFSS](https://github.com/98mxr/GMFSS_Fortuna) ; c'est devenu un modèle à part
entière : un mouvement plus léger, une fusion réapprise sur de l'anime, et une fusion qui ne travaille que là où
l'image est difficile.

> **Statut : labo de recherche.** Le code est là ; les poids entraînés ne sont pas encore publiés (voir
> [Poids](#poids)). Attendez-vous à des expériences qui bougent vite, à des mesures faites sur une seule carte
> (RTX 4060) et à des commentaires de code surtout en français.

## Résultats

<p align="center"><img src="assets/benchmarks.fr.svg" alt="Qualité et coût : Nakawari 21,22 dB à 41 ms par image ajoutée, contre GMFSS 20,66 dB à 267 ms et RIFE 4.25 lite 19,15 dB" width="900"></p>

Nakawari fait mieux que le modèle dont il vient, et chaque image ajoutée coûte **6,5× moins**. La qualité est mesurée
sur 63 triplets de référence tirés d'épisodes d'anime : l'image du milieu est cachée, prédite, puis comparée.

<p align="center"><img src="assets/speed.fr.svg" alt="10 secondes d'anime en 4K 60 i/s dans Kira Studio : 174 s avec le port de GMFSS, 81,5 s avec la première fusion allégée, 41,8 s avec Nakawari, 25,4 s en travaillant en 720p" width="900"></p>

L'objectif aujourd'hui, c'est la vitesse hors ligne : passer un clip en 60 i/s doit prendre des secondes, pas des
minutes. L'application native du labo fait déjà le même travail d'interpolation **1,6× plus vite** que Chrome.

## Comment ça marche

<p align="center"><img src="assets/pipeline.fr.svg" alt="Chaîne : une fois par paire, FeatureNet, mouvement NeuFlow v2 et MetricNet ; pour chaque image ajoutée, splatting, guide RIFE lite et fusion allégée" width="900"></p>

L'anime est dessiné « en 2 » et « en 3 » : un même dessin reste affiché 2 ou 3 images. Nakawari repère d'abord les
dessins tenus et les changements de plan : il n'interpole qu'entre deux dessins *différents*, et ne mélange jamais
deux plans. Ensuite :

1. **Une fois par paire de dessins** : les caractéristiques des deux images (FeatureNet), le mouvement dans les deux
   sens ([NeuFlow v2](https://arxiv.org/abs/2408.10161)), et des poids d'occlusion qui disent quel côté passe devant
   (MetricNet).
2. **Pour chaque instant intermédiaire t** : les deux images sont poussées le long du mouvement jusqu'à t (splatting
   softmax), une image RIFE 4.25 lite bon marché à demi-taille sert de guide, et un petit réseau de fusion (GridNet)
   répare ce que le splatting n'a pas su placer.

De 24 à 60 i/s, cela fait environ 8 paires pour 56 images ajoutées par seconde : c'est le travail par image ajoutée
qui compte le plus.

<p align="center"><img src="assets/selective-fusion.fr.svg" alt="Fusion sélective : seules les tuiles où les deux images poussées divergent passent par la fusion" width="900"></p>

La **fusion sélective** réduit justement ce travail : là où les deux images poussées sont déjà d'accord, un mélange
suffit ; seules les tuiles où elles divergent passent par le réseau.

Plus de détails, les raisons de chaque choix, ce qu'on a essayé puis abandonné, et les articles dont tout ça vient :
**[docs/research.fr.md](docs/research.fr.md)**.

## Organisation du dépôt

| Chemin | Rôle |
|---|---|
| `engine/nakawari.js` | le réseau en WebGPU : une liste de passes « paire » et une liste « synthèse » par image ajoutée |
| `engine/nakawari-ops.js` | noyaux WGSL : convolutions, attention (avec une voie cœurs tensoriels), corrélation, splatting, fusion sélective |
| `engine/interp.js`, `engine/rife.js` | suivi des dessins tenus et des coupes, RIFE 4.25 lite en WGSL (communs avec Kira) |
| `native/render.mjs` | **moteur de rendu labo** : vidéo en entrée, vidéo à 60 i/s en sortie, via dawn.node (Vulkan) et ffmpeg |
| `native/check.mjs` | tout le moteur sous dawn.node : exactitude contre PyTorch, temps par étape |
| `app/kira-bench` | **application native (Rust)** : ONNX Runtime + TensorRT for RTX, splatting en noyau CUDA (NVRTC) |
| `tools/nakawari/` | côté PyTorch : entraînement (`train.py`), fusion allégée (`student.py`), export, évaluation, aperçus |
| `test/nakawari.html` | banc navigateur : comparaison étape par étape avec PyTorch, temps, profils |
| `test/suivi.html` | tableau de suivi en direct d'un entraînement |
| `tools/figures.py` | les figures de ce README, en anglais et en français |

## Mise en route

Nakawari est un labo, pas encore un paquet. Il faut une carte graphique avec WebGPU et `shader-f16` (développé sur
une NVIDIA RTX 4060).

**Modèle de référence et données (PyTorch).**
- Un checkout de [DRBA](https://github.com/routineLife1/DRBA) avec son environnement Python (PyTorch avec CUDA) et ses
  poids `weights/train_log_gmfss_union` : le GMFSS d'origine, qui sert de professeur.
- Un checkout de [NeuFlow v2](https://github.com/neufieldrobotics/NeuFlow_v2) avec `neuflow_sintel.pth`.
- Vos propres vidéos pour les triplets d'entraînement (`tools/nakawari/triplets.py`). Aucune n'est fournie.

**Exporter des poids et les vérifier dans le navigateur.**

```sh
<DRBA>/.venv/Scripts/python -I -B tools/nakawari/export.py --drba <DRBA> --neuflow <NeuFlow_v2>:sintel \
  --fusion <run>/last.pt --out tools/.cache/<export> --pair a.png b.png
python -m http.server 8123 --bind 127.0.0.1
# puis ouvrir http://127.0.0.1:8123/test/nakawari.html?dir=<export>&size=1920x1152&profile=1 dans Chrome
```

**Entraîner la fusion allégée.**

```sh
<DRBA>/.venv/Scripts/python -I -B tools/nakawari/train.py --drba <DRBA> --widths 20,40,64 --name monrun \
  --data <dossier de triplets> --hard <triplets de combats mis de côté> --focus 1
```

**Rendre une vidéo hors navigateur** (plus rapide : Vulkan au lieu de D3D12, et cœurs tensoriels pour l'attention).

```sh
npm install --ignore-scripts webgpu      # dans un dossier à part ; sous Windows, copier vulkan-1.dll à côté de dawn.node
node native/render.mjs <ce dossier> entree.mp4 sortie.mp4 --from 12:00 --to 12:10 --dir <export> --select 0.12
```

`tools/.cache/` (ignoré par git) contient données, entraînements, exports et vidéos de comparaison.

## Poids

Les poids entraînés ne sont pas encore publiés. Ils sont distillés de GMFSS (MIT) et utilisent NeuFlow v2
(Apache-2.0) : les licences le permettent ; la question ouverte, ce sont les données d'entraînement, qui comprennent
des épisodes d'anime du commerce. En attendant, ce dépôt fournit le code et la recette pour entraîner les vôtres.

## Limites

- **Mouvements très rapides.** Les scènes de combat plafonnent vers 13,4 dB quelle que soit la fusion : la limite y
  est l'estimation du mouvement (NeuFlow v2 a appris sur Sintel et FlyingThings, pas sur de l'anime). Des fantômes
  peuvent encore apparaître sur les pires images.
- **Les moyennes cachent les défauts.** Une modification peut gagner en moyenne et casser un gros plan. Juger sur les
  pires images et à l'œil, pas seulement en dB.
- **Une seule machine.** Toutes les mesures viennent d'une RTX 4060 ; les cœurs tensoriels ne sont accessibles
  qu'en dehors de Chrome aujourd'hui.

## Feuille de route et contributions

La suite est dans **[ROADMAP.fr.md](ROADMAP.fr.md)** ; le journal de labo complet, avec chaque mesure, est
[docs/lab-notebook.fr.md](docs/lab-notebook.fr.md). Idées, mesures sur d'autres cartes graphiques et signalements de
bugs sont les bienvenus : voir **[CONTRIBUTING.fr.md](CONTRIBUTING.fr.md)**.

## Crédits et licence

Nakawari s'appuie sur [GMFSS / GMFSS_Fortuna](https://github.com/98mxr/GMFSS_Fortuna) (98mxr, MIT),
[DRBA](https://github.com/routineLife1/DRBA) (routineLife1, MIT), [RIFE](https://github.com/hzwer/Practical-RIFE)
(hzwer, MIT), [NeuFlow v2](https://github.com/neufieldrobotics/NeuFlow_v2) (Apache-2.0) et
[GMFlow](https://github.com/haofeixu/gmflow) (Apache-2.0). Leurs mentions sont dans
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Le code propre à Nakawari est publié sous [licence MIT](LICENSE).
