# Notes de conception et recherches

[English](research.md) · **Français**

Pourquoi Nakawari est fait comme ça : le problème, chaque choix avec la mesure qui le justifie, ce qu'on a essayé
puis abandonné, et les travaux sur lesquels on s'appuie. Toutes les mesures viennent d'une RTX 4060 (f16) ; les notes
brutes sont dans le [journal de labo](lab-notebook.fr.md).

## 1. Pourquoi l'anime est un problème à part

- **Les dessins tenus.** L'anime est dessiné en 2 et en 3 : le même dessin reste à l'écran 2 ou 3 images. Interpoler
  bêtement entre deux images identiques ne sert à rien, et interpoler *à travers* un dessin tenu étale le mouvement.
  Nakawari repère d'abord les dessins tenus et les changements de plan, puis n'interpole qu'entre deux dessins
  différents, aux bons instants.
- **Des mouvements grands et pas physiques.** Les membres sautent de plusieurs dizaines de pixels d'un dessin à
  l'autre ; les traînées et les images d'impact cassent l'hypothèse « les pixels bougent en douceur » sur laquelle la
  plupart des modèles de mouvement ont appris.
- **Traits et aplats.** Un trait déchiré ou dédoublé saute aux yeux même quand l'erreur moyenne est minuscule. **Le
  PSNR ne voit pas les déchirures** : notre premier moteur à règles et RIFE étaient à 1 dB l'un de l'autre, mais seul
  RIFE dessinait proprement un œil à demi fermé. On mesure, puis on juge toujours les pires images à l'œil.

## 2. Point de départ : GMFSS

Sur notre banc (63 triplets tirés d'anime, image du milieu cachée), en PyTorch :

| Modèle | PSNR |
|---|---|
| RIFE 4.25 lite (celui de Kira) | 19,15 dB |
| RIFE 4.25 complet / 4.26 lourd | 19,3 à 19,45 dB |
| **GMFSS union** ([GMFSS_Fortuna](https://github.com/98mxr/GMFSS_Fortuna), via [DRBA](https://github.com/routineLife1/DRBA)) | **20,66 dB** |

GMFSS réduisait l'erreur moyenne d'environ 25 % et se voyait nettement plus propre sur de vrais extraits. Il enchaîne
mouvement (GMFlow), poids d'occlusion (MetricNet), caractéristiques à plusieurs échelles, splatting softmax et réseau
de fusion (GridNet). Son coût était le problème : 267 ms par image ajoutée et environ 290 ms par paire en 1920×1152.

## 3. Les choix, un par un

### Du WebGPU écrit à la main plutôt qu'un moteur d'inférence
ONNX Runtime Web faisait tourner RIFE 10 à 20× en dessous de ce que peut la carte (29 ms en 640×384). Un port WGSL
écrit à la main, avec des convolutions en tuiles qui placent entrées et poids en mémoire de groupe, faisait tourner le
même réseau en 2,6 ms (11×). Nakawari suit la même voie : chaque couche est un noyau WGSL, vérifié contre PyTorch
couche par couche (`test/nakawari.html`, `native/check.mjs`).

### Une fusion allégée, distillée sur de l'anime
L'essentiel du temps part dans la fusion, faite pour chaque image ajoutée, et il y en a environ 7 par paire. On a gardé
le graphe et les noms de couches de GridNet mais réduit ses largeurs (28/56/96, puis 20/40/64 canaux : **7,8× moins
de calcul**), et on l'a entraîné par distillation à partir du GMFSS d'origine et des vraies images du milieu, sur des
épisodes d'anime. Ce sont les épisodes de combat et un poids `--focus` sur les zones en mouvement qui ont réduit les
fantômes sur les mouvements rapides ; élaguer l'entraînement précédent donnait une longueur d'avance au suivant.

### NeuFlow v2 à la place de GMFlow
Le transformer de GMFlow rendait la paire chère (240 ms sur 263, l'attention seule environ 160 ms).
[NeuFlow v2](https://arxiv.org/abs/2408.10161) est conçu pour la vitesse sur petits appareils. Branché sans
réentraîner, il a fait passer le mouvement de 568 à 48 ms en PyTorch **et** gagné 0,46 dB sur le banc. Porté en
WebGPU, une paire enchaînée est passée de 166 à 75 ms. MetricNet et la fusion ont ensuite été réappris sur ses
mouvements (entraînement `essai5`, le modèle actuel).

### La fusion sélective
Là où les deux images poussées sont d'accord, la fusion ne change presque rien. On mesure le désaccord par tuile de
64 px et on ne lance la fusion lourde qu'au-dessus d'un seuil (0,12) : environ 55 % des tuiles sur le banc, 90 % dans
les combats. Inspiré d'[UGSP](https://arxiv.org/abs/2307.16555), qui saute les zones fixes mais perd son gain de
calcul à cause des convolutions creuses sur GPU ; nous utilisons des tuiles denses et une liste indirecte, donc le gain
est réel : rendus 18 à 27 % plus courts, même image à l'œil.

### Un guide RIFE lite
GMFSS donne à sa fusion une image RIFE 4.26 lourde. La remplacer par le RIFE 4.25 lite que Kira fait déjà tourner
coûte 0,15 dB, sans différence à l'œil, pour une fraction du temps.

### Le mouvement une fois par paire, coupes et dessins tenus d'abord
[M2M](https://arxiv.org/abs/2204.03513) calcule le mouvement une fois par paire quel que soit le nombre d'images
ajoutées ; on fait de même, et on garde en cache le travail par image entre paires enchaînées. Les dessins tenus et
les coupes viennent d'un test de doublon sur GPU et d'un détecteur de coupes communs avec Kira (`engine/interp.js`) :
aucun calcul sur des images identiques, aucune image qui mélange deux plans.

### Travailler en 720p
La plupart des anime sont produits entre 720p et 900p, puis agrandis pour la diffusion. Interpoler en 720p puis
agrandir avec Anime4K rend 10 s en 4K 60 i/s en 25,4 s au lieu d'environ 45 s, pour une image très proche d'un calcul
en pleine taille. Descendre sous 720p ne rapporte plus grand-chose et commence à se voir.

### Hors du navigateur
- **Vulkan via dawn.node** fait tourner exactement les mêmes noyaux bien plus vite que D3D12 (ce qu'utilise Chrome
  sous Windows) : une paire est passée de 350 à 235 ms. `native/render.mjs` est un moteur de rendu vidéo complet
  construit dessus, avec ffmpeg en entrée et en sortie.
- **Les cœurs tensoriels** (les matrices de sous-groupe, expérimentales dans WebGPU) y sont accessibles aussi.
  L'attention y est 37 % plus rapide. Nos convolutions étroites y gagnent peu : elles sont limitées par la mémoire,
  pas par le calcul (voir [ANVIL](https://arxiv.org/abs/2603.26835)).
- **Une application native** (`app/kira-bench`, Rust, ONNX Runtime avec TensorRT for RTX, splatting en noyau CUDA
  compilé à l'exécution) rejoue exactement le travail d'un rendu de Kira Studio : 13,0 s contre environ 21 s dans
  Chrome, paire 83 → 22,5 ms.

## 4. Essayé puis abandonné

| Idée | Ce qui s'est passé |
|---|---|
| Temps réel (1 s de calcul par seconde de vidéo) | Encore 3,2× trop lent après tous les leviers ; la fusion domine. L'objectif est devenu la vitesse hors ligne. |
| Une seule fusion partagée par toutes les images d'une paire | Bien en moyenne (−0,3 dB au pire), mais de gros traits fantômes sur un gros plan rapide. Rejeté à l'œil. |
| Reprendre le mouvement de la paire précédente (moins d'itérations NeuFlow) | −0,12 à −0,30 dB pour 5 % du rendu au mieux. Pas construit. |
| Entraîner la fusion sur la composition sélective (`essai6`) | Aucun gain : sur les combats, la limite est le mouvement, pas la fusion. |
| Réentraîner la correction partagée (`essai7`) | Plat ; MetricNet a dérivé. |
| Cœurs tensoriels, WebNN, plusieurs GPU dans Chrome | Indisponibles ou inutilisables sur cette machine aujourd'hui. |
| Vecteurs de mouvement du codec | WebCodecs ne les expose pas. |

## 5. Où mènent les recherches

Dans l'ordre, dans [ROADMAP.fr.md](../ROADMAP.fr.md) : une fusion moins chère (à demi-taille, ou plus étroite), toutes
les images d'une paire dans une seule passe de fusion, l'int8 par DP4a, affiner le mouvement sur de l'anime pour
relever le plafond des combats, l'indexation par la distance contre les fantômes, et un modèle propre entraîné de zéro
sans les poids de GMFSS.

## Références

- **GMFSS / GMFSS_Fortuna** : [github.com/98mxr/GMFSS_Fortuna](https://github.com/98mxr/GMFSS_Fortuna) · **DRBA** : [github.com/routineLife1/DRBA](https://github.com/routineLife1/DRBA)
- **RIFE** : Huang et al., *Real-Time Intermediate Flow Estimation for Video Frame Interpolation*, ECCV 2022 · [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
- **GMFlow** : Xu et al., *Learning Optical Flow via Global Matching*, CVPR 2022 · [github.com/haofeixu/gmflow](https://github.com/haofeixu/gmflow)
- **NeuFlow v2** : Zhang et al., *Push the Limits of Efficient Optical Flow Estimation on Edge Devices* · [arXiv 2408.10161](https://arxiv.org/abs/2408.10161)
- **Splatting softmax** : Niklaus et Liu, *Softmax Splatting for Video Frame Interpolation*, CVPR 2020
- **M2M** : Hu et al., *Many-to-many Splatting for Efficient Video Frame Interpolation*, CVPR 2022 · [arXiv 2204.03513](https://arxiv.org/abs/2204.03513) · **M2M-SSR** : [arXiv 2310.18946](https://arxiv.org/abs/2310.18946)
- **UGSP** : [arXiv 2307.16555](https://arxiv.org/abs/2307.16555) · **ANVIL** : [arXiv 2603.26835](https://arxiv.org/abs/2603.26835)
- **Interpolation d'anime** : [AnimeInterp](https://github.com/lisiyao21/AnimeInterp) (Li et al., CVPR 2021) · [AnimeRun](https://lisiyao21.github.io/projects/AnimeRun) (NeurIPS 2022) · [TPS-Inbetween](https://arxiv.org/abs/2408.09131) · [ToonCrafter](https://arxiv.org/abs/2405.17933)
- **Grands mouvements et fantômes** : [SGM-VFI](https://arxiv.org/abs/2404.06913) · [BiM-VFI](https://arxiv.org/abs/2412.11365) · [InterpAny-Clearer](https://arxiv.org/abs/2311.08007) · [perte de cohérence de texture](https://arxiv.org/abs/2203.10291)
- **Cœurs tensoriels en WebGPU** : prise en charge des matrices de sous-groupe dans Dawn ([Vulkan](https://dawn.googlesource.com/dawn/+/refs/heads/chromium/7950/src/dawn/native/vulkan/PhysicalDeviceVk.cpp)) · [npm webgpu (dawn.node)](https://www.npmjs.com/package/webgpu)
