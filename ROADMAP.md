# Feuille de route

Modèle labo, local : on s'autorise tout (fonctions expérimentales de Chrome, entraînements longs, architectures
nouvelles). Les gains annoncés sont des estimations à mesurer. Références citées de mémoire : à vérifier avant usage.

## Priorités

1. Cœurs tensoriels via `chromium-experimental-subgroup-matrix` : nos convolutions tournent à ~3 TMAC/s.
2. Toutes les images ajoutées d'une paire en un lot ; fusion sautée sur les tuiles immobiles.
3. Entraînement par indexation de la distance contre le ghosting des mouvements rapides.

## A. Moteur, sans réentraîner

- [ ] Cœurs tensoriels (subgroup matrix) pour les convolutions et l'attention.
- [ ] Attention façon FlashAttention : softmax en ligne, tuiles en mémoire de groupe, sous-groupes (~160 ms par paire).
- [ ] Lot de t : les 6-7 images ajoutées d'une paire en une passe (poids lus une fois, plus d'attente GPU par image).
- [ ] Fusion de noyaux : PReLU et sommes résiduelles dans la convolution ; ConvTranspose remplacée par PixelShuffle.
- [ ] Fusion clairsemée : tuiles où les deux images déplacées concordent et où rien ne bouge → mélange direct.
- [ ] Paire adaptative : affinage 1/4 sauté si le mouvement 1/8 est petit ; un seul sens calculé, l'autre déduit.
- [x] Cache par image entre paires enchaînées (encodeur GMFlow + caractéristiques).

## B. Architecture

- [ ] Fusion qui prédit une correction du mélange des images déplacées, pas l'image entière.
- [ ] Largeurs rééquilibrées : moins en demi-taille (le plus cher), plus aux niveaux réduits (ex. 12/48/96).
- [ ] Re-paramétrisation façon RepVGG (branches à l'entraînement, une convolution à l'inférence).
- [ ] Mouvement léger entraîné pour l'anime, à la place de GMFlow (pistes : NeuFlow v2, SEA-RAFT), appris de GMFlow et
      d'AnimeRun.
- [ ] Grands mouvements : appariement par segments de couleur (AnimeInterp, CVPR 2021), appariement global clairsemé
      (SGM-VFI, CVPR 2024).
- [ ] int8 : entraînement avec quantification simulée, `dot4I8Packed` en WGSL.

## C. Entraînement

- [ ] Indexation par la distance (« Clearer Frames, Anytime », ECCV 2024) contre l'ambiguïté de vitesse.
- [ ] Perte de cohérence de texture (Zhou et al., CVPR 2023) : moins de moyennage flou.
- [ ] Pertes qui respectent le trait : LPIPS + contours pondérés par le line art ; « écart » comme validation.
- [ ] Données : ATD-12K, AnimeRun (licences à vérifier) ; grands mouvements synthétiques (recadrages glissants, calques).
- [ ] t tirés comme en usage réel : 24 → 60 i/s avec dessins tenus 2 ou 3 images ; mouvement à taille 720p.
- [ ] Version propre : fusion réentraînée depuis zéro, sans les poids GMFSS, puis le mouvement.
- [ ] Idée folle : un modèle génératif d'intervalles (ToonCrafter) comme professeur hors ligne sur les mouvements
      extrêmes.

## Historique

- Runs 1-3 (28/56/96) : de 20,50 à 20,68 dB, ghosting réduit par les épisodes de combat et `--focus`.
- Run 4 (20/40/64, élagué de slim3) : 7,8× moins de calcul que la fusion d'origine, −35 % par image ajoutée,
  sans perte visible.
