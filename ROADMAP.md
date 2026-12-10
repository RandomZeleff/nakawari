# Feuille de route

Modèle labo, local : on s'autorise tout (fonctions expérimentales, entraînements longs, architectures nouvelles).
Les gains annoncés sont des estimations à mesurer ; chaque piste « recherche » renvoie à sa source, vérifiée en ligne
le 10/12/2026.

Rappel des coûts (RTX 4060, 1920×1152, slim4) : paire ~347 ms (transformer GMFlow 240, dont attention ~160) ;
image ajoutée 53 ms (fusion 42, splatting 9) ; 6 à 7 images ajoutées par paire en anime.

## Priorités

1. **Mouvement léger** à la place de GMFlow (NeuFlow v2) : la paire est le deuxième poste et le plus gros bloc unique.
2. **Fusion sélective** : correction lourde seulement sur les zones difficiles (M2M-SSR, UGSP), le reste par mélange.
3. **Ghosting** : indexation par la distance + champ de mouvement bidirectionnel (InterpAny-Clearer, BiM-VFI).
4. **Cœurs tensoriels** : bloqués dans Chrome sur ce PC (voir A.1) ; à tester hors navigateur.

## A. Moteur, sans réentraîner

1. [ ] **Cœurs tensoriels.** `chromium-experimental-subgroup-matrix` n'est pas exposé ici (Chrome 158, `test/tensor-probe.html`) :
   Chrome n'a que le backend D3D12 (« Driver Vulkan API version : Not supported »), et Dawn n'active la fonction en
   D3D12 qu'avec un pilote de niveau « algèbre linéaire » ≥ 1.0. Côté Vulkan, Dawn l'active avec les matrices
   coopératives. Piste : banc hors navigateur avec dawn.node (npm `webgpu`, backend `vulkan`). Un noyau matmul-mma
   accordé montre ×7 de moyenne géométrique contre ONNX Runtime là où les unités matricielles existent.
2. [ ] **Noyaux fusionnés.** ANVIL (2026) mesure sur RIFE que les convolutions ne font que ~5 % des cycles : le reste
   est limité par la mémoire. PReLU, sommes résiduelles et redimensionnements à fondre dans les convolutions ;
   ConvTranspose → PixelShuffle.
3. [ ] **Attention façon FlashAttention** (softmax en ligne, tuiles, sous-groupes) : ~160 ms par paire. Aucun noyau
   WebGPU publié trouvé : à écrire.
4. [ ] **Lot de t.** M2M (CVPR 2022) estime le mouvement une fois par paire quel que soit le nombre d'images : on le fait
   déjà ; reste à passer les 6-7 images d'une paire dans la fusion en une passe.
5. [ ] **Tuiles fixes sautées.** UGSP (ACM MM 2023) : −30 à −52 % de FLOPs à PSNR égal, mais sans gain de temps GPU à
   cause de la convolution clairsemée. Chez nous : tuiles denses de 64 px + liste indirecte, pour un vrai gain.
6. [ ] **Paire adaptative** : affinage 1/4 sauté quand le mouvement 1/8 est petit ; un seul sens calculé.
7. [x] Cache par image entre paires enchaînées.

## B. Architecture

1. [ ] **Mouvement : NeuFlow v2** (2024) : >20 i/s en 512×384 sur Jetson Orin Nano, 10 à 70× plus rapide que l'état de
   l'art à précision proche (chiffres des auteurs). L'entraîner sur l'anime, appris de GMFlow et d'AnimeRun.
2. [ ] **Grands mouvements :**
   - SGM-VFI (CVPR 2024) : appariement global clairsemé qui corrige le mouvement local là où il se trompe.
   - AnimeInterp (CVPR 2021) : appariement par segments de couleur pour les aplats et les mouvements extrêmes.
   - Suite d'AnimeInterp (IPSJ 2025) : agrégation globale du mouvement (GMA) pour les occultations + perte de style.
3. [ ] **Champ de mouvement bidirectionnel (BiM-VFI, CVPR 2025)** : rapport des amplitudes et angle entre les deux
   mouvements, contre l'ambiguïté temps/position ; −26 % LPIPS selon les auteurs. Leur KDVCF (distillation avec des
   mouvements « professeur » calculés avec l'image du milieu) colle à notre façon d'entraîner.
4. [ ] **Fusion sélective (M2M-SSR, 2023)** : affinage seulement sur les zones difficiles, choisies par une carte
   d'erreur estimée.
5. [ ] Fusion qui prédit une correction du mélange, pas l'image entière ; largeurs rééquilibrées (moins en
   demi-taille) ; re-paramétrisation façon RepVGG.
6. [ ] int8 : utile seulement si les convolutions dominent (cf. ANVIL) ; en dernier.

## C. Entraînement

1. [ ] **Indexation par la distance** (InterpAny-Clearer, ECCV 2024) : une carte de distance remplace le t scalaire et
   lève l'ambiguïté de vitesse ; leur estimation itérative par référence traite la direction. DRBA utilise déjà une
   carte de rapport de distances : à relier.
2. [ ] **Perte de cohérence de texture** (Zhou et al., CVPR 2023) : patch apparié dans les images source (espace
   census) comme pseudo-cible, contre le moyennage flou.
3. [ ] **Mesure du trait** : distance de Chamfer pondérée (TPS-Inbetween, AAAI 2025) pour détecter les traits cassés,
   en plus de notre « écart ».
4. [ ] **Données :** AnimeRun (NeurIPS 2022) : mouvement exact, 30 clips, ~2 900 images, CC-BY-NC 4.0 (usage labo
   seulement) ; LinkTo-Anime (2025), plus grand. ATD-12K : 12 000 triplets d'anime.
5. [ ] t tirés comme en usage réel (24 → 60 i/s, dessins tenus 2 ou 3 images) ; mouvement à taille 720p.
6. [ ] Version propre : fusion réentraînée depuis zéro, sans les poids GMFSS, puis le mouvement.
7. [ ] Idée folle : ToonCrafter (SIGGRAPH Asia 2024) comme professeur hors ligne sur les mouvements extrêmes. Limites :
   512×320, 16 images, réussite non garantie.

## Historique

- Runs 1-3 (28/56/96) : de 20,50 à 20,68 dB, ghosting réduit par les épisodes de combat et `--focus`.
- Run 4 (20/40/64, élagué de slim3) : 7,8× moins de calcul que la fusion d'origine, −35 % par image ajoutée,
  sans perte visible.

## Sources

- Subgroup matrix : [Dawn, Vulkan](https://dawn.googlesource.com/dawn/+/refs/heads/chromium/7950/src/dawn/native/vulkan/PhysicalDeviceVk.cpp),
  [Dawn, D3D12](https://dawn.googlesource.com/dawn/+/59d283c4b5c568397b9c369be1f60d39304ea03a/src/dawn/native/d3d12/PhysicalDeviceD3D12.cpp),
  [GPU Goldmines (matmul-mma)](https://arxiv.org/pdf/2610.17321), [dawn.node / npm webgpu](https://www.npmjs.com/package/webgpu)
- [ANVIL](https://arxiv.org/abs/2603.26835) · [M2M](https://arxiv.org/abs/2204.03513) · [M2M-SSR](https://arxiv.org/abs/2310.18946) · [UGSP](https://arxiv.org/abs/2307.16555)
- [NeuFlow v2](https://arxiv.org/abs/2408.10161) · [SGM-VFI](https://arxiv.org/abs/2404.06913) · [BiM-VFI](https://arxiv.org/abs/2412.11365) · [AnimeInterp](https://github.com/lisiyao21/AnimeInterp) · [GMA + style (IPSJ 2025)](https://www.ipsj.or.jp/event/taikai/87/WEB/data/pdf/6S-03.html)
- [InterpAny-Clearer](https://arxiv.org/abs/2311.08007) · [Cohérence de texture](https://arxiv.org/abs/2203.10291) · [TPS-Inbetween](https://arxiv.org/abs/2408.09131)
- [AnimeRun](https://lisiyao21.github.io/projects/AnimeRun) · [ToonCrafter](https://arxiv.org/abs/2405.17933) · [DRBA](https://github.com/hyw-dev/DRBA)
