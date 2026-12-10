# Journal de labo

> Notes brutes du labo, au fil des essais (décembre 2026), avec chaque mesure. Pour la synthèse : [research.fr.md](research.fr.md) ;
> pour la suite : [ROADMAP.fr.md](../ROADMAP.fr.md). Les chemins `upscaler-extension/…` renvoient au dépôt de Kira, privé.

Modèle labo, local : on s'autorise tout (fonctions expérimentales, entraînements longs, architectures nouvelles).
Les gains annoncés sont des estimations à mesurer ; chaque piste « recherche » renvoie à sa source, vérifiée en ligne
le 10/12/2026.

Rappel des coûts (RTX 4060, 1920×1152, slim4) : paire ~347 ms (transformer GMFlow 240, dont attention ~160) ;
image ajoutée 53 ms (fusion 42, splatting 9) ; 6 à 7 images ajoutées par paire en anime.

## File de tests (dans l'ordre)

Toutes les idées retenues, à tester une par une ; chaque ligne renvoie au détail plus bas.

1. ~~**Attention sur cœurs tensoriels**~~ (A.1) : fait, attention −37 %, paire −12 % ; reste la version un passage (A.3).
1b. ~~**Moteur de rendu labo en Node + Vulkan**~~ : fait (`native/render.mjs`), rendus −24 à −28 % contre le Studio.
2. ~~**Mouvement léger NeuFlow v2**~~ (B.1) : porté en WebGPU, paire enchaînée 166 → 75 ms, rendus −24 à −38 % de plus. Reste : réapprendre MetricNet + fusion sur ses mouvements.
3. **Fusion sélective en tuiles denses** (A.5, B.4) : correction lourde seulement sur les zones difficiles.
4. **Lot de t + noyaux fusionnés** (A.2, A.4) : la fusion est limitée par la mémoire, pas par le calcul.
5. **Contre le ghosting** : indexation par la distance (C.1) puis champ bidirectionnel BiM-VFI (B.3).
6. **Convolution implicite sur cœurs tensoriels** (A.1) : tuile d'entrée en mémoire de groupe, pas de matrice dépliée.
7. **Grands mouvements** : SGM-VFI, segments AnimeInterp, GMA + perte de style (B.2).
8. **Entraînement** : cohérence de texture (C.2), Chamfer pondérée comme mesure du trait (C.3), données AnimeRun (C.4),
   t réalistes (C.5).
9. **Fusion qui prédit une correction**, largeurs rééquilibrées, RepVGG (B.5) ; puis version propre sans GMFSS (C.6).
10. **En dernier** : int8 (B.6), professeur génératif ToonCrafter (C.7).

## Nouvelle cible : vitesse hors temps réel (10/12)

Décision de l'utilisateur : ne plus viser le temps réel, mais une vitesse « absurde » hors ligne (aujourd'hui 1 min
d'anime = plusieurs minutes de calcul). Le hors-ligne autorise : analyse préalable de tout le passage, ordre de calcul
libre (lots), calcul différé, réutilisation entre images. Pistes issues des recherches du 10/12, par ordre proposé :

1. **Calcul par différence sur la chaîne d'amélioration** (Skip-Convolutions CVPR 2021 : ×3-4 ; DeltaCNN CVPR 2022 :
   jusqu'à ×7, caméra fixe ; MotionDeltaCNN pour la caméra mobile) : Anime4K tourne sur chaque image de sortie en 4K,
   alors que les images ajoutées ne changent que là où ça bouge. Tuiles inchangées recopiées de l'image précédente.
2. **Lots** : plusieurs t d'une paire, ou plusieurs paires, dans la même passe de fusion (réseau étroit, limité par la
   mémoire : un lot remplit mieux la carte). Sans perte.
3. **Définition de production** (getnative / descale : la plupart des anime sont faits entre 720p et 900p) : détecter
   la définition d'origine une fois par vidéo, interpoler à cette taille, agrandir après.
4. **int8 par DP4a** (`dot4I8Packed`, dans Chrome depuis la 123) : moitié moins de mémoire lue que f16, utile justement
   parce que la fusion est limitée par la mémoire ; demande un entraînement conscient de la quantification.
5. **Analyse en deux passes** : passe rapide à petite taille (coupes, dessins tenus, plans fixes, panoramiques), puis
   calcul dosé : pas de mouvement neuronal sur les paires presque identiques, panoramiques par simple transformation.
**Mesure du Studio complet, 10/12** (`upscaler-extension/tools/studio-run.mjs`, Chrome sans fenêtre, One Piece 1095 10 s
1080p, essai5 sélective, Anime4K rapide) : 4K60 44-51 s ; 1080p60 41,7 s ; 4K sans interpolation 2,1 s (240 images).
Nakawari ≈ 80 % du rendu, Anime4K + encodage 4K ≈ 9 s : **la piste 1 (Anime4K par différence) plafonne à ≈ 18 %**,
reléguée. Source réduite en 720p (lanczos) → 4K60 : **25,4 s, ×1,75 à ×2**, image très proche à l'œil sur des recadrages
4K (traits un peu plus fins) ; côte à côte `upscaler-extension/tools/.cache/studio-compare/op1095-4k-1080-vs-720-ralenti.mp4`
(verdict de l'utilisateur attendu). Ce n'est pas encore un vrai « descale » à la définition de production.

Écartés pour l'instant : cœurs tensoriels dans Chrome (subgroup matrix toujours expérimental), WebNN (essai d'origine,
GPU/NPU en préversion), plusieurs GPU (Chrome n'en utilise qu'un), vecteurs de mouvement du codec (CIAF, CDA-VSR :
WebCodecs ne les expose pas), modèles génératifs (bien plus lents).

## Vers le temps réel (10/12, abandonné au profit de la vitesse hors ligne)

Budget pour 1 s de sortie (One Piece, Node Vulkan, 1080p → 60) : 8,4 paires × 75 ms + 56 images ajoutées × 41 ms
(≈ 25 en sélectif) + ≈ 0,6 s d'attentes ≈ 3,5 s (≈ 2,6 s). Il faut ≈ 1 s. Leviers : (1) lourd par paire, léger par
image ; (2) mouvement repris de la paire précédente (warm start, 8 → 2-3 passes) ; (3) travail à la définition de
dessin (≈ 720p) puis Anime4K ; (4) décodage, encodage et relectures en parallèle.

**Pré-test du levier 1, correction partagée** (`tools/nakawari/shared.py`, essai5, sans réentraîner) : la fusion ne
tourne qu'aux ancrages (1/3 et 2/3) ; sa correction (fusion − mélange pleine taille) est ramenée sur les pixels des
deux sources (échantillonnée à p + ta·flux), annulée là où le pixel source est caché à ta (« vis »), puis pour chaque
t on déplace « source + correction » et on mélange. Coût par image ajoutée : deux splattings au lieu d'une fusion ;
fusion par paire : 2 au lieu de ≈ 6,6.

| Vérité à t = 0,5 | banc (63) | combats (64) |
|---|---|---|
| mélange seul | 20,654 | 13,333 |
| fusion à t (aujourd'hui) | 21,238 | 13,475 |
| correction d'un ancrage à 0,5, vis | **21,283** | **13,527** |
| correction venue de 1/3, vis | 20,879 | 13,451 |
| correction venue de 2/3, vis | 21,014 | 13,469 |

Accord moyen avec la fusion actuelle à t = 0,2…0,8 : mélange 26,2 dB, deux ancrages 30,5 dB (banc) ; 23,4 → 27,6
(combats). Sur extraits 1080p (t = 0,2 / 0,5 / 0,8) : One Piece 43,3 dB, JJK17 40,4, DS19 49,9 en moyenne (pires
images 13 à 23 dB, probablement des coupes : l'aperçu n'en détecte pas).

Lecture : le format lui-même ne coûte rien (ancrage au même t : +0,05 dB sur la fusion, la correction s'applique à des
sources pleine taille) ; ce qui coûte, c'est le voyage de la correction (−0,22 à −0,36 dB sur le banc pour 1/6 d'écart
en t, presque rien sur les combats). Sans réentraîner, on garde 40 à 60 % de l'avance de la fusion sur le banc, 80 à
95 % sur les combats. Suite : réentraîner la fusion pour qu'elle sorte directement une correction par source, jugée
sur plusieurs t à la fois (perte sur t tirés au hasard). Ralentis : `upscaler-extension/tools/.cache/studio-compare/
{onepiece,jjk17,ds19}-correction-partagee-ralenti.mp4` (gauche fusion à chaque t, droite deux fusions par paire).

**essai7, lancé le 10/12 vers 07:45** : `train.py --shared` (fusion à l'ancrage le plus proche de t, 1/3 ou 2/3,
correction portée à t comme dans `shared.py`, perte au t visé contre l'original et la vérité), depuis essai5, MetricNet
apprise, 10 000 pas, lr 5e-5, ≈ 1,6 pas/s (≈ 1 h 45 + validations). La note du banc y est la moyenne des deux ancrages
évalués à t = 0,5 (1/6 de voyage, le pire cas réel). Départ : banc 20,914 dB (essai5 en fusion à chaque t : 21,192 au
même banc), combats 13,434 (essai5 : 13,422). Test de 200 pas : 20,971 / 13,466. Suivi : `test/suivi.html?run=essai7`.
Mis en pause au pas 600 pour accélérer l'entraînement, relancé de zéro avec le code ci-dessous (≈ 1 h 10).
**Résultat (10 000 pas) : rien gagné sur le banc.** Banc 20,914 → 20,899 (plat dès le départ, 20,88-20,92), combats
13,434 → 13,477 (+0,04). La MetricNet dérive pour servir la correction partagée : la fusion d'origine mesurée avec
elle tombe de 21,119 à 20,980. Le réseau n'apprend donc pas à rendre sa correction « voyageuse » : la limite est le
transport lui-même (correction échantillonnée à p + ta·flux, erreurs de mouvement et d'occultation), pas la fusion.
Écart restant au pire voyage (1/6) : ≈ −0,3 dB face à essai5 en fusion à chaque t. Pistes : trois ancrages (voyage
max 1/8, 3 fusions par paire au lieu de ≈ 6,6), ou accepter la perte (ralentis non entraînés : accord 40-50 dB sur
extraits réels), ou passer au levier 2 (warm start du mouvement).
**Rejeté à l'œil par l'utilisateur (10/12)** : sur le gros plan de Demon Slayer 19 (zoom rapide), la correction
transportée se pose à côté et dessine des éclats et des traits fantômes sur tout le visage ; les moyennes en dB
(40-50) ne le montrent pas. Les zones où la correction compte sont justement celles où le mouvement est faux, donc la
combiner avec la fusion sélective n'aiderait pas. Levier 1 abandonné sous cette forme.

**Levier 2 borné avant d'être construit (10/12)** : `neuflow_eval.py --variants sintel:8,…` (la première variante sert
maintenant de référence), essai5. Ce que coûte le simple fait de faire moins de passes à 1/8 :

| Passes | Mouvement PyTorch (paire, 2 sens) | Banc essai5 | Combats essai5 |
|---|---|---|---|
| 8 | 49,3 ms | 21,196 | 13,421 |
| 6 | 44,0 | 21,145 | 13,416 |
| 4 | 40,5 | 21,079 | 13,421 |
| 3 | 38,4 | 21,013 | 13,420 |
| 2 | 35,9 | 20,894 | 13,419 |

La reprise du mouvement servirait à retrouver ces dB à 2-3 passes. Plafond du gain : dans le moteur, les 8 passes à 1/8
coûtent ≈ 22,5 ms par paire, soit ≈ 17 ms gagnables × 8,4 paires/s ≈ 0,14 s par seconde de sortie sur ≈ 2,6 s, **≈ 5 %**.
Mon estimation de départ (paire 75 → 40 ms) supposait que le mouvement faisait l'essentiel de la paire : faux, il n'en
fait que ≈ 34 ms. Pas construit : trop peu pour le risque (mouvement saccadé de l'anime, coupes). Restent les leviers 4
(attentes ≈ 0,6 s par seconde, sans perte) et 3 (définition de travail ≈ 720p, ×2 environ, à juger à l'œil).

**Levier 4 mesuré (10/12)** : `render.mjs` sur One Piece 1095 (10 s, 1080p → 60, essai5, Vulkan + matrices), occupation du
GPU relevée toutes les 200 ms. Fusion partout 42,1 s (premier lancement 74,8 s : compilation des noyaux), fusion
sélective 0,12 **31,6 s** ; GPU occupé 94-96 % du temps dans les deux cas. Depuis que les coupes sont décidées sur le GPU,
les attentes ont presque disparu : plafond du levier 4 ≈ 5 %, pas prioritaire. Temps réel : il manque encore ×3,2, et
la fusion fait l'essentiel du calcul.

**Entraînement accéléré, 10/12** (mêmes scores au pas 0, 200 et 400, à l'arrondi près) : 1,65 → **2,78 pas/s (×1,68)** en
`--shared`, carte libre.
- Mouvement et caractéristiques calculés une fois par pas (ils ne dépendent pas de t), maître sauté à l'ancrage,
  réseaux en `channels_last` : 1,65 → 2,21.
- Dérivée du splatting par `grid_sample` (mêmes poids bilinéaires, exacte à 1,8e-5) au lieu du `gather` d'`index_add_` :
  2,21 → 2,78.
- `torch.compile` (`--compile`, triton-windows 3.7.1 installé dans le venv DRBA) : aucun gain (2,79), laissé en option.
  cupy non installé (demande la boîte à outils CUDA).
- Profil (`PROFILE=1`, avant la dérivée `grid_sample`) : maître au t visé 30 % du pas, entrées à l'ancrage 15 %, splatting
  ≈ 15 %, mouvement 11 %. Levier suivant : le maître (calculé moins souvent ou stocké), mais il change la recette.

## A. Moteur, sans réentraîner

1. [~] **Cœurs tensoriels.** Pas dans Chrome sur ce PC (Chrome 158, `test/tensor-probe.html`) : Chrome n'y a que
   D3D12 (« Driver Vulkan API version : Not supported »), et Dawn n'y active la fonction qu'avec un pilote de niveau
   « algèbre linéaire » ≥ 1.0. **Disponibles hors navigateur** avec dawn.node (npm `webgpu` 0.6.2, backend Vulkan,
   `native/`) : 12 configurations, dont f16 16×16×16 (cumul f16 ou f32) et int8 16×16×32 ; sous-groupes de 32.
   Mesure du 10/12 (`native/gemm.mjs`, noyau simple sans mémoire de groupe, cumul f32, même erreur que le noyau
   classique) :

   | Forme | Matrices | Classique | Gain |
   |---|---|---|---|
   | Carré 4096 | 7,1 TMAC/s | 2,3 TMAC/s | ×3,1 |
   | Conv 28→32, 960×576 (matrice dépliée) | 2,4 | 1,2 | ×2,1 |
   | Conv 128→32, 960×576 (dépliée) | 1,2 | 1,1 | ×1,1 |
   | Conv 64→64, 480×288 (dépliée) | 2,8 | 2,2 | ×1,3 |

   Lecture : gros gain quand le calcul domine (attention, produits carrés), faible sur nos convolutions étroites
   limitées par la mémoire, surtout avec une matrice dépliée (nos vraies convolutions font la tête 1 en 5,8 ms, pas
   16,6). Suites : attention sur matrices ; convolution implicite (tuile d'entrée partagée en mémoire de groupe) ;
   noyau carré avec mémoire de groupe pour trouver le plafond (la 4060 est loin des 7 TMAC/s). Contrainte : hors
   Chrome, donc un moteur de rendu labo en Node (décodage et encodage par ffmpeg), pas le Studio du site.
   Un noyau matmul-mma accordé montre ×7 de moyenne géométrique contre ONNX Runtime là où les unités existent.

   **Attention sur matrices, faite le 10/12** (`attnMatWGSL` dans `engine/nakawari-ops.js`, choisie seule quand le
   GPU expose la fonction ; `native/check.mjs` fait tourner tout le moteur sous dawn.node). Deux passages sur les
   clés (maxima et sommes, puis valeurs pondérées), Q·Kᵀ et P·V en tuiles 16×16×16. Exactitude : sortie à 1,6e-4
   d'écart moyen du noyau classique (max 0,018), même écart à PyTorch. Slim4, 1920×1152, Vulkan :

   | | Classique | Matrices |
   |---|---|---|
   | Attention par paire | 80 ms | 48-52 ms (−37 %) |
   | Paire complète | 231-238 ms | 204-210 ms (−12 %) |
   | Image ajoutée | 42-44 ms | 42-43 ms |

   **Trouvaille au passage : Vulkan seul est déjà bien plus rapide que D3D12** avec les mêmes noyaux classiques
   (paire 350 → 235 ms, image ajoutée 52 → 43 ms ; D3D12 sous dawn.node ≈ Chrome). Le moteur labo en Node vaut donc
   le coup même sans cœurs tensoriels. Restent : un seul passage façon FlashAttention 2 (remise à l'échelle des
   sorties via la mémoire de groupe), blocs de clés plus longs, l'attention globale 80×48 (valeurs en f32, non
   couverte). Note : dawn.node quitte sans message si on recrée un deuxième réseau dans le même processus.

   **Moteur de rendu labo, fait le 10/12** (`native/render.mjs`) : ffmpeg décode, même pilotage que le Studio
   (dessins tenus, coupes, paires enchaînées : 84 paires dont 81 enchaînées sur One Piece, comme Chrome), ffmpeg
   encode en HEVC NVENC avec le son. Sortie à la taille source (pas d'Anime4K). Même image que le Studio : 37,8 dB
   en moyenne (l'écart restant = passe Anime4K du Studio et codecs). 10 s, 1080p → 60 i/s, RTX 4060 :

   | Extrait | Studio Chrome (1080p) | Node D3D12 | Node Vulkan | Node Vulkan + matrices |
   |---|---|---|---|---|
   | One Piece 1095 | 61,6 s | 63,9 s | 51,8 s | **45,9 s (−25 %)** |
   | Demon Slayer 19, 12:00-12:10 | 48,9 s | | | **37,2 s (−24 %)** |
   | JJK S2E17, 12:00-12:10 | 72,9 s | | | **52,5 s (−28 %)** |

   Piège trouvé : dawn.node rend les lectures GPU plus tard que Chrome ; sans attente, les tests de dessin tenu
   s'accumulaient, le suivi repartait de zéro tous les 8 dessins et seules 133 images sur 557 étaient calculées.
   On attend donc dès 3 tests en suspens. Reste ~15 % d'attentes (GPU seul ≈ 39 s sur One Piece) : décision de
   coupe et tests lus sans bloquer, décodage/encodage en parallèle.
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


**NeuFlow v2 à la place de GMFlow, essai du 10/12** (`tools/nakawari/neuflow_eval.py`, `neuflow_glue.py`, `preview.py
--neuflow`). Dépôt officiel [neufieldrobotics/NeuFlow_v2](https://github.com/neufieldrobotics/NeuFlow_v2) (code
Apache-2.0, poids sans licence explicite) cloné dans `nakawari-deps/`. Branché tel quel, sans rien réentraîner
(MetricNet, FeatureNet et fusion appris sur GMFlow), mouvement calculé comme GMFSS à demi-taille, les deux sens en
un lot de 2. RTX 4060, PyTorch f16 :

| Mouvement | Temps d'une paire (1920×1152) | Banc 63 triplets, fusion d'origine / slim4 | Combats, origine / slim4 |
|---|---|---|---|
| GMFlow | 567,6 ms | 20,663 / 20,658 dB | 13,290 / 13,355 dB |
| NeuFlow mixed, 8 passes | 48,2 ms | 20,765 / 20,791 dB | 13,386 / 13,445 dB |
| **NeuFlow sintel, 8 passes** | **48,1 ms** | **21,119 / 21,145 dB** | 13,353 / 13,416 dB |
| NeuFlow things, 8 passes | 48,0 ms | 21,073 / 21,094 dB | 13,360 / 13,418 dB |
| NeuFlow mixed, 4 passes | 40,4 ms | 20,659 / 20,712 dB | 13,375 / 13,436 dB |

Mieux partout (+0,46 dB sur le banc avec les poids sintel) et 12× plus rapide. Ralentis à l'œil (slim4, GMFlow à
gauche, NeuFlow sintel à droite) : `tools/.cache/studio-compare/neuflow-{onepiece,demonslayer}-ralenti.mp4`.
Portage WebGPU : tout existe déjà dans le moteur ou presque (convolutions, attention 1/16 à 2 couches, corrélation
globale = attention avec les coordonnées comme valeurs, corrélation locale rayon 4 calculée à la volée par
échantillonnage bilinéaire de f1, agrandissement convexe ×8). Ensuite : réapprendre MetricNet + fusion sur ses
mouvements.

**Portage WebGPU, fait le 10/12** (`export.py --neuflow <dépôt>:sintel`, poids dans `tools/.cache/nakawari-neuflow` avec la
fusion slim4 ; `#neuflows` dans `engine/nakawari.js`). Nouveaux noyaux : corrélation locale (10 × 10 produits aux
points entiers puis interpolation, exact car linéaire), sortie de raffinement, agrandissement convexe ×8, ×2 au plus
proche, vues sur des plans. Encodeur par image (gardé d'une paire à l'autre), transformeur 1/16 et contexte par paire.
Exactitude contre PyTorch (512×384) : mouvement 1,2e-2 / 3,5e-2, image finale 1,1e-3 (GMFlow porté : 2,8e-2 / 1,7e-3).
La convolution 8×8 pas 8 demande 34 Ko de mémoire de groupe : les outils Node demandent le maximum de la carte (48 Ko) ;
dans Chrome il faudra le demander aussi (ou la passer en dépliage ×8 + 1×1).

| 1920×1152, Vulkan + matrices | GMFlow (slim4) | NeuFlow (mouvement 640×384) | NeuFlow (960×576) |
|---|---|---|---|
| Paire complète | 194 ms | **103 ms** | 132 ms |
| Paire enchaînée | 166 ms | **75 ms** | 102 ms |
| Mouvement seul (liste « paire ») | 121 ms | 34 ms (1/16 : 8, 1/8 : 22,5, ×8 : 3,9) | 55 ms |

Rendus 10 s, 1080p → 60 i/s (`native/render.mjs --dir nakawari-neuflow`) :

| Extrait | Studio Chrome | Node GMFlow | **Node NeuFlow** |
|---|---|---|---|
| One Piece 1095 | 61,6 s | 45,9 s | **34,9 s (−43 %)** |
| Demon Slayer 19 | 48,9 s | 37,2 s | **29,5 s (−40 %)** |
| JJK S2E17 | 72,9 s | 52,5 s | **32,7 s (−55 %)** |

Comparaisons à l'œil : `tools/.cache/studio-compare/{jjk17,ds19}-gmflow-neuflow-ralenti.mp4` (côte à côte, demi-vitesse).
Suites : essayer 4-6 passes, mouvement 960×576 si la qualité le justifie.

**Où passe le temps maintenant** (One Piece, 34,9 s) : images ajoutées ≈ 23 s (557 × 41 ms, fusion 32 ms), paires ≈ 6 s,
attentes + décodage/encodage ≈ 6 s. Le mouvement ne pèse plus que ≈ 11 % : le levier suivant est la fusion.
- Corrélation : 1,9 ms sur 34 (profil, étape « corrélation ») : rien à gagner. Le 1/8 coûte par ses 16 raffinements de
  8 petites convolutions sur 80×48 (grille trop petite pour remplir la carte). Piste notée, pas faite : passer les deux sens
  dans le même lancement (dimension z du noyau), ≈ 4 % du rendu au mieux.
- Coupes décidées sur le GPU dans `native/render.mjs` (fait le 10/12) : la paire est toujours calculée, une passe recopie
  l'image source si c'est une coupe, le décompte est relu sans attendre. Plus aucune relecture bloquante par paire ;
  sortie identique (601 images, pire écart 48 dB = bruit d'encodage). Gain à chronométrer quand la carte sera libre.

**Fusion sélective, mesure préalable du 10/12** (`tools/nakawari/selective.py`, fusion slim4 + NeuFlow, tuiles de 64 px à
1920 de large). Repli = mélange des deux images déplacées en pleine taille (splatting softmax des images source, trous
comblés par RIFE). Indice = désaccord entre les deux images déplacées (lissé 8 px) ou trou, max par tuile, + une tuile
de marge. Coupure franche entre tuiles (coutures non traitées).

| | fusion partout | seuil 0,12 | seuil 0,18 |
|---|---|---|---|
| Banc : tuiles fusionnées / dB | 100 % / 21,145 | 68 % / **21,180** | 63 % / **21,189** |
| Combats 384² (pires) | 100 % / 13,416 | 94 % / 13,410 | 92 % / 13,411 |
| One Piece 1095 (68 paires, moyenne / médiane) | | 38 % / 21 % | 28 % / 10 % |
| Demon Slayer 19 (27 paires) | | 9 % / 0 % | 7 % / 0 % |
| JJK S2E17 (168 paires) | | 53 % / 52 % | 46 % / 46 % |

Surprise : le mélange pleine taille bat la fusion sur les tuiles faciles (la fusion part d'images à demi-taille) :
la composition gagne +0,04 dB sur le banc au lieu d'en perdre. Mélange seul partout : 20,72 dB (−0,42). Oracle (tuiles
où le mélange s'écarte le plus de la fusion) : 30 % fusionnées → −0,06 dB, 50 % → −0,01 dB.
Estimation (fusion ∝ part de tuiles × 1,2 de surcoût, + mélange pleine taille ≈ 2 ms) : image ajoutée 41 → ≈ 25 ms
(One Piece), ≈ 29 ms (JJK), ≈ 14 ms (Demon Slayer), soit un rendu ≈ 1,4 à 2× plus rapide, sans réentraîner.
Ralentis 1080p (`selective.py --preview <dossier> --clips …`, 12 i/s, image dessinée / ajoutée en alternance) :
`{op1095-1080-test,demon-slayer,jujutsu-kaisen}-fusion-selective-ralenti.mp4` (gauche fusion partout, droite sélective)
et `*-tuiles-fusionnees-ralenti.mp4` (rouge = fusionné), dans upscaler-extension/tools/.cache/studio-compare.
Tuiles fusionnées : One Piece 41 %, Demon Slayer 11 %, JJK 53 %. À mon œil : pas de couture visible, côté sélectif un
peu plus net (traits fins non adoucis) ; zones sombres en mouvement souvent laissées au mélange (écarts faibles en
valeur absolue) : à surveiller. Utilisateur : aucun défaut vu, mais extraits peu animés. Test ajouté sur One Piece 1112 (jamais vu à
l'entraînement), haki des rois à 11:05 et 14:45 (`onepiece-{665,885}-*-ralenti.mp4`) : 65 et 71 % de tuiles fusionnées,
la règle garde la fusion sur les éclairs et les débris ; aucune différence visible à mon œil côte à côte.
Défaut signalé par l'utilisateur à 15 s du ralenti 665 (image toute floue, identique des deux côtés) : saut de cadrage
gros plan → plan large entre deux images dessinées. L'aperçu PyTorch n'a pas de détection de coupe ; le vrai moteur
(`render.mjs`, 56 coupes sur ces 10 s) traite ce saut comme une coupe et passe proprement. Rien à voir avec la fusion
sélective.
Reste ensuite : noyaux (convolutions qui sautent les tuiles
inactives, zone active élargie selon le champ récepteur, plutôt que des tuiles empaquetées avec marges).

**Fusion sélective dans le moteur, faite le 10/12** (option `select` de `Gmfss` / `GmfssSynth`, `render.mjs --select 0.12`).
- Choix fait d'après une simulation PyTorch du calcul creux (`selective.py --sparse`) : tuiles choisies SANS marge,
  fusion calculée sur les choisies + 1 tuile autour (zéros au-delà). Banc : 21,197 dB pour 68 % de calcul
  (fusion partout 21,145 ; avec marge de sélection 21,172 pour 80 %). Sans tuile de calcul autour : 21,117.
- Moteur : splatting des images source en pleine taille (mouvement et métrique agrandis ×2, poids total en .w),
  score par tuile de 64 px (`tileScore`), tuiles choisies + zone (`tileMask`), convolutions et convolutions transposées
  de la fusion qui testent la zone par groupe (`workgroupUniformLoad`) et n'écrivent que des zéros hors zone,
  composition finale (`compose`). En paire enchaînée, img0 reçoit l'ancienne img1 (la fusion sélective la relit).
- Exactitude (`check.mjs --select <seuil>`, références `selective_ref.py`) : seuil −1 (tout fusionné) 1,1e-3,
  seuil 100 (mélange seul) 1,9e-3, seuil 0,12 9,0e-4 ; tuiles choisies identiques à PyTorch (23 / 48).
- Rendus 10 s (carte partagée avec l'entraînement, temps gonflés, rapport indicatif) : One Piece 89,1 → 64,6 s (−27 %),
  JJK 90,2 → 74,0 s (−18 %). Écart à la fusion partout : 48,6 dB en moyenne, pire image 43,8 dB (côté sélectif plus
  net). À refaire carte libre, et à juger à l'œil dans le moteur.

**essai5 arrêté au pas 14 000, le 10/12** : plateau depuis ~4 000 pas, le point 14 000 était le meilleur sur les quatre
mesures (banc 21,192, écart banc 20,12, combats 13,422, écart combats 22,31). Exporté dans `tools/.cache/nakawari-essai5`
(MetricNet réapprise comprise), exact dans le moteur (out 9,7e-4 ; sélectif 6,8e-4, 26 / 48 tuiles comme PyTorch).
En fusion sélective (`selective.py --sparse`, réglage du moteur : sélection sans marge, calcul +1 tuile) :

| | banc, fusion partout | banc, sélective | combats, sélective | mélange seul (banc) |
|---|---|---|---|---|
| essai4 | 21,145 | 21,197 | 13,412 | 20,721 |
| essai5 | 21,187 | 21,220 | 13,415 | 20,654 |

essai5 gagne un peu partout et devient la base. Mais sa MetricNet, apprise pour la fusion seule, dégrade le mélange
(−0,07 dB), qui produit pourtant plus de la moitié de l'image en fusion sélective.

**essai6, lancé le 10/12 : apprendre ce que le moteur affiche** (`train.py --select 0.12`). L'image jugée par la perte est
la composition du moteur (fusion sur les tuiles choisies, mélange pleine taille ailleurs, RIFE dans les trous). La fusion
n'apprend plus que là où elle sert ; la MetricNet reçoit l'erreur du mélange. Depuis essai5, 10 000 pas, lr 5e-5.
Le journal donne en plus la part de tuiles fusionnées ; « bench student » y est la note de la composition.
Résultat (10 000 pas) : banc 21,229 → 21,211, combats 13,413 → 13,410, écarts à l'original 20,43 → 20,12 et
22,37 → 22,22. Aucun gain en dB, plateau dès le départ comme essai5 : **essai5 reste la base**. Sur les combats, la
fusion n'apporte que ~0,1 dB au simple mélange (13,30 → 13,42) : la limite est le mouvement (NeuFlow, appris sur
Sintel / FlyingThings), pas la fusion. Prochain levier : affiner NeuFlow sur de l'anime, avec de nouveaux épisodes
d'action (entraînement + banc de combats plus large que 2 épisodes).

**Dans le Studio local, 10/12** (extension : `test/nakawari*.js`, copies de `engine/`, `test/studio.js` charge
`nakawari-essai5`, fusion sélective 0,12 par défaut, `?select=off`, `?nakawari=<dossier>`).
- Chrome limite la mémoire de groupe (16 Ko par défaut, 32 Ko au plus) : les grands noyaux de NeuFlow (patchs 6×6 à
  8×8) passent par une variante qui charge une rangée du noyau à la fois (`convWGSL rows`), exacte
  (`check.mjs --rows 1` : mêmes écarts à PyTorch).
- Banc du Studio dans Chrome (63 triplets, chaîne réelle du navigateur) : slim3 20,51 dB, essai5 21,03, essai5
  sélective 21,08.
- Studio complet (Anime4K rapide, 1080p → 4K 60 i/s, One Piece 1095, 10 s) : slim3 81,5 s, essai5 47,7 s,
  **essai5 sélective 41,8 s** (×1,95). Haki de One Piece 1112 (11:05) : 48,7 s. Verdict à l'œil attendu.
- Le site (`site/app`) n'est pas touché : `tools/studio-site.js` copie déjà les nouveaux fichiers, mais les poids
  publiés restent ceux de slim3 tant que l'utilisateur n'a pas décidé.

**Noms, 10/12** : le code ne s'appelle plus GMFSS. `engine/nakawari.js` (classes `Nakawari`, `NakawariSynth`),
`engine/nakawari-ops.js` (`NakawariGraph`), `native/check.mjs`, `test/nakawari.html`, `test/suivi.html`, globales
`NAKAWARI_TENSOR` / `NAKAWARI_TUNE`, poids par défaut `tools/.cache/nakawari-neuflow`. Dossiers du cache renommés le 10/12
(`gmfss-train` → `nakawari-train`, slim3 rangé dans `nakawari-train/anciens-exports/`, export du maître
`gmfss` → `gmfss-origine`) ; dans l'extension, plus aucun « gmfss » pour notre modèle (`?nakawari=`, `site/app/nakawari/`).
« GMFSS d'origine » reste le nom du modèle de départ (maître de la distillation, repère des mesures).

**essai5, lancé le 10/12** : `train.py --neuflow <NeuFlow_v2>:sintel:8 --metric --init essai4/last.pt`, 20 000 pas,
MetricNet apprise avec la fusion (le maître reste la fusion d'origine, sans gradient), mouvements NeuFlow. Départ :
banc 21,149 dB (fusion d'origine sur NeuFlow 21,126), combats 13,416 dB. Suivi : `test/suivi.html?run=essai5`
(repère « fusion d'origine, même mouvement » lu dans le journal). Export : `export.py --fusion essai5/last.pt` reprend
la MetricNet apprise (clé `metric`). Ensuite : fusion sélective (B.5, M2M-SSR / UGSP), réentraînement court.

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
  [GPU Goldmines (matmul-mma)](https://arxiv.org/pdf/2610.17321), [dawn.node / npm webgpu](https://www.npmjs.com/package/webgpu), [tests subgroup matrix de Dawn](https://dawn.googlesource.com/dawn/+/refs/heads/main/src/dawn/tests/end2end/SubgroupMatrixTests.cpp)
- [ANVIL](https://arxiv.org/abs/2603.26835) · [M2M](https://arxiv.org/abs/2204.03513) · [M2M-SSR](https://arxiv.org/abs/2310.18946) · [UGSP](https://arxiv.org/abs/2307.16555)
- [NeuFlow v2](https://arxiv.org/abs/2408.10161) · [SGM-VFI](https://arxiv.org/abs/2404.06913) · [BiM-VFI](https://arxiv.org/abs/2412.11365) · [AnimeInterp](https://github.com/lisiyao21/AnimeInterp) · [GMA + style (IPSJ 2025)](https://www.ipsj.or.jp/event/taikai/87/WEB/data/pdf/6S-03.html)
- [InterpAny-Clearer](https://arxiv.org/abs/2311.08007) · [Cohérence de texture](https://arxiv.org/abs/2203.10291) · [TPS-Inbetween](https://arxiv.org/abs/2408.09131)
- [AnimeRun](https://lisiyao21.github.io/projects/AnimeRun) · [ToonCrafter](https://arxiv.org/abs/2405.17933) · [DRBA](https://github.com/hyw-dev/DRBA)

**Studio : définition de travail 720p par défaut (10/12)** — option « Calcul » retirée, 720p imposé (`?work=` pour le banc).
Décomposition (op1095 10 s → 4K60, 720p de travail, `studio-run.mjs` + `?prof=1` / `?prof=stages`) : 84 paires seulement
(dessins tenus) pour 565 images inventées. Paires 7,0 s (dont mouvement ≈ 2 s), synthèse 14,1 s, Anime4K des images
inventées 4,0 s. Par image inventée : **fusion 12,6 ms (63 passes)**, splatting 3,3 ms, sélection 1,8 ms, RIFE lite 2,7 ms.
Le mouvement n'est plus le goulot : le réduire encore (`?flow=61440`) ne gagne que ≈ 2 s.

| travail | durée | écart à la définition source (moy / pire image) |
|---|---|---|
| source 1080p | 44,7 s | référence |
| 720p | 25,9 s | 41,1 / 31,8 dB |
| 720p + mouvement 320×192 | 23,7 s | 40,1 / 30,2 dB |
| 640p | 22,5 s | 39,3 / 30,5 dB |
| 540p (remplissage à 640) | 20,4 s | 37,1 / 29,7 dB |

Descendre sous 720p rapporte peu (−13 à −21 %) pour une perte nette : la suite est de rendre **la fusion** moins
chère (fusion à demi-taille puis agrandissement, à la RIFE, ou réseau plus étroit), donc un réentraînement.

**Application locale : banc Rust + TensorRT for RTX (10/12)** — `app/kira-bench` (crate `ort` 2.0.0-rc.15, ONNX Runtime
1.32 chargé à l'exécution, greffon `onnxruntime-ep-nv-tensorrt-rtx-cu12` 0.5.1 dans `.venv-trt`, ≈ 105 Mo, TensorRT-RTX 1.8
et CUDA 12 inclus). Fusion seule (SlimGridNet 20/40/64, poids aléatoires : même temps), exportée par
`tools/nakawari/fusion_onnx.py`, données sur la carte (liaison d'E/S), RTX 4060 :

| fusion, demi-précision | 1280×768 (travail 720p) | 1920×1152 |
|---|---|---|
| WebGPU Chrome, image entière (`select=off`) | 22,0 ms | — |
| WebGPU Chrome, fusion sélective 0,12 | 12,6 ms | — |
| PyTorch cuDNN | 16,0 ms | 48,2 ms |
| **Rust + TensorRT for RTX** | **8,8 ms** | 21,9 ms |

×2,5 sur l'image entière, ×1,4 seulement contre notre fusion sélective (TensorRT calcule toute l'image). Compilation à
l'ouverture ≈ 2 s. Pleine précision : 23,5 ms (TensorRT-RTX suit les types du modèle : exporter en f16). Projection pour le
rendu complet (non mesurée) : fusion seule remplacée ≈ −10 % ; tout le moteur natif (Vulkan −25 % déjà mesuré + fusion
TensorRT) ≈ −35 à −40 %. Pistes : tout le graphe de synthèse en ONNX (splatting = opérateur à écrire), FP8/INT8
(cœurs Ada), fusion par tuiles choisies en lot.

**Rejeu natif d'un rendu complet (10/12)** — `app/kira-bench/src/bin/replay.rs` rejoue la suite exacte de calculs d'un
rendu du Studio (journal `?trace=1`, `TRACE=` de `studio-run.mjs`) : One Piece 1095 10 s, travail 720p, 84 paires,
553 images calculées. Graphes ONNX de `tools/nakawari/native_graph.py` (pair, rife, fuse ; essai5) sur TensorRT for RTX,
splatting par noyau CUDA compilé à l'exécution (NVRTC de PyTorch, sans en-têtes) : TensorRT for RTX n'a pas
l'addition par dispersion (ScatterElements/ScatterND add refusés), et le splatting ONNX sur CUDA générique coûte 53 ms.
ONNX Runtime 1.32 pour l'app (`tools/.cache/trt/ort132`), 1.26 GPU dans `.venv-trt` pour les essais Python.

| interpolation seule | Chrome (WebGPU) | natif (Rust + TensorRT + CUDA) |
|---|---|---|
| par paire | 83 ms | **22,5 ms** |
| par image calculée | ≈ 25 ms | 20,0 ms (RIFE 4,35 · splatting 7,67 · fusion 8,02) |
| total (84 paires, 553 images) | ≈ 21 s | **13,0 s (×1,6)** |

Image conforme (synthèse contre PyTorch : 68 dB ; image rejouée propre à l'œil). Le natif est désavantagé ici : RIFE
4.26 lourd au lieu du lite du Studio, fusion sur toute l'image, noyau de splatting naïf (7,7 ms contre 3,3 en WebGPU,
une boucle d'atomiques par canal). Avec un splatting à ≈ 2,5 ms et RIFE lite : ≈ 9-10 s (×2,1 à ×2,3). Anime4K et
l'encodage ne sont pas portés (≈ 4-5 s dans Chrome pour ce rendu 4K ; NVENC en natif).
