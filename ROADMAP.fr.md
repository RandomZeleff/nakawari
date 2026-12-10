# Feuille de route

[English](ROADMAP.md) · **Français**

L'objectif actuel est la **vitesse hors ligne** : une minute d'anime en 60 i/s doit demander quelques secondes de
calcul, sans perte visible. Le temps réel a été exploré puis mis de côté (encore 3,2× trop lent). Côté qualité, on
s'attaque à ce que les moyennes ne voient pas : fantômes et traits déchirés sur les mouvements rapides.

Où part le temps aujourd'hui (travail en 720p, par image ajoutée) : fusion 12,6 ms, splatting 3,3 ms, choix des
tuiles 1,8 ms, guide RIFE lite 2,7 ms. Le mouvement n'est plus le goulot : **c'est la fusion**.

## Vitesse

- [ ] **Une fusion moins chère** : à demi-taille puis agrandie (comme RIFE), ou encore plus étroite. Demande un
      réentraînement.
- [ ] **Toutes les images d'une paire dans une seule passe de fusion** : le réseau est étroit et limité par la
      mémoire, un lot remplit mieux la carte. Sans perte.
- [ ] **Noyaux fusionnés** : fondre PReLU, sommes résiduelles et redimensionnements dans les convolutions
      ([ANVIL](https://arxiv.org/abs/2603.26835) : les convolutions ne font que ~5 % des cycles de RIFE).
- [ ] **int8 par DP4a** (`dot4I8Packed`, dans Chrome depuis la 123) : moitié moins de mémoire lue qu'en f16 ;
      demande un entraînement conscient de la quantification.
- [ ] **Définition de production** : détecter une fois par vidéo la définition à laquelle l'anime a été dessiné
      (getnative / descale), interpoler à cette taille, agrandir après.
- [ ] **Analyse en deux passes** : une passe rapide à petite taille (coupes, dessins tenus, plans fixes,
      panoramiques) avant le vrai calcul ; pas de mouvement neuronal sur les paires presque identiques, panoramiques
      par simple transformation.
- [ ] **Application native** : porter tout le graphe de synthèse (splatting plus rapide, RIFE lite) et l'encodage,
      pour atteindre le ×2 projeté sur Chrome.

## Qualité

- [ ] **Mouvement affiné sur de l'anime** : affiner NeuFlow v2 avec davantage d'épisodes d'action, pour relever le
      plafond des combats (~13,4 dB, fixé par le mouvement, pas par la fusion).
- [ ] **Indexation par la distance** contre les fantômes ([InterpAny-Clearer](https://arxiv.org/abs/2311.08007)),
      puis champ de mouvement bidirectionnel ([BiM-VFI](https://arxiv.org/abs/2412.11365)).
- [ ] **Grands mouvements** : [SGM-VFI](https://arxiv.org/abs/2404.06913), appariement de segments façon
      [AnimeInterp](https://github.com/lisiyao21/AnimeInterp).
- [ ] **Évaluer le trait** : distance de Chamfer pondérée sur les traits
      ([TPS-Inbetween](https://arxiv.org/abs/2408.09131)) à côté du PSNR, pour repérer automatiquement les traits
      cassés.
- [ ] **Entraînement** : perte de cohérence de texture, instants t tirés comme en usage réel (24 → 60 i/s, dessins
      tenus en 2 et en 3), [AnimeRun](https://lisiyao21.github.io/projects/AnimeRun) pour un mouvement d'anime exact
      (non commercial, labo seulement).

## Ouverture

- [ ] **Un modèle propre** : fusion, puis mouvement, entraînés de zéro sans les poids de GMFSS, sur des données
      partageables.
- [ ] **Publication des poids** une fois la question des données d'entraînement réglée.
- [ ] **Mesures sur d'autres cartes** (AMD, Intel, Apple, anciennes NVIDIA) : contributions bienvenues.
- [ ] Commentaires de code en anglais, au fur et à mesure.

## En dernier, et un peu fou

- [ ] [ToonCrafter](https://arxiv.org/abs/2405.17933) comme professeur hors ligne sur les mouvements extrêmes
      (512×320, 16 images : aucune garantie que ça aide).

L'historique complet des essais, avec chaque mesure, est dans le [journal de labo](docs/lab-notebook.fr.md).
