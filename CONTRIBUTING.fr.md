# Contribuer à Nakawari

[English](CONTRIBUTING.md) · **Français**

Merci de votre intérêt. Nakawari est un labo de recherche : les contributions les plus utiles sont souvent une mesure,
une idée appuyée par un article, ou un extrait où le modèle échoue, plus qu'une grosse pull request.

## Comment aider

- **Mesurer sur votre carte graphique.** Toutes les mesures viennent pour l'instant d'une RTX 4060. Lancez
  `test/nakawari.html?profile=1` (Chrome) ou `native/check.mjs`, puis ouvrez une issue avec votre carte, votre pilote,
  votre navigateur ou backend, et les temps obtenus.
- **Signaler un échec.** Fantômes, traits déchirés, mélange à travers une coupe : décrivez la scène (série, épisode,
  minutage) et joignez un court côte à côte si possible. N'envoyez pas d'épisodes protégés ; quelques images pour
  illustrer suffisent.
- **Proposer une piste de recherche.** Donnez le lien de l'article, ce qu'il devrait changer (vitesse ou qualité) et
  comment le mesurer à moindre coût avant de le construire.
- **Du code.** Noyaux, entraînement, application native, outils, traduction des commentaires en anglais.

## Avant une pull request

1. **Ouvrez d'abord une issue** pour tout ce qui dépasse un correctif, pour s'accorder sur l'approche et sur la
   façon de mesurer.
2. **Le moteur doit rester exact.** Une modification d'un noyau ou de `engine/nakawari.js` doit toujours
   correspondre à PyTorch : lancez `test/nakawari.html` (navigateur) ou `node native/check.mjs` (dawn.node) et donnez
   les écarts.
3. **Mesurez avant et après**, sur la même machine, carte graphique au repos (un jeu ou un autre entraînement fausse
   tout). Pour la vitesse, donnez les temps par étape ; pour la qualité, le PSNR du banc **et** un coup d'œil aux
   pires images. Les moyennes cachent les défauts.
4. **Ne commitez jamais de données ni de poids.** Vidéos, images, checkpoints et exports vont dans `tools/.cache/`,
   ignoré par git.
5. Des pull requests ciblées : une idée, une mesure.

## Conventions

- JavaScript : du JavaScript de navigateur, sans étape de build ni dépendance dans `engine/`. Les noyaux WGSL sont
  générés sous forme de chaînes dans `engine/nakawari-ops.js`.
- Python : lancer les scripts avec l'environnement de DRBA et `-I -B` (isolé, sans fichiers de bytecode).
- Commentaires et messages de commit en anglais ou en français. Toute nouvelle doc destinée aux utilisateurs existe
  dans les deux langues (`fichier.md` en anglais, `fichier.fr.md` en français).
- Commits : un résumé court, puis ce qui change et la mesure qui le justifie.

## Licence

En contribuant, vous acceptez que votre contribution soit publiée sous la [licence MIT](LICENSE) du projet. Le code
repris d'autres projets garde sa licence et doit être listé dans [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
