# Gestes Vision

Un diaporama commandé par cinq gestes de la main, devant une webcam. Le projet utilise
seulement des méthodes classiques : soustraction de fond, morphologie, HOG, k-NN et SVM.

| Geste | Commande | Effet |
|---|---|---|
| Main ouverte | Lecture | lance le défilement automatique |
| Poing fermé | Pause | arrête le défilement |
| Deux doigts | Suivant | affiche la photo suivante |
| Index levé | Sélectionner | agrandit la photo, ou annule |
| Pouce levé | Valider | ajoute la photo aux favoris |

## Installation dans PyCharm

1. **File > Open**, puis choisir le dossier `gestes-vision` (celui qui contient ce fichier).
2. **Settings > Project > Python Interpreter > Add Interpreter > Add Local Interpreter**, puis créer
   un environnement virtuel avec Python 3.10 ou plus récent.
3. Ouvrir l'onglet **Terminal** en bas de PyCharm et exécuter :

   ```
   pip install -r requirements.txt
   ```

Les scripts peuvent aussi être lancés depuis la liste en haut à droite de PyCharm, où ils sont
numérotés dans l'ordre. Si une configuration est refusée, faire un clic droit sur le script,
puis **Run**.

## Utilisation

| Ordre | Commande | Résultat |
|---|---|---|
| 1 | `python collect_data.py` | silhouettes dans `dataset/` |
| 2 | `python features.py` | contrôle du dataset, figures HOG |
| 3 | `python train.py` | modèles M1 à M4 dans `models/` |
| 4 | `python evaluate.py` | tableau, matrices de confusion et erreurs dans `outputs/` |
| 5 | `python app.py` | application ; touche `a` pour faire les six captures du rapport |
| 6 | `python compare_segmentation.py` | comparaison des seuils et des noyaux |
| 7 | `python live_test.py --participant connu` | 38 essais guidés (participant 01 ou 02) |
| 8 | `python live_test.py --participant nouveau` | 38 essais guidés (participant 03) |
| 9 | `python report.py` | `rapport/Rapport_gestes.docx` |

Si la mauvaise webcam s'ouvre, ajouter `--camera 1` aux étapes 1, 5, 7 et 8.

### Collecter les images

Il faut 3 personnes, 5 gestes et 2 sessions de 25 images, soit 750 images.

1. Fixer la caméra devant un mur uni qui contraste avec la peau.
2. Retirer la main du cadre et appuyer sur `b`.
3. Choisir la personne (`p`), la session (`n`) et le geste (`1` à `5`).
4. Placer la main, poignet visible, et appuyer sur `a`. Bouger et incliner doucement la main :
   les images trop semblables sont refusées. La capture s'arrête à 25 images.
5. Regarder la silhouette affichée. `u` supprime la dernière image.

Pour la deuxième session, changer de moment ou de place, puis recalibrer avec `b`. Utiliser la
même main (droite ou gauche) pour tout le monde. Le participant 03 sert uniquement au test : ne
pas utiliser ses images pour choisir les réglages.

### Régler la segmentation

Les réglages sont dans `config.py`. Après une modification, il faut refaire la collecte et
l'entraînement, car les silhouettes changent.

| Problème | Solution |
|---|---|
| Doigts coupés ou main trouée | baisser `THRESHOLD` (15 à 25) |
| Taches ou ombres dans le masque | augmenter `THRESHOLD` (40 à 50), éloigner la main du mur |
| Message « Recalibrer » fréquent | éclairage instable : couper l'exposition automatique, puis `b` |
| Doigts qui se collent | écarter les doigts, garder `MORPH_KERNEL = 3` |

### Optimiser les paramètres (facultatif)

`python train.py --tune` compare plusieurs réglages sur la session 2 des participants 01 et 02,
choisit le modèle final, puis réentraîne. Le participant 03 n'intervient pas. Il faut choisir
cette option **avant** de lancer `evaluate.py`.

## Rapport

Remplir `rapport_infos.json` (exemple : `"membres": ["Nom Prénom", "Nom Prénom"]`), puis lancer
`report.py`. Les passages en rouge restent à écrire à la main : ils demandent votre analyse.
Relancer `report.py` remplace le fichier. Renommer votre version avant de la corriger dans Word.

## Partage

- **Code** : dépôt Git. `dataset/`, `models/`, `outputs/` et `rapport/` sont exclus par `.gitignore`.
- **Dataset et modèles** : dossier privé (Google Drive ou OneDrive) partagé avec l'enseignant.
- **Accord** : demander l'accord de chaque participant avant la collecte. Les fichiers portent un
  numéro, jamais un nom. Les captures de l'application peuvent montrer un visage.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `config.py` | tous les réglages |
| `preprocessing.py` | étapes 1 à 7 : caméra, segmentation, normalisation |
| `collect_data.py` | étapes 8 et 9 : collecte |
| `features.py` | étapes 9 à 12 : contrôle, pixels, HOG, matrices |
| `train.py` | étapes 13 et 14 |
| `evaluate.py` | étape 15 |
| `app.py` | étapes 16 à 18 |
| `live_test.py` | partie 8 : tests du système |
| `compare_segmentation.py` | comparaison des réglages des étapes 4 et 5 |
| `report.py` | rapport Word |
| `ui.py` | affichage |

Les photos du diaporama sont dans `assets/gallery/`. Vous pouvez y mettre les vôtres.
