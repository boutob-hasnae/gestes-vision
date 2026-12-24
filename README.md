# Reconnaissance de gestes de la main

Mini-projet de vision artificielle, ENIAD Berkane, filière IA.

Ghizlan AKACHAR, Hasnae BOUTOB et Amal LACHAAL

On contrôle un diaporama avec la main devant la webcam. Le programme isole la main par
soustraction de fond, extrait sa silhouette et la classe avec un SVM sur des
caractéristiques HOG.

Gestes reconnus :

- main ouverte : lecture
- poing : pause
- index : sélectionner la photo (zoom)
- index + majeur : photo suivante
- pouce levé : ajouter aux favoris

## Installation

Python 3.10 ou plus.

```
pip install -r requirements.txt
```

## Lancer l'application

Il faut d'abord copier le dossier `models` (lien dans le rapport) à la racine du projet.

```
python app.py
```

Retirer la main du cadre et appuyer sur `b` pour mémoriser le fond, puis faire les gestes.
`q` pour quitter. Si ce n'est pas la bonne caméra : `python app.py --camera 1`.

## Refaire l'entraînement

```
python collect_data.py
python features.py
python train.py
python evaluate.py
```

Dans `collect_data.py` : `b` calibre le fond, `1` à `5` choisit le geste, `p` change de
participant, `n` change de session, `a` lance la capture et `u` annule la dernière image.

Les participants 01 et 02 servent à l'entraînement, le 03 au test.

`live_test.py` sert aux tests en temps réel (`--participant connu` ou `nouveau`) et
`compare_segmentation.py` à comparer les seuils.

Les réglages (seuil, taille des noyaux, caméra) sont dans `config.py`.

## Données

Les images des mains et les modèles ne sont pas dans le dépôt. Ils sont partagés par un lien
privé.
