"""Étapes 13 et 14 : séparation par participant et entraînement de M1 à M4.

    python train.py          paramètres de l'énoncé, modèle final M4
    python train.py --tune   réglage sur une session de validation (participants
                             d'entraînement seulement), puis réentraînement
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import config as cfg
from features import Dataset, check_dataset, load_dataset
from preprocessing import segmentation_params

GRID = {
    "knn": [{"n_neighbors": k} for k in (3, 5, 7, 9)],
    "svm": [{"kernel": "rbf", "C": c, "gamma": g}
            for c in (1, 10, 100) for g in ("scale", 0.001, 0.01)],
}


def make_classifier(kind: str, params: dict | None = None):
    if kind == "knn":
        return KNeighborsClassifier(**(params or cfg.KNN_PARAMS))
    if kind == "svm":
        return SVC(**(params or cfg.SVM_PARAMS))
    raise ValueError(f"Classificateur inconnu : {kind}")


def tune(train: Dataset, matrices: dict[str, np.ndarray]) -> tuple[dict, str, dict]:
    """Choisit les paramètres et le modèle final sur la dernière session (validation)."""
    sessions = sorted(set(train.sessions))
    if len(sessions) < 2:
        raise SystemExit("--tune demande au moins deux sessions d'entraînement.")
    validation = train.sessions == sessions[-1]
    print(f"\nValidation : session {sessions[-1]} ({validation.sum()} images), "
          f"participants {', '.join(sorted(set(train.participants)))}")
    best_params, scores = {}, {}
    for name, (feature, classifier) in cfg.MODELS.items():
        X = matrices[feature]
        results = []
        for params in GRID[classifier]:
            model = make_classifier(classifier, params).fit(X[~validation], train.y[~validation])
            results.append(f1_score(train.y[validation], model.predict(X[validation]),
                                    average="macro", labels=cfg.GESTURES, zero_division=0))
        best = int(np.argmax(results))
        best_params[name], scores[name] = GRID[classifier][best], results[best]
        print(f"  {name} {cfg.MODEL_LABELS[name]:14} F1 validation = {results[best]:.3f} "
              f"avec {best_params[name]}")
    # À égalité, on préfère le modèle recommandé par l'énoncé.
    final = max(scores, key=lambda n: (scores[n], n == cfg.FINAL_MODEL))
    return best_params, final, scores


def train_all(dataset_dir: Path, models_dir: Path, tuning: bool = False) -> dict:
    data = load_dataset(dataset_dir)
    check_dataset(data)
    train = data.subset(cfg.TRAIN_PARTICIPANTS)
    missing = set(cfg.GESTURES) - set(train.y)
    if missing:
        raise SystemExit(f"Gestes absents des données d'entraînement : {sorted(missing)}")
    print(f"\nEntraînement : {len(train.y)} images ({', '.join(cfg.TRAIN_PARTICIPANTS)}). "
          f"{', '.join(cfg.TEST_PARTICIPANTS)} est réservé au test.")

    matrices = {kind: train.matrix(kind) for kind in ("pixels", "hog")}
    params, final, scores = {}, cfg.FINAL_MODEL, {}
    if tuning:
        params, final, scores = tune(train, matrices)

    models_dir.mkdir(parents=True, exist_ok=True)
    bundles = {}
    for name, (feature, classifier) in cfg.MODELS.items():
        model = make_classifier(classifier, params.get(name)).fit(matrices[feature], train.y)
        bundles[name] = {
            "name": name,
            "label": cfg.MODEL_LABELS[name],
            "model": model,
            "feature_type": feature,
            "feature_params": cfg.HOG_PARAMS if feature == "hog" else {},
            "classifier": classifier,
            "classifier_params": params.get(name)
            or (cfg.KNN_PARAMS if classifier == "knn" else cfg.SVM_PARAMS),
            "segmentation": segmentation_params(),
            "train_participants": cfg.TRAIN_PARTICIPANTS,
            "train_images": len(train.y),
            "tuned": tuning,
            "validation_f1": scores.get(name),
            "sklearn": sklearn.__version__,
            "date": datetime.now().isoformat(timespec="seconds"),
        }
        joblib.dump(bundles[name], models_dir / f"{name}.joblib", compress=3)
        print(f"  {name} {cfg.MODEL_LABELS[name]:14} -> {models_dir / (name + '.joblib')}")
    joblib.dump(bundles[final], models_dir / cfg.FINAL_MODEL_FILE, compress=3)
    print(f"\nModèle final : {final} ({cfg.MODEL_LABELS[final]}) "
          f"-> {models_dir / cfg.FINAL_MODEL_FILE}")
    return bundles


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne les quatre modèles")
    parser.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    parser.add_argument("--models", type=Path, default=cfg.MODELS_DIR)
    parser.add_argument("--tune", action="store_true",
                        help="règle les paramètres sur une session de validation")
    args = parser.parse_args()
    train_all(args.dataset, args.models, args.tune)


if __name__ == "__main__":
    main()
