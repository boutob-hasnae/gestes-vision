"""Étape 15 : comparaison de M1 à M4 sur le participant de test.

Produit dans outputs/ : metrics.json, comparaison.csv, matrices_confusion.png,
comparaison_modeles.png et erreurs.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

import config as cfg
from features import extract_features, load_dataset

INK, MUTED, BLUE, GREY = "#1f2430", "#667085", "#2a78d6", "#b8c0cc"
BLUES = LinearSegmentedColormap.from_list("bleus", ["#f7f9fc", "#9ec5f4", "#2a78d6", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})


def predict_one(bundle: dict, image: np.ndarray) -> str:
    """Extraction + prédiction pour une silhouette, comme dans app.py."""
    features = extract_features(image, bundle["feature_type"], bundle["feature_params"])
    return str(bundle["model"].predict(features.reshape(1, -1))[0])


def measure(bundle: dict, images: np.ndarray) -> tuple[np.ndarray, float]:
    """Prédit image par image ; renvoie aussi le temps moyen en millisecondes."""
    for image in images[:10]:       # mise en route, non chronométrée
        predict_one(bundle, image)
    start = time.perf_counter()
    predictions = [predict_one(bundle, image) for image in images]
    return np.array(predictions), (time.perf_counter() - start) / len(images) * 1000


def evaluate_all(dataset_dir: Path, models_dir: Path, outputs_dir: Path) -> dict:
    test = load_dataset(dataset_dir).subset(cfg.TEST_PARTICIPANTS)
    if not len(test.y):
        raise SystemExit(f"Aucune image pour {cfg.TEST_PARTICIPANTS}.")
    final_path = models_dir / cfg.FINAL_MODEL_FILE
    if not final_path.exists():
        raise SystemExit("Aucun modèle trouvé. Lancez d'abord train.py.")
    final = joblib.load(final_path)

    results, predictions = {}, {}
    for name in cfg.MODELS:
        bundle = joblib.load(models_dir / f"{name}.joblib")
        if set(bundle["train_participants"]) & set(cfg.TEST_PARTICIPANTS):
            raise SystemExit("Fuite de données : le participant de test a servi à l'entraînement.")
        predicted, milliseconds = measure(bundle, test.images)
        predictions[name] = predicted
        options = dict(average="macro", labels=cfg.GESTURES, zero_division=0)
        results[name] = {
            "label": bundle["label"],
            "params": bundle["classifier_params"],
            "accuracy": float(accuracy_score(test.y, predicted)),
            "precision": float(precision_score(test.y, predicted, **options)),
            "recall": float(recall_score(test.y, predicted, **options)),
            "f1": float(f1_score(test.y, predicted, **options)),
            "ms": milliseconds,
            "confusion": confusion_matrix(test.y, predicted, labels=cfg.GESTURES).tolist(),
        }

    figures = outputs_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_confusions(results, final["name"], figures / "matrices_confusion.png")
    plot_comparison(results, final["name"], figures / "comparaison_modeles.png")
    plot_errors(test, predictions[final["name"]], figures / "erreurs.png")

    report = {"final_model": final["name"], "tuned": final["tuned"],
              "gestures": cfg.GESTURES,
              "train_images": final["train_images"], "test_images": len(test.y),
              "models": results}
    (outputs_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(results, outputs_dir / "comparaison.csv")
    print_table(results, final["name"], len(test.y))
    print(f"\nRésultats et figures : {outputs_dir}")
    return report


def write_csv(results: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["modele", "configuration", "accuracy", "precision_macro",
                         "rappel_macro", "f1_macro", "temps_ms"])
        for name, r in results.items():
            writer.writerow([name, r["label"]] + [f"{r[k]:.4f}" for k in
                            ("accuracy", "precision", "recall", "f1", "ms")])


def print_table(results: dict, final: str, count: int) -> None:
    print(f"\nTest sur {count} images de {', '.join(cfg.TEST_PARTICIPANTS)}")
    print(f"{'Modèle':22}{'Accuracy':>10}{'Précision':>11}{'Rappel':>9}{'F1':>8}{'ms/image':>10}")
    for name, r in results.items():
        star = " *" if name == final else ""
        print(f"{name + ' ' + r['label'] + star:22}{r['accuracy']:>10.3f}{r['precision']:>11.3f}"
              f"{r['recall']:>9.3f}{r['f1']:>8.3f}{r['ms']:>10.2f}")
    print("* modèle final, fixé avant cette évaluation")


# ------------------------------------------------------------------ Figures
def plot_confusions(results: dict, final: str, path: Path) -> None:
    names = [cfg.GESTURE_LABELS[g] for g in cfg.GESTURES]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.6))
    for ax, (name, r) in zip(axes.flat, results.items()):
        matrix = np.array(r["confusion"])
        share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=11,
                    color="white" if share[i, j] > 0.45 else (INK if matrix[i, j] else GREY))
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xticks(np.arange(-.5, len(names)), minor=True)
        ax.set_yticks(np.arange(-.5, len(names)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{name} · {r['label']}" + (" (modèle final)" if name == final else ""),
                     fontweight="bold", loc="left")
        ax.set_xlabel("Geste prédit")
        ax.set_ylabel("Geste réel")
    fig.tight_layout(h_pad=2.5, w_pad=2.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison(results: dict, final: str, path: Path) -> None:
    labels = [f"{n} · {r['label']}" for n, r in results.items()]
    colors = [BLUE if n == final else GREY for n in results]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), sharey=True)
    for ax, key, title, fmt in ((axes[0], "f1", "F1-score macro", "{:.3f}"),
                                (axes[1], "ms", "Temps moyen par image (ms)", "{:.2f}")):
        values = [r[key] for r in results.values()]
        ax.barh(labels, values, color=colors, height=0.55)
        for i, value in enumerate(values):
            ax.text(value, i, "  " + fmt.format(value), va="center", color=INK)
        ax.set_xlim(0, max(max(values), 1e-6) * 1.18)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks([])
        ax.tick_params(length=0)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(GREY)
    axes[0].invert_yaxis()
    fig.text(0.99, 0.01, "En bleu : modèle final", ha="right", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_errors(test, predicted: np.ndarray, path: Path, limit: int = 10) -> None:
    """Quelques silhouettes mal classées par le modèle final."""
    path.unlink(missing_ok=True)
    wrong = np.where(predicted != test.y)[0]
    if not len(wrong):
        return
    # On parcourt les confusions à tour de rôle pour montrer des erreurs variées.
    groups: dict[tuple, list[int]] = {}
    for i in wrong:
        groups.setdefault((test.y[i], predicted[i]), []).append(i)
    chosen, queues = [], sorted(groups.values(), key=len, reverse=True)
    while queues and len(chosen) < limit:
        for queue in queues:
            chosen.append(queue.pop(0))
        queues = [q for q in queues if q]
    chosen = chosen[:limit]
    cols = 5
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10.5, 2.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, chosen):
        ax.imshow(test.images[i], cmap="gray")
        ax.set_title(f"Réel : {cfg.GESTURE_LABELS[test.y[i]]}\n"
                     f"Prédit : {cfg.GESTURE_LABELS[predicted[i]]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évalue les quatre modèles")
    parser.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    parser.add_argument("--models", type=Path, default=cfg.MODELS_DIR)
    parser.add_argument("--outputs", type=Path, default=cfg.OUTPUTS_DIR)
    args = parser.parse_args()
    evaluate_all(args.dataset, args.models, args.outputs)


if __name__ == "__main__":
    main()
