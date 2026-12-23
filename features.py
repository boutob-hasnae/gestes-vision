"""Étapes 10 à 12 : pixels bruts, HOG et construction des matrices.

Exécuté directement (python features.py), ce module vérifie aussi le dataset
et enregistre la visualisation HOG des cinq gestes.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog

import config as cfg

FEATURE_DIMENSIONS = {"pixels": 4096, "hog": 1764}


def extract_pixels(image: np.ndarray) -> np.ndarray:
    """Étape 10 : 64 x 64 -> 4096 valeurs comprises entre 0 et 1."""
    return (image.flatten() / 255.0).astype(np.float32)


def extract_hog(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    """Étape 11 : 7 x 7 blocs x 4 cellules x 9 orientations = 1764 valeurs."""
    return hog(image, **(params or cfg.HOG_PARAMS)).astype(np.float32)


def hog_view(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    """Image des orientations HOG, en niveaux de gris 8 bits, pour l'affichage."""
    _, view = hog(image, visualize=True, **(params or cfg.HOG_PARAMS))
    return (view / max(view.max(), 1e-6) * 255).astype(np.uint8)


def extract_features(image: np.ndarray, kind: str, params: dict | None = None) -> np.ndarray:
    """Point d'entrée unique, utilisé à l'entraînement ET en temps réel."""
    if kind == "pixels":
        return extract_pixels(image)
    if kind == "hog":
        return extract_hog(image, params)
    raise ValueError(f"Représentation inconnue : {kind}")


@dataclass
class Dataset:
    """Images et étiquettes, toujours dans le même ordre."""
    images: np.ndarray          # (N, 64, 64)
    y: np.ndarray               # (N,) geste
    participants: np.ndarray    # (N,)
    sessions: np.ndarray        # (N,)
    paths: list[Path]

    def subset(self, participants: list[str]) -> "Dataset":
        keep = np.isin(self.participants, participants)
        return Dataset(self.images[keep], self.y[keep], self.participants[keep],
                       self.sessions[keep],
                       [p for p, k in zip(self.paths, keep) if k])

    def matrix(self, kind: str) -> np.ndarray:
        """X_pixels (N, 4096) ou X_hog (N, 1764)."""
        if not len(self.images):
            return np.empty((0, FEATURE_DIMENSIONS[kind]), np.float32)
        return np.stack([extract_features(image, kind) for image in self.images])


def session_of(path: Path) -> str:
    """p01_s2_fist_....png -> s2"""
    parts = path.stem.split("_")
    return parts[1] if len(parts) > 1 else "s?"


def read_image(path: Path) -> np.ndarray | None:
    """Lecture en gris ; np.fromfile accepte les chemins accentués sous Windows."""
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def write_image(path: Path, image: np.ndarray) -> None:
    """Écriture d'une image, y compris dans un dossier au nom accentué."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Impossible d'encoder {path.name}")
    data.tofile(path)


def load_dataset(root: Path = cfg.DATASET_DIR) -> Dataset:
    """Charge dataset/participant/geste/*.png et écarte les fichiers invalides."""
    root = Path(root)
    images, labels, people, sessions, paths = [], [], [], [], []
    for participant in cfg.PARTICIPANTS:
        for gesture in cfg.GESTURES:
            for path in sorted((root / participant / gesture).glob("*.png")):
                image = read_image(path)
                if image is None or image.shape != (cfg.NORMALIZED_SIZE,) * 2:
                    print(f"[ignoré] {path} : image illisible ou de mauvaise taille")
                    continue
                images.append(image)
                labels.append(gesture)
                people.append(participant)
                sessions.append(session_of(path))
                paths.append(path)
    if not images:
        raise SystemExit(f"Aucune image dans {root}. Lancez d'abord collect_data.py.")
    return Dataset(np.stack(images), np.array(labels), np.array(people),
                   np.array(sessions), paths)


def check_dataset(data: Dataset) -> list[str]:
    """Étape 9 : nombre d'images, sessions et masques suspects."""
    problems = []
    print(f"\n{'':16}" + "".join(f"{g:>13}" for g in cfg.GESTURES) + "   sessions")
    for participant in cfg.PARTICIPANTS:
        mine = data.participants == participant
        counts = [int(np.sum(mine & (data.y == g))) for g in cfg.GESTURES]
        sessions = sorted(set(data.sessions[mine]))
        print(f"{participant:16}" + "".join(f"{c:>13}" for c in counts)
              + f"   {', '.join(sessions) or '-'}")
        for gesture, count in zip(cfg.GESTURES, counts):
            if count < cfg.IMAGES_PER_GESTURE:
                problems.append(f"{participant}/{gesture} : {count} images, "
                                f"il en manque {cfg.IMAGES_PER_GESTURE - count}")
        if len(sessions) < 2:
            problems.append(f"{participant} : deux sessions distinctes sont demandées")
    fill = (data.images > 0).mean(axis=(1, 2))
    for index in np.where((fill < 0.10) | (fill > 0.95))[0]:
        problems.append(f"silhouette à vérifier : {data.paths[index]}")
    print(f"Total : {len(data.y)} images")
    for problem in problems:
        print("  /!\\", problem)
    if not problems:
        print("  OK : le dataset est complet.")
    return problems


def save_gesture_figures(data: Dataset, out: Path) -> None:
    """Planche d'exemples du dataset et visualisation HOG de chaque geste."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    source = data.subset(cfg.TRAIN_PARTICIPANTS)
    source = source if len(source.y) else data

    present = [g for g in cfg.GESTURES if np.any(source.y == g)]
    fig, axes = plt.subplots(2, len(present), figsize=(2.1 * len(present), 4.5),
                             squeeze=False)
    for col, gesture in enumerate(present):
        image = source.images[np.where(source.y == gesture)[0][0]]
        axes[0, col].imshow(image, cmap="gray")
        axes[0, col].set_title(cfg.GESTURE_LABELS[gesture], fontsize=11)
        axes[1, col].imshow(hog_view(image), cmap="gray")
    for ax, text in zip(axes[:, 0], ("Silhouette 64 × 64", "HOG")):
        ax.set_ylabel(text)
    _finish(fig, axes, out / "hog_par_geste.png", plt)

    fig, axes = plt.subplots(len(present), 8, figsize=(9, 1.2 * len(present)),
                             squeeze=False)
    for row, gesture in enumerate(present):
        choices = np.where(data.y == gesture)[0]
        for ax, index in zip(axes[row], rng.permutation(choices)[:8]):
            ax.imshow(data.images[index], cmap="gray")
        axes[row, 0].set_ylabel(cfg.GESTURE_LABELS[gesture], rotation=0,
                                ha="right", va="center")
    _finish(fig, axes, out / "exemples_dataset.png", plt)


def _finish(fig, axes, path: Path, plt) -> None:
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("Figure :", path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vérifie le dataset et construit X et y")
    parser.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    parser.add_argument("--outputs", type=Path, default=cfg.OUTPUTS_DIR)
    args = parser.parse_args()
    data = load_dataset(args.dataset)
    check_dataset(data)
    print("\nX_pixels    ", data.matrix("pixels").shape)
    print("X_hog       ", data.matrix("hog").shape)
    print("y           ", data.y.shape)
    print("participants", data.participants.shape)
    save_gesture_figures(data, args.outputs / "figures")


if __name__ == "__main__":
    main()
