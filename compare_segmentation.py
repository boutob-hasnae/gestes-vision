"""Étapes 4 et 5 : compare les seuils, les filtres et les noyaux morphologiques.

Utilise les images brutes enregistrées par app.py (touche s ou a) :
    python compare_segmentation.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from preprocessing import clean_mask, preprocess, segment


def load_pair(folder: Path, gesture: str):
    def read(kind):
        path = folder / f"{gesture}_{kind}.png"
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if path.exists() else None
    return read("fond"), read("main")


def regions(mask: np.ndarray) -> str:
    """Nombre de régions blanches : 1 est l'idéal, davantage signale du bruit."""
    count = cv2.connectedComponents(mask)[0] - 1
    return f"{count} région{'s' if count > 1 else ''}"


def compare(background: np.ndarray, roi: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 9.2))
    for row, blur in enumerate((3, 5)):
        for col, threshold in enumerate((15, 30, 50)):
            _, mask = segment(preprocess(roi, blur), preprocess(background, blur), threshold)
            axes[row, col].imshow(mask, cmap="gray")
            axes[row, col].set_title(f"T = {threshold}, flou {blur} × {blur}\n{regions(mask)}",
                                     fontsize=10)
    _, raw = segment(preprocess(roi), preprocess(background))
    for col, size in enumerate((None, 3, 5)):
        mask = raw if size is None else clean_mask(raw, size)
        label = "Sans morphologie" if size is None else f"Morphologie {size} × {size}"
        axes[2, col].imshow(mask, cmap="gray")
        axes[2, col].set_title(f"{label}\n{regions(mask)}", fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Figure :", path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare les réglages de segmentation")
    parser.add_argument("--outputs", type=Path, default=cfg.OUTPUTS_DIR)
    parser.add_argument("--gesture", choices=cfg.GESTURES, default="open_hand")
    args = parser.parse_args()
    background, roi = load_pair(args.outputs / "captures" / "brut", args.gesture)
    if background is None or roi is None:
        raise SystemExit("Images brutes absentes : lancez app.py, calibrez (b), activez les "
                         "captures (a) et montrez les cinq gestes.")
    compare(background, roi, args.outputs / "figures" / "segmentation_parametres.png")


if __name__ == "__main__":
    main()
