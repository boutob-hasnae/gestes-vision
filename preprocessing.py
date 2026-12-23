"""Étapes 1 à 7 : acquisition, segmentation et normalisation de la main.

    Webcam -> ROI -> gris + flou -> |ROI - fond| -> seuil -> ouverture
           -> fermeture -> plus grand contour -> silhouette 64 x 64

Ce module est importé par collect_data.py, app.py et live_test.py : les images
d'entraînement et celles de l'application subissent le même traitement.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2
import numpy as np

import config as cfg

# États possibles d'une segmentation
NOT_CALIBRATED = "non_calibre"
NO_HAND = "aucune_main"
RECALIBRATE = "recalibrer"
HAND = "main"


# ----------------------------------------------------------------- Étape 1
def open_camera(index: int = cfg.CAMERA_INDEX) -> cv2.VideoCapture:
    """Ouvre la webcam en 640 x 480 et vérifie qu'elle fournit une image."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Impossible d'ouvrir la caméra {index}. Fermez les autres logiciels "
            "qui l'utilisent (Teams, Zoom...) ou essayez --camera 1."
        )
    for _ in range(10):     # laisse la caméra démarrer et régler son exposition
        ok, _ = camera.read()
    if not ok:
        camera.release()
        raise RuntimeError(f"La caméra {index} est ouverte mais ne renvoie aucune image.")
    return camera


def read_frame(camera) -> np.ndarray | None:
    """Lit une image, au format 640 x 480 et en miroir. None si échec."""
    ok, frame = camera.read()
    if not ok or frame is None:
        return None
    if frame.shape[:2] != (cfg.FRAME_HEIGHT, cfg.FRAME_WIDTH):
        frame = _crop_to_4_3(frame)
        frame = cv2.resize(frame, (cfg.FRAME_WIDTH, cfg.FRAME_HEIGHT),
                           interpolation=cv2.INTER_AREA)
    return cv2.flip(frame, 1) if cfg.MIRROR else frame


def _crop_to_4_3(frame: np.ndarray) -> np.ndarray:
    """Recadre au format 4:3 pour ne pas déformer la main (webcams 16:9)."""
    height, width = frame.shape[:2]
    target = height * cfg.FRAME_WIDTH // cfg.FRAME_HEIGHT
    if width > target:
        left = (width - target) // 2
        return frame[:, left:left + target]
    target = width * cfg.FRAME_HEIGHT // cfg.FRAME_WIDTH
    top = (height - target) // 2
    return frame[top:top + target, :]


# ----------------------------------------------------------------- Étape 2
def extract_roi(frame: np.ndarray) -> np.ndarray:
    """Copie de la ROI, à extraire AVANT de dessiner les annotations."""
    return frame[cfg.ROI_Y1:cfg.ROI_Y2, cfg.ROI_X1:cfg.ROI_X2].copy()


# ------------------------------------------------------------ Étapes 3 et 4
def preprocess(roi: np.ndarray, blur: int = cfg.BLUR_KERNEL) -> np.ndarray:
    """Niveaux de gris puis filtre gaussien (identique pour le fond et la main)."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (blur, blur), 0)


def segment(current_gray: np.ndarray, background: np.ndarray,
            threshold: int = cfg.THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """Différence absolue avec le fond, puis seuillage binaire."""
    difference = cv2.absdiff(current_gray, background)
    _, mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)
    return difference, mask


# ----------------------------------------------------------------- Étape 5
def clean_mask(mask: np.ndarray, size: int = cfg.MORPH_KERNEL) -> np.ndarray:
    """Ouverture (supprime le bruit) puis fermeture (comble les petits trous)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


# ----------------------------------------------------------------- Étape 6
def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    """Plus grand contour externe, ou None si le masque est vide."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None


def extract_silhouette(shape: tuple[int, int], contour: np.ndarray
                       ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Dessine le seul contour retenu, puis le découpe selon sa boîte englobante."""
    canvas = np.zeros(shape, np.uint8)
    cv2.drawContours(canvas, [contour], -1, 255, cv2.FILLED)
    x, y, w, h = cv2.boundingRect(contour)
    return canvas[y:y + h, x:x + w], (x, y, w, h)


# ----------------------------------------------------------------- Étape 7
def normalize_silhouette(silhouette: np.ndarray,
                         size: int = cfg.NORMALIZED_SIZE) -> np.ndarray:
    """Redimensionne sans déformer, puis centre sur un carré noir size x size."""
    height, width = silhouette.shape[:2]
    scale = size / max(height, width)
    new_w = min(size, max(1, round(width * scale)))
    new_h = min(size, max(1, round(height * scale)))
    resized = cv2.resize(silhouette, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    return cv2.copyMakeBorder(resized, top, size - new_h - top, left, size - new_w - left,
                              cv2.BORDER_CONSTANT, value=0)


# --------------------------------------------------------- Chaîne complète
@dataclass
class Segmentation:
    """Résultat de chaque étape, pour l'affichage et pour le rapport."""
    status: str
    roi: np.ndarray
    difference: np.ndarray | None = None
    raw_mask: np.ndarray | None = None
    mask: np.ndarray | None = None
    contour: np.ndarray | None = None
    box: tuple[int, int, int, int] | None = None
    silhouette: np.ndarray | None = None    # 64 x 64, seulement si status == HAND

    @property
    def has_hand(self) -> bool:
        return self.status == HAND


class HandSegmenter:
    """Mémorise l'arrière-plan et applique toute la chaîne à une ROI."""

    def __init__(self, threshold: int = cfg.THRESHOLD, blur: int = cfg.BLUR_KERNEL,
                 morph: int = cfg.MORPH_KERNEL, min_area: int = cfg.MIN_HAND_AREA):
        self.threshold, self.blur, self.morph = threshold, blur, morph
        self.min_area = min_area
        self.background_roi: np.ndarray | None = None
        self.background: np.ndarray | None = None

    @classmethod
    def from_params(cls, params: dict) -> "HandSegmenter":
        """Recrée la segmentation enregistrée avec un modèle."""
        return cls(params["threshold"], params["blur"], params["morph"], params["min_area"])

    @property
    def calibrated(self) -> bool:
        return self.background is not None

    def calibrate(self, empty_roi: np.ndarray) -> None:
        """Étape 3 : mémorise la ROI vide (touche b)."""
        self.background_roi = empty_roi.copy()
        self.background = preprocess(empty_roi, self.blur)

    def process(self, roi: np.ndarray) -> Segmentation:
        """Applique les étapes 4 à 7."""
        if self.background is None:
            return Segmentation(NOT_CALIBRATED, roi)
        difference, raw_mask = segment(preprocess(roi, self.blur), self.background,
                                       self.threshold)
        mask = clean_mask(raw_mask, self.morph)
        result = Segmentation(NO_HAND, roi, difference, raw_mask, mask)

        contour = largest_contour(mask)
        if contour is None or cv2.contourArea(contour) < self.min_area:
            return result
        if cv2.contourArea(contour) > cfg.MAX_HAND_RATIO * mask.size:
            result.status = RECALIBRATE
            return result
        crop, box = extract_silhouette(mask.shape, contour)
        result.status, result.contour, result.box = HAND, contour, box
        result.silhouette = normalize_silhouette(crop)
        return result


def segmentation_params() -> dict:
    """Paramètres enregistrés avec les modèles."""
    return {"threshold": cfg.THRESHOLD, "blur": cfg.BLUR_KERNEL,
            "morph": cfg.MORPH_KERNEL, "min_area": cfg.MIN_HAND_AREA}


def draw_contour(roi: np.ndarray, result: Segmentation,
                 color=(186, 208, 53)) -> np.ndarray:
    """Copie de la ROI avec le contour retenu et sa boîte englobante."""
    view = roi.copy()
    if result.contour is not None:
        x, y, w, h = result.box
        cv2.rectangle(view, (x, y), (x + w, y + h), (75, 184, 245), 1, cv2.LINE_AA)
        cv2.drawContours(view, [result.contour], -1, color, 2, cv2.LINE_AA)
    return view
