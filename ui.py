"""Outils d'affichage pour les fenêtres OpenCV : cartes, textes accentués, icônes.

cv2.putText ne gère pas les accents. Les textes sont donc rendus avec Pillow et
la police DejaVu fournie par matplotlib, puis gardés en mémoire pour rester rapides.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Couleurs au format BGR d'OpenCV
BG = (30, 20, 15)
CARD = (48, 34, 26)
CARD_HI = (70, 52, 40)
LINE = (84, 66, 52)
TEXT = (250, 245, 240)
MUTED = (190, 168, 150)
ACCENT = (186, 208, 53)     # turquoise
WARM = (75, 184, 245)       # ambre
DANGER = (110, 110, 245)    # corail

_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


@lru_cache(maxsize=32)
def _font(size: int, bold: bool):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(_FONTS / name), size)


@lru_cache(maxsize=1024)
def _text_mask(text: str, size: int, bold: bool) -> np.ndarray:
    font = _font(size, bold)
    ascent, descent = font.getmetrics()
    image = Image.new("L", (max(1, int(font.getlength(text)) + 2), ascent + descent), 0)
    ImageDraw.Draw(image).text((0, 0), text, font=font, fill=255)
    return np.asarray(image)


def text_width(value: str, size: int, bold: bool = False) -> int:
    return _text_mask(value, size, bold).shape[1] if value else 0


def text(img: np.ndarray, value: str, x: int, y: int, size: int = 16, color=TEXT,
         bold: bool = False, align: str = "left") -> None:
    """Écrit un texte ; (x, y) est le coin supérieur gauche, centré ou droit."""
    if not value:
        return
    mask = _text_mask(value, size, bold)
    h, w = mask.shape
    x -= {"left": 0, "center": w // 2, "right": w}[align]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    alpha = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) / 255
    area = img[y0:y1, x0:x1]
    area[:] = (area * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


@lru_cache(maxsize=64)
def _corner(radius: int, thickness: int) -> np.ndarray:
    """Opacité lissée du coin supérieur gauche, plein (-1) ou en contour."""
    yy, xx = np.mgrid[:radius, :radius] + 0.5
    distance = np.hypot(radius - xx, radius - yy)
    alpha = np.clip(radius - distance + 0.5, 0, 1)
    if thickness > 0:
        alpha *= np.clip(distance - (radius - thickness) + 0.5, 0, 1)
    return alpha[..., None].astype(np.float32)


def _corners(x: int, y: int, w: int, h: int, r: int, thickness: int):
    """Les quatre coins : zone de l'image et opacité correspondante."""
    alpha = _corner(r, thickness)
    top, bottom = slice(y, y + r), slice(y + h - r, y + h)
    left, right = slice(x, x + r), slice(x + w - r, x + w)
    yield (top, left), alpha
    yield (top, right), alpha[:, ::-1]
    yield (bottom, left), alpha[::-1]
    yield (bottom, right), alpha[::-1, ::-1]


def rounded(img: np.ndarray, x: int, y: int, w: int, h: int, color,
            radius: int = 12, thickness: int = -1) -> None:
    """Rectangle à coins arrondis, plein ou en contour."""
    r = max(1, min(radius, w // 2, h // 2))
    if thickness < 0:
        img[y:y + h, x + r:x + w - r] = color
        img[y + r:y + h - r, x:x + r] = color
        img[y + r:y + h - r, x + w - r:x + w] = color
    else:
        t = thickness
        img[y:y + t, x + r:x + w - r] = color
        img[y + h - t:y + h, x + r:x + w - r] = color
        img[y + r:y + h - r, x:x + t] = color
        img[y + r:y + h - r, x + w - t:x + w] = color
    ink = np.array(color, np.float32)
    for area, alpha in _corners(x, y, w, h, r, thickness):
        img[area] = (img[area] * (1 - alpha) + ink * alpha).astype(np.uint8)


def pill(img: np.ndarray, value: str, right: int, y: int, color=TEXT, fill=CARD) -> int:
    """Étiquette arrondie alignée à droite ; renvoie son bord gauche."""
    width = text_width(value, 14, True) + 28
    rounded(img, right - width, y, width, 30, fill, 15)
    text(img, value, right - width + 14, y + 6, 14, color, True)
    return right - width


def bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def paste(img: np.ndarray, content: np.ndarray, x: int, y: int, w: int, h: int,
          radius: int = 12, interpolation=cv2.INTER_LINEAR) -> None:
    """Colle une image redimensionnée, avec des coins arrondis."""
    if content.shape[:2] != (h, w):
        content = cv2.resize(content, (w, h), interpolation=interpolation)
    corners = [(area, alpha, img[area].copy())
               for area, alpha in _corners(x, y, w, h, radius, -1)]
    img[y:y + h, x:x + w] = bgr(content)
    for area, alpha, behind in corners:
        img[area] = (img[area] * alpha + behind * (1 - alpha)).astype(np.uint8)


def progress(img: np.ndarray, x: int, y: int, w: int, value: float, color=ACCENT,
             height: int = 6) -> None:
    rounded(img, x, y, w, height, LINE, height // 2)
    filled = int(w * min(max(value, 0), 1))
    if filled >= height:
        rounded(img, x, y, filled, height, color, height // 2)


def shade(img: np.ndarray, x: int, y: int, w: int, h: int, strength: float = 0.6) -> None:
    """Assombrit une zone pour rendre un texte lisible par-dessus."""
    area = img[y:y + h, x:x + w]
    area[:] = cv2.convertScaleAbs(area, alpha=1 - strength)


def star(img: np.ndarray, cx: int, cy: int, radius: int, color) -> None:
    angles = -np.pi / 2 + np.arange(10) * np.pi / 5
    radii = np.where(np.arange(10) % 2 == 0, radius, radius * 0.42)
    points = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1)
    cv2.fillPoly(img, [points.round().astype(np.int32)], color, cv2.LINE_AA)


def open_window(name: str, width: int, height: int) -> None:
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, width, height)


def show(name: str, canvas: np.ndarray) -> int:
    """Affiche l'image et renvoie la touche ('q' si la fenêtre a été fermée)."""
    cv2.imshow(name, canvas)
    key = cv2.waitKey(1) & 0xFF
    if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
        return ord("q")
    if key == 27:                       # Échap
        return ord("q")
    return ord(chr(key).lower()) if key < 128 else key


def draw_webcam(canvas: np.ndarray, frame: np.ndarray, result, x: int, y: int,
                w: int, h: int) -> None:
    """Flux webcam avec le cadre de la ROI et le contour de la main."""
    import config as cfg
    from preprocessing import draw_contour
    view = frame.copy()
    view[cfg.ROI_Y1:cfg.ROI_Y2, cfg.ROI_X1:cfg.ROI_X2] = draw_contour(result.roi, result)
    color = ACCENT if result.has_hand else WARM
    rounded(view, cfg.ROI_X1 - 2, cfg.ROI_Y1 - 2, cfg.ROI_SIZE + 4, cfg.ROI_SIZE + 4,
            color, 8, 2)
    paste(canvas, view, x, y, w, h, 14, cv2.INTER_AREA)
