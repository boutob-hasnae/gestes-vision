"""Étapes 16 à 18 : diaporama commandé par gestes, en temps réel.

    python app.py              webcam et modèle final

Main ouverte = lecture | Poing = pause | Deux doigts = suivant
Index = sélectionner (zoom) | Pouce levé = valider (favori)

Touches : b calibrer | s capture | a captures automatiques | h HOG | q quitter
"""
from __future__ import annotations

import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import numpy as np

import config as cfg
import ui
from features import extract_features, hog_view, write_image
from preprocessing import (NOT_CALIBRATED, RECALIBRATE, HandSegmenter, draw_contour,
                           extract_roi, open_camera, read_frame)

WINDOW = "Gestes Vision"
WIDTH, HEIGHT = 1280, 720
PHOTO_W, PHOTO_H = 728, 410


# ---------------------------------------------------------- Étapes 17 et 18
class GestureStabilizer:
    """Vote majoritaire sur les cinq dernières prédictions."""

    def __init__(self):
        self.history: deque[str] = deque(maxlen=cfg.HISTORY_LENGTH)
        self.confirmed: str | None = None
        self.missing = 0

    def update(self, prediction: str | None) -> str | None:
        """Ajoute une prédiction ; renvoie le geste s'il vient d'être confirmé.

        prediction=None signifie « aucune main ». L'historique est vidé tout de
        suite, mais la commande n'est réarmée qu'après REARM_FRAMES images sans
        main : une seule image mal segmentée ne la déclenche donc pas deux fois.
        """
        if prediction is None:
            self.history.clear()
            self.missing += 1
            if self.missing >= cfg.REARM_FRAMES:
                self.confirmed = None
            return None
        self.missing = 0
        self.history.append(prediction)
        if len(self.history) < cfg.HISTORY_LENGTH:
            return None
        gesture, votes = Counter(self.history).most_common(1)[0]
        if votes < cfg.MIN_VOTES or gesture == self.confirmed:
            return None
        self.confirmed = gesture
        return gesture

    def leader(self) -> tuple[str | None, int]:
        return Counter(self.history).most_common(1)[0] if self.history else (None, 0)


class Recognizer:
    """Segmentation + caractéristiques + modèle sauvegardé + stabilisation."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.segmenter = HandSegmenter.from_params(bundle["segmentation"])
        self.stabilizer = GestureStabilizer()
        self.prediction: str | None = None

    def process(self, frame: np.ndarray):
        """Renvoie (segmentation, geste nouvellement confirmé ou None)."""
        result = self.segmenter.process(extract_roi(frame))
        self.prediction = None
        if result.has_hand:         # sinon le classificateur n'est pas appelé
            features = extract_features(result.silhouette, self.bundle["feature_type"],
                                        self.bundle["feature_params"])
            self.prediction = str(self.bundle["model"].predict(features.reshape(1, -1))[0])
        return result, self.stabilizer.update(self.prediction)


class FpsMeter:
    def __init__(self):
        self.times: deque[float] = deque(maxlen=60)

    def tick(self) -> float:
        self.times.append(time.perf_counter())
        return self.value

    @property
    def value(self) -> float:
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / max(self.times[-1] - self.times[0], 1e-6)


# --------------------------------------------------------------- Diaporama
class Slideshow:
    """Petite visionneuse : assets/gallery/, à remplacer par vos photos."""

    FADE = 0.45

    def __init__(self, folder: Path = cfg.GALLERY_DIR):
        files = sorted(p for p in folder.glob("*")
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        self.photos, self.names = [], []
        for path in files:
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                self.photos.append(self._cover(image))
                self.names.append(path.stem.split("_", 1)[-1].replace("_", " "))
        if not self.photos:
            raise SystemExit(f"Ajoutez au moins une image dans {folder}")
        self.index = 0
        self.playing = self.zoomed = False
        self.favorites: set[int] = set()
        self.changed_at = 0.0
        self.previous = self.photos[0]

    @staticmethod
    def _cover(image: np.ndarray) -> np.ndarray:
        """Remplit le cadre du diaporama sans déformer la photo."""
        h, w = image.shape[:2]
        scale = max(PHOTO_W / w, PHOTO_H / h)
        image = cv2.resize(image, (max(PHOTO_W, round(w * scale)), max(PHOTO_H, round(h * scale))),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        y, x = (image.shape[0] - PHOTO_H) // 2, (image.shape[1] - PHOTO_W) // 2
        return image[y:y + PHOTO_H, x:x + PHOTO_W].copy()

    def next(self, now: float) -> None:
        self.previous = self.photos[self.index]
        self.index = (self.index + 1) % len(self.photos)
        self.zoomed, self.changed_at = False, now

    def command(self, gesture: str, now: float) -> str:
        """Exécute la commande associée au geste et décrit son effet."""
        if gesture == "open_hand":
            self.playing, self.zoomed, self.changed_at = True, False, now
            self.previous = self.photos[self.index]
            return "Lecture du diaporama"
        if gesture == "fist":
            self.playing = False
            return "Diaporama en pause"
        if gesture == "two_fingers":
            self.next(now)
            return "Photo suivante"
        if gesture == "one_finger":
            self.zoomed, self.playing = not self.zoomed, False
            return "Photo sélectionnée" if self.zoomed else "Sélection retirée"
        self.favorites.add(self.index)
        return "Ajoutée aux favoris"

    def render(self, now: float) -> np.ndarray:
        if self.playing and now - self.changed_at > cfg.SLIDE_SECONDS:
            self.next(now)
        photo = self.photos[self.index]
        fade = (now - self.changed_at) / self.FADE
        if fade < 1:
            photo = cv2.addWeighted(photo, fade, self.previous, 1 - fade, 0)
        if self.zoomed:
            mx, my = PHOTO_W // 5, PHOTO_H // 5
            photo = cv2.resize(photo[my:PHOTO_H - my, mx:PHOTO_W - mx], (PHOTO_W, PHOTO_H),
                               interpolation=cv2.INTER_CUBIC)
        return photo.copy()


# ------------------------------------------------------------- Application
class GestureApp:
    def __init__(self, bundle: dict):
        self.recognizer = Recognizer(bundle)
        self.slideshow = Slideshow()
        self.fps = FpsMeter()
        self.captures = cfg.OUTPUTS_DIR / "captures"
        self.show_hog = self.auto_capture = False
        self.done: set[str] = set()
        self.toast, self.toast_at = "", -10.0

    def notify(self, message: str) -> None:
        self.toast, self.toast_at = message, time.time()

    def step(self, frame: np.ndarray):
        """Traite une image complète et renvoie (segmentation, écran)."""
        now = time.time()
        result, confirmed = self.recognizer.process(frame)
        if confirmed:               # une seule fois par nouveau geste
            self.notify(self.slideshow.command(confirmed, now))
        self.fps.tick()
        canvas = self.draw(frame, result, now)
        if self.auto_capture:
            state = self.current_state(result)
            if state and state not in self.done:
                self.save_capture(result, canvas, state)
        return result, canvas

    def current_state(self, result) -> str | None:
        """Nom du geste confirmé, 'aucune_main', ou None si rien n'est stable."""
        stabilizer = self.recognizer.stabilizer
        if not result.has_hand:
            stable = result.status not in (NOT_CALIBRATED, RECALIBRATE)
            return "aucune_main" if stable and stabilizer.missing >= cfg.REARM_FRAMES else None
        # Une capture demande cinq votes identiques : on évite les images prises
        # pendant le passage d'un geste à l'autre.
        ready = stabilizer.leader()[1] == cfg.HISTORY_LENGTH
        return stabilizer.confirmed if ready and stabilizer.confirmed == self.recognizer.prediction \
            else None

    def save_capture(self, result, canvas: np.ndarray, state: str) -> None:
        """Captures pour le rapport : écran, étapes, et images brutes."""
        write_image(self.captures / f"app_{state}.png", canvas)
        if result.has_hand:
            background = self.recognizer.segmenter.background_roi
            write_image(self.captures / f"etapes_{state}.png", steps_figure(result, background))
            write_image(self.captures / "brut" / f"{state}_fond.png", background)
            write_image(self.captures / "brut" / f"{state}_main.png", result.roi)
        self.done.add(state)
        print(f"Capture enregistrée : {self.captures / f'app_{state}.png'}")

    def on_key(self, key: int, result, canvas) -> bool:
        if key == ord("q"):
            return False
        if key == ord("b"):
            self.recognizer.segmenter.calibrate(result.roi)
            self.recognizer.stabilizer = GestureStabilizer()
            self.notify("Arrière-plan mémorisé")
        elif key == ord("h"):
            self.show_hog = not self.show_hog
        elif key == ord("a"):
            self.auto_capture, self.done = not self.auto_capture, set()
            self.notify("Captures automatiques " + ("activées" if self.auto_capture else "arrêtées"))
        elif key == ord("s"):
            state = self.current_state(result)
            if state:
                self.save_capture(result, canvas, state)
                self.notify("Capture enregistrée")
            else:
                self.notify("Attendez un geste confirmé")
        return True

    # ------------------------------------------------------------ Dessin
    def draw(self, frame, result, now: float) -> np.ndarray:
        canvas = np.full((HEIGHT, WIDTH, 3), ui.BG, np.uint8)
        self._header(canvas, result)
        ui.draw_webcam(canvas, frame, result, 24, 64, 480, 360)
        self._pipeline(canvas, result)
        self._votes(canvas)
        self._photo(canvas, now)
        self._gesture(canvas, result)
        self._commands(canvas)
        ui.text(canvas, "b calibrer    s capture    a captures auto    h HOG    q quitter",
                WIDTH // 2, 697, 13, ui.MUTED, align="center")
        return canvas

    def _header(self, canvas, result) -> None:
        ui.text(canvas, "Gestes Vision", 24, 13, 24, bold=True)
        bundle = self.recognizer.bundle
        left = ui.pill(canvas, f"{self.fps.value:.0f} FPS", 1256, 16)
        left = ui.pill(canvas, f"{bundle['name']} · {bundle['label']}", left - 10, 16)
        if self.auto_capture:
            wanted = len(cfg.GESTURES) + 1
            ui.pill(canvas, f"Captures {len(self.done)}/{wanted}", left - 10, 16, ui.ACCENT)

    def _pipeline(self, canvas, result) -> None:
        last, label = result.silhouette, "Silhouette"
        if self.show_hog:
            label = "HOG"
            last = hog_view(result.silhouette) if result.has_hand else None
        contour = draw_contour(result.roi, result) if result.contour is not None else None
        views = (("Différence", result.difference, cv2.INTER_AREA),
                 ("Masque", result.mask, cv2.INTER_AREA),
                 ("Contour", contour, cv2.INTER_AREA),
                 (label, last, cv2.INTER_NEAREST))
        for i, (name, image, interpolation) in enumerate(views):
            x = 24 + i * 123
            ui.rounded(canvas, x, 438, 111, 134, ui.CARD, 12)
            if image is not None:
                ui.paste(canvas, image, x + 4, 442, 103, 103, 9, interpolation)
            ui.text(canvas, name, x + 55, 549, 13, ui.MUTED, align="center")

    def _votes(self, canvas) -> None:
        ui.rounded(canvas, 24, 586, 480, 104, ui.CARD, 14)
        ui.text(canvas, "Cinq dernières prédictions", 42, 596, 13, ui.MUTED)
        history = list(self.recognizer.stabilizer.history)
        leader, votes = self.recognizer.stabilizer.leader()
        for i in range(cfg.HISTORY_LENGTH):
            x = 42 + i * 90
            known = i < len(history)
            good = known and history[i] == leader and votes >= cfg.MIN_VOTES
            ui.rounded(canvas, x, 622, 82, 52, ui.CARD_HI, 10)
            if known:
                ui.rounded(canvas, x, 622, 82, 52, ui.ACCENT if good else ui.LINE, 10, 2)
                words = cfg.GESTURE_LABELS[history[i]].split()
                for j, word in enumerate(words):
                    ui.text(canvas, word, x + 41, 630 + j * 18, 13,
                            ui.TEXT if good else ui.MUTED, align="center")

    def _photo(self, canvas, now: float) -> None:
        show = self.slideshow
        photo = show.render(now)
        ui.shade(photo, 0, PHOTO_H - 52, PHOTO_W, 52, 0.55)
        ui.text(photo, show.names[show.index].capitalize(), 20, PHOTO_H - 38, 18, bold=True)
        ui.text(photo, f"{show.index + 1} / {len(show.photos)}", PHOTO_W - 20, PHOTO_H - 36,
                15, align="right")
        if show.playing:
            ui.progress(photo, 0, PHOTO_H - 5, PHOTO_W,
                        (now - show.changed_at) / cfg.SLIDE_SECONDS, height=5)
        state = "Lecture" if show.playing else "Pause"
        ui.pill(photo, state, 20 + ui.text_width(state, 14, True) + 28, 16,
                ui.BG if show.playing else ui.TEXT, ui.ACCENT if show.playing else ui.CARD)
        if show.index in show.favorites:
            cv2.circle(photo, (PHOTO_W - 36, 36), 20, ui.CARD, -1, cv2.LINE_AA)
            ui.star(photo, PHOTO_W - 36, 37, 13, ui.WARM)
        if now - self.toast_at < 1.6:
            width = ui.text_width(self.toast, 20, True) + 48
            x = (PHOTO_W - width) // 2
            ui.rounded(photo, x, PHOTO_H // 2 - 26, width, 52, ui.BG, 26)
            ui.text(photo, self.toast, PHOTO_W // 2, PHOTO_H // 2 - 13, 20, ui.ACCENT, True, "center")
        ui.paste(canvas, photo, 528, 64, PHOTO_W, PHOTO_H, 16)
        if show.zoomed:
            ui.rounded(canvas, 528, 64, PHOTO_W, PHOTO_H, ui.ACCENT, 16, 4)

    def _gesture(self, canvas, result) -> None:
        ui.rounded(canvas, 528, 488, 356, 202, ui.CARD, 16)
        stabilizer = self.recognizer.stabilizer
        if result.status == NOT_CALIBRATED:
            title, detail, color = "Calibration", ("Retirez la main du cadre,", "puis appuyez sur b."), ui.WARM
        elif result.status == RECALIBRATE:
            title, detail, color = "Recalibrer", ("L'éclairage ou le fond a changé :",
                                                  "retirez la main et appuyez sur b."), ui.DANGER
        elif not result.has_hand:
            title, detail, color = "Aucune main", ("Placez la main dans le cadre.",), ui.MUTED
        elif stabilizer.confirmed and len(stabilizer.history) == cfg.HISTORY_LENGTH:
            title, color = cfg.GESTURE_LABELS[stabilizer.confirmed], ui.ACCENT
            detail = (f"Commande : {cfg.COMMAND_LABELS[stabilizer.confirmed]}",)
        else:
            title, detail, color = "Analyse...", ("Gardez la main immobile.",), ui.TEXT
        ui.text(canvas, "Geste reconnu", 550, 504, 14, ui.MUTED)
        ui.text(canvas, title, 550, 530, 32, color, True)
        for i, line in enumerate(detail):
            ui.text(canvas, line, 550, 582 + i * 24, 16)
        _, votes = stabilizer.leader()
        ui.text(canvas, f"Votes concordants : {votes} / {cfg.HISTORY_LENGTH}", 550, 638, 13, ui.MUTED)
        ui.progress(canvas, 550, 664, 312, votes / cfg.HISTORY_LENGTH,
                    ui.ACCENT if votes >= cfg.MIN_VOTES else ui.WARM, 8)

    def _commands(self, canvas) -> None:
        ui.rounded(canvas, 900, 488, 356, 202, ui.CARD, 16)
        for i, gesture in enumerate(cfg.GESTURES):
            y = 496 + i * 38
            active = gesture == self.recognizer.stabilizer.confirmed
            if active:
                ui.rounded(canvas, 908, y, 340, 34, ui.ACCENT, 10)
            ui.text(canvas, cfg.GESTURE_LABELS[gesture], 924, y + 7, 16,
                    ui.BG if active else ui.TEXT, active)
            ui.text(canvas, cfg.COMMAND_LABELS[gesture], 1232, y + 7, 15,
                    ui.BG if active else ui.MUTED, active, "right")


def steps_figure(result, background: np.ndarray) -> np.ndarray:
    """Planche des étapes de traitement demandée pour le rapport."""
    views = (("1. Arrière-plan", background), ("2. ROI originale", result.roi),
             ("3. Différence", result.difference), ("4. Masque brut", result.raw_mask),
             ("5. Après morphologie", result.mask), ("6. Contour retenu", draw_contour(result.roi, result)),
             ("7. Silhouette 64 × 64", result.silhouette), ("8. HOG", hog_view(result.silhouette)))
    size, gap, caption = 260, 16, 34
    sheet = np.full((2 * (size + caption) + 3 * gap, 4 * size + 5 * gap, 3), 255, np.uint8)
    for i, (label, image) in enumerate(views):
        x = gap + (i % 4) * (size + gap)
        y = gap + (i // 4) * (size + caption + gap)
        ui.text(sheet, label, x, y + 4, 17, (48, 36, 31), True)
        method = cv2.INTER_NEAREST if image.shape[0] < size else cv2.INTER_AREA
        sheet[y + caption:y + caption + size, x:x + size] = ui.bgr(
            cv2.resize(image, (size, size), interpolation=method))
    return sheet


def load_bundle(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Modèle introuvable : {path}\nLancez d'abord train.py.")
    return joblib.load(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diaporama commandé par gestes")
    parser.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX)
    parser.add_argument("--model", type=Path, default=cfg.MODELS_DIR / cfg.FINAL_MODEL_FILE)
    args = parser.parse_args()

    app = GestureApp(load_bundle(args.model))
    camera = open_camera(args.camera)
    ui.open_window(WINDOW, WIDTH, HEIGHT)
    try:
        while True:
            frame = read_frame(camera)
            if frame is None:
                print("Image non reçue : la caméra a été déconnectée.")
                break
            result, canvas = app.step(frame)
            if not app.on_key(ui.show(WINDOW, canvas), result, canvas):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
