"""Étapes 8 et 9 : collecte des silhouettes normalisées.

    python collect_data.py

Touches : b calibrer | 1-5 geste | p participant | n session | Espace capturer
          a capture automatique | u annuler la dernière image | q quitter
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config as cfg
import ui
from features import read_image, session_of, write_image
from preprocessing import (NO_HAND, NOT_CALIBRATED, RECALIBRATE, HandSegmenter,
                           extract_roi, open_camera, read_frame)

WINDOW = "Collecte des gestes"
WIDTH, HEIGHT = 1120, 640
AUTO_INTERVAL = 0.35        # secondes entre deux essais automatiques


def difference_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Part de pixels différents par rapport à l'union (0 = identiques)."""
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a != b) / union if union else 0.0


class Collector:
    def __init__(self, dataset_dir: Path):
        self.root = dataset_dir
        self.segmenter = HandSegmenter()
        self.participant = self.session = self.gesture = 0
        self.auto = False
        self.last_try = 0.0
        self.saved: list[tuple[str, str, Path]] = []
        self.message, self.message_color = "Retirez la main puis appuyez sur b", ui.WARM
        self.flash = 0.0
        self.images: dict[tuple[str, str], list[tuple[str, np.ndarray]]] = {}
        for participant in cfg.PARTICIPANTS:
            for gesture in cfg.GESTURES:
                folder = self.root / participant / gesture
                folder.mkdir(parents=True, exist_ok=True)
                loaded = [(session_of(p), read_image(p)) for p in sorted(folder.glob("*.png"))]
                self.images[participant, gesture] = [i for i in loaded if i[1] is not None]

    @property
    def key(self) -> tuple[str, str]:
        return cfg.PARTICIPANTS[self.participant], cfg.GESTURES[self.gesture]

    def say(self, message: str, color=ui.MUTED) -> None:
        self.message, self.message_color = message, color

    def save(self, result) -> bool:
        """Enregistre la silhouette si elle est valide et assez différente."""
        if not result.has_hand:
            self.say({NOT_CALIBRATED: "Calibrez d'abord l'arrière-plan (b)",
                      NO_HAND: "Aucune main : rien n'est enregistré",
                      RECALIBRATE: "L'éclairage a changé : recalibrez (b)"}[result.status],
                     ui.DANGER)
            return False
        silhouette, known = result.silhouette, self.images[self.key]
        if any(difference_ratio(silhouette, old) < cfg.MIN_DIFFERENCE for _, old in known):
            self.say("Trop semblable : inclinez ou écartez un peu la main", ui.WARM)
            return False
        participant, gesture = self.key
        session = cfg.SESSIONS[self.session]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        name = f"p{participant[-2:]}_{session}_{gesture}_{stamp}.png"
        path = self.root / participant / gesture / name
        write_image(path, silhouette)
        known.append((session, silhouette))
        self.saved.append((participant, gesture, path))
        self.flash = time.time()
        self.say(f"Image {len(known)} enregistrée", ui.ACCENT)
        return True

    def undo(self) -> None:
        if not self.saved:
            self.say("Rien à annuler")
            return
        participant, gesture, path = self.saved.pop()
        path.unlink(missing_ok=True)
        self.images[participant, gesture].pop()
        self.say(f"Image supprimée : {cfg.GESTURE_LABELS[gesture]}", ui.WARM)

    def on_key(self, key: int, result) -> bool:
        """Traite une touche ; renvoie False pour quitter."""
        if key == ord("q"):
            return False
        if key == ord("b"):
            self.segmenter.calibrate(result.roi)
            self.say("Arrière-plan mémorisé : placez la main", ui.ACCENT)
        elif ord("1") <= key < ord("1") + len(cfg.GESTURES):
            self.gesture, self.auto = key - ord("1"), False
            self.say(f"Geste : {cfg.GESTURE_LABELS[self.key[1]]}")
        elif key == ord("p"):
            self.participant = (self.participant + 1) % len(cfg.PARTICIPANTS)
            self.auto = False
            self.say("Vérifiez que cette personne a donné son accord", ui.WARM)
        elif key == ord("n"):
            self.session, self.auto = (self.session + 1) % len(cfg.SESSIONS), False
            self.say("Nouvelle session : changez de moment ou de place, puis b", ui.WARM)
        elif key == ord("a"):
            self.auto = not self.auto
            self.say("Capture automatique : bougez doucement la main" if self.auto
                     else "Capture automatique arrêtée")
        elif key == ord("u"):
            self.undo()
        elif key == ord(" "):
            self.save(result)
        return True

    def step(self, frame: np.ndarray):
        result = self.segmenter.process(extract_roi(frame))
        now = time.time()
        if self.auto and now - self.last_try > AUTO_INTERVAL:
            self.last_try = now
            self.save(result)
            target = cfg.IMAGES_PER_GESTURE // len(cfg.SESSIONS)
            session = cfg.SESSIONS[self.session]
            if sum(s == session for s, _ in self.images[self.key]) >= target:
                self.auto = False
                self.say("Objectif de la session atteint : geste suivant", ui.ACCENT)
        return result, self.draw(frame, result)

    def draw(self, frame, result) -> np.ndarray:
        canvas = np.full((HEIGHT, WIDTH, 3), ui.BG, np.uint8)
        ui.text(canvas, "Collecte du dataset", 24, 14, 22, bold=True)
        if self.auto:
            ui.pill(canvas, "AUTO", 664, 14, ui.BG, ui.ACCENT)
        ui.draw_webcam(canvas, frame, result, 24, 56, 640, 480)
        if time.time() - self.flash < 0.15:
            ui.rounded(canvas, 24, 56, 640, 480, ui.ACCENT, 14, 5)
        ui.rounded(canvas, 24, 548, 640, 44, ui.CARD, 12)
        ui.text(canvas, self.message, 42, 560, 16, self.message_color, True)

        session = cfg.SESSIONS[self.session]
        participant = cfg.PARTICIPANTS[self.participant]
        ui.rounded(canvas, 688, 56, 408, 74, ui.CARD, 14)
        ui.text(canvas, participant.replace("_", " ").capitalize(), 708, 66, 20, bold=True)
        ui.text(canvas, f"Session {session[1:]}", 708, 98, 15, ui.MUTED)
        role = "test" if participant in cfg.TEST_PARTICIPANTS else "entraînement"
        ui.text(canvas, role, 1076, 98, 15, ui.WARM if role == "test" else ui.ACCENT,
                align="right")

        per_session = cfg.IMAGES_PER_GESTURE // len(cfg.SESSIONS)
        for i, gesture in enumerate(cfg.GESTURES):
            y = 142 + i * 58
            active = i == self.gesture
            ui.rounded(canvas, 688, y, 408, 50, ui.CARD_HI if active else ui.CARD, 12)
            if active:
                ui.rounded(canvas, 688, y, 408, 50, ui.ACCENT, 12, 2)
            items = self.images[participant, gesture]
            here = sum(s == session for s, _ in items)
            ui.text(canvas, f"{i + 1}", 706, y + 8, 17, ui.ACCENT, True)
            ui.text(canvas, cfg.GESTURE_LABELS[gesture], 732, y + 8, 16, bold=active)
            ui.text(canvas, f"session {here}/{per_session}   total {len(items)}/"
                            f"{cfg.IMAGES_PER_GESTURE}", 1080, y + 10, 13, ui.MUTED,
                    align="right")
            ui.progress(canvas, 732, y + 36, 348, here / per_session)

        for i, (label, image) in enumerate((("Masque", result.mask),
                                            ("Silhouette 64 × 64", result.silhouette))):
            x = 688 + i * 210
            ui.rounded(canvas, x, 436, 198, 156, ui.CARD, 12)
            ui.text(canvas, label, x + 99, 566, 13, ui.MUTED, align="center")
            if image is not None:
                ui.paste(canvas, image, x + 39, 442, 120, 120, 6, cv2.INTER_NEAREST)
        ui.text(canvas, "b calibrer   1-5 geste   p participant   n session   "
                        "Espace capturer   a auto   u annuler   q quitter",
                WIDTH // 2, 606, 14, ui.MUTED, align="center")
        return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Collecte les silhouettes 64 x 64")
    parser.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX)
    parser.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    args = parser.parse_args()

    camera = open_camera(args.camera)
    collector = Collector(args.dataset)
    ui.open_window(WINDOW, WIDTH, HEIGHT)
    try:
        while True:
            frame = read_frame(camera)
            if frame is None:
                print("Image non reçue : la caméra a été déconnectée.")
                break
            result, canvas = collector.step(frame)
            if not collector.on_key(ui.show(WINDOW, canvas), result):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"{len(collector.saved)} nouvelles images enregistrées dans {args.dataset}")


if __name__ == "__main__":
    main()
