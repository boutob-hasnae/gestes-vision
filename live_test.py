"""Partie 8 : tests guidés du système complet, avec enregistrement des résultats.

    python live_test.py --participant connu     (participant 01 ou 02)
    python live_test.py --participant nouveau   (participant 03)

Touches : b calibrer | Espace lancer l'essai | r refaire le précédent
          n passer | q terminer
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config as cfg
import ui
from app import FpsMeter, Recognizer, load_bundle
from preprocessing import RECALIBRATE, open_camera, read_frame

WINDOW = "Tests du système"
WIDTH, HEIGHT = 1080, 600
COUNTDOWN, DURATION = 1.5, 2.0
NO_HAND, SEGMENTATION_FAILED, UNCONFIRMED = "aucune_main", "echec_segmentation", "non_confirme"
SCENARIOS = {               # nom : (consigne, nombre de répétitions par geste)
    "normal": ("Conditions normales", 3),
    "rotation": ("Inclinez légèrement la main", 1),
    "distance": ("Éloignez ou rapprochez la main", 1),
    "eclairage": ("Changez l'éclairage, sans recalibrer", 1),
    "nouveau_fond": ("Changez le fond, puis recalibrez (b)", 1),
}
FIELDS = ["participant", "scenario", "essai", "attendu", "reconnu", "correct", "fps", "date"]
LABELS = {**cfg.GESTURE_LABELS, NO_HAND: "Aucune main",
          SEGMENTATION_FAILED: "Échec de segmentation", UNCONFIRMED: "Non confirmé"}


def build_plan() -> list[tuple[str, int, str]]:
    plan = [(scenario, trial, gesture)
            for scenario, (_, repeats) in SCENARIOS.items()
            for trial in range(1, repeats + 1) for gesture in cfg.GESTURES]
    return plan + [("aucune_main", trial, NO_HAND) for trial in range(1, 4)]


def verdict(expected: str, confirmed: str | None, hand_frames: int, recalibrate_frames: int,
            total: int) -> str:
    """Résultat d'un essai. Un échec de segmentation compte comme une erreur."""
    if confirmed:
        return confirmed
    if recalibrate_frames > total / 2:
        return SEGMENTATION_FAILED
    if hand_frames > total / 2:
        return UNCONFIRMED
    return NO_HAND if expected == NO_HAND else SEGMENTATION_FAILED


class LiveTest:
    def __init__(self, bundle: dict, participant: str, path: Path):
        self.recognizer = Recognizer(bundle)
        self.participant, self.path = participant, path
        self.plan, self.position = build_plan(), 0
        self.rows: dict[int, dict] = {}
        self.fps = FpsMeter()
        self.started: float | None = None
        self.running = False

    @property
    def finished(self) -> bool:
        return self.position >= len(self.plan)

    def begin(self) -> None:
        if self.recognizer.segmenter.calibrated and self.started is None and not self.finished:
            self.started, self.running = time.time(), False

    def step(self, frame: np.ndarray):
        if self.started is not None and not self.running \
                and time.time() - self.started >= COUNTDOWN:
            self.running = True
            self.recognizer.stabilizer = type(self.recognizer.stabilizer)()
            self.first, self.hands, self.bad, self.total = None, 0, 0, 0
        result, confirmed = self.recognizer.process(frame)
        self.fps.tick()
        if self.running:
            self.first = self.first or confirmed
            self.total += 1
            self.hands += result.has_hand
            self.bad += result.status == RECALIBRATE
            if time.time() - self.started >= COUNTDOWN + DURATION:
                self._record()
        return result, self.draw(frame, result)

    def _record(self) -> None:
        scenario, trial, expected = self.plan[self.position]
        found = verdict(expected, self.first, self.hands, self.bad, self.total)
        self.rows[self.position] = {
            "participant": self.participant, "scenario": scenario, "essai": trial,
            "attendu": expected, "reconnu": found, "correct": int(found == expected),
            "fps": f"{self.fps.value:.1f}", "date": datetime.now().isoformat(timespec="seconds")}
        self.position += 1
        self.started, self.running = None, False
        self.write()

    def write(self) -> None:
        """Sauvegarde après chaque essai : rien n'est perdu en cas d'arrêt."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, FIELDS, delimiter=";")
            writer.writeheader()
            writer.writerows(self.rows[i] for i in sorted(self.rows))

    def on_key(self, key: int, result) -> bool:
        if key == ord("q"):
            return False
        if key == ord("b") and self.started is None:
            self.recognizer.segmenter.calibrate(result.roi)
        elif key == ord(" "):
            self.begin()
        elif key == ord("n") and self.started is None:
            self.position = min(self.position + 1, len(self.plan))
        elif key == ord("r") and self.started is None:
            self.position = max(self.position - 1, 0)
        return True

    def draw(self, frame, result) -> np.ndarray:
        canvas = np.full((HEIGHT, WIDTH, 3), ui.BG, np.uint8)
        ui.text(canvas, f"Tests · participant {self.participant}", 24, 14, 22, bold=True)
        ui.pill(canvas, f"{self.fps.value:.0f} FPS", WIDTH - 24, 14)
        ui.draw_webcam(canvas, frame, result, 24, 58, 640, 480)
        ui.rounded(canvas, 688, 58, 368, 300, ui.CARD, 16)
        if self.finished:
            ui.text(canvas, "Tests terminés", 712, 80, 26, ui.ACCENT, True)
            ui.text(canvas, "Appuyez sur q pour quitter.", 712, 124, 16)
        else:
            scenario, trial, expected = self.plan[self.position]
            instruction = SCENARIOS.get(scenario, ("Laissez le cadre vide", 1))[0]
            ui.text(canvas, f"Essai {self.position + 1} / {len(self.plan)}", 712, 76, 14, ui.MUTED)
            ui.text(canvas, LABELS[expected], 712, 102, 28, ui.ACCENT, True)
            ui.text(canvas, instruction, 712, 150, 15)
            if not self.recognizer.segmenter.calibrated:
                status, color = "Retirez la main, puis b", ui.WARM
            elif self.started is None:
                status, color = "Espace pour commencer", ui.TEXT
            elif not self.running:
                status, color = "Préparez-vous...", ui.WARM
            else:
                status, color = "Mesure en cours", ui.ACCENT
                ui.progress(canvas, 712, 330, 320,
                            (time.time() - self.started - COUNTDOWN) / DURATION, height=8)
            ui.text(canvas, status, 712, 286, 18, color, True)
        ui.rounded(canvas, 688, 372, 368, 166, ui.CARD, 16)
        good = sum(r["correct"] for r in self.rows.values())
        ui.text(canvas, f"Réussis : {good} / {len(self.rows)}", 712, 388, 18, bold=True)
        for i, index in enumerate(sorted(self.rows)[-4:]):
            row = self.rows[index]
            ui.text(canvas, f"{LABELS[row['attendu']]} : {LABELS[row['reconnu']]}", 712, 422 + i * 26,
                    14, ui.ACCENT if row["correct"] else ui.DANGER)
        ui.text(canvas, "b calibrer    Espace lancer    r refaire le précédent    n passer    "
                        "q terminer", WIDTH // 2, 560, 14, ui.MUTED, align="center")
        return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Tests guidés en temps réel")
    parser.add_argument("--participant", choices=("connu", "nouveau"), required=True)
    parser.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX)
    parser.add_argument("--model", type=Path, default=cfg.MODELS_DIR / cfg.FINAL_MODEL_FILE)
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = cfg.OUTPUTS_DIR / "tests" / f"tests_{args.participant}_{stamp}.csv"
    session = LiveTest(load_bundle(args.model), args.participant, path)
    camera = open_camera(args.camera)
    ui.open_window(WINDOW, WIDTH, HEIGHT)
    try:
        while True:
            frame = read_frame(camera)
            if frame is None:
                print("Image non reçue : la caméra a été déconnectée.")
                break
            result, canvas = session.step(frame)
            if not session.on_key(ui.show(WINDOW, canvas), result):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    if session.rows:
        good = sum(r["correct"] for r in session.rows.values())
        print(f"{good}/{len(session.rows)} essais réussis. Résultats : {path}")


if __name__ == "__main__":
    main()
