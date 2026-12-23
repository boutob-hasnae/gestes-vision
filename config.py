"""Paramètres centraux du projet.

Tous les modules lisent leurs réglages ici : la collecte, l'entraînement et
l'application utilisent donc exactement la même chaîne de traitement.
"""
from pathlib import Path

# --- Dossiers ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
GALLERY_DIR = ROOT / "assets" / "gallery"

# --- Caméra -----------------------------------------------------------------
CAMERA_INDEX = 0            # essayer 1 ou 2 si la mauvaise webcam s'ouvre
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
MIRROR = True               # effet miroir, plus naturel devant l'écran

# --- Région d'intérêt (ROI) : carré de 300 x 300 dans une image 640 x 480 ----
ROI_X1, ROI_Y1 = 310, 60
ROI_SIZE = 300
ROI_X2, ROI_Y2 = ROI_X1 + ROI_SIZE, ROI_Y1 + ROI_SIZE

# --- Segmentation -----------------------------------------------------------
THRESHOLD = 30              # seuil T sur la différence absolue (tester 15/30/50)
BLUR_KERNEL = 5             # noyau gaussien : 3 ou 5
MORPH_KERNEL = 3            # noyau morphologique : 3 ou 5
MIN_HAND_AREA = 4000        # aire minimale du contour, en pixels
MAX_HAND_RATIO = 0.80       # au-delà : l'éclairage a changé, il faut recalibrer
NORMALIZED_SIZE = 64        # silhouette finale 64 x 64

# --- Gestes -----------------------------------------------------------------
GESTURES = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]
GESTURE_LABELS = {
    "fist": "Poing fermé",
    "one_finger": "Index levé",
    "two_fingers": "Deux doigts",
    "open_hand": "Main ouverte",
    "thumbs_up": "Pouce levé",
}
COMMAND_LABELS = {
    "fist": "Pause",
    "one_finger": "Sélectionner",
    "two_fingers": "Suivant",
    "open_hand": "Lecture",
    "thumbs_up": "Valider",
}

# --- Dataset ----------------------------------------------------------------
PARTICIPANTS = ["participant_01", "participant_02", "participant_03"]
TRAIN_PARTICIPANTS = ["participant_01", "participant_02"]
TEST_PARTICIPANTS = ["participant_03"]      # jamais utilisé pour les réglages
SESSIONS = ["s1", "s2"]
IMAGES_PER_GESTURE = 50                     # minimum par participant et par geste
MIN_DIFFERENCE = 0.04       # différence minimale avec les images déjà gardées

# --- Caractéristiques -------------------------------------------------------
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}

# --- Modèles ----------------------------------------------------------------
KNN_PARAMS = {"n_neighbors": 5}
SVM_PARAMS = {"kernel": "rbf", "C": 10, "gamma": "scale"}
MODELS = {                  # nom : (représentation, classificateur)
    "M1": ("pixels", "knn"),
    "M2": ("pixels", "svm"),
    "M3": ("hog", "knn"),
    "M4": ("hog", "svm"),
}
MODEL_LABELS = {
    "M1": "Pixels + k-NN",
    "M2": "Pixels + SVM",
    "M3": "HOG + k-NN",
    "M4": "HOG + SVM",
}
FINAL_MODEL = "M4"          # fixé à l'avance, comme demandé dans l'énoncé
FINAL_MODEL_FILE = "final_model.joblib"

# --- Stabilisation temps réel -----------------------------------------------
HISTORY_LENGTH = 5          # nombre de prédictions conservées
MIN_VOTES = 3               # majorité requise
REARM_FRAMES = 3            # images sans main avant de réarmer la commande
SLIDE_SECONDS = 3.0         # durée d'une photo pendant la lecture
