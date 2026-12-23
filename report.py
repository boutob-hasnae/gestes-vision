"""Assemble le rapport technique Word à partir de VOS résultats.

    python report.py        -> rapport/Rapport_gestes.docx

Tableaux, figures et chiffres viennent des dossiers dataset/ et outputs/. Tout ce
qui manque apparaît en rouge dans le document et dans la console.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import config as cfg
from features import load_dataset
from live_test import LABELS, SCENARIOS

BLUE, RED, GREY = RGBColor(0x1F, 0x5F, 0xAE), RGBColor(0xC0, 0x26, 0x2D), RGBColor(0x66, 0x70, 0x85)
SCENARIO_NAMES = {"normal": "Conditions normales", "rotation": "Légère rotation",
                  "distance": "Variation de distance", "eclairage": "Changement d'éclairage",
                  "nouveau_fond": "Nouvel arrière-plan recalibré", "aucune_main": "Absence de main"}


def fr(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


class Report:
    def __init__(self, outputs: Path):
        self.outputs, self.missing, self.figure_count = outputs, [], 0
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.3)
        section.top_margin = section.bottom_margin = Cm(2.2)
        self._style("Normal", 11, after=6)
        self.doc.styles["Normal"].paragraph_format.line_spacing = 1.12
        self._style("Title", 26, BLUE, True, 0, 6)
        self._style("Heading 1", 17, BLUE, True, 18, 6)
        self._style("Heading 2", 13, BLUE, True, 12, 4)
        self._style("Caption", 9.5, GREY, False, 2, 10)
        self._page_number(section.footer.paragraphs[0])

    def _style(self, name, size, color=None, bold=False, before=0, after=0) -> None:
        style = self.doc.styles[name]
        style.font.name, style.font.size, style.font.bold = "Calibri", Pt(size), bold
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for key in list(fonts.attrib):
            if "Theme" in key or "theme" in key:
                del fonts.attrib[key]
        for key in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(key), "Calibri")
        if color is not None:
            style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    @staticmethod
    def _page_number(paragraph) -> None:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for kind, value in (("begin", None), (None, "PAGE"), ("end", None)):
            run = paragraph.add_run()
            element = OxmlElement("w:fldChar" if kind else "w:instrText")
            if kind:
                element.set(qn("w:fldCharType"), kind)
            else:
                element.text = value
            run._r.append(element)

    def h1(self, value): self.doc.add_heading(value, 1)
    def h2(self, value): self.doc.add_heading(value, 2)
    def p(self, value): return self.doc.add_paragraph(value)

    def bullets(self, items) -> None:
        for item in items:
            self.doc.add_paragraph(item, style="List Bullet")

    def todo(self, value: str) -> None:
        """Élément manquant, visible en rouge."""
        self.missing.append(value)
        run = self.doc.add_paragraph().add_run(f"[À COMPLÉTER : {value}]")
        run.font.color.rgb, run.font.bold = RED, True

    def field(self, label: str, value: str, hint: str) -> None:
        paragraph = self.doc.add_paragraph()
        paragraph.add_run(f"{label} : ").bold = True
        if value:
            paragraph.add_run(value)
        else:
            self.missing.append(hint)
            run = paragraph.add_run(f"[À COMPLÉTER : {hint}]")
            run.font.color.rgb = RED

    def figure(self, name: str, caption: str, width: float, hint: str) -> bool:
        path = self.outputs / name
        if not path.exists():
            self.todo(hint)
            return False
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.space_after = Pt(0)
        shape = paragraph.add_run().add_picture(str(path), width=Cm(width))
        shape._inline.docPr.set("descr", caption)
        self.figure_count += 1
        text = self.doc.add_paragraph(f"Figure {self.figure_count}. {caption}", style="Caption")
        text.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return True

    def table(self, header: list[str], rows: list[list], widths: list[float],
              bold_row: int | None = None, numeric_from: int = 1) -> None:
        table = self.doc.add_table(rows=1, cols=len(header))
        table.style, table.autofit = "Table Grid", False
        for column, width in zip(table.columns, widths):
            column.width = Cm(width)
        for i, row in enumerate([header] + rows):
            cells = table.rows[0].cells if i == 0 else table.add_row().cells
            for j, value in enumerate(row):
                cell = cells[j]
                cell.width = Cm(widths[j])
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.keep_with_next = i < len(rows) and len(rows) < 15
                if j >= numeric_from:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = paragraph.add_run(str(value))
                run.font.size = Pt(10)
                run.font.bold = i == 0 or i - 1 == bold_row
                if i == 0:
                    shading = OxmlElement("w:shd")
                    for key, val in (("val", "clear"), ("color", "auto"), ("fill", "DCE8F7")):
                        shading.set(qn(f"w:{key}"), val)
                    cell._tc.get_or_add_tcPr().append(shading)
        repeat = OxmlElement("w:tblHeader")
        table.rows[0]._tr.get_or_add_trPr().append(repeat)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)


def read_tests(folder: Path) -> list[dict]:
    """Dernière série de tests de chaque participant."""
    rows = []
    for participant in ("connu", "nouveau"):
        files = sorted(folder.glob(f"tests_{participant}_*.csv"))
        if files:
            with files[-1].open(encoding="utf-8-sig", newline="") as file:
                rows += list(csv.DictReader(file, delimiter=";"))
    return rows


# ---------------------------------------------------------------- Sections
def cover(r: Report, infos: dict) -> None:
    r.doc.add_paragraph(infos.get("titre") or "Rapport technique", style="Title")
    r.p("Mini-projet de vision artificielle, rapport technique")
    for key, label in (("etablissement", "Établissement"), ("filiere", "Filière")):
        if infos.get(key):
            r.field(label, infos[key], "")
    r.field("Membres du groupe", ", ".join(infos.get("membres", [])),
            "noms et prénoms de tous les membres")
    r.field("Dépôt Git", infos.get("lien_git", ""), "lien du dépôt")
    r.field("Dataset et modèles (accès privé)", infos.get("lien_dataset_modeles", ""),
            "lien privé vers le dataset et les modèles")


def processing(r: Report) -> None:
    r.h1("1. Objectif")
    r.p("L'application reconnaît cinq gestes de la main dans un flux webcam et s'en sert pour "
        "commander un diaporama. Elle détecte aussi l'absence de main. La solution utilise "
        "uniquement OpenCV, NumPy, Scikit-image et Scikit-learn, sans réseau de neurones ni "
        "détecteur préentraîné.")
    r.h1("2. Chaîne de traitement")
    kernel = f"{cfg.MORPH_KERNEL} × {cfg.MORPH_KERNEL}"
    r.table(["Étape", "Méthode", "Réglage"], [
        ["Acquisition", "cv2.VideoCapture, image en miroir", f"{cfg.FRAME_WIDTH} × {cfg.FRAME_HEIGHT}"],
        ["ROI", "Découpage NumPy, avant toute annotation", f"{cfg.ROI_SIZE} × {cfg.ROI_SIZE}"],
        ["Prétraitement", "Niveaux de gris, filtre gaussien", f"{cfg.BLUR_KERNEL} × {cfg.BLUR_KERNEL}"],
        ["Segmentation", "Différence absolue avec le fond, seuil binaire", f"T = {cfg.THRESHOLD}"],
        ["Morphologie", "Ouverture, puis fermeture", kernel],
        ["Extraction", "Plus grand contour externe", f"aire ≥ {cfg.MIN_HAND_AREA} px"],
        ["Normalisation", "Proportions conservées, INTER_NEAREST, centrage",
         f"{cfg.NORMALIZED_SIZE} × {cfg.NORMALIZED_SIZE}"],
    ], [3.4, 9.0, 4.0], numeric_from=2)
    r.p("L'arrière-plan est mémorisé avec la touche b lorsque la ROI est vide. Aucune segmentation "
        "n'a lieu avant cette calibration. L'ouverture supprime les petites régions parasites et "
        "la fermeture comble les petits trous. Le contour retenu est redessiné seul, ce qui exclut "
        "les autres régions. Si le contour couvre plus de "
        f"{cfg.MAX_HAND_RATIO:.0%} de la ROI, l'application considère que l'éclairage ou le fond a "
        "changé et demande une nouvelle calibration.".replace("%", " %"))
    r.figure("captures/etapes_open_hand.png", "Étapes de traitement, de l'arrière-plan au descripteur HOG",
             16, "captures des étapes (app.py, touche a)")
    r.h2("Choix du seuil et des noyaux")
    if r.figure("figures/segmentation_parametres.png",
                "Comparaison des seuils, des filtres gaussiens et des noyaux morphologiques", 12.5,
                "comparaison des réglages (compare_segmentation.py)"):
        r.todo("justifier les réglages retenus d'après cette figure")


def dataset(r: Report, data) -> None:
    r.h1("3. Dataset")
    if data is None:
        r.todo("collecter le dataset (collect_data.py)")
        return
    rows = []
    for participant in cfg.PARTICIPANTS:
        mine = data.participants == participant
        role = "Test" if participant in cfg.TEST_PARTICIPANTS else "Entraînement"
        rows.append([participant.replace("_", " ").capitalize(), role]
                    + [int(np.sum(mine & (data.y == g))) for g in cfg.GESTURES]
                    + [int(mine.sum()), len(set(data.sessions[mine]))])
    r.table(["Participant", "Rôle"] + [cfg.GESTURE_LABELS[g] for g in cfg.GESTURES]
            + ["Total", "Sessions"], rows, [2.9, 2.6, 1.5, 1.4, 1.5, 1.7, 1.5, 1.4, 1.9])
    r.p(f"Le dataset contient {len(data.y)} silhouettes PNG de 64 × 64 pixels. Seules les images "
        "où une main est correctement segmentée sont enregistrées. Une silhouette trop proche "
        f"d'une image existante (moins de {cfg.MIN_DIFFERENCE:.0%} de pixels différents) est "
        "refusée. Les personnes sont désignées par un numéro et les images ne sont "
        "pas publiées.".replace("%", " %"))
    r.figure("figures/exemples_dataset.png", "Exemples de silhouettes pour chaque geste", 15,
             "exemples du dataset (features.py)")
    r.todo("décrire les conditions de collecte (lieux, dates des sessions, accord des participants)")


def features(r: Report, metrics: dict | None) -> None:
    r.h1("4. Caractéristiques et modèles")
    r.p("Deux représentations sont calculées sur les mêmes silhouettes, dans le même ordre. Les pixels "
        "bruts donnent 4 096 valeurs comprises entre 0 et 1. Le descripteur HOG donne "
        "7 × 7 blocs × 4 cellules × 9 orientations = 1 764 valeurs (cellules de 8 × 8 pixels, blocs de "
        "2 × 2 cellules, normalisation L2-Hys).")
    r.figure("figures/hog_par_geste.png", "Silhouette et descripteur HOG pour chacun des gestes", 16,
             "visualisation HOG (features.py)")
    if metrics:
        r.table(["Modèle", "Configuration", "Paramètres"],
                [[n, m["label"], ", ".join(f"{k}={v}" for k, v in m["params"].items())]
                 for n, m in metrics["models"].items()], [2.2, 5.0, 9.2], numeric_from=9)
        r.p(f"L'entraînement utilise {metrics['train_images']} images des participants 01 et 02. Le "
            f"participant 03 ({metrics['test_images']} images) sert uniquement au test. "
            + ("Les paramètres et le modèle final ont été choisis sur une session de validation "
               "issue des participants d'entraînement, puis les modèles ont été réentraînés sur "
               "toutes les données d'entraînement." if metrics["tuned"] else
               "Les paramètres sont ceux de l'énoncé et le modèle final M4 a été fixé avant le test."))


def top_confusions(model: dict, gestures: list[str], count: int = 3) -> list[tuple[int, str, str]]:
    matrix = model["confusion"]
    pairs = [(matrix[i][j], gestures[i], gestures[j]) for i in range(len(gestures))
             for j in range(len(gestures)) if i != j and matrix[i][j]]
    return sorted(pairs, reverse=True)[:count]


def results(r: Report, metrics: dict | None) -> None:
    r.h1("5. Résultats comparatifs")
    if not metrics:
        r.todo("lancer train.py puis evaluate.py")
        return
    models, final = metrics["models"], metrics["final_model"]
    r.table(["Modèle", "Accuracy", "Précision", "Rappel", "F1 macro", "Temps (ms)"],
            [[f"{n} · {m['label']}"] + [fr(m[k]) for k in ("accuracy", "precision", "recall", "f1")]
             + [fr(m["ms"], 2)] for n, m in models.items()],
            [5.4, 2.2, 2.2, 2.2, 2.2, 2.2], bold_row=list(models).index(final))
    r.p("Précision, rappel et F1 sont des moyennes macro. Le temps inclut l'extraction des "
        f"caractéristiques et la prédiction d'une image. Le modèle final, {final}, est en gras.")
    r.figure("figures/comparaison_modeles.png", "F1-score et temps d'inférence des quatre modèles", 16,
             "graphique comparatif (evaluate.py)")
    r.figure("figures/matrices_confusion.png", "Matrices de confusion sur le participant de test", 15,
             "matrices de confusion (evaluate.py)")
    r.h2("Impact de la représentation et du classificateur")
    f1 = {n: m["f1"] for n, m in models.items()}
    r.bullets([
        f"Passer des pixels à HOG fait varier le F1 de {fr(f1['M1'])} à {fr(f1['M3'])} avec k-NN, "
        f"et de {fr(f1['M2'])} à {fr(f1['M4'])} avec SVM.",
        f"Passer de k-NN à SVM fait varier le F1 de {fr(f1['M1'])} à {fr(f1['M2'])} sur les pixels, "
        f"et de {fr(f1['M3'])} à {fr(f1['M4'])} sur HOG.",
        "Les pixels bruts dépendent de la position exacte de chaque point. HOG décrit la direction "
        "des bords dans de petites zones : il tolère mieux les légers décalages.",
        "k-NN compare chaque image à toutes les images d'entraînement. SVM ne garde que ses "
        "vecteurs de support.",
    ])
    r.h2("Erreurs du modèle final")
    confusions = top_confusions(models[final], metrics["gestures"])
    if confusions:
        r.p("Confusions les plus fréquentes : " + " ; ".join(
            f"{cfg.GESTURE_LABELS[a]} prédit {cfg.GESTURE_LABELS[b]} ({n} fois)"
            for n, a, b in confusions) + ".")
        r.figure("figures/erreurs.png", "Silhouettes mal classées par le modèle final", 15,
                 "silhouettes mal classées (evaluate.py)")
        r.todo("expliquer ces erreurs en regardant les silhouettes (doigts collés, inclinaison, ombre...)")
    else:
        r.p("Le modèle final n'a fait aucune erreur sur le participant de test.")


def application(r: Report) -> None:
    r.h1("6. Application en temps réel")
    r.p(f"L'application conserve les {cfg.HISTORY_LENGTH} dernières prédictions et confirme un geste "
        f"lorsque {cfg.MIN_VOTES} d'entre elles au moins concordent. La commande part une seule fois par "
        "nouveau geste. Le retrait de la main vide l'historique et réarme la commande après "
        f"{cfg.REARM_FRAMES} images sans main, pour qu'une seule image mal segmentée ne la répète pas. "
        "Sans main, le classificateur n'est pas appelé.")
    effects = {"fist": "Arrête le défilement", "one_finger": "Agrandit la photo, ou annule la sélection",
               "two_fingers": "Affiche la photo suivante", "open_hand": "Lance le défilement automatique",
               "thumbs_up": "Ajoute la photo aux favoris"}
    r.table(["Geste", "Commande", "Effet"], [[cfg.GESTURE_LABELS[g], cfg.COMMAND_LABELS[g], effects[g]]
                                             for g in cfg.GESTURES], [4.2, 3.8, 8.4], numeric_from=9)
    for gesture in cfg.GESTURES:
        r.figure(f"captures/app_{gesture}.png", f"Reconnaissance du geste « {cfg.GESTURE_LABELS[gesture]} »",
                 15, f"capture du geste {cfg.GESTURE_LABELS[gesture]} (app.py, touche a)")
    r.figure("captures/app_aucune_main.png", "Absence de main détectée", 15,
             "capture sans main (app.py, touche a)")


def live(r: Report, rows: list[dict], infos: dict) -> None:
    r.h1("7. Tests en temps réel")
    r.field("Matériel", infos.get("materiel", ""), "ordinateur et webcam utilisés")
    present = {row["participant"] for row in rows}
    for participant in ("connu", "nouveau"):
        if participant not in present:
            r.todo(f"tests du participant {participant} (live_test.py --participant {participant})")
    if not rows:
        return
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        for key in ((row["scenario"], row["participant"]), ("total", row["participant"])):
            counts[key][0] += int(row["correct"])
            counts[key][1] += 1

    def cell(scenario, participant):
        good, total = counts[scenario, participant]
        return f"{good} / {total}" if total else "non testé"
    names = list(SCENARIOS) + ["aucune_main"]
    r.table(["Situation", "Participant connu", "Nouveau participant"],
            [[SCENARIO_NAMES[s], cell(s, "connu"), cell(s, "nouveau")] for s in names]
            + [["Total", cell("total", "connu"), cell("total", "nouveau")]],
            [7.4, 4.5, 4.5], bold_row=len(names))
    failed = sum(row["reconnu"] == "echec_segmentation" for row in rows)
    fps = np.mean([float(row["fps"]) for row in rows])
    r.p(f"Chaque valeur indique le nombre d'essais réussis. Les échecs de segmentation ({failed} sur "
        f"{len(rows)} essais) comptent comme des erreurs. Le débit moyen mesuré est de {fr(fps, 1)} FPS.")
    r.h2("Détail des essais")
    r.p("Geste reconnu à chaque essai, avec le nombre d'essais concernés.")

    def recognized(scenario, expected, participant):
        found = Counter(LABELS[row["reconnu"]] for row in rows if row["participant"] == participant
                        and row["scenario"] == scenario and row["attendu"] == expected)
        return ", ".join(f"{label} ({n})" for label, n in found.most_common()) or "non testé"
    cases = list(dict.fromkeys((row["scenario"], row["attendu"]) for row in rows))
    r.table(["Situation", "Geste attendu", "Reconnu, participant connu", "Reconnu, nouveau participant"],
            [[SCENARIO_NAMES[s], LABELS[g], recognized(s, g, "connu"), recognized(s, g, "nouveau")]
             for s, g in cases], [5.4, 3.0, 4.0, 4.0], numeric_from=9)


def limits(r: Report) -> None:
    r.h1("8. Analyse des limites")
    r.p("Certaines limites découlent directement des méthodes utilisées :")
    r.bullets([
        "La soustraction de fond suppose une caméra fixe et un éclairage stable. Une ombre ou un "
        "réglage automatique de l'exposition modifie la différence et peut déformer le masque.",
        "Une peau et un fond de même niveau de gris se confondent, car la couleur n'est pas utilisée.",
        "La silhouette ne garde que le contour : un doigt replié devant la paume est invisible.",
        "HOG n'est pas invariant à la rotation. Une main très inclinée s'éloigne des exemples appris.",
        "La taille de l'avant-bras visible change le cadrage de la silhouette normalisée.",
        "Le classificateur choisit toujours l'un des cinq gestes, même devant un geste inconnu.",
        "Le test porte sur une seule personne : le score ne garantit pas le même résultat pour tous.",
    ])
    r.todo("indiquer les limites observées pendant vos tests, avec des exemples")
    r.h1("9. Conclusion")
    r.todo("conclure en quelques phrases : résultat obtenu, difficulté principale, amélioration envisagée")


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble le rapport Word")
    parser.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    parser.add_argument("--outputs", type=Path, default=cfg.OUTPUTS_DIR)
    parser.add_argument("--destination", type=Path, default=cfg.ROOT / "rapport" / "Rapport_gestes.docx")
    args = parser.parse_args()

    infos = json.loads((cfg.ROOT / "rapport_infos.json").read_text(encoding="utf-8"))
    metrics_path = args.outputs / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    try:
        data = load_dataset(args.dataset)
    except SystemExit:
        data = None

    report = Report(args.outputs)
    cover(report, infos)
    processing(report)
    dataset(report, data)
    features(report, metrics)
    results(report, metrics)
    application(report)
    live(report, read_tests(args.outputs / "tests"), infos)
    limits(report)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        report.doc.save(args.destination)
    except PermissionError:
        raise SystemExit(f"Fermez {args.destination.name} dans Word, puis relancez report.py.")
    print(f"Rapport créé : {args.destination}")
    if report.missing:
        print(f"\nIl reste {len(report.missing)} éléments à compléter (en rouge dans le document) :")
        for item in report.missing:
            print("  -", item)


if __name__ == "__main__":
    main()
