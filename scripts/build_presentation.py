#!/usr/bin/env python3
"""Build the final seven-minute course presentation as a 16:9 PowerPoint."""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "presentation"
FIG = ROOT / "docs" / "final_report" / "source" / "fig"
OUTPUT = OUT_DIR / "2 - Presentation - Fire and Flame Detection in Images.pptx"

SW = Inches(13.333)
SH = Inches(7.5)

NAVY = "081423"
NAVY_2 = "10243A"
NAVY_3 = "17334D"
WHITE = "F7F8FA"
MUTED = "AEBCCB"
ORANGE = "FF6B35"
AMBER = "FFB000"
CYAN = "47C5D5"
GREEN = "36C98F"
RED = "F45B69"
GRAY = "718096"
INK = "17202B"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_background(slide, color=NAVY):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def shape(slide, kind, x, y, w, h, fill, line=None, radius=True):
    obj = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    obj.fill.solid()
    obj.fill.fore_color.rgb = rgb(fill)
    obj.line.color.rgb = rgb(line or fill)
    obj.line.width = Pt(0.8)
    return obj


def textbox(slide, text, x, y, w, h, size=20, color=WHITE, bold=False,
            font="Aptos", align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
            margin=0.04, line_spacing=1.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    p = frame.paragraphs[0]
    p.text = text
    p.alignment = align
    p.line_spacing = line_spacing
    # PowerPoint may split manual line breaks into several runs. Format every
    # run so LibreOffice and PowerPoint render multiline text consistently.
    for run in p.runs:
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
    return box


def rich_textbox(slide, paragraphs, x, y, w, h, size=18, color=WHITE,
                 bullet_color=ORANGE, gap=8, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = Inches(0.05)
    frame.margin_right = Inches(0.02)
    frame.margin_top = Inches(0.02)
    frame.vertical_anchor = valign
    for index, item in enumerate(paragraphs):
        if isinstance(item, tuple):
            marker, heading, body = item
        else:
            marker, heading, body = "•", "", item
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.05
        p.level = 0
        r = p.add_run()
        r.text = f"{marker} "
        r.font.name = "Aptos"
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = rgb(bullet_color)
        if heading:
            r = p.add_run()
            r.text = heading
            r.font.name = "Aptos"
            r.font.size = Pt(size)
            r.font.bold = True
            r.font.color.rgb = rgb(color)
        r = p.add_run()
        r.text = body
        r.font.name = "Aptos"
        r.font.size = Pt(size)
        r.font.color.rgb = rgb(color)
    return box


def add_image_cover(slide, path, x, y, w, h):
    path = str(path)
    with Image.open(path) as image:
        iw, ih = image.size
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    source = iw / ih
    target = w / h
    if source > target:
        visible = target / source
        crop = (1 - visible) / 2
        pic.crop_left = crop
        pic.crop_right = crop
    else:
        visible = source / target
        crop = (1 - visible) / 2
        pic.crop_top = crop
        pic.crop_bottom = crop
    return pic


def add_image_contain(slide, path, x, y, w, h):
    path = str(path)
    with Image.open(path) as image:
        iw, ih = image.size
    source = iw / ih
    target = w / h
    if source > target:
        rw = w
        rh = w / source
        rx, ry = x, y + (h - rh) / 2
    else:
        rh = h
        rw = h * source
        rx, ry = x + (w - rw) / 2, y
    return slide.shapes.add_picture(path, Inches(rx), Inches(ry), Inches(rw), Inches(rh))


def footer(slide, number, presenter, source="D-Fire • held-out test results unless noted"):
    shape(slide, MSO_SHAPE.RECTANGLE, 0.0, 7.23, 13.333, 0.27, NAVY_2, NAVY_2)
    textbox(slide, f"{number:02d}", 0.34, 7.25, 0.45, 0.17, 9, MUTED, True)
    textbox(slide, source, 0.83, 7.25, 5.4, 0.17, 8.5, MUTED)
    textbox(slide, f"PRESENTER  {presenter.upper()}", 8.45, 7.25, 4.45, 0.17,
            8.5, AMBER, True, align=PP_ALIGN.RIGHT)


def header(slide, kicker, title, number, presenter, subtitle=None):
    set_background(slide)
    shape(slide, MSO_SHAPE.RECTANGLE, 0.0, 0.0, 0.10, 7.5, ORANGE, ORANGE)
    textbox(slide, kicker.upper(), 0.55, 0.34, 4.8, 0.25, 10, AMBER, True)
    textbox(slide, title, 0.55, 0.69, 12.1, 0.62, 27, WHITE, True)
    if subtitle:
        textbox(slide, subtitle, 0.58, 1.28, 11.9, 0.36, 12, MUTED)
    footer(slide, number, presenter)


def metric_card(slide, x, y, w, label, value, accent=ORANGE, detail=None):
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, 1.02, NAVY_2, NAVY_3)
    shape(slide, MSO_SHAPE.RECTANGLE, x, y, 0.07, 1.02, accent, accent)
    textbox(slide, value, x + 0.22, y + 0.13, w - 0.30, 0.42, 24, WHITE, True)
    textbox(slide, label.upper(), x + 0.23, y + 0.58, w - 0.30, 0.20, 9.5, MUTED, True)
    if detail:
        textbox(slide, detail, x + 0.23, y + 0.78, w - 0.30, 0.15, 8, MUTED)


def label_pill(slide, text, x, y, w, color=ORANGE, text_color=WHITE):
    obj = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, 0.34, color, color)
    textbox(slide, text, x, y + 0.01, w, 0.25, 9.5, text_color, True,
            align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    return obj


def add_title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_image_cover(slide, FIG / "true_positive.jpg", 7.45, 0.0, 5.883, 7.5)
    shape(slide, MSO_SHAPE.RECTANGLE, 7.35, 0.0, 0.12, 7.5, ORANGE, ORANGE)
    label_pill(slide, "7-MINUTE PROJECT PRESENTATION", 0.72, 0.63, 2.95, ORANGE)
    textbox(slide, "Fire and Flame\nDetection in Images", 0.70, 1.30, 6.15, 1.58,
            35, WHITE, True, line_spacing=0.9)
    textbox(slide, "A two-stage transfer-learning study for sensitive fire recognition\nand spatial flame localization", 0.74, 3.10, 5.95, 0.76,
            17, MUTED, line_spacing=1.05)
    shape(slide, MSO_SHAPE.RECTANGLE, 0.74, 4.15, 5.80, 0.02, NAVY_3, NAVY_3)
    textbox(slide, "Awny Atya  ·  Fares Hamad", 0.74, 4.46, 5.7, 0.35, 15, WHITE, True)
    textbox(slide, "Robera Abera  ·  Kaleab Nega", 0.74, 4.90, 5.7, 0.35, 15, WHITE, True)
    textbox(slide, "Deep Learning for Computer Vision  ·  2026", 0.74, 5.52, 5.7, 0.28, 11, MUTED)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.08, 6.30, 4.62, 0.57, NAVY_2, NAVY_3)
    textbox(slide, "Ground truth  →  detector output", 8.18, 6.45, 4.42, 0.20,
            10.5, WHITE, True, align=PP_ALIGN.CENTER)
    footer(slide, 1, "Awny Atya", "Project overview")


def add_data_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    header(slide, "Problem + data", "Why image-based fire monitoring is difficult", 2,
           "Awny Atya", "Small flames can be missed; bright non-fire regions can look deceptively similar.")

    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.58, 1.78, 4.15, 4.95, NAVY_2, NAVY_3)
    textbox(slide, "THE SAFETY TRADE-OFF", 0.88, 2.04, 3.55, 0.25, 10, AMBER, True)
    rich_textbox(slide, [
        ("01", " Missed fires", " delay intervention and carry the highest safety cost."),
        ("02", " False alarms", " arise from glare, lamps, reflections, and compression artifacts."),
        ("03", " Localization", " gives an operator visible evidence instead of only a binary warning."),
    ], 0.88, 2.45, 3.48, 2.55, 15.5, WHITE, ORANGE, 14)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.88, 5.38, 3.52, 0.92, NAVY_3, NAVY_3)
    textbox(slide, "Priority", 1.08, 5.57, 0.70, 0.20, 10, MUTED, True)
    textbox(slide, "High recall, controlled false alarms", 1.08, 5.85, 3.05, 0.25, 13, WHITE, True)

    textbox(slide, "D-FIRE DATASET", 5.10, 1.85, 2.5, 0.24, 10, AMBER, True)
    textbox(slide, "21,527 images", 5.08, 2.16, 3.15, 0.45, 26, WHITE, True)
    textbox(slide, "surveillance • web imagery • public sources", 5.10, 2.63, 4.0, 0.25, 11, MUTED)

    # Binary target balance.
    textbox(slide, "Binary fire target", 5.10, 3.08, 2.3, 0.24, 11, WHITE, True)
    total_w = 6.95
    pos_w = total_w * (5822 / 21527)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 5.10, 3.48, total_w, 0.48, NAVY_3, NAVY_3)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 5.10, 3.48, pos_w, 0.48, ORANGE, ORANGE)
    textbox(slide, "27.05% fire-positive", 5.22, 3.57, pos_w - 0.15, 0.20, 9.2, WHITE, True)
    textbox(slide, "72.95% fire-negative", 7.25, 3.57, 4.55, 0.20, 9.2, WHITE, True,
            align=PP_ALIGN.RIGHT)
    textbox(slide, "Smoke-only images are negative for the final fire-specific task.",
            5.10, 4.04, 6.85, 0.25, 10, MUTED)

    # Split cards.
    splits = [("TRAIN", "15,499", "72%", ORANGE),
              ("VALIDATION", "1,722", "8%", CYAN),
              ("TEST", "4,306", "20%", GREEN)]
    sx = 5.10
    for name, count, share, color in splits:
        shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, sx, 4.62, 2.12, 1.30, NAVY_2, NAVY_3)
        shape(slide, MSO_SHAPE.RECTANGLE, sx, 4.62, 2.12, 0.07, color, color)
        textbox(slide, count, sx + 0.16, 4.86, 1.72, 0.36, 20, WHITE, True)
        textbox(slide, f"{name}  ·  {share}", sx + 0.17, 5.35, 1.75, 0.20, 9, MUTED, True)
        sx += 2.33
    textbox(slide, "Validation selects checkpoints and thresholds; test is reserved for final evaluation.",
            5.10, 6.18, 6.95, 0.30, 10.5, MUTED)


def add_method_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    header(slide, "Method", "One dataset, two complementary tasks", 3, "Fares Hamad",
           "Classification answers “is fire present?”; detection answers “where is the flame?”")

    # Input block.
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.65, 2.18, 2.05, 3.60, NAVY_2, NAVY_3)
    add_image_cover(slide, FIG / "true_positive.jpg", 0.82, 2.43, 1.70, 1.25)
    textbox(slide, "D-Fire image", 0.87, 3.90, 1.60, 0.28, 14, WHITE, True, align=PP_ALIGN.CENTER)
    textbox(slide, "validated labels\nfixed split\nfire-only target", 0.87, 4.40, 1.60, 0.88,
            12, MUTED, align=PP_ALIGN.CENTER, line_spacing=1.1)

    # Connectors.
    for end_y in (2.82, 4.66):
        conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(2.70), Inches(4.00),
                                          Inches(3.42), Inches(end_y))
        conn.line.color.rgb = rgb(AMBER)
        conn.line.width = Pt(2.2)
        conn.line.end_arrowhead = True

    # Classifier path.
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 3.45, 2.05, 4.10, 1.72, NAVY_2, ORANGE)
    label_pill(slide, "TASK 1", 3.70, 2.27, 0.86, ORANGE)
    textbox(slide, "ResNet18 classifier", 3.70, 2.72, 3.42, 0.32, 19, WHITE, True)
    textbox(slide, "ImageNet transfer learning  •  224 px  •  weighted BCE",
            3.70, 3.17, 3.42, 0.22, 10, MUTED)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 7.90, 2.05, 4.52, 1.72, NAVY_3, NAVY_3)
    textbox(slide, "fire probability  →  threshold 0.19", 8.20, 2.44, 3.94, 0.30, 15, WHITE, True)
    textbox(slide, "Validation F2 emphasizes recall", 8.20, 2.98, 3.75, 0.25, 11, CYAN, True)

    # Detector path.
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 3.45, 4.02, 4.10, 1.72, NAVY_2, CYAN)
    label_pill(slide, "TASK 2", 3.70, 4.24, 0.86, CYAN, NAVY)
    textbox(slide, "YOLO flame detector", 3.70, 4.69, 3.42, 0.32, 19, WHITE, True)
    textbox(slide, "Pretrained YOLO11  •  one class  •  box supervision",
            3.70, 5.14, 3.45, 0.22, 10, MUTED)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 7.90, 4.02, 4.52, 1.72, NAVY_3, NAVY_3)
    textbox(slide, "boxes + confidence  →  threshold 0.25", 8.20, 4.41, 3.94, 0.30, 15, WHITE, True)
    textbox(slide, "Localization supports human review", 8.20, 4.95, 3.75, 0.25, 11, CYAN, True)

    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 2.05, 6.15, 9.30, 0.60, NAVY_2, NAVY_3)
    textbox(slide, "Why two stages?  The classifier provides sensitive scene screening; the detector provides spatial evidence.",
            2.27, 6.32, 8.86, 0.22, 11.5, WHITE, True, align=PP_ALIGN.CENTER)


def add_classifier_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    header(slide, "Classifier results", "Strong recognition — with interpretable lighting sensitivity", 4,
           "Fares Hamad")
    metric_card(slide, 0.60, 1.58, 2.26, "Accuracy", "96.31%", ORANGE)
    metric_card(slide, 2.99, 1.58, 2.26, "Recall", "96.68%", GREEN, "37 missed fires")
    metric_card(slide, 5.38, 1.58, 2.26, "F1", "93.13%", CYAN)
    metric_card(slide, 7.77, 1.58, 2.26, "ROC-AUC", "98.81%", AMBER)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 10.16, 1.58, 2.56, 1.02, NAVY_2, NAVY_3)
    textbox(slide, "3,069 TN  ·  122 FP", 10.35, 1.79, 2.18, 0.24, 11.5, WHITE, True)
    textbox(slide, "1,078 TP  ·  37 FN", 10.35, 2.14, 2.18, 0.22, 11.5, WHITE, True)

    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.60, 2.94, 7.32, 3.88, WHITE, WHITE)
    add_image_contain(slide, FIG / "classifier_gradcam_correct_examples.png", 0.78, 3.10, 6.96, 3.52)
    label_pill(slide, "GRAD-CAM", 0.86, 3.16, 1.04, ORANGE)

    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.20, 2.94, 4.52, 3.88, NAVY_2, NAVY_3)
    textbox(slide, "WHAT THE MODEL ATTENDS TO", 8.52, 3.26, 3.85, 0.25, 10, AMBER, True)
    rich_textbox(slide, [
        ("+", " Positive image", " — strongest response overlaps the flame and surrounding glow."),
        ("−", " Negative image", " — attention appears near a bright ridge, but fire probability stays low."),
        ("!", " Interpretation", " — illumination remains a plausible source of false alarms."),
    ], 8.48, 3.74, 3.88, 2.10, 14, WHITE, ORANGE, 11)
    textbox(slide, "Grad-CAM indicates score sensitivity; it is not a flame segmentation mask.",
            8.53, 6.11, 3.78, 0.44, 10.5, MUTED, True)


def add_detector_setup_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    header(slide, "Detector experiment", "A practical capacity + resolution upgrade", 5,
           "Robera Abera", "The comparison measures the complete configuration, not one isolated causal factor.")

    # Configuration cards.
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.62, 1.83, 4.18, 4.92, NAVY_2, NAVY_3)
    textbox(slide, "BASELINE", 0.94, 2.09, 1.35, 0.24, 10, MUTED, True)
    textbox(slide, "YOLO11n", 0.93, 2.43, 1.90, 0.38, 24, WHITE, True)
    label_pill(slide, "COMPACT", 3.30, 2.30, 1.05, GRAY)
    baseline = [("Input", "640 × 640"), ("Epochs", "30"), ("Batch", "16"), ("Init", "Pretrained")]
    y = 3.05
    for label, value in baseline:
        textbox(slide, label.upper(), 0.96, y, 1.25, 0.20, 9.5, MUTED, True)
        textbox(slide, value, 2.38, y - 0.03, 1.90, 0.25, 14, WHITE, True, align=PP_ALIGN.RIGHT)
        shape(slide, MSO_SHAPE.RECTANGLE, 0.96, y + 0.32, 3.30, 0.01, NAVY_3, NAVY_3)
        y += 0.69

    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 4.99, 1.83, 7.72, 4.92, NAVY_2, NAVY_3)
    textbox(slide, "IMPROVED CONFIGURATION", 5.32, 2.09, 2.55, 0.24, 10, AMBER, True)
    textbox(slide, "YOLO11s  ·  768 px  ·  42 completed epochs", 5.31, 2.43, 6.74, 0.35, 20, WHITE, True)
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 5.30, 2.98, 7.08, 3.13, WHITE, WHITE)
    add_image_contain(slide, FIG / "detector_training_curves.png", 5.44, 3.10, 6.80, 2.88)
    textbox(slide, "Losses decline while validation metrics continue improving with diminishing late gains.",
            5.31, 6.27, 6.88, 0.28, 10.5, MUTED)

    # Arrow between configurations.
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(4.55), Inches(4.29),
                                      Inches(5.14), Inches(4.29))
    conn.line.color.rgb = rgb(ORANGE)
    conn.line.width = Pt(3)
    conn.line.end_arrowhead = True


def add_detector_results_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    header(slide, "Detector results", "The larger detector improves every held-out metric", 6,
           "Robera Abera", "Absolute percentage-point gains over the YOLO11n baseline")

    metrics = [
        ("Precision", 65.83, 66.80, 0.98),
        ("Recall", 56.39, 65.91, 9.52),
        ("mAP@0.5", 63.33, 70.75, 7.42),
        ("mAP@0.5:0.95", 32.58, 37.93, 5.35),
    ]
    x0, chart_y, chart_h = 0.80, 2.02, 3.72
    textbox(slide, "0", 0.45, 5.63, 0.30, 0.18, 8, MUTED, align=PP_ALIGN.RIGHT)
    textbox(slide, "80%", 0.32, 1.98, 0.45, 0.18, 8, MUTED, align=PP_ALIGN.RIGHT)
    for level in (0, 20, 40, 60, 80):
        y = chart_y + chart_h - chart_h * (level / 80)
        shape(slide, MSO_SHAPE.RECTANGLE, x0, y, 8.42, 0.008, NAVY_3, NAVY_3)
        if level not in (0, 80):
            textbox(slide, str(level), 0.42, y - 0.09, 0.32, 0.18, 8, MUTED, align=PP_ALIGN.RIGHT)
    group_w = 1.75
    gap = 0.33
    for i, (name, base, improved, gain) in enumerate(metrics):
        gx = x0 + 0.35 + i * (group_w + gap)
        bw = 0.55
        base_h = chart_h * base / 80
        imp_h = chart_h * improved / 80
        shape(slide, MSO_SHAPE.RECTANGLE, gx, chart_y + chart_h - base_h, bw, base_h, GRAY, GRAY)
        shape(slide, MSO_SHAPE.RECTANGLE, gx + 0.67, chart_y + chart_h - imp_h, bw, imp_h, ORANGE, ORANGE)
        textbox(slide, f"{base:.1f}", gx - 0.05, chart_y + chart_h - base_h - 0.28, 0.68, 0.20,
                8.5, MUTED, True, align=PP_ALIGN.CENTER)
        textbox(slide, f"{improved:.1f}", gx + 0.61, chart_y + chart_h - imp_h - 0.28, 0.68, 0.20,
                8.5, WHITE, True, align=PP_ALIGN.CENTER)
        textbox(slide, name, gx - 0.20, 5.91, 1.58, 0.34, 9.5, WHITE, True, align=PP_ALIGN.CENTER)
        label_pill(slide, f"+{gain:.2f}", gx + 0.12, 6.34, 0.92, GREEN, NAVY)

    # Right-side insight panel.
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 9.62, 1.84, 3.10, 4.98, NAVY_2, NAVY_3)
    textbox(slide, "KEY RESULT", 9.93, 2.13, 2.40, 0.23, 10, AMBER, True)
    textbox(slide, "+9.52", 9.92, 2.55, 2.40, 0.55, 32, WHITE, True)
    textbox(slide, "recall points", 9.94, 3.12, 2.30, 0.25, 13, GREEN, True)
    shape(slide, MSO_SHAPE.RECTANGLE, 9.94, 3.62, 2.42, 0.015, NAVY_3, NAVY_3)
    textbox(slide, "Operating point", 9.94, 3.92, 2.30, 0.20, 10, MUTED, True)
    textbox(slide, "confidence 0.25", 9.94, 4.26, 2.35, 0.28, 16, WHITE, True)
    textbox(slide, "selected on validation F2", 9.94, 4.66, 2.45, 0.22, 10, CYAN, True)
    textbox(slide, "mAP uses the evaluator’s confidence sweep; it is not manufactured by this operating threshold.",
            9.94, 5.25, 2.38, 0.82, 10.5, MUTED, line_spacing=1.0)
    textbox(slide, "YOLO11n", 0.82, 6.75, 0.83, 0.18, 8.5, MUTED, True)
    shape(slide, MSO_SHAPE.RECTANGLE, 1.67, 6.78, 0.26, 0.10, GRAY, GRAY)
    textbox(slide, "YOLO11s", 2.18, 6.75, 0.83, 0.18, 8.5, WHITE, True)
    shape(slide, MSO_SHAPE.RECTANGLE, 3.04, 6.78, 0.26, 0.10, ORANGE, ORANGE)


def add_qualitative_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    header(slide, "Qualitative analysis", "Clear flames succeed; small dim flames remain difficult", 7,
           "Kaleab Nega")

    cards = [
        ("TRUE POSITIVE", FIG / "true_positive.jpg", GREEN,
         "Clear flame evidence is localized."),
        ("FALSE POSITIVE", FIG / "false_positive.jpg", AMBER,
         "A bright degraded region resembles fire."),
        ("FALSE NEGATIVE", FIG / "false_negative.jpg", RED,
         "A small, dark edge flame is missed."),
    ]
    x = 0.58
    for title, image, color, note in cards:
        shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.67, 3.90, 3.95, NAVY_2, NAVY_3)
        label_pill(slide, title, x + 0.20, 1.89, 1.52, color, NAVY if color != RED else WHITE)
        add_image_cover(slide, image, x + 0.20, 2.38, 3.50, 2.25)
        textbox(slide, note, x + 0.23, 4.88, 3.42, 0.40, 11.5, WHITE, True, align=PP_ALIGN.CENTER)
        x += 4.19

    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.58, 5.94, 12.28, 0.87, NAVY_2, NAVY_3)
    textbox(slide, "50.91 FPS", 0.89, 6.14, 1.75, 0.30, 21, ORANGE, True)
    textbox(slide, "on one Tesla T4", 2.69, 6.19, 1.55, 0.22, 10.5, MUTED, True)
    shape(slide, MSO_SHAPE.RECTANGLE, 4.57, 6.11, 0.015, 0.50, NAVY_3, NAVY_3)
    textbox(slide, "Real-time potential", 4.88, 6.10, 2.64, 0.24, 12.5, WHITE, True)
    textbox(slide, "19.64 ms/image, including preprocessing and postprocessing", 4.88, 6.40, 3.54, 0.20, 9.5, MUTED)
    shape(slide, MSO_SHAPE.RECTANGLE, 8.68, 6.11, 0.015, 0.50, NAVY_3, NAVY_3)
    textbox(slide, "Video scope", 8.97, 6.10, 1.25, 0.24, 12.5, WHITE, True)
    textbox(slide, "frame-by-frame demo only; no natural-video evaluation", 8.97, 6.40, 3.34, 0.20, 9.5, MUTED)


def add_conclusion_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    header(slide, "Conclusions", "What the evidence supports — and what it does not", 8,
           "Kaleab Nega")
    cols = [
        (0.62, "WHAT WORKED", GREEN, [
            "96.68% classifier recall",
            "+9.52 detector recall points",
            "+7.42 mAP@0.5 points",
            "50.91 FPS on one T4",
        ]),
        (4.54, "LIMITATIONS", AMBER, [
            "Combined detector changes",
            "Possible related scenes across splits",
            "Imperfect box annotations",
            "Still-image benchmark",
        ]),
        (8.46, "NEXT STEPS", CYAN, [
            "Controlled multi-seed ablation",
            "Scene-grouped external test",
            "Continuous unseen videos",
            "Temporal + smoke modeling",
        ]),
    ]
    for x, title, color, items in cols:
        shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.73, 3.57, 3.95, NAVY_2, NAVY_3)
        shape(slide, MSO_SHAPE.RECTANGLE, x, 1.73, 3.57, 0.08, color, color)
        textbox(slide, title, x + 0.29, 2.10, 2.98, 0.25, 11, color, True)
        rich_textbox(slide, [("•", "", item) for item in items], x + 0.27, 2.66, 3.02, 2.42,
                     14, WHITE, color, 13)

    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 1.18, 6.02, 10.96, 0.78, ORANGE, ORANGE)
    textbox(slide, "A strong image-based research baseline — deployment still requires external and continuous-video validation.",
            1.49, 6.21, 10.34, 0.31, 15, WHITE, True, align=PP_ALIGN.CENTER)


def add_qa_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_image_cover(slide, FIG / "true_positive.jpg", 0.0, 0.0, 6.05, 7.5)
    shape(slide, MSO_SHAPE.RECTANGLE, 6.03, 0.0, 0.10, 7.5, ORANGE, ORANGE)
    textbox(slide, "QUESTIONS?", 6.76, 1.02, 5.75, 0.34, 12, AMBER, True)
    textbox(slide, "Thank you", 6.72, 1.63, 5.88, 0.72, 36, WHITE, True)
    textbox(slide, "Fire and Flame Detection in Images", 6.76, 2.63, 5.50, 0.38, 18, MUTED, True)
    shape(slide, MSO_SHAPE.RECTANGLE, 6.78, 3.37, 5.35, 0.02, NAVY_3, NAVY_3)
    textbox(slide, "Awny Atya  ·  Fares Hamad\nRobera Abera  ·  Kaleab Nega", 6.76, 3.83, 5.30, 0.90,
            17, WHITE, True, line_spacing=1.15)
    label_pill(slide, "CLASSIFICATION", 6.78, 5.19, 1.44, ORANGE)
    label_pill(slide, "LOCALIZATION", 8.42, 5.19, 1.39, CYAN, NAVY)
    label_pill(slide, "INTERPRETABILITY", 10.01, 5.19, 1.76, GREEN, NAVY)
    footer(slide, 9, "All team members", "Q&A")


def build():
    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH
    prs.core_properties.title = "Fire and Flame Detection in Images"
    prs.core_properties.subject = "Deep Learning for Computer Vision final project presentation"
    prs.core_properties.author = "Awny Atya; Fares Hamad; Robera Abera; Kaleab Nega"
    prs.core_properties.keywords = "fire detection, ResNet18, YOLO11, Grad-CAM, D-Fire"
    prs.core_properties.comments = "Seven-minute course presentation; generated from verified final-report results."

    add_title_slide(prs)
    add_data_slide(prs)
    add_method_slide(prs)
    add_classifier_slide(prs)
    add_detector_setup_slide(prs)
    add_detector_results_slide(prs)
    add_qualitative_slide(prs)
    add_conclusion_slide(prs)
    add_qa_slide(prs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
