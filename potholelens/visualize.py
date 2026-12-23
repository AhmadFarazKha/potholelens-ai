"""Pillow-only rendering: annotated frames, heatmap, charts, CLI capture.
Every number drawn comes from the real evaluation run."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
SEVERITY_COLOURS = {"low": (56, 189, 248), "medium": (250, 204, 21),
                    "high": (251, 146, 60), "severe": (248, 113, 113)}
BG = (18, 22, 30)
TEXT = (240, 244, 248)
MUTED = (180, 190, 200)


def font(size: int):
    for p in _FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotated_frame(image: np.ndarray, detections: list[dict], title: str,
                    scale: int = 2) -> Image.Image:
    """Road frame with severity-coloured boxes + labels (real detections)."""
    h, w = image.shape[:2]
    img = Image.fromarray(image).resize((w * scale, h * scale), Image.NEAREST)
    canvas = Image.new("RGB", (w * scale, h * scale + 36), BG)
    canvas.paste(img, (0, 36))
    d = ImageDraw.Draw(canvas)
    d.text((8, 9), title, fill=TEXT, font=font(16))
    for det in detections:
        b, colour = det["box"], SEVERITY_COLOURS[det["severity"]]
        x0, y0 = b["x0"] * scale, b["y0"] * scale + 36
        x1, y1 = b["x1"] * scale, b["y1"] * scale + 36
        d.rectangle([x0, y0, x1, y1], outline=colour, width=3)
        label = f"{det['defect_type']} {det['severity']}"
        ly = max(38, y0 - 20)
        d.rectangle([x0, ly, x0 + 8 + len(label) * 8, ly + 18], fill=BG)
        d.text((x0 + 4, ly + 2), label, fill=colour, font=font(13))
    return canvas


def heatmap_overlay(image: np.ndarray, darkness: np.ndarray,
                    detections: list[dict], title: str,
                    scale: int = 2) -> Image.Image:
    """Darkness-below-background heat over the frame + detection boxes."""
    heat = np.clip((darkness - 6) / 45.0, 0, 1)
    base = image.astype(float)
    out = base.copy()
    out[..., 0] = base[..., 0] * (1 - 0.8 * heat) + 255 * 0.8 * heat
    out[..., 1] = base[..., 1] * (1 - 0.8 * heat)
    out[..., 2] = base[..., 2] * (1 - 0.8 * heat)
    return annotated_frame(np.clip(out, 0, 255).astype(np.uint8),
                           detections, title, scale)


def _canvas(w=780, h=520, title=""):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((24, 16), title, fill=TEXT, font=font(19))
    return img, d


def severity_priority_chart(queue: list[dict], severity_counts: dict) -> Image.Image:
    """Left: detections per severity grade. Right: top-8 repair priorities."""
    img, d = _canvas(title="Severity grades + repair-priority queue (synthetic test set)")
    grades = ["low", "medium", "high", "severe"]
    peak = max(severity_counts.values() or [1])
    for i, grade in enumerate(grades):
        count = severity_counts.get(grade, 0)
        x = 50 + i * 82
        bh = count / peak * 300
        d.rectangle([x, 430 - bh, x + 56, 430], fill=SEVERITY_COLOURS[grade])
        d.text((x + 14, 410 - bh), str(count), fill=TEXT, font=font(17))
        d.text((x, 440), grade, fill=MUTED, font=font(14))
    d.text((50, 70), "detections by severity", fill=MUTED, font=font(15))
    d.text((410, 70), "top repair priorities", fill=MUTED, font=font(15))
    for i, entry in enumerate(queue[:8]):
        y = 100 + i * 46
        colour = SEVERITY_COLOURS[entry["severity"]]
        d.rectangle([410, y, 410 + entry["priority_score"] * 2.4, y + 22],
                    fill=colour)
        d.text((410, y + 24),
               f"#{entry['rank']} {entry['frame_id']} {entry['defect_type']} "
               f"{entry['severity']}  {entry['priority_score']:.1f}",
               fill=TEXT, font=font(13))
    return img


def precision_recall_chart(metrics: dict) -> Image.Image:
    """Overall + per-type precision/recall/F1 bars from the real run."""
    img, d = _canvas(title="Precision / recall / F1 vs ground truth (IoU>=0.25, synthetic)")
    rows = [("overall precision", metrics["precision"], (56, 189, 248)),
            ("overall recall", metrics["recall"], (248, 113, 113)),
            ("overall F1", metrics["f1"], (251, 191, 36)),
            ("pothole recall", metrics["per_type_recall"]["pothole"]["recall"],
             (74, 222, 128)),
            ("crack recall", metrics["per_type_recall"]["crack"]["recall"],
             (192, 132, 252)),
            ("severity exact", metrics["severity_accuracy_on_matched"],
             (251, 146, 60)),
            ("severity within-1", metrics["severity_within_one_on_matched"],
             (250, 204, 21))]
    for i, (label, value, colour) in enumerate(rows):
        y = 84 + i * 58
        d.text((40, y), label, fill=TEXT, font=font(15))
        d.rectangle([230, y, 230 + value * 430, y + 24], fill=colour)
        d.text((240 + value * 430, y + 2), f"{value:.3f}", fill=colour,
               font=font(16))
    d.text((40, 492), f"TP {metrics['tp']}  FP {metrics['fp']}  FN {metrics['fn']}"
           "   (synthetic scenes; not real-world accuracy)",
           fill=MUTED, font=font(14))
    return img


def cli_capture(lines: list[str], width: int = 980) -> Image.Image:
    lh = 24
    img = Image.new("RGB", (width, lh * len(lines) + 36), (12, 15, 20))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 30], fill=(30, 36, 46))
    d.text((12, 6), "potholelens — demo run (real output)",
           fill=(200, 210, 220), font=font(15))
    for i, line in enumerate(lines):
        colour = (251, 191, 36) if line.startswith("$") else (215, 224, 232)
        d.text((14, 38 + i * lh), line, fill=colour, font=font(16))
    return img
