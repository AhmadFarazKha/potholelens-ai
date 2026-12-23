"""Seeded SYNTHETIC road-scene generation with ground-truth defect boxes.

Dashcam/phone-style perspective frames: asphalt trapezoid, lane markings,
verge, texture noise, normal confounders (oil stains, repair patches,
shadows) and labelled potholes / cracks with severity grades. This is
synthetic data generated in code -- NOT real road photography, and no
real-world accuracy is claimed anywhere in this project.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

W, H = 320, 240
DEFECT_TYPES = ["pothole", "crack"]
SEVERITIES = ["low", "medium", "high", "severe"]
# grade -> (pothole radius px at scale 1, darkness drop, crack length px)
_GRADE = {
    "low": (11, 30, 55),
    "medium": (17, 42, 80),
    "high": (24, 55, 105),
    "severe": (32, 70, 135),
}


@dataclass
class Defect:
    defect_type: str          # "pothole" | "crack"
    severity: str             # low | medium | high | severe (ground truth)
    box: dict                 # x0,y0,x1,y1 pixel box
    subtle: bool = False


@dataclass
class Scene:
    image: np.ndarray         # HxWx3 uint8
    defects: list = field(default_factory=list)   # list[Defect]
    kind: str = "normal"      # normal | pothole | crack | mixed | severe
    frame_id: str = ""

    @property
    def label(self) -> int:
        return 1 if self.defects else 0


def road_bounds(y: float) -> tuple[float, float]:
    """Left/right x of the road trapezoid at row y (perspective)."""
    t = np.clip((y - 70) / (H - 70), 0.0, 1.0)
    left = 128 + (-24 - 128) * t
    right = 192 + (344 - 192) * t
    return float(left), float(right)


def road_mask(h: int = H, w: int = W) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w]
    t = np.clip((ys - 70) / (H - 70), 0.0, 1.0)
    left = 128 + (-24 - 128) * t
    right = 192 + (344 - 192) * t
    return (ys >= 70) & (xs >= left) & (xs <= right)


def _base_scene(rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((H, W, 3), dtype=float)
    # Sky / distant verge band, then grass-dirt shoulders.
    img[:70] = (168, 186, 196)
    img[46:70] = (104, 122, 88)
    img[70:] = (96, 108, 74)
    img += rng.normal(0, 5, img.shape)
    # Asphalt with per-scene tone + aggregate speckle.
    tone = rng.uniform(92, 112)
    mask = road_mask()
    asphalt = tone + rng.normal(0, 6, (H, W))
    speck = rng.random((H, W)) < 0.02
    asphalt[speck] += rng.choice([-22, 24], size=int(speck.sum()))
    for c in range(3):
        img[..., c] = np.where(mask, asphalt + (2 if c == 2 else 0), img[..., c])
    # Edge lines + dashed centre line (bright: must not read as damage).
    ys, xs = np.mgrid[0:H, 0:W]
    t = np.clip((ys - 70) / (H - 70), 0.0, 1.0)
    left = 128 + (-24 - 128) * t
    right = 192 + (344 - 192) * t
    centre = (left + right) / 2
    edge = mask & ((np.abs(xs - left - 7) < 2.2) | (np.abs(xs - right + 7) < 2.2))
    dash = mask & (np.abs(xs - centre) < 1.6 + 2.2 * t) & (((ys // 26) % 2) == 0) & (ys > 84)
    img[edge] = (225, 228, 220)
    img[dash] = (232, 205, 110)
    return img


def _confounder(rng, img: np.ndarray) -> None:
    """Normal road features a naive dark-blob detector would false-alarm on."""
    kind = rng.choice(["oil_stain", "patch", "shadow", "none", "none"])
    ys, xs = np.mgrid[0:H, 0:W]
    mask = road_mask()
    if kind == "oil_stain":  # soft-edged dark ellipse, shallow darkness
        cx, cy = rng.uniform(90, 230), rng.uniform(120, 205)
        rx, ry = rng.uniform(22, 40), rng.uniform(10, 18)
        d = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
        img -= (rng.uniform(13, 20) * np.exp(-d * 1.6))[..., None] * mask[..., None]
    elif kind == "patch":  # rectangular repair patch, slightly darker
        x0, y0 = int(rng.uniform(70, 200)), int(rng.uniform(120, 180))
        w, h = int(rng.uniform(45, 80)), int(rng.uniform(22, 38))
        sub = img[y0:y0 + h, x0:x0 + w]
        m = mask[y0:y0 + h, x0:x0 + w]
        sub[m] -= rng.uniform(8, 13)
    elif kind == "shadow":  # broad diagonal shadow band
        band = mask & (np.abs((xs + 0.6 * ys) - rng.uniform(180, 300)) < rng.uniform(16, 30))
        img[band] -= rng.uniform(11, 16)


def _place(rng, margin: float) -> tuple[float, float, float]:
    cy = rng.uniform(112, 208)
    left, right = road_bounds(cy)
    cx = rng.uniform(left + margin, right - margin)
    scale = 0.5 + 0.75 * (cy - 70) / (H - 70)   # perspective size factor
    return float(cx), float(cy), float(scale)


def _add_pothole(rng, img, severity: str, subtle: bool) -> Defect:
    radius, dark, _ = _GRADE[severity]
    cx, cy, scale = _place(rng, margin=radius + 14)
    rx, ry = radius * scale * rng.uniform(0.9, 1.15), radius * scale * 0.55
    ys, xs = np.mgrid[0:H, 0:W]
    wobble = 1 + 0.16 * np.sin(np.arctan2(ys - cy, xs - cx) * 3 + rng.uniform(0, 6.28))
    d = ((xs - cx) / (rx * wobble)) ** 2 + ((ys - cy) / (ry * wobble)) ** 2
    drop = dark * (0.55 if subtle else 1.0)
    img -= (drop * np.clip(1.15 - d, 0, 1))[..., None]          # bowl shading
    rim = (d > 0.85) & (d < 1.25) & (ys > cy)                  # lit lower rim
    img[rim] += 16
    box = {"x0": int(max(0, cx - rx)), "y0": int(max(0, cy - ry)),
           "x1": int(min(W, cx + rx)), "y1": int(min(H, cy + ry))}
    return Defect("pothole", severity, box, subtle)


def _add_crack(rng, img, severity: str, subtle: bool) -> Defect:
    _, dark, length = _GRADE[severity]
    cx, cy, scale = _place(rng, margin=46)
    drop = dark * 0.8 * (0.55 if subtle else 1.0)
    width = 1 if severity in ("low", "medium") else 2
    pts = []
    x, y = cx, cy
    angle = rng.uniform(0, 6.28)
    steps = int(length * scale / 4)
    for _ in range(steps):
        pts.append((x, y))
        angle += rng.normal(0, 0.45)
        x += 4 * np.cos(angle)
        y += 2.2 * np.sin(angle)
        x = float(np.clip(x, 8, W - 9)); y = float(np.clip(y, 84, H - 8))
    # One branch from the middle, like real fatigue cracking.
    bx, by = pts[len(pts) // 2]
    b_angle = angle + rng.choice([-1.1, 1.1])
    for _ in range(steps // 3):
        pts.append((bx, by))
        b_angle += rng.normal(0, 0.4)
        bx = float(np.clip(bx + 4 * np.cos(b_angle), 8, W - 9))
        by = float(np.clip(by + 2.2 * np.sin(b_angle), 84, H - 8))
    for (px, py) in pts:
        xi, yi = int(round(px)), int(round(py))
        img[yi - width:yi + width + 1, xi - width:xi + width + 1] -= drop
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    box = {"x0": int(max(0, min(xs) - 3)), "y0": int(max(0, min(ys) - 3)),
           "x1": int(min(W, max(xs) + 3)), "y1": int(min(H, max(ys) + 3))}
    return Defect("crack", severity, box, subtle)


def make_scene(rng: np.random.Generator, kind: str = "normal",
               severity: str | None = None) -> Scene:
    """One synthetic frame. kind: normal|pothole|crack|mixed|severe."""
    img = _base_scene(rng)
    _confounder(rng, img)
    defects: list[Defect] = []
    subtle = bool(rng.random() < 0.25)

    def grade() -> str:
        return severity or str(rng.choice(SEVERITIES, p=[0.25, 0.3, 0.27, 0.18]))

    if kind == "pothole":
        defects.append(_add_pothole(rng, img, grade(), subtle))
    elif kind == "crack":
        defects.append(_add_crack(rng, img, grade(), subtle))
    elif kind == "severe":
        defects.append(_add_pothole(rng, img, "severe", False))
        defects.append(_add_crack(rng, img, "high", False))
    elif kind == "mixed":
        defects.append(_add_pothole(rng, img, grade(), subtle))
        defects.append(_add_crack(rng, img, grade(), bool(rng.random() < 0.25)))
    elif kind != "normal":
        raise ValueError(f"unknown scene kind: {kind}")
    return Scene(np.clip(img, 0, 255).astype(np.uint8), defects, kind)


def generate_dataset(seed: int = 20261222):
    """(validation, test) splits. Validation calibrates the darkness
    threshold; the test split is touched once, for reporting."""
    rng = np.random.default_rng(seed)
    val = []
    for i in range(60):
        kind = ["normal", "pothole", "crack"][i % 3]
        s = make_scene(rng, kind); s.frame_id = f"val-{i:03d}"; val.append(s)
    test = []
    plan = (["normal"] * 36 + ["pothole"] * 36 + ["crack"] * 36
            + ["mixed"] * 8 + ["severe"] * 4)
    rng.shuffle(plan)
    for i, kind in enumerate(plan):
        s = make_scene(rng, kind); s.frame_id = f"frame-{i:03d}"; test.append(s)
    return val, test
