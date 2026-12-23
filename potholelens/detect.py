"""Classical road-damage detection: local-background darkness + components.

Pipeline (numpy only, no OpenCV / no learned model):
  grayscale -> large-radius box-blur background (integral image)
  -> darkness = background - image, restricted to the road trapezoid
  -> threshold (calibrated on validation) -> dilate -> connected
  components -> per-component type (pothole vs crack by shape),
  severity grade and box.

Honest scope: tuned and measured on the bundled SYNTHETIC scenes only.
Real dashcam frames (wet asphalt, glare, worn markings, other vehicles)
will shift every number; see README limitations.
"""
from __future__ import annotations

import numpy as np

from .dataset import road_mask
from .severity import grade_severity, severity_score

DEFAULT_THRESHOLD = 17.0
MIN_AREA = 40
MIN_PEAK_DARKNESS = 26.0  # speckle clusters peak low; real damage peaks high


def to_gray(image: np.ndarray) -> np.ndarray:
    return image.astype(float).mean(axis=2)


def box_blur(gray: np.ndarray, radius: int = 22) -> np.ndarray:
    """Local background estimate via integral image (edge-clamped)."""
    padded = np.pad(gray, radius, mode="edge")
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    k = 2 * radius + 1
    total = (integral[k:, k:] - integral[:-k, k:]
             - integral[k:, :-k] + integral[:-k, :-k])
    return total / (k * k)


def darkness_map(image: np.ndarray) -> np.ndarray:
    """How much darker each pixel is than its local road background.
    A 3x3 smoothing pass first suppresses aggregate speckle."""
    gray = box_blur(to_gray(image), radius=1)
    return box_blur(gray) - gray


def _bright_halo_mask(image: np.ndarray) -> np.ndarray:
    """Pixels near bright lane markings. A bright dash inflates the local
    background, making plain asphalt beside it look 'dark' -- the classic
    false-alarm ring around markings. Exclude a dilated halo instead."""
    gray = box_blur(to_gray(image), radius=1)
    bright = gray > box_blur(gray) + 22
    halo = bright
    for _ in range(3):
        halo = _dilate(halo)
    return halo


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:] |= mask[:-1]; out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]; out[:, :-1] |= mask[:, 1:]
    return out


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Two-pass union-find labelling; returns pixel-coordinate arrays."""
    ys, xs = np.nonzero(mask)
    index = {int(y) * mask.shape[1] + int(x): i for i, (y, x) in enumerate(zip(ys, xs))}
    parent = list(range(len(ys)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    w = mask.shape[1]
    for i, (y, x) in enumerate(zip(ys, xs)):
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            j = index.get(int(y + dy) * w + int(x + dx))
            if j is not None:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
    groups: dict[int, list[int]] = {}
    for i in range(len(ys)):
        groups.setdefault(find(i), []).append(i)
    return [np.stack([ys[idx], xs[idx]], axis=1) for idx in groups.values()]


def classify_component(area: int, box_w: int, box_h: int) -> str:
    """Cracks are long and sparse inside their box; potholes are filled."""
    fill = area / max(box_w * box_h, 1)
    aspect = max(box_w, box_h) / max(min(box_w, box_h), 1)
    length = max(box_w, box_h)
    mean_width = area / max(length, 1)  # crack: thin ribbon; pothole: blob
    if length >= 32 and (fill < 0.45 or mean_width < 8.5):
        return "crack"
    if aspect >= 3.2 and fill < 0.55:
        return "crack"
    return "pothole"


def detect(image: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> list[dict]:
    """Detect potholes/cracks in one frame. Returns detection dicts with
    defect_type, severity, box, area, mean_darkness, severity_score."""
    dark = darkness_map(image)
    mask = ((dark > threshold) & road_mask(image.shape[0], image.shape[1])
            & ~_bright_halo_mask(image))
    # One dilation pass joins crack segments broken by texture noise.
    components = connected_components(_dilate(_dilate(mask)))  # join crack fragments
    detections = []
    for coords in components:
        ys, xs = coords[:, 0], coords[:, 1]
        # Area/darkness measured on original (undilated) pixels only.
        keep = mask[ys, xs]
        if keep.sum() < MIN_AREA:
            continue
        ys_k, xs_k = ys[keep], xs[keep]
        peak_dark = float(dark[ys_k, xs_k].max())
        if peak_dark < MIN_PEAK_DARKNESS:
            continue
        box = {"x0": int(xs.min()), "y0": int(ys.min()),
               "x1": int(xs.max()) + 1, "y1": int(ys.max()) + 1}
        area = int(keep.sum())
        mean_dark = float(dark[ys_k, xs_k].mean())
        box_w, box_h = box["x1"] - box["x0"], box["y1"] - box["y0"]
        defect_type = classify_component(area, box_w, box_h)
        length = float(max(box_w, box_h))
        detections.append({
            "defect_type": defect_type,
            "severity": grade_severity(defect_type, area, mean_dark, length),
            "severity_score": severity_score(defect_type, area, mean_dark, length),
            "box": box,
            "area": area,
            "mean_darkness": round(mean_dark, 2),
            "peak_darkness": round(peak_dark, 2),
            "length_px": int(length),
        })
    detections.sort(key=lambda d: -d["severity_score"])
    return detections


def calibrate_threshold(val_scenes, candidates=None) -> tuple[float, list[dict]]:
    """Pick the darkness threshold by max detection F1 on VALIDATION only.

    Imported lazily from metrics to avoid a circular import.
    """
    from .metrics import match_frame, prf

    if candidates is None:
        candidates = [10, 12, 14, 16, 18, 20, 22, 25, 28]
    sweep = []
    for thr in candidates:
        tp = fp = fn = 0
        for scene in val_scenes:
            dets = detect(scene.image, float(thr))
            m = match_frame(dets, scene.defects)
            tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
        p, r, f1 = prf(tp, fp, fn)
        sweep.append({"threshold": float(thr), "precision": round(p, 4),
                      "recall": round(r, 4), "f1": round(f1, 4),
                      "tp": tp, "fp": fp, "fn": fn})
    best = max(sweep, key=lambda s: s["f1"])
    return best["threshold"], sweep
