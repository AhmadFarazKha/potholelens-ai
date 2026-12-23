"""Severity grading + municipal repair-priority queue.

Severity is estimated from measured evidence only: component area (or
crack length), mean darkness below the local road background (a depth
proxy -- a deeper hole shades darker; it is NOT a depth measurement),
and position in the lane (centre-of-lane defects hit more tyres).
"""
from __future__ import annotations

SEVERITIES = ["low", "medium", "high", "severe"]
_SEVERITY_WEIGHT = {"low": 1.0, "medium": 2.0, "high": 3.5, "severe": 5.0}


def severity_score(defect_type: str, area: float, mean_darkness: float,
                   length: float = 0.0) -> float:
    """Continuous 0..~10 evidence score behind the grade."""
    if defect_type == "crack":
        size_term = min(length, 130.0) / 130.0 * 5.0
    else:
        size_term = min(area, 1400.0) / 1400.0 * 5.0
    depth_term = min(max(mean_darkness, 0.0), 45.0) / 45.0 * 5.0
    return round(size_term + depth_term, 3)


def grade_severity(defect_type: str, area: float, mean_darkness: float,
                   length: float = 0.0) -> str:
    score = severity_score(defect_type, area, mean_darkness, length)
    if score >= 6.55:  # cutoffs from validation distributions
        return "severe"
    if score >= 5.0:
        return "high"
    if score >= 3.95:
        return "medium"
    return "low"


def lane_centrality(box: dict, image_w: int = 320) -> float:
    """1.0 at lane centre -> 0.0 at frame edge (tyre-strike likelihood)."""
    cx = (box["x0"] + box["x1"]) / 2
    return round(max(0.0, 1.0 - abs(cx - image_w / 2) / (image_w / 2)), 3)


def priority_score(detection: dict) -> float:
    """Repair-queue ranking: severity first, then size, then lane position."""
    return round(
        _SEVERITY_WEIGHT[detection["severity"]] * 10
        + min(detection["area"], 2600) / 2600 * 12
        + lane_centrality(detection["box"]) * 8
        + min(detection["mean_darkness"], 65) / 65 * 5,
        2,
    )


def build_repair_queue(frame_results: list[dict]) -> list[dict]:
    """Flatten per-frame detections into one ranked municipal work queue.

    frame_results: [{"frame_id": str, "detections": [detection, ...]}]
    Returns queue entries ranked worst-first with a 1-based rank and a
    plain-language recommended action per severity grade.
    """
    actions = {
        "severe": "Emergency patch within 24h; cone off lane section",
        "high": "Schedule repair within 1 week",
        "medium": "Add to next resurfacing batch",
        "low": "Monitor; re-inspect next survey pass",
    }
    queue = []
    for fr in frame_results:
        for det in fr["detections"]:
            queue.append({
                "frame_id": fr["frame_id"],
                "defect_type": det["defect_type"],
                "severity": det["severity"],
                "box": det["box"],
                "area_px": det["area"],
                "mean_darkness": det["mean_darkness"],
                "priority_score": priority_score(det),
                "recommended_action": actions[det["severity"]],
            })
    queue.sort(key=lambda q: -q["priority_score"])
    for i, entry in enumerate(queue, 1):
        entry["rank"] = i
    return queue
