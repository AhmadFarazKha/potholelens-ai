"""Detection metrics vs ground-truth boxes (greedy IoU matching)."""
from __future__ import annotations

from .severity import SEVERITIES

IOU_MATCH = 0.25  # thin crack boxes make strict 0.5 IoU misleading; stated openly


def iou(a: dict, b: dict) -> float:
    x0, y0 = max(a["x0"], b["x0"]), max(a["y0"], b["y0"])
    x1, y1 = min(a["x1"], b["x1"]), min(a["y1"], b["y1"])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = ((a["x1"] - a["x0"]) * (a["y1"] - a["y0"])
             + (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]) - inter)
    return inter / union if union > 0 else 0.0


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def match_frame(detections: list[dict], ground_truth: list) -> dict:
    """Greedy best-IoU matching. A match also records type/severity agreement;
    a wrong-type match still counts as localised but is tallied separately."""
    pairs = []
    for di, det in enumerate(detections):
        for gi, gt in enumerate(ground_truth):
            score = iou(det["box"], gt.box)
            if score >= IOU_MATCH:
                pairs.append((score, di, gi))
    pairs.sort(reverse=True)
    used_d, used_g, matches = set(), set(), []
    for score, di, gi in pairs:
        if di in used_d or gi in used_g:
            continue
        used_d.add(di); used_g.add(gi)
        det, gt = detections[di], ground_truth[gi]
        matches.append({
            "iou": round(score, 3),
            "pred_type": det["defect_type"], "gt_type": gt.defect_type,
            "pred_severity": det["severity"], "gt_severity": gt.severity,
            "type_correct": det["defect_type"] == gt.defect_type,
            "severity_correct": det["severity"] == gt.severity,
            "severity_within_one": abs(SEVERITIES.index(det["severity"])
                                       - SEVERITIES.index(gt.severity)) <= 1,
        })
    return {
        "tp": len(matches),
        "fp": len(detections) - len(used_d),
        "fn": len(ground_truth) - len(used_g),
        "matches": matches,
        "missed": [ground_truth[gi] for gi in range(len(ground_truth))
                   if gi not in used_g],
        "false_alarms": [detections[di] for di in range(len(detections))
                         if di not in used_d],
    }


def evaluate(scenes, detections_per_scene) -> dict:
    """Aggregate precision/recall/F1, per-type recall, severity accuracy,
    and the explicit miss / false-alarm lists."""
    tp = fp = fn = 0
    per_type = {t: {"detected": 0, "total": 0} for t in ("pothole", "crack")}
    matches, missed, false_alarms = [], [], []
    for scene, dets in zip(scenes, detections_per_scene):
        m = match_frame(dets, scene.defects)
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
        matches += m["matches"]
        for gt in scene.defects:
            per_type[gt.defect_type]["total"] += 1
        for match in m["matches"]:
            per_type[match["gt_type"]]["detected"] += 1
        missed += [{"frame_id": scene.frame_id, "defect_type": g.defect_type,
                    "severity": g.severity, "subtle": g.subtle}
                   for g in m["missed"]]
        false_alarms += [{"frame_id": scene.frame_id,
                          "defect_type": d["defect_type"],
                          "severity": d["severity"], "area": d["area"]}
                         for d in m["false_alarms"]]
    precision, recall, f1 = prf(tp, fp, fn)
    n = len(matches)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_type_recall": {
            t: {**v, "recall": round(v["detected"] / v["total"], 4)
                if v["total"] else 0.0}
            for t, v in per_type.items()},
        "type_accuracy_on_matched": round(
            sum(m["type_correct"] for m in matches) / n, 4) if n else 0.0,
        "severity_accuracy_on_matched": round(
            sum(m["severity_correct"] for m in matches) / n, 4) if n else 0.0,
        "severity_within_one_on_matched": round(
            sum(m["severity_within_one"] for m in matches) / n, 4) if n else 0.0,
        "mean_iou_on_matched": round(
            sum(m["iou"] for m in matches) / n, 4) if n else 0.0,
        "missed_defects": missed,
        "false_alarms": false_alarms,
    }
