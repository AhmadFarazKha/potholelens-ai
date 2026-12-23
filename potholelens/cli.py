"""CLI: `python -m potholelens demo` (full eval + municipal report) and
`python -m potholelens predict frame.png` (single user frame)."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import generate_dataset
from .detect import calibrate_threshold, darkness_map, detect
from .metrics import IOU_MATCH, evaluate
from .severity import build_repair_queue
from .visualize import (annotated_frame, cli_capture, heatmap_overlay,
                        precision_recall_chart, severity_priority_chart)

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
SEED = 20261222


def run_demo(out_dir: Path = OUTPUTS, seed: int = SEED) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    val, test = generate_dataset(seed=seed)
    threshold, sweep = calibrate_threshold(val)

    t0 = time.perf_counter()
    detections = [detect(s.image, threshold) for s in test]
    latency_ms = (time.perf_counter() - t0) / len(test) * 1000

    metrics = evaluate(test, detections)
    queue = build_repair_queue(
        [{"frame_id": s.frame_id, "detections": d}
         for s, d in zip(test, detections)])
    severity_counts = dict(Counter(d["severity"] for dets in detections
                                   for d in dets))
    gt_total = sum(len(s.defects) for s in test)

    report = {
        "project": "PotholeLens AI",
        "data": "SYNTHETIC seeded road scenes (not real road photography)",
        "seed": seed,
        "dataset": {"validation_frames": len(val), "test_frames": len(test),
                    "test_normal_frames": sum(1 for s in test if not s.defects),
                    "test_ground_truth_defects": gt_total},
        "darkness_threshold_from_validation_f1": threshold,
        "iou_match_rule": IOU_MATCH,
        "test_metrics": {k: metrics[k] for k in (
            "tp", "fp", "fn", "precision", "recall", "f1",
            "type_accuracy_on_matched", "severity_accuracy_on_matched",
            "severity_within_one_on_matched", "mean_iou_on_matched")},
        "per_type_recall": metrics["per_type_recall"],
        "severity_counts_detected": severity_counts,
        "repair_queue_top10": queue[:10],
        "repair_queue_size": len(queue),
        "latency_ms_per_frame": round(latency_ms, 2),
        "missed_defects": metrics["missed_defects"],
        "false_alarms": metrics["false_alarms"],
        "threshold_sweep_validation": sweep,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "repair_queue.json").write_text(json.dumps(queue, indent=2))

    # Annotated example frames: one per kind, real detections only.
    # Prefer the richest example per kind (most detections; severe frames
    # where both defects were found) so hero images show the full output.
    def example_score(i):
        scene, dets = test[i], detections[i]
        types = [d["defect_type"] for d in dets]
        if scene.kind in ("pothole", "crack"):
            return (scene.kind in types, len(dets))
        if scene.kind == "severe":
            return (len(dets) == 2,
                    any(d["defect_type"] == "pothole"
                        and d["severity"] == "severe" for d in dets))
        return (len(dets),)

    order = sorted(range(len(test)), key=example_score, reverse=True)
    shown = set()
    for scene, dets in [(test[i], detections[i]) for i in order]:
        if scene.kind in shown:
            continue
        if scene.kind == "normal" and dets:
            continue  # show a clean normal frame, not a false-alarm frame
        if scene.kind != "normal" and not dets:
            continue
        shown.add(scene.kind)
        label = ", ".join(f"{d['defect_type']} {d['severity']}" for d in dets)
        annotated_frame(scene.image, dets,
                        f"{scene.kind}  {scene.frame_id}  ->  {label or 'no damage'}"
                        ).save(out_dir / f"annotated_{scene.kind}.png")
        if scene.kind == "severe":
            heatmap_overlay(scene.image, darkness_map(scene.image), dets,
                            "darkness heatmap  severe frame").save(
                out_dir / "heatmap_severe.png")

    severity_priority_chart(queue, severity_counts).save(
        out_dir / "severity_priority_chart.png")
    precision_recall_chart(metrics).save(out_dir / "precision_recall_chart.png")

    m = report["test_metrics"]
    lines = [
        "$ python scripts/run_demo.py",
        f"dataset (SYNTHETIC): validation {len(val)} frames | test {len(test)} frames "
        f"| {gt_total} ground-truth defects",
        f"darkness threshold (validation F1): {threshold:.0f}",
        f"TEST  precision {m['precision']:.3f}   recall {m['recall']:.3f}   "
        f"F1 {m['f1']:.3f}   (IoU>={IOU_MATCH})",
        "per-type recall: " + "  ".join(
            f"{k} {v['detected']}/{v['total']}"
            for k, v in metrics["per_type_recall"].items()),
        f"severity exact {m['severity_accuracy_on_matched']:.3f}   "
        f"within-one-grade {m['severity_within_one_on_matched']:.3f}",
        f"repair queue: {len(queue)} ranked defects   "
        f"top: {queue[0]['frame_id']} {queue[0]['defect_type']} "
        f"{queue[0]['severity']} (priority {queue[0]['priority_score']:.1f})",
        f"latency: {latency_ms:.1f} ms/frame (CPU, numpy)",
        f"missed defects: {len(metrics['missed_defects'])}   "
        f"false alarms: {len(metrics['false_alarms'])}",
        "honest limit: synthetic scenes only - re-measure on real dashcam frames",
    ]
    cli_capture(lines).save(out_dir / "cli_output.png")
    _write_report_md(out_dir, report)
    for line in lines:
        print(line)
    return report


def _write_report_md(out_dir: Path, r: dict) -> None:
    m = r["test_metrics"]
    per_type = "\n".join(
        f"| {k} | {v['detected']}/{v['total']} | {v['recall']:.1%} |"
        for k, v in r["per_type_recall"].items())
    queue_rows = "\n".join(
        f"| {q['rank']} | {q['frame_id']} | {q['defect_type']} | "
        f"{q['severity']} | {q['priority_score']} | {q['recommended_action']} |"
        for q in r["repair_queue_top10"])
    sweep = "\n".join(
        f"| {s['threshold']} | {s['precision']} | {s['recall']} | {s['f1']} |"
        for s in r["threshold_sweep_validation"])
    (out_dir / "report.md").write_text(f"""# PotholeLens AI — municipal road-damage inspection report

Data: **{r['data']}** (seed {r['seed']}). Validation {r['dataset']['validation_frames']}
frames; test {r['dataset']['test_frames']} frames
({r['dataset']['test_normal_frames']} normal, {r['dataset']['test_ground_truth_defects']}
ground-truth defects). Darkness threshold {r['darkness_threshold_from_validation_f1']}
chosen by max F1 on validation, never on test. Match rule: IoU >= {r['iou_match_rule']}.

| Metric (test) | Value |
|---|---|
| Precision | {m['precision']} |
| Recall | {m['recall']} |
| F1 | {m['f1']} |
| TP/FP/FN | {m['tp']}/{m['fp']}/{m['fn']} |
| Type accuracy (matched) | {m['type_accuracy_on_matched']} |
| Severity exact (matched) | {m['severity_accuracy_on_matched']} |
| Severity within one grade | {m['severity_within_one_on_matched']} |
| Mean IoU (matched) | {m['mean_iou_on_matched']} |
| Latency | {r['latency_ms_per_frame']} ms/frame (CPU) |

## Per-type recall (test)
| Type | Detected | Recall |
|---|---|---|
{per_type}

## Repair-priority queue (top 10 of {r['repair_queue_size']})
| Rank | Frame | Type | Severity | Priority | Recommended action |
|---|---|---|---|---|---|
{queue_rows}

Full ranked queue: `repair_queue.json`.

## Failure cases (honest)
Missed defects: {len(r['missed_defects'])} — {r['missed_defects']}
False alarms: {len(r['false_alarms'])} — {r['false_alarms']}

## Validation threshold sweep
| Threshold | Precision | Recall | F1 |
|---|---|---|---|
{sweep}
""")


def predict_image(path: str, seed: int = SEED) -> dict:
    """Inspect one user frame. Threshold calibrated on the synthetic
    validation split; verdicts on real photos are unvalidated -- stated."""
    val, _ = generate_dataset(seed=seed)
    threshold, _ = calibrate_threshold(val)
    img = Image.open(path).convert("RGB").resize((320, 240), Image.NEAREST)
    detections = detect(np.asarray(img), threshold)
    queue = build_repair_queue([{"frame_id": Path(path).name,
                                 "detections": detections}])
    return {"file": path, "threshold": threshold, "detections": detections,
            "repair_queue": queue,
            "note": "threshold calibrated on SYNTHETIC scenes; re-measure on "
                    "real dashcam frames before any operational use"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="potholelens")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    pp = sub.add_parser("predict")
    pp.add_argument("image")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        run_demo()
    else:
        print(json.dumps(predict_image(args.image), indent=2))
    return 0
