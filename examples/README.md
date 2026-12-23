# Examples

- `../outputs/annotated_<kind>.png` — detector boxes + severity labels on one
  synthetic test frame of each kind (normal, pothole, crack, mixed, severe).
- `../outputs/heatmap_severe.png` — darkness-below-background heatmap for the
  severe frame.
- `../outputs/severity_priority_chart.png` / `precision_recall_chart.png` —
  severity distribution, top repair priorities, precision/recall/F1.
- `../outputs/report.md` + `report.json` — municipal-style inspection report
  with measured metrics, failure cases and the validation threshold sweep.
- `../outputs/repair_queue.json` — the full ranked repair-priority queue
  (92 defects in the seeded run) with recommended actions.
- Inspect your own image: `python -m potholelens predict path/to/frame.png`
  (threshold calibrated on synthetic scenes — re-measure on real dashcam
  frames before any operational use).
