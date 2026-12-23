# PotholeLens AI — municipal road-damage inspection report

Data: **SYNTHETIC seeded road scenes (not real road photography)** (seed 20261222). Validation 60
frames; test 120 frames
(36 normal, 96
ground-truth defects). Darkness threshold 14.0
chosen by max F1 on validation, never on test. Match rule: IoU >= 0.25.

| Metric (test) | Value |
|---|---|
| Precision | 0.9783 |
| Recall | 0.9375 |
| F1 | 0.9574 |
| TP/FP/FN | 90/2/6 |
| Type accuracy (matched) | 0.8556 |
| Severity exact (matched) | 0.6222 |
| Severity within one grade | 0.9556 |
| Mean IoU (matched) | 0.7675 |
| Latency | 14.64 ms/frame (CPU) |

## Per-type recall (test)
| Type | Detected | Recall |
|---|---|---|
| pothole | 43/48 | 89.6% |
| crack | 47/48 | 97.9% |

## Repair-priority queue (top 10 of 92)
| Rank | Frame | Type | Severity | Priority | Recommended action |
|---|---|---|---|---|---|
| 1 | frame-102 | crack | severe | 64.8 | Emergency patch within 24h; cone off lane section |
| 2 | frame-115 | pothole | severe | 64.71 | Emergency patch within 24h; cone off lane section |
| 3 | frame-023 | crack | severe | 64.07 | Emergency patch within 24h; cone off lane section |
| 4 | frame-090 | pothole | severe | 63.73 | Emergency patch within 24h; cone off lane section |
| 5 | frame-092 | crack | severe | 63.68 | Emergency patch within 24h; cone off lane section |
| 6 | frame-025 | crack | severe | 62.91 | Emergency patch within 24h; cone off lane section |
| 7 | frame-055 | pothole | severe | 62.88 | Emergency patch within 24h; cone off lane section |
| 8 | frame-028 | pothole | severe | 62.78 | Emergency patch within 24h; cone off lane section |
| 9 | frame-065 | crack | severe | 62.78 | Emergency patch within 24h; cone off lane section |
| 10 | frame-103 | crack | severe | 62.72 | Emergency patch within 24h; cone off lane section |

Full ranked queue: `repair_queue.json`.

## Failure cases (honest)
Missed defects: 6 — [{'frame_id': 'frame-001', 'defect_type': 'pothole', 'severity': 'low', 'subtle': True}, {'frame_id': 'frame-023', 'defect_type': 'pothole', 'severity': 'severe', 'subtle': False}, {'frame_id': 'frame-044', 'defect_type': 'pothole', 'severity': 'low', 'subtle': True}, {'frame_id': 'frame-048', 'defect_type': 'pothole', 'severity': 'low', 'subtle': True}, {'frame_id': 'frame-051', 'defect_type': 'pothole', 'severity': 'severe', 'subtle': False}, {'frame_id': 'frame-063', 'defect_type': 'crack', 'severity': 'low', 'subtle': True}]
False alarms: 2 — [{'frame_id': 'frame-028', 'defect_type': 'crack', 'severity': 'high', 'area': 152}, {'frame_id': 'frame-069', 'defect_type': 'pothole', 'severity': 'low', 'area': 74}]

## Validation threshold sweep
| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 10.0 | 0.975 | 0.975 | 0.975 |
| 12.0 | 0.975 | 0.975 | 0.975 |
| 14.0 | 1.0 | 1.0 | 1.0 |
| 16.0 | 1.0 | 1.0 | 1.0 |
| 18.0 | 1.0 | 0.975 | 0.9873 |
| 20.0 | 1.0 | 0.95 | 0.9744 |
| 22.0 | 0.9474 | 0.9 | 0.9231 |
| 25.0 | 0.9697 | 0.8 | 0.8767 |
| 28.0 | 0.9355 | 0.725 | 0.8169 |
