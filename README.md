# PotholeLens AI — Road-Damage Inspection from Dashcam/Phone Frames

**Computer Vision flagship by Ahmad Faraz Khan** (Islamabad, Pakistan — open to
remote roles worldwide). PotholeLens inspects road frames for potholes and
cracks, grades each defect's severity, and turns a folder of frames into a
ranked municipal repair-priority queue — the output a road crew actually
needs, not just bounding boxes.

> **Honest data note:** the bundled dataset is **synthetic** — seeded
> perspective road scenes generated in code (`potholelens/dataset.py`) with
> ground-truth boxes, lane markings, and normal confounders (oil stains,
> repair patches, shadows). It proves the pipeline end-to-end on real pixels;
> it is not real road photography and **no real-world accuracy is claimed**.
> Every number below must be re-measured on real dashcam frames first.

![CLI output](outputs/cli_output.png)

## Problem
Cities inspect roads by sending crews to drive and eyeball, or by buying
expensive survey vehicles. Meanwhile every bus, delivery van and citizen phone
already carries a camera. Most portfolio CV projects stop at a YOLO pothole
demo on a public dataset: no severity grade, no repair ranking, no failure
analysis, no confounders. A municipality cannot dispatch a crew from "box
detected" — it needs *which defect, how bad, fix in what order*. PotholeLens
is built around exactly that gap.

## Features
- **Local-background darkness detection** (numpy only): integral-image box
  blur estimates the road background; damage is what is darker than its
  surroundings. Bright lane-marking halos are masked out — the classic
  false-alarm ring around markings — and speckle clusters are rejected by a
  peak-darkness floor.
- **Pothole vs crack by shape**: filled blob vs thin ribbon (fill ratio,
  mean width, aspect), per-component boxes.
- **Severity grading** (low/medium/high/severe) from measured area/length +
  mean darkness as a depth *proxy* (not a depth measurement), with cutoffs
  chosen from validation-split score distributions.
- **Repair-priority queue**: every detection across all frames ranked by
  severity, size, lane centrality (tyre-strike likelihood) and darkness,
  with a plain-language recommended action per grade — exported as
  `outputs/repair_queue.json` and a municipal-style `outputs/report.md`.
- **Calibrated threshold**: darkness threshold chosen by maximum F1 on a
  validation split; the full sweep is published. The test set never touches it.
- **Measured evaluation**: precision/recall/F1 vs ground-truth boxes
  (IoU >= 0.25, stated openly because thin crack boxes make strict 0.5 IoU
  misleading), per-type recall, type/severity accuracy, mean IoU, latency,
  and an explicit missed-defect + false-alarm list.
- **Zero heavy dependencies**: Python 3.10+, numpy + Pillow only. No OpenCV,
  no GPU, no model download. About 15-17 ms/frame on CPU.
- **Inspect your own frame**: `python -m potholelens predict frame.png`.

## Architecture
```mermaid
flowchart LR
    A[Road frame 320x240] --> B[Grayscale + speckle smoothing]
    B --> C[Local background<br/>integral-image blur]
    C --> D[Darkness map<br/>background - image]
    D --> E[Road trapezoid mask<br/>minus lane-marking halo]
    F[Validation split] --> G[F1 threshold calibration<br/>threshold = 14] --> E
    E --> H[Connected components]
    H --> I[Shape typing<br/>pothole vs crack]
    I --> J[Severity grade<br/>area + darkness proxy]
    J --> K[Repair-priority queue<br/>ranked + recommended action]
    J --> L[Annotated frames + heatmap]
```

## Screenshots (real run output)
| Severe frame | Pothole | Crack |
|---|---|---|
| ![severe](outputs/annotated_severe.png) | ![pothole](outputs/annotated_pothole.png) | ![crack](outputs/annotated_crack.png) |

| Severity + repair queue | Precision / recall |
|---|---|
| ![severity](outputs/severity_priority_chart.png) | ![pr](outputs/precision_recall_chart.png) |

## Measured results (synthetic test set, seed 20261222)
Dataset: 60 validation frames, 120 test frames (36 normal with confounders,
96 ground-truth defects: 48 potholes, 48 cracks, ~25% subtle low-contrast).
Threshold 14 from validation F1.

| Metric | Value |
|---|---|
| Precision | 0.978 |
| Recall | 0.938 |
| F1 | 0.957 |
| TP / FP / FN | 90 / 2 / 6 |
| Pothole recall | 43/48 (89.6%) |
| Crack recall | 47/48 (97.9%) |
| Type accuracy (matched) | 0.856 |
| Severity exact (matched) | 0.622 |
| Severity within one grade | 0.956 |
| Mean IoU (matched) | 0.768 |
| Repair queue | 92 ranked defects |
| Latency | about 15-17 ms/frame (CPU, numpy) |

**Failure cases, honestly:** 6 defects missed, 2 false alarms. Four of the
six misses are subtle low-contrast defects; the other two are severe
potholes that overlap a crack in the same frame and merge into one component
— overlapping damage is this classical pipeline's known weak spot, and
`outputs/report.json` lists every miss. Severity grading is exact only
62.2% of the time (95.6% within one grade): darkness is a weak depth proxy,
stated as such.

## Setup
Windows PowerShell:
```powershell
git clone https://github.com/AhmadFarazKha/potholelens-ai
cd potholelens-ai
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\run_demo.py
python -m unittest discover -s tests
```
Linux / macOS:
```bash
git clone https://github.com/AhmadFarazKha/potholelens-ai
cd potholelens-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py
python -m unittest discover -s tests
```

## Usage
```bash
python scripts/run_demo.py                  # dataset -> calibrate -> evaluate -> outputs/
python -m potholelens demo                  # same, via package CLI
python -m potholelens predict my_frame.png  # inspect one PNG (JSON detections + queue)
```

## Limitations
- Synthetic data only; real roads (wet asphalt, glare, worn markings, other
  vehicles, camera shake, night) will shift every number. Re-measure and
  recalibrate on real labelled dashcam frames before any operational use.
- Assumes a roughly fixed dashcam viewpoint (known road trapezoid) and
  daylight. Handheld/arbitrary viewpoints need a learned road segmentation.
- Classical features, not a learned model: overlapping pothole+crack merges
  into one detection, subtle low-contrast damage is missed, and severity
  from darkness is a proxy, not measured depth. A YOLO/RF-DETR detector
  trained on real data (e.g. RDD2022-style) is the upgrade path; this repo
  is the explainable baseline and evaluation harness it should have to beat.
- Not a replacement for a validated municipal road-survey system.

## Roadmap
- Real dashcam frame import + labelling workflow, recalibration per camera
- Learned detector backend behind the same severity/queue/eval harness
- GPS/frame-position tagging so the queue maps to road segments
- ONNX/edge export notes for in-vehicle deployment

## Credits & license
Built by **Ahmad Faraz Khan**, Senior Full-Stack AI Engineer — Islamabad,
Pakistan; open to AI / Computer Vision / ML roles, remote worldwide and in
Islamabad/Rawalpindi. Prior-art framing (public road-damage datasets,
commercial survey systems) is discussed in `RESEARCH.md`; all code and data
generation here are original.
MIT License — see `LICENSE`. Dependencies: numpy (BSD), Pillow (HPND).
