# PotholeLens AI — research & uniqueness note

Protocol: `RESEARCH-UNIQUENESS-PROTOCOL.md` (evidence first, no
"nobody can build this" claims). Caveat: competitor rows below are the
well-known prior-art categories for road-damage inspection, described
generically from established knowledge of the field; no live market search
was run for this build, so treat demand/gap scores as reasoned estimates,
not audited market data.

## Demand
Road-condition inspection is a standing Computer Vision application niche
(municipal maintenance, highway authorities, fleet/dashcam analytics,
insurers), and Pakistan's cities visibly struggle with pothole repair
backlogs that manual surveys cannot keep up with. The scarce, hireable
combination shown here is not "ran a pothole detector" but the full
operational chain: detection + severity grading + a ranked repair queue a
crew can dispatch from, with calibrated thresholds and published failures.

## Competitors / prior art
| Tool / benchmark | What it does well | Where it stops for this use |
|---|---|---|
| Public road-damage datasets (RDD2022-style) | Real labelled pothole/crack images, benchmark protocol | Data, not a deployable inspection product; no severity queue |
| Typical portfolio YOLO pothole demo | Quick bounding boxes on a public dataset | No severity, no repair ranking, no confounders, no failure list |
| Commercial road-survey systems (laser profilers, survey vehicles) | Accurate, proven, depth measurement | Expensive hardware + service contracts; closed, not inspectable |
| Smartphone roughness apps (accelerometer-based) | Cheap, crowdsourceable | Measures bumpiness, not visual defect type/severity/location |
| **PotholeLens AI** | Zero-heavy-dependency explainable detector; severity grades; ranked municipal repair queue with actions; calibrated threshold + sweep; per-type recall; seeded synthetic harness with ground truth + confounders; 39 tests | Synthetic data only; classical features merge overlapping damage; severity is a darkness proxy, not depth |

Gap statement: no small, dependency-light, fully measured road-inspection
baseline was identified that ships detection + severity + repair-priority
queue + failure analysis together; learned detectors are stronger as models
but stop at boxes, and survey systems are closed and hardware-priced.

## Scorecard (/100)
| Criterion | Score | Justification |
|---|---|---|
| Demand evidence /25 | 21 | Standing municipal/fleet CV niche; visible repair-backlog pain; queue output matches how crews dispatch |
| Gap vs existing tools /25 | 18 | Named prior art above; gap is the measured detection+severity+queue package, not a new algorithm |
| Real integration depth /20 | 16 | Real pixel pipeline, CLI predict on user PNG, annotated frames/heatmap, queue JSON + municipal report; no GPS/camera integration |
| Measured proof /20 | 17 | Precision 0.978, recall 0.938, F1 0.957, per-type recall, severity within-one 0.956, latency, published misses; synthetic data caps this |
| Ahmad-edge fit /10 | 9 | CV + full-stack + eval discipline, locally relevant problem |
| **Total** | **81** | Ships (>=70); honestly below the 85 flagship bar because data is synthetic — real dashcam frames + a learned-detector comparison are what would earn the remaining points |

## Reviewer attacks, answered
- "Synthetic data, so numbers are meaningless." -> Labelled synthetic
  everywhere; the harness (splits, calibration, per-type recall, severity
  accuracy, misses) is the deliverable and transfers unchanged to real
  frames. Numbers are never presented as real-world performance.
- "Threshold tuned on test?" -> No: max-F1 on validation (threshold 14),
  sweep published in `outputs/report.md`; test touched once. Severity
  cutoffs likewise chosen from validation score distributions.
- "Just use YOLO." -> Agreed as upgrade path (README roadmap); this is the
  explainable CPU baseline it must beat, at about 15-17 ms/frame with no GPU,
  and YOLO alone still does not produce severity grades or a repair queue.
- "Severity from darkness is fake depth." -> Stated as a proxy everywhere;
  exact-grade accuracy 0.622 and within-one 0.956 are published, not hidden.
- "Lane markings / stains / shadows will false-alarm." -> They are in the
  synthetic scenes as confounders; marking halos are masked, speckle is
  peak-filtered, and the test run produced 2 false alarms in 120 frames.
- "Where does it fail?" -> 6 misses listed in `outputs/report.json`: 4
  subtle low-contrast defects and 2 severe potholes merged with an
  overlapping crack into one component.
- "IoU 0.25 is lenient." -> Stated openly in README/report; thin crack
  boxes make 0.5 IoU misleading, and mean matched IoU 0.768 is published
  so readers can judge localisation quality themselves.
