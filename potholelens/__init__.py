"""PotholeLens AI — road-damage inspection from dashcam/phone frames.

Local-background darkness detection of potholes + cracks, severity
grading, and a ranked municipal repair-priority queue. Synthetic seeded
data; see README limitations. No real-world accuracy is claimed.
"""
from .dataset import DEFECT_TYPES, SEVERITIES, Scene, generate_dataset, make_scene
from .detect import calibrate_threshold, darkness_map, detect
from .metrics import evaluate, iou, match_frame, prf
from .severity import build_repair_queue, grade_severity, priority_score

__version__ = "1.0.0"
__all__ = ["DEFECT_TYPES", "SEVERITIES", "Scene", "generate_dataset",
           "make_scene", "calibrate_threshold", "darkness_map", "detect",
           "evaluate", "iou", "match_frame", "prf", "build_repair_queue",
           "grade_severity", "priority_score"]
