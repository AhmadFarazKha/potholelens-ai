"""PotholeLens AI tests. Synthetic data only; no real-world claims."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from potholelens.cli import predict_image, run_demo
from potholelens.dataset import (DEFECT_TYPES, SEVERITIES, generate_dataset,
                                 make_scene, road_bounds, road_mask)
from potholelens.detect import (box_blur, calibrate_threshold,
                                classify_component, connected_components,
                                darkness_map, detect)
from potholelens.metrics import evaluate, iou, match_frame, prf
from potholelens.severity import (build_repair_queue, grade_severity,
                                  lane_centrality, priority_score,
                                  severity_score)


class TestDataset(unittest.TestCase):
    def test_scene_shape_and_dtype(self):
        s = make_scene(np.random.default_rng(1), "pothole")
        self.assertEqual(s.image.shape, (240, 320, 3))
        self.assertEqual(s.image.dtype, np.uint8)

    def test_normal_scene_has_no_defects(self):
        s = make_scene(np.random.default_rng(2), "normal")
        self.assertEqual(s.defects, [])
        self.assertEqual(s.label, 0)

    def test_pothole_scene_ground_truth(self):
        s = make_scene(np.random.default_rng(3), "pothole", severity="severe")
        self.assertEqual(len(s.defects), 1)
        self.assertEqual(s.defects[0].defect_type, "pothole")
        self.assertEqual(s.defects[0].severity, "severe")

    def test_crack_scene_ground_truth(self):
        s = make_scene(np.random.default_rng(4), "crack")
        self.assertEqual(s.defects[0].defect_type, "crack")
        self.assertIn(s.defects[0].severity, SEVERITIES)

    def test_severe_scene_has_two_defects(self):
        s = make_scene(np.random.default_rng(5), "severe")
        self.assertEqual(len(s.defects), 2)

    def test_boxes_inside_frame(self):
        rng = np.random.default_rng(6)
        for kind in ("pothole", "crack", "mixed", "severe"):
            for _ in range(5):
                for d in make_scene(rng, kind).defects:
                    self.assertGreaterEqual(d.box["x0"], 0)
                    self.assertLessEqual(d.box["x1"], 320)
                    self.assertGreater(d.box["x1"], d.box["x0"])
                    self.assertGreater(d.box["y1"], d.box["y0"])

    def test_seeded_reproducibility(self):
        a = make_scene(np.random.default_rng(7), "mixed")
        b = make_scene(np.random.default_rng(7), "mixed")
        self.assertTrue(np.array_equal(a.image, b.image))

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            make_scene(np.random.default_rng(8), "sinkhole")

    def test_generate_dataset_sizes(self):
        val, test = generate_dataset()
        self.assertEqual(len(val), 60)
        self.assertEqual(len(test), 120)
        self.assertTrue(all(s.frame_id for s in test))

    def test_road_geometry_widens_toward_camera(self):
        top = road_bounds(80)
        bottom = road_bounds(230)
        self.assertGreater(bottom[1] - bottom[0], top[1] - top[0])

    def test_road_mask_excludes_sky(self):
        mask = road_mask()
        self.assertFalse(mask[10].any())
        self.assertTrue(mask[200, 160])


class TestDetect(unittest.TestCase):
    def test_box_blur_preserves_constant(self):
        img = np.full((50, 60), 100.0)
        self.assertTrue(np.allclose(box_blur(img, 5), 100.0))

    def test_darkness_positive_on_pothole(self):
        s = make_scene(np.random.default_rng(11), "pothole", severity="severe")
        dark = darkness_map(s.image)
        b = s.defects[0].box
        self.assertGreater(dark[b["y0"]:b["y1"], b["x0"]:b["x1"]].max(), 25)

    def test_detect_severe_pothole(self):
        found = 0
        for seed in range(20, 28):
            s = make_scene(np.random.default_rng(seed), "pothole",
                           severity="severe")
            if detect(s.image, 14):
                found += 1
        self.assertGreaterEqual(found, 7)

    def test_detect_crack(self):
        found = 0
        for seed in range(30, 38):
            s = make_scene(np.random.default_rng(seed), "crack",
                           severity="high")
            if detect(s.image, 14):
                found += 1
        self.assertGreaterEqual(found, 7)

    def test_normal_frames_mostly_clean(self):
        alarms = sum(len(detect(make_scene(np.random.default_rng(seed),
                                           "normal").image, 14))
                     for seed in range(40, 55))
        self.assertLessEqual(alarms, 3)

    def test_detection_fields(self):
        s = make_scene(np.random.default_rng(50), "severe")
        dets = detect(s.image, 14)
        self.assertTrue(dets)
        for d in dets:
            self.assertIn(d["defect_type"], DEFECT_TYPES)
            self.assertIn(d["severity"], SEVERITIES)
            self.assertGreater(d["area"], 0)
            self.assertGreater(d["peak_darkness"], 0)

    def test_higher_threshold_fewer_detections(self):
        s = make_scene(np.random.default_rng(51), "mixed")
        self.assertLessEqual(len(detect(s.image, 40)),
                             len(detect(s.image, 10)))

    def test_classify_blob_as_pothole(self):
        self.assertEqual(classify_component(900, 40, 30), "pothole")

    def test_classify_ribbon_as_crack(self):
        self.assertEqual(classify_component(300, 90, 40), "crack")

    def test_connected_components_separate_blobs(self):
        mask = np.zeros((20, 20), bool)
        mask[2:5, 2:5] = True
        mask[14:17, 14:17] = True
        self.assertEqual(len(connected_components(mask)), 2)

    def test_connected_components_empty(self):
        self.assertEqual(connected_components(np.zeros((10, 10), bool)), [])

    def test_calibrate_threshold_on_validation(self):
        val, _ = generate_dataset()
        thr, sweep = calibrate_threshold(val)
        self.assertIn(thr, [s["threshold"] for s in sweep])
        best = max(sweep, key=lambda s: s["f1"])
        self.assertEqual(thr, best["threshold"])
        self.assertGreater(best["f1"], 0.9)


class TestSeverityAndQueue(unittest.TestCase):
    def test_severity_score_monotonic_in_area(self):
        self.assertGreater(severity_score("pothole", 1200, 30),
                           severity_score("pothole", 200, 30))

    def test_severity_score_monotonic_in_darkness(self):
        self.assertGreater(severity_score("pothole", 500, 45),
                           severity_score("pothole", 500, 15))

    def test_grade_extremes(self):
        self.assertEqual(grade_severity("pothole", 1400, 45), "severe")
        self.assertEqual(grade_severity("pothole", 60, 16), "low")

    def test_grade_crack_by_length(self):
        self.assertEqual(grade_severity("crack", 600, 40, length=130),
                         "severe")

    def test_lane_centrality_centre_beats_edge(self):
        centre = lane_centrality({"x0": 150, "x1": 170})
        edge = lane_centrality({"x0": 0, "x1": 20})
        self.assertGreater(centre, edge)

    def _det(self, severity, area=500, dark=30, x0=140):
        return {"defect_type": "pothole", "severity": severity,
                "box": {"x0": x0, "y0": 150, "x1": x0 + 40, "y1": 180},
                "area": area, "mean_darkness": dark}

    def test_priority_severe_beats_low(self):
        self.assertGreater(priority_score(self._det("severe")),
                           priority_score(self._det("low")))

    def test_repair_queue_ranked_worst_first(self):
        queue = build_repair_queue([
            {"frame_id": "f1", "detections": [self._det("low")]},
            {"frame_id": "f2", "detections": [self._det("severe"),
                                              self._det("medium")]}])
        self.assertEqual([q["rank"] for q in queue], [1, 2, 3])
        self.assertEqual(queue[0]["severity"], "severe")
        self.assertIn("24h", queue[0]["recommended_action"])

    def test_repair_queue_empty(self):
        self.assertEqual(build_repair_queue(
            [{"frame_id": "f", "detections": []}]), [])


class TestMetrics(unittest.TestCase):
    def test_iou_identical(self):
        b = {"x0": 0, "y0": 0, "x1": 10, "y1": 10}
        self.assertEqual(iou(b, b), 1.0)

    def test_iou_disjoint(self):
        a = {"x0": 0, "y0": 0, "x1": 10, "y1": 10}
        b = {"x0": 20, "y0": 20, "x1": 30, "y1": 30}
        self.assertEqual(iou(a, b), 0.0)

    def test_prf_perfect_and_empty(self):
        self.assertEqual(prf(10, 0, 0), (1.0, 1.0, 1.0))
        self.assertEqual(prf(0, 0, 0), (0.0, 0.0, 0.0))

    def test_match_frame_counts(self):
        s = make_scene(np.random.default_rng(60), "pothole", severity="high")
        gt = s.defects[0]
        det = {"defect_type": "pothole", "severity": "high", "box": gt.box}
        m = match_frame([det], s.defects)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 0, 0))
        self.assertTrue(m["matches"][0]["severity_correct"])

    def test_match_frame_miss_and_false_alarm(self):
        s = make_scene(np.random.default_rng(61), "crack")
        far = {"defect_type": "pothole", "severity": "low",
               "box": {"x0": 0, "y0": 0, "x1": 5, "y1": 5}}
        m = match_frame([far], s.defects)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (0, 1, 1))

    def test_evaluate_aggregates(self):
        _, test = generate_dataset()
        scenes = test[:12]
        result = evaluate(scenes, [detect(s.image, 14) for s in scenes])
        self.assertEqual(result["tp"] + result["fn"],
                         sum(len(s.defects) for s in scenes))
        self.assertIn("pothole", result["per_type_recall"])


class TestEndToEnd(unittest.TestCase):
    def test_demo_report_shape_and_quality(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_demo(Path(td))
            self.assertGreaterEqual(r["test_metrics"]["f1"], 0.90)
            self.assertGreaterEqual(r["test_metrics"]["precision"], 0.90)
            for name in ("report.json", "report.md", "repair_queue.json",
                         "cli_output.png", "annotated_normal.png",
                         "annotated_pothole.png", "annotated_crack.png",
                         "annotated_severe.png", "heatmap_severe.png",
                         "severity_priority_chart.png",
                         "precision_recall_chart.png"):
                self.assertTrue((Path(td) / name).exists(), name)
            saved = json.loads((Path(td) / "report.json").read_text())
            self.assertIn("SYNTHETIC", saved["data"])
            self.assertGreater(saved["repair_queue_size"], 50)

    def test_predict_user_png(self):
        s = make_scene(np.random.default_rng(70), "severe")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "frame.png"
            Image.fromarray(s.image).save(p)
            out = predict_image(str(p))
            self.assertTrue(out["detections"])
            self.assertIn("SYNTHETIC", out["note"])


if __name__ == "__main__":
    unittest.main()
