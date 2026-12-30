import random
import sqlite3
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.ai.detector import Detection, DetectionResult
from app.ai.violation_analyzer import Tally, ViolationAnalyzer
from app.camera.camera_worker import CameraType, Frame
from app.camera.inference_worker import AnalyzedFrame
from app.config import StorageConfig, ViolationConfig
from app.database.database import Database
from app.database.repository import CameraRepository, DetectionLogRepository, SettingsRepository, ViolationRepository
from app.services.snapshot_service import SnapshotService, crop_around
from app.services.violation_service import ViolationService

T0 = datetime(2026, 1, 5, 10, 0, 0).timestamp()
FPS = 15


def rider(x, y, bare=True, conf=0.8, motor=True, head=True):
    out = []
    if motor:
        out.append(Detection((x, y, x + 100, y + 220), 0.9, 2, "Motorcycle", "motorcycle"))
    if head:
        role, name = ("no_helmet", "No Helmet") if bare else ("helmet", "Helmet")
        out.append(Detection((x + 30, y + 5, x + 70, y + 50), conf, 1, name, role))
    return out


def scene(boxes, color=(40, 40, 200)):
    img = np.full((720, 1280, 3), 90, np.uint8)
    for d in boxes:
        if d.role == "motorcycle":
            x1, y1, x2, y2 = d.box
            img[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = color
    return img


class AnalyzerTest(unittest.TestCase):
    def play(self, frames, colors=None, analyzer=None, start=0, **cfg):
        a = analyzer or ViolationAnalyzer(1, ViolationConfig(**cfg))
        out = []
        for i, dets in enumerate(frames):
            img = scene(dets, *(colors[i:i + 1] if colors else []))
            out += a.process(img, DetectionResult(dets, 1), T0 + (start + i) / FPS)
        self.analyzer = a
        return out

    def test_one_report_per_motorcycle(self):
        out = self.play([rider(100 + 8 * i, 200) for i in range(60)])
        self.assertEqual(len(out), 1)
        self.analyzer.flush()
        self.assertEqual(self.analyzer.take_tally(), Tally(1, 0, 1))

    def test_two_riders_side_by_side(self):
        out = self.play([rider(100 + 8 * i, 200) + rider(260 + 8 * i, 210) + rider(420 + 8 * i, 200, bare=False)
                         for i in range(60)])
        self.assertEqual(len(out), 2)
        self.assertEqual(len({v.track_id for v in out}), 2)
        self.analyzer.flush()
        self.assertEqual(self.analyzer.take_tally(), Tally(3, 1, 2))

    def test_brief_misread_is_ignored(self):
        # helm yang salah dibaca 2 dari setiap 10 frame
        out = self.play([rider(100 + 8 * i, 200, bare=i % 10 < 2) for i in range(80)])
        self.assertEqual(out, [])

    def test_flickering_detection_keeps_one_event(self):
        rng = random.Random(1)
        out = self.play([rider(100 + 6 * i, 200, motor=rng.random() > .25, head=rng.random() > .3) for i in range(120)])
        self.assertEqual(len(out), 1)

    def test_same_vehicle_after_occlusion(self):
        still = [rider(500, 200)] * 30
        out = self.play(still + [[]] * (3 * FPS) + still)
        self.assertEqual(len(out), 1)
        self.analyzer.flush()
        self.assertEqual(self.analyzer.take_tally().no_helmet, 1)

    def test_next_vehicle_at_same_spot_is_new_event(self):
        frames = [rider(500, 200)] * 30 + [[]] * (3 * FPS) + [rider(500, 200)] * 30
        colors = [(40, 40, 200)] * 75 + [(200, 160, 20)] * 30
        self.assertEqual(len(self.play(frames, colors)), 2)

    def test_same_spot_after_cooldown_is_new_event(self):
        still = [rider(500, 200)] * 30
        self.assertEqual(len(self.play(still + [[]] * (12 * FPS) + still)), 2)

    def test_pedestrian_is_not_a_violation(self):
        walk = [rider(100 + 3 * i, 200, motor=False) for i in range(60)]
        self.assertEqual(self.play(walk), [])
        self.assertEqual(len(self.play(walk, require_motorcycle=False)), 1)

    def test_bare_passenger_behind_helmeted_rider(self):
        extra = Detection((0, 0, 0, 0), 0.8, 1, "No Helmet", "no_helmet")
        frames = []
        for i in range(40):
            x = 100 + 8 * i
            frames.append(rider(x, 200, bare=False) + [Detection((x + 55, 215, x + 90, 255), *list(vars(extra).values())[1:])])
        self.assertEqual(len(self.play(frames)), 1)

    def test_evidence_is_clearest_frame(self):
        out = self.play([rider(100 + 8 * i, 200, conf=0.95 if i == 3 else 0.6) for i in range(30)])
        self.assertEqual(out[0].confidence, 0.95)
        self.assertAlmostEqual(out[0].detected_at, T0 + 3 / FPS, places=3)


class CropTest(unittest.TestCase):
    def test_crop_stays_inside_image(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        for box in [(-20, -10, 60, 200), (1200, 600, 1290, 730), (0, 0, 1280, 720), (600, 300, 604, 306), (300, -50, 500, 900)]:
            h, w = crop_around(img, box).shape[:2]
            self.assertTrue(50 <= h <= 720 and abs(w / h - 1.6) < 0.05, (box, w, h))


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "folder uji"
        self.db = Database(root / "app.db")
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.db.close)
        self.cams, self.violations = CameraRepository(self.db), ViolationRepository(self.db)
        self.logs = DetectionLogRepository(self.db)
        self.storage = StorageConfig(root / "app.db", root / "foto")
        self.service = ViolationService(self.violations, self.logs, SnapshotService(self.storage))
        self.cam = self.cams.add("Gerbang", "0", CameraType.USB, "Depan").id

    def feed(self, n=30, start=0, x=100):
        for i in range(n):
            dets = rider(x + 8 * i, 200)
            self.service.on_frame(AnalyzedFrame(self.cam, Frame(scene(dets), T0 + start + i / FPS), DetectionResult(dets, 1)))

    def test_saves_photos_and_rows(self):
        seen = []
        self.service.add_listener(seen.append)
        self.feed()
        self.feed(start=60)
        self.service.shutdown()
        rows = self.violations.recent()
        self.assertEqual([r.violation_code for r in rows], ["VIO-20260105-0002", "VIO-20260105-0001"])
        self.assertEqual([r.violation_code for r in seen], ["VIO-20260105-0001", "VIO-20260105-0002"])
        self.assertEqual((rows[0].camera_id, rows[0].verification_status), (self.cam, "pending"))
        original = cv2.imread(str(self.storage.snapshot_dir / rows[0].original_image))
        annotated = cv2.imread(str(self.storage.snapshot_dir / rows[0].annotated_image))
        self.assertEqual(original.shape, (720, 1280, 3))
        self.assertGreater(cv2.absdiff(original, annotated).max(), 50)
        self.assertEqual(self.logs.totals(), Tally(2, 0, 2))
        self.assertEqual(self.service.failed, 0)

    def test_code_survives_restart_and_new_day(self):
        self.violations.add("VIO-20260105-0041", self.cam, "no_helmet", .9, "a", "b", T0)
        self.assertEqual(ViolationRepository(self.db).next_code(T0), "VIO-20260105-0042")
        self.assertEqual(self.violations.next_code(T0 + 86400), "VIO-20260106-0001")

    def test_on_frame_does_not_wait_for_disk(self):
        slow = self.service.snapshots.save
        self.service.snapshots.save = lambda *a: (time.sleep(1), slow(*a))[1]
        t = time.perf_counter()
        self.feed(15)
        self.assertLess(time.perf_counter() - t, 0.8)
        self.service.shutdown()
        self.assertEqual(len(self.violations.recent()), 1)

    def test_disk_error_does_not_kill_service(self):
        ok, calls = self.service.snapshots.save, []

        def flaky(*a):
            calls.append(1)
            if len(calls) == 1:
                raise OSError("disk penuh")
            return ok(*a)
        self.service.snapshots.save = flaky
        self.feed()
        self.feed(start=60)
        self.service.shutdown()
        self.assertEqual((self.service.failed, len(self.violations.recent())), (1, 1))

    def test_foreign_key_and_checks(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.violations.add("X", 999, "no_helmet", .9, "a", "b", T0)

    def test_reads_while_writing(self):
        errors = []

        def write():
            try:
                for i in range(100):
                    self.logs.add(self.cam, Tally(1, 1, 0), T0)
            except Exception as e:
                errors.append(e)
        threads = [threading.Thread(target=write) for _ in range(3)]
        [t.start() for t in threads]
        while any(t.is_alive() for t in threads):
            self.logs.totals()
        self.assertEqual((errors, self.logs.totals().motorcycle), ([], 300))

    def test_settings_persist(self):
        s = SettingsRepository(self.db)
        s.set("conf", "0.4")
        s.set("conf", "0.5")
        again = Database(self.db.path)
        self.addCleanup(again.close)
        self.assertEqual(SettingsRepository(again).all(), {"conf": "0.5"})


if __name__ == "__main__":
    unittest.main()
