import tempfile
import time
import unittest
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.ai.detector import DetectionResult
from app.ai.violation_analyzer import Tally
from app.camera.camera_worker import CameraType
from app.config import CameraConfig, StorageConfig
from app.database.database import Database
from app.database.repository import CameraRepository, DetectionLogRepository, ViolationRepository
from app.main import create_app
from app.services.monitoring_service import MonitoringService
from app.services.statistics_service import Period, StatisticsService
from tests.test_violations import rider

BASE = "http://127.0.0.1"
WS = "ws://127.0.0.1"  # alamat relatif di TestClient selalu memakai host testserver


class RiderDetector:
    def __init__(self, cfg):
        self.cfg = cfg

    def detect(self, image):
        return DetectionResult(rider(300, 200), 1.0)


def broken_model(cfg):
    raise RuntimeError("model rusak")


class ApiTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = str(self.root / "v.avi")
        w = cv2.VideoWriter(self.video, cv2.VideoWriter_fourcc(*"MJPG"), 25, (1280, 720))
        for _ in range(50):
            w.write(np.full((720, 1280, 3), 90, np.uint8))
        w.release()

    def client(self, detector=RiderDetector):
        storage = StorageConfig(self.root / "app.db", self.root / "foto")
        cfg = CameraConfig(open_timeout=2, read_timeout=1)
        return TestClient(create_app(lambda: MonitoringService(storage, cfg, detector)), base_url=BASE)

    def add(self, c, **kw):
        return c.post("/api/cameras", json={"name": "Uji", "type": "file", "source": self.video, **kw})

    def test_violation_reaches_browser_and_statistics(self):
        with self.client() as c, c.websocket_connect(f"{WS}/ws/events", headers={"origin": BASE}) as ws:
            cam = self.add(c).json()["id"]
            self.assertEqual(c.post(f"/api/cameras/{cam}/start").status_code, 204)
            kinds, v = set(), None
            while v is None or "status" not in kinds:
                e = ws.receive_json()
                kinds.add(e["type"])
                v = e.get("violation", v)
            self.assertEqual((v["camera"], v["type"], v["status"]), ("Uji", "no_helmet", "pending"))
            for kind in ("original", "annotated"):
                r = c.get(f"/api/violations/{v['id']}/image/{kind}")
                self.assertEqual(cv2.imdecode(np.frombuffer(r.content, np.uint8), 1).shape, (720, 1280, 3))
            r = c.get(f"/api/violations/{v['id']}/image/crop")
            h, w = cv2.imdecode(np.frombuffer(r.content, np.uint8), 1).shape[:2]
            self.assertTrue(200 < h < 400 and w > h, (w, h))
            self.assertEqual(c.get(f"/api/violations/{v['id']}/image/lain").status_code, 422)
            self.assertEqual(c.get("/api/violations/recent").json(), [v])
            self.assertEqual(c.post(f"/api/cameras/{cam}/stop").status_code, 204)
            time.sleep(0.3)
            s = c.get("/api/dashboard/summary").json()
            self.assertEqual((s["violations_today"], s["motorcycles"]), (1, 1))
            self.assertEqual(sum(c.get("/api/dashboard/chart?period=hour").json()["violations"]), 1)

    def test_video_waits_for_browser(self):
        with self.client() as c:
            cam = self.add(c).json()["id"]
            c.post(f"/api/cameras/{cam}/start")
            with c.websocket_connect(f"{WS}/ws/video/{cam}") as ws:
                for _ in range(5):
                    self.assertEqual(ws.receive_bytes()[:2], b"\xff\xd8")
                    ws.send_text("ok")
            c.post(f"/api/cameras/{cam}/stop")

    def test_settings_and_active_camera_survive_restart(self):
        with self.client() as c:
            cam = self.add(c).json()["id"]
            c.post(f"/api/cameras/{cam}/start")
            self.assertEqual(c.patch("/api/settings", json={"confidence": 0.55, "sound": False}).json()["confidence"], 0.55)
            self.assertEqual(c.patch("/api/settings", json={"confidence": 5}).status_code, 422)
        with self.client() as c:
            s = c.get("/api/settings").json()
            self.assertEqual((s["confidence"], s["sound"]), (0.55, False))
            service = c.app.state.service
            self.assertEqual(service.manager.inference.detector.cfg.conf, 0.55)
            self.assertNotEqual(service.manager.states()[0].status, "stopped")
            self.assertEqual(c.delete(f"/api/cameras/{cam}").status_code, 204)
            self.assertEqual(c.get("/api/cameras").json(), [])

    def test_camera_validation_and_hidden_password(self):
        with self.client() as c:
            self.assertEqual(self.add(c, type="usb", source="depan").status_code, 422)
            self.assertEqual(self.add(c, type="rtsp", source="http://x").status_code, 422)
            r = self.add(c, type="rtsp", source="rtsp://admin:rahasia@10.0.0.9/s")
            self.assertEqual(r.json()["source"], "rtsp://***@10.0.0.9/s")
            self.assertNotIn("rahasia", c.get("/api/cameras").text)
            self.assertEqual(self.add(c).status_code, 201)
            self.assertEqual(self.add(c).status_code, 409)
            self.assertEqual(c.post("/api/cameras/99/start").status_code, 404)

    def test_other_sites_are_blocked(self):
        with self.client() as c:
            evil = {"origin": "http://evil.example"}
            self.assertEqual(c.post("/api/cameras/1/stop", headers=evil).status_code, 403)
            self.assertEqual(c.get("/", headers={"host": "evil.example"}).status_code, 400)
            for url in ("/ws/events", "/ws/video/1"):
                with c.websocket_connect(WS + url, headers={"origin": BASE}):
                    pass
                with self.assertRaises(WebSocketDisconnect) as e, c.websocket_connect(WS + url, headers=evil) as ws:
                    ws.receive_text()
                self.assertEqual(e.exception.code, 1008)

    def test_broken_model_keeps_server_up(self):
        with self.assertLogs("app.services.monitoring_service", "ERROR"), self.client(broken_model):
            pass
        with self.client(broken_model) as c:
            cam = self.add(c).json()["id"]
            r = c.post(f"/api/cameras/{cam}/start")
            self.assertEqual((r.status_code, "model rusak" in r.text), (503, True))
            self.assertIn("model rusak", c.get("/api/settings").json()["model_error"])
            self.assertEqual([c.get(p).status_code for p in ("/", "/live")], [200, 200])


class StatisticsTest(unittest.TestCase):
    def test_periods(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "a.db")
            cam = CameraRepository(db).add("A", "0", CameraType.USB).id
            v, logs = ViolationRepository(db), DetectionLogRepository(db)
            stats, today = StatisticsService(db), date(2026, 3, 4)  # Rabu
            for i, day in enumerate(["2026-03-04 07:10:00", "2026-03-04 07:59:59", "2026-03-02 00:00:00", "2026-03-01 23:59:59",
                                     "2025-04-01 10:00:00", "2025-03-31 10:00:00"]):
                with db.transaction() as c:
                    c.execute("INSERT INTO violations (violation_code, camera_id, violation_type, confidence, original_image, "
                              "annotated_image, detected_at) VALUES (?, ?, 'no_helmet', .9, 'a', 'b', ?)", (f"V{i}", cam, day))
            logs.add(cam, Tally(5, 3, 2), time.mktime((2026, 3, 4, 7, 0, 0, 0, 0, -1)))
            hour, week, month = (stats.chart(p, today) for p in (Period.HOUR, Period.WEEK, Period.MONTH))
            self.assertEqual((hour["violations"][7], sum(hour["violations"]), hour["helmet"][7]), (2, 2, 3))
            self.assertEqual(week["violations"][-2:], [1, 3])
            self.assertEqual((month["labels"][0], month["violations"][0], month["violations"][-1]), ("Apr 2025", 1, 4))
            self.assertEqual(sum(stats.chart(Period.DAY, today)["violations"]), 4)
            s = stats.summary(today)
            self.assertEqual((s["violations"], s["violations_today"], s["helmet_today"]), (6, 2, 3))
            self.assertEqual(v.next_code(0)[-4:], "0001")
            db.close()


if __name__ == "__main__":
    unittest.main()
