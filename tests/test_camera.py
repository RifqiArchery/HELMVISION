import socketserver
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from app.ai.detector import Detection, DetectionResult
from app.camera.camera_manager import CameraManager
from app.camera.camera_worker import CameraSource, CameraStatus, CameraType, mask_url, test_connection
from app.camera.slot import LatestSlot
from app.config import CameraConfig

check_connection = test_connection
del test_connection


def wait_until(fn, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(0.02)
    return False


class FakeDetector:
    def __init__(self, delay=0.0, fail_first=0):
        self.delay, self.fail = delay, fail_first

    def detect(self, image):
        time.sleep(self.delay)
        if self.fail > 0:
            self.fail -= 1
            raise RuntimeError("gagal sengaja")
        return DetectionResult([Detection((10, 10, 60, 60), 0.9, 1, "No Helmet", "no_helmet")], self.delay * 1000)


class MjpegCamera(socketserver.ThreadingTCPServer):
    """Kamera IP tiruan yang bisa diputus."""
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port=0):
        self.alive = True
        _, buf = cv2.imencode(".jpg", np.random.randint(0, 255, (240, 320, 3), np.uint8))
        self.jpeg = buf.tobytes()
        super().__init__(("127.0.0.1", port), _MjpegHandler)
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    @property
    def port(self):
        return self.server_address[1]

    def kill(self):
        self.alive = False
        self.shutdown()
        self.server_close()


class _MjpegHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while self.server.alive:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(self.server.jpeg)
                                 + self.server.jpeg + b"\r\n")
                time.sleep(0.03)
        except OSError:
            pass

    def log_message(self, *args):
        pass


class CameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = str(Path(cls.tmp.name) / "v.avi")
        w = cv2.VideoWriter(cls.video, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
        for i in range(45):
            w.write(np.full((240, 320, 3), i * 5, np.uint8))
        w.release()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def manager(self, detector=None, **cfg):
        cfg = {"max_fps": 25, "open_timeout": 2, "read_timeout": 1, "reconnect_min": 0.2, "reconnect_max": 0.5, **cfg}
        m = CameraManager(detector or FakeDetector(), CameraConfig(**cfg))
        self.addCleanup(m.shutdown)
        return m

    def file_cam(self, i=1):
        return CameraSource(i, f"file{i}", self.video, CameraType.FILE)

    def state(self, m, i=1):
        return next(s for s in m.states() if s.id == i)

    def test_slot_keeps_only_latest(self):
        slot = LatestSlot()
        for i in range(100):
            slot.put(i)
        self.assertEqual(slot.get(), (100, 99))
        self.assertEqual(slot.get(100, 0.05), (100, None))

    def test_mask_url(self):
        self.assertEqual(mask_url("rtsp://admin:rahasia@10.0.0.2/s1"), "rtsp://***@10.0.0.2/s1")

    def test_detects_and_limits_fps(self):
        m = self.manager(max_fps=10)
        m.add(self.file_cam())
        m.start(1)
        time.sleep(3.5)  # lebih lama dari videonya, jadi pengulangan ikut teruji
        s = self.state(m)
        self.assertEqual(s.status, CameraStatus.ONLINE)
        self.assertEqual((s.no_helmet, s.reconnects), (1, 0))
        self.assertAlmostEqual(s.camera_fps, 10, delta=1.5)
        self.assertAlmostEqual(s.detection_fps, 10, delta=1.5)

    def test_slow_ai_does_not_slow_capture(self):
        m = self.manager(FakeDetector(delay=0.3))
        m.add(self.file_cam())
        m.start(1)
        time.sleep(3)
        s = self.state(m)
        self.assertGreater(s.camera_fps, 20)
        self.assertLess(s.detection_fps, 4)
        self.assertLess(s.delay_ms, 900)

    def test_dead_camera_does_not_block_others(self):
        m = self.manager()
        m.add(self.file_cam())
        m.add(CameraSource(2, "mati", "http://127.0.0.1:9/video", CameraType.IP))
        m.start(1), m.start(2)
        self.assertTrue(wait_until(lambda: self.state(m, 2).reconnects >= 1))
        t = time.perf_counter()
        states = m.states()
        self.assertLess(time.perf_counter() - t, 0.05)
        self.assertEqual([s.status for s in states], [CameraStatus.ONLINE, CameraStatus.RECONNECTING])
        self.assertTrue(states[1].error)

    def test_reconnects_after_ip_camera_drops(self):
        server = MjpegCamera()
        port = server.port
        m = self.manager()
        m.add(CameraSource(1, "ip", f"http://127.0.0.1:{port}/video", CameraType.IP))
        m.start(1)
        self.assertTrue(wait_until(lambda: self.state(m).no_helmet == 1), self.state(m))
        server.kill()
        self.assertTrue(wait_until(lambda: self.state(m).status is CameraStatus.RECONNECTING), self.state(m))
        self.assertEqual(self.state(m).no_helmet, 0)
        server = MjpegCamera(port)
        self.addCleanup(server.kill)
        self.assertTrue(wait_until(lambda: self.state(m).status is CameraStatus.ONLINE, 15), self.state(m))

    def test_survives_detector_and_listener_errors(self):
        m = self.manager(FakeDetector(fail_first=2))
        seen = []

        def bad(_):
            raise ValueError("listener rusak")
        m.add_listener(bad)
        m.add_listener(lambda a: seen.append(a.camera_id))
        m.add(self.file_cam())
        m.start(1)
        self.assertTrue(wait_until(lambda: len(seen) > 5))
        self.assertEqual(m.inference.errors, 2)

    def test_unplugged_webcam_reconnects(self):
        class Webcam:
            opened = 0

            def __init__(self):
                Webcam.opened += 1
                self.left = 5 if Webcam.opened == 1 else 10 ** 9

            def isOpened(self): return True
            def get(self, _): return 30
            def grab(self): return True
            def release(self): pass

            def retrieve(self):
                self.left -= 1
                return (True, np.zeros((240, 320, 3), np.uint8)) if self.left >= 0 else (False, None)

        m = self.manager(read_timeout=0.5)
        m.add(CameraSource(1, "webcam", "0", CameraType.USB))
        with mock.patch("app.camera.camera_worker.open_capture", lambda *_: Webcam()):
            m.start(1)
            self.assertTrue(wait_until(lambda: self.state(m).status is CameraStatus.RECONNECTING, 5))
            self.assertTrue(wait_until(lambda: self.state(m).status is CameraStatus.ONLINE, 5))
            cpu = time.process_time()
            time.sleep(1)
            self.assertLess(time.process_time() - cpu, 0.5)
            m.stop(1)

    def test_mjpeg_stream(self):
        m = self.manager()
        m.add(self.file_cam())
        m.start(1)
        stop = threading.Event()
        chunk = next(m.stream(1).mjpeg(stop))
        jpeg = chunk.split(b"\r\n\r\n", 1)[1]
        self.assertEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape, (240, 320, 3))

    def test_restart_update_and_clean_shutdown(self):
        before = threading.active_count()
        m = self.manager()
        m.add(self.file_cam())
        for _ in range(5):
            m.start(1)
            self.assertTrue(wait_until(lambda: self.state(m).status is CameraStatus.ONLINE))
            m.stop(1)
            self.assertEqual(self.state(m).status, CameraStatus.STOPPED)
        m.start(1)
        m.update(CameraSource(1, "baru", self.video, CameraType.FILE))
        self.assertTrue(wait_until(lambda: self.state(m).no_helmet == 1))
        self.assertEqual(self.state(m).name, "baru")
        m.shutdown()
        self.assertTrue(wait_until(lambda: threading.active_count() <= before, 3))

    def test_connection_check(self):
        cfg = CameraConfig(open_timeout=1, read_timeout=1)
        self.assertEqual(check_connection(self.file_cam(), cfg), (True, "320x240"))
        self.assertFalse(check_connection(CameraSource(1, "x", "bukan-file.mp4", CameraType.FILE), cfg)[0])


if __name__ == "__main__":
    unittest.main()
