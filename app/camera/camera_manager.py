import logging
import threading
import time
from dataclasses import dataclass

from app.ai.detector import HelmetDetector
from app.ai.model_loader import HELMET, MOTORCYCLE, NO_HELMET
from app.camera.camera_worker import CameraSource, CameraStatus, CameraWorker
from app.camera.inference_worker import InferenceWorker, Listener
from app.camera.stream_handler import StreamHandler
from app.config import CameraConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraState:
    id: int
    name: str
    status: CameraStatus
    error: str
    camera_fps: float
    detection_fps: float
    inference_ms: float
    delay_ms: float
    reconnects: int
    helmet: int
    no_helmet: int
    motorcycle: int


class CameraManager:
    """Pintu tunggal untuk menambah, menyalakan, dan memantau semua kamera."""

    def __init__(self, detector: HelmetDetector, cfg: CameraConfig | None = None):
        self.cfg = cfg or CameraConfig()
        self.inference = InferenceWorker(detector)
        self._cams: dict[int, CameraWorker] = {}
        self._streams: dict[int, StreamHandler] = {}
        self._lock = threading.RLock()
        self.inference.start()

    def add_listener(self, fn: Listener) -> None:
        self.inference.add_listener(fn)

    def add(self, cam: CameraSource) -> None:
        with self._lock:
            if cam.id in self._cams:
                raise ValueError(f"Kamera {cam.id} sudah ada")
            self._cams[cam.id] = CameraWorker(cam, self.cfg)

    def update(self, cam: CameraSource) -> None:
        """Ganti pengaturan kamera; kalau sedang menyala, dinyalakan ulang."""
        was_running = self._cams[cam.id].running
        self.remove(cam.id)
        self.add(cam)
        if was_running:
            self.start(cam.id)

    def remove(self, camera_id: int) -> None:
        self.stop(camera_id)
        with self._lock:
            del self._cams[camera_id]

    def start(self, camera_id: int) -> None:
        with self._lock:
            worker = self._cams[camera_id]
            if worker.running:
                return
            worker.start()
            self._streams[camera_id] = StreamHandler(self.inference.add(worker), self.cfg)

    def stop(self, camera_id: int) -> None:
        with self._lock:
            worker = self._cams[camera_id]
            self.inference.remove(camera_id)
            self._streams.pop(camera_id, None)
        # menunggu di luar lock, supaya kamera lain tetap bisa dipantau
        worker.stop()

    def stream(self, camera_id: int) -> StreamHandler | None:
        return self._streams.get(camera_id)

    def states(self) -> list[CameraState]:
        with self._lock:
            workers = list(self._cams.values())
            streams = dict(self._streams)
        out = []
        for w in workers:
            ch = streams[w.cam.id].channel if w.cam.id in streams else None
            item = ch.results.get()[1] if ch and w.status is CameraStatus.ONLINE else None
            count = item.result.count if item else lambda role: 0
            out.append(CameraState(
                w.cam.id, w.cam.name, w.status, w.error, round(w.fps.value, 1),
                round(ch.fps.value, 1) if ch else 0.0,
                round(item.result.inference_ms, 1) if item else 0.0,
                round((time.time() - item.frame.captured_at) * 1000) if item else 0,
                w.reconnects, count(HELMET), count(NO_HELMET), count(MOTORCYCLE)))
        return out

    def shutdown(self) -> None:
        """Hentikan AI dulu, lalu semua kamera bersamaan."""
        self.inference.stop()
        with self._lock:
            workers = list(self._cams.values())
            self._streams.clear()
        for w in workers:
            w.request_stop()
        for w in workers:
            w.stop()
        log.info("Semua kamera berhenti")
