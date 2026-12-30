import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.ai.detector import DetectionResult, HelmetDetector
from app.camera.camera_worker import CameraWorker, FpsMeter, Frame
from app.camera.slot import LatestSlot

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalyzedFrame:
    camera_id: int
    frame: Frame
    result: DetectionResult


@dataclass
class Channel:
    """Hasil deteksi satu kamera."""
    worker: CameraWorker
    results: LatestSlot[AnalyzedFrame] = field(default_factory=LatestSlot)
    fps: FpsMeter = field(default_factory=FpsMeter)
    seen: int = 0


Listener = Callable[[AnalyzedFrame], None]


class InferenceWorker:
    """Satu thread AI untuk semua kamera: bergiliran, selalu memakai frame terbaru."""

    def __init__(self, detector: HelmetDetector):
        self.detector = detector
        self.errors = 0
        self._channels: dict[int, Channel] = {}
        self._lock = threading.Lock()
        self._listeners: list[Listener] = []
        self._stop, self._thread = threading.Event(), None

    def add_listener(self, fn: Listener) -> None:
        """Dipanggil di thread AI, jadi `fn` harus cepat (pekerjaan berat taruh di antrean)."""
        self._listeners.append(fn)

    def add(self, worker: CameraWorker) -> Channel:
        with self._lock:
            channel = self._channels[worker.cam.id] = Channel(worker, seen=worker.frames.seq)
        return channel

    def remove(self, camera_id: int) -> None:
        with self._lock:
            self._channels.pop(camera_id, None)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="inference", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                channels = list(self._channels.values())
            busy = False
            for ch in channels:
                seq, frame = ch.worker.frames.get(ch.seen)
                if frame is None or self._stop.is_set():
                    continue
                ch.seen, busy = seq, True
                try:
                    done = AnalyzedFrame(ch.worker.cam.id, frame, self.detector.detect(frame.image))
                except Exception:
                    self.errors += 1
                    log.exception("Deteksi gagal di kamera %s", ch.worker.cam.name)
                    self._stop.wait(0.5)
                    continue
                ch.results.put(done)
                ch.fps.tick()
                for fn in self._listeners:
                    try:
                        fn(done)
                    except Exception:
                        log.exception("Listener deteksi gagal")
            if not busy:
                self._stop.wait(0.003)
