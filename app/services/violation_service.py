import logging
import queue
import threading
import time
from collections.abc import Callable

from app.ai.violation_analyzer import Tally, Violation, ViolationAnalyzer
from app.camera.inference_worker import AnalyzedFrame
from app.config import ViolationConfig
from app.database.models import NO_HELMET_VIOLATION, ViolationRecord
from app.database.repository import DetectionLogRepository, ViolationRepository
from app.services.snapshot_service import SnapshotService

log = logging.getLogger(__name__)


class ViolationService:
    """Analisis di thread AI (ringan); foto dan database ditulis di thread sendiri."""

    def __init__(self, violations: ViolationRepository, logs: DetectionLogRepository, snapshots: SnapshotService,
                 cfg: ViolationConfig | None = None):
        self.violations, self.logs, self.snapshots = violations, logs, snapshots
        self.cfg = cfg or ViolationConfig()
        self.failed = 0
        self._analyzers: dict[int, ViolationAnalyzer] = {}
        self._last_log: dict[int, float] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue(maxsize=50)
        self._listeners: list[Callable[[ViolationRecord], None]] = []
        self._thread = threading.Thread(target=self._run, name="violations", daemon=True)
        self._thread.start()

    def add_listener(self, fn: Callable[[ViolationRecord], None]) -> None:
        self._listeners.append(fn)

    def on_frame(self, item: AnalyzedFrame) -> None:
        cam, now = item.camera_id, item.frame.captured_at
        with self._lock:
            analyzer = self._analyzers.setdefault(cam, ViolationAnalyzer(cam, self.cfg))
            found = analyzer.process(item.frame.image, item.result, now)
            tally = None
            if now - self._last_log.setdefault(cam, now) >= self.cfg.log_interval:
                self._last_log[cam], tally = now, analyzer.take_tally()
        for v in found:
            self._put(v)
        self._put_tally(cam, tally, now)

    def reset_camera(self, camera_id: int) -> None:
        """Panggil saat kamera dimatikan, supaya motor yang masih dilacak ikut terhitung."""
        with self._lock:
            analyzer = self._analyzers.pop(camera_id, None)
            self._last_log.pop(camera_id, None)
        if analyzer:
            analyzer.flush()
            self._put_tally(camera_id, analyzer.take_tally(), time.time())

    def _put_tally(self, camera_id: int, tally: Tally | None, at: float) -> None:
        if tally and (tally.motorcycle or tally.helmet or tally.no_helmet):
            self._put((camera_id, tally, at))

    def _put(self, job) -> None:
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            self.failed += 1
            log.error("Antrean penyimpanan penuh, satu data tidak tersimpan")

    def _run(self) -> None:
        while (job := self._queue.get()) is not None:
            try:
                if isinstance(job, Violation):
                    self._save(job)
                else:
                    self.logs.add(*job)
            except Exception:
                self.failed += 1
                log.exception("Gagal menyimpan data deteksi")
            finally:
                job = None  # jangan tahan frame terakhir di memori

    def _save(self, v: Violation) -> None:
        code = self.violations.next_code(v.detected_at)
        original, annotated = self.snapshots.save(code, v)
        record = self.violations.add(code, v.camera_id, NO_HELMET_VIOLATION, v.confidence, original, annotated, v.detected_at)
        log.info("Pelanggaran %s kamera %s (%.0f%%)", code, v.camera_id, v.confidence * 100)
        for fn in self._listeners:
            try:
                fn(record)
            except Exception:
                log.exception("Listener pelanggaran gagal")

    def shutdown(self) -> None:
        """Tulis semua yang masih di antrean lalu berhenti. Panggil setelah kamera berhenti."""
        for cam in list(self._analyzers):
            self.reset_camera(cam)
        self._queue.put(None)
        self._thread.join(30)
