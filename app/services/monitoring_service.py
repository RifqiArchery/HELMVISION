import logging
import threading
from collections.abc import Callable

from app.ai.detector import HelmetDetector
from app.camera.camera_manager import CameraManager
from app.camera.camera_worker import CameraSource, CameraType
from app.config import CameraConfig, ModelConfig, StorageConfig, ViolationConfig
from app.database.database import Database
from app.database.repository import CameraRepository, DetectionLogRepository, SettingsRepository, ViolationRepository
from app.services.snapshot_service import SnapshotService
from app.services.statistics_service import StatisticsService
from app.services.violation_service import ViolationService

log = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    pass


class MonitoringService:
    """Merangkai database, AI, kamera, dan pencatatan pelanggaran."""

    def __init__(self, storage: StorageConfig | None = None, camera_cfg: CameraConfig | None = None,
                 make_detector: Callable[[ModelConfig], HelmetDetector] = HelmetDetector):
        self.storage = storage or StorageConfig()
        self.db = Database(self.storage.database_path)
        self.cameras = CameraRepository(self.db)
        self.violations = ViolationRepository(self.db)
        self.settings = SettingsRepository(self.db)
        self.statistics = StatisticsService(self.db)
        self._lock = threading.Lock()

        self.model_cfg = ModelConfig()
        saved = self.settings.all()
        self.model_cfg.conf = float(saved.get("confidence", self.model_cfg.conf))
        self.sound = saved.get("sound", "1") == "1"

        self.model_error, detector = "", None
        try:
            detector = make_detector(self.model_cfg)
        except Exception as e:
            # server tetap hidup supaya penyebabnya terlihat di dashboard
            self.model_error = str(e)
            log.exception("Model gagal dimuat")

        self.recorder = ViolationService(self.violations, DetectionLogRepository(self.db), SnapshotService(self.storage),
                                         ViolationConfig())
        self.manager = CameraManager(detector, camera_cfg)
        self.manager.add_listener(self.recorder.on_frame)
        for cam in self.cameras.all():
            self.manager.add(cam)
        if not self.model_error:
            for camera_id in self.cameras.active_ids():
                self.manager.start(camera_id)

    def set_confidence(self, value: float) -> None:
        self.settings.set("confidence", str(value))
        self.model_cfg.conf = value

    def set_sound(self, on: bool) -> None:
        self.settings.set("sound", "1" if on else "0")
        self.sound = on

    def camera(self, camera_id: int) -> CameraSource | None:
        return next((c for c in self.cameras.all() if c.id == camera_id), None)

    def add_camera(self, name: str, source: str, type: CameraType, location: str) -> CameraSource:
        with self._lock:
            if any(c.source == source for c in self.cameras.all()):
                raise ValueError("Sumber kamera ini sudah terdaftar")
            cam = self.cameras.add(name, source, type, location)
            self.manager.add(cam)
        return cam

    def start_camera(self, camera_id: int) -> None:
        if self.model_error:
            raise ModelUnavailable(self.model_error)
        with self._lock:
            self.manager.start(camera_id)
            self.cameras.set_status(camera_id, "active")

    def stop_camera(self, camera_id: int) -> None:
        with self._lock:
            self.manager.stop(camera_id)
            self.recorder.reset_camera(camera_id)
            self.cameras.set_status(camera_id, "stopped")

    def remove_camera(self, camera_id: int) -> None:
        with self._lock:
            self.manager.remove(camera_id)
            self.recorder.reset_camera(camera_id)
            self.cameras.set_status(camera_id, "deleted")

    def shutdown(self) -> None:
        self.manager.shutdown()
        self.recorder.shutdown()
        self.db.close()
