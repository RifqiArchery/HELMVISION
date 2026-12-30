import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _path(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else BASE_DIR / p


@dataclass
class ModelConfig:
    model_path: Path = field(default_factory=lambda: _path(os.getenv("SHM_MODEL_PATH", "models/helm_v2.pt")))
    # folder kode YOLOv5 lokal; kosong = cache torch hub, lalu GitHub
    yolov5_repo: str = field(default_factory=lambda: os.getenv("SHM_YOLOV5_REPO", ""))
    conf: float = field(default_factory=lambda: float(os.getenv("SHM_CONF", "0.4")))
    iou: float = field(default_factory=lambda: float(os.getenv("SHM_IOU", "0.45")))
    img_size: int = field(default_factory=lambda: int(os.getenv("SHM_IMG_SIZE", "960")))
    device: str = field(default_factory=lambda: os.getenv("SHM_DEVICE", "auto"))


@dataclass
class CameraConfig:
    width: int = field(default_factory=lambda: int(os.getenv("SHM_CAMERA_WIDTH", "1280")))
    height: int = field(default_factory=lambda: int(os.getenv("SHM_CAMERA_HEIGHT", "720")))
    max_fps: float = field(default_factory=lambda: float(os.getenv("SHM_MAX_FPS", "25")))
    open_timeout: float = 8.0
    read_timeout: float = 5.0
    reconnect_min: float = 1.0
    reconnect_max: float = 30.0
    jpeg_quality: int = 80
    stream_width: int = 1280


@dataclass
class ViolationConfig:
    # abaikan kepala yang tidak berada di atas motor (pejalan kaki, orang di trotoar)
    require_motorcycle: bool = field(default_factory=lambda: os.getenv("SHM_REQUIRE_MOTORCYCLE", "1") == "1")
    min_votes: int = 5
    vote_window: int = 15
    vote_ratio: float = 0.6
    min_duration: float = 0.3
    min_confidence: float = 0.5
    track_lost_after: float = 1.5
    # jejak yang terputus lalu muncul lagi di tempat yang sama dianggap kejadian yang sama
    cooldown: float = field(default_factory=lambda: float(os.getenv("SHM_COOLDOWN", "10")))
    log_interval: float = 10.0


@dataclass
class StorageConfig:
    database_path: Path = field(default_factory=lambda: _path(os.getenv("SHM_DATABASE", "database/app.db")))
    snapshot_dir: Path = field(default_factory=lambda: _path(os.getenv("SHM_SNAPSHOT_DIR", "storage/violations")))
    jpeg_quality: int = 92


@dataclass
class ServerConfig:
    # hanya komputer ini; aplikasi belum punya login, jadi jangan dibuka ke jaringan
    host: str = field(default_factory=lambda: os.getenv("SHM_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("SHM_PORT", "8010")))
    allowed_hosts: list[str] = field(
        default_factory=lambda: os.getenv("SHM_ALLOWED_HOSTS", "127.0.0.1,localhost").split(","))
