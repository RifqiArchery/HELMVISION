import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

# cegah YOLOv5 memasang paket pip sendiri saat model dimuat
os.environ.setdefault("YOLOv5_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch

from app.config import ModelConfig

log = logging.getLogger(__name__)

HELMET, NO_HELMET, MOTORCYCLE, OTHER = "helmet", "no_helmet", "motorcycle", "other"

ROLE_ALIASES = {
    NO_HELMET: {"nohelmet", "withouthelmet", "nohelm", "tanpahelm", "tidakpakaihelm"},
    HELMET: {"helmet", "withhelmet", "helm", "pakaihelm"},
    MOTORCYCLE: {"motorcycle", "motorbike", "motor", "sepedamotor"},
}


class ModelLoadError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    net: torch.nn.Module
    names: dict[int, str]
    roles: dict[int, str]
    device: torch.device


def class_role(name: str) -> str:
    key = re.sub(r"[^a-z]", "", name.lower())
    return next((role for role, keys in ROLE_ALIASES.items() if key in keys), OTHER)


def pick_device(value: str) -> str:
    if value != "auto":
        return value
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_model(cfg: ModelConfig) -> LoadedModel:
    if not cfg.model_path.is_file():
        raise ModelLoadError(f"File model tidak ditemukan: {cfg.model_path}")
    repo = Path(cfg.yolov5_repo) if cfg.yolov5_repo else Path(torch.hub.get_dir()) / "ultralytics_yolov5_master"
    local = (repo / "hubconf.py").is_file()
    if cfg.yolov5_repo and not local:
        raise ModelLoadError(f"hubconf.py tidak ada di {repo}")
    device = pick_device(cfg.device)
    try:
        net = torch.hub.load(
            str(repo) if local else "ultralytics/yolov5",
            "custom",
            path=str(cfg.model_path),
            source="local" if local else "github",
            device=device,
            _verbose=False,
        )
    except Exception as e:
        raise ModelLoadError(f"Gagal memuat {cfg.model_path.name}: {e}") from e

    names = dict(net.names) if isinstance(net.names, dict) else dict(enumerate(net.names))
    roles = {i: class_role(n) for i, n in names.items()}
    if NO_HELMET not in roles.values():
        log.warning("Model tidak punya kelas tanpa helm: %s", names)
    return LoadedModel(net, names, roles, torch.device(device))
