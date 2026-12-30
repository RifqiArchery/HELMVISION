from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.ai.detector import draw
from app.ai.violation_analyzer import Violation
from app.config import StorageConfig


def crop_around(image: np.ndarray, box: tuple, aspect: float = 1.6) -> np.ndarray:
    """Potongan foto di sekitar motor pelanggar, untuk alert dan daftar."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    ch = min(max((y2 - y1) * 1.3, (x2 - x1) * 1.3 / aspect, 60), h, w / aspect)
    cw = ch * aspect
    left = int(min(max((x1 + x2 - cw) / 2, 0), w - cw))
    top = int(min(max((y1 + y2 - ch) / 2, 0), h - ch))
    return image[top:top + int(ch), left:left + int(cw)]


def crop_path(annotated: str) -> str:
    return annotated.replace("_annotated.jpg", "_crop.jpg")


class SnapshotService:
    """Simpan foto asli, foto berkotak, dan potongannya. Mengembalikan path relatif terhadap folder snapshot."""

    def __init__(self, cfg: StorageConfig):
        self.cfg = cfg

    def save(self, code: str, v: Violation) -> tuple[str, str]:
        day = datetime.fromtimestamp(v.detected_at).strftime("%Y-%m-%d")
        (self.cfg.snapshot_dir / day).mkdir(parents=True, exist_ok=True)
        original, annotated = f"{day}/{code}_original.jpg", f"{day}/{code}_annotated.jpg"
        self._write(self.cfg.snapshot_dir / original, v.image)
        self._write(self.cfg.snapshot_dir / annotated, draw(v.image, v.result))
        self._write(self.cfg.snapshot_dir / crop_path(annotated), crop_around(v.image, v.box))
        return original, annotated

    def _write(self, path: Path, image: np.ndarray) -> None:
        # imencode + write_bytes karena imwrite gagal diam-diam pada path non-ASCII di Windows
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
        if not ok:
            raise OSError(f"Gagal encode {path.name}")
        path.write_bytes(buf.tobytes())
