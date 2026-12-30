import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from app.ai.model_loader import HELMET, MOTORCYCLE, NO_HELMET, load_model
from app.config import ModelConfig

COLORS = {HELMET: (80, 200, 60), NO_HELMET: (50, 50, 235), MOTORCYCLE: (230, 160, 40)}


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str
    role: str


@dataclass(frozen=True)
class DetectionResult:
    detections: list[Detection]
    inference_ms: float

    def count(self, role: str) -> int:
        return sum(d.role == role for d in self.detections)


class HelmetDetector:
    def __init__(self, cfg: ModelConfig | None = None):
        self.cfg = cfg or ModelConfig()
        self.model = load_model(self.cfg)
        self._lock = threading.Lock()
        # inferensi pertama di CUDA lambat; lakukan sebelum kamera menyala
        self.detect(np.zeros((720, 1280, 3), np.uint8))

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Deteksi satu frame BGR. Aman dipanggil dari beberapa thread."""
        rgb = np.ascontiguousarray(frame[..., ::-1])
        with self._lock:
            net = self.model.net
            net.conf, net.iou = self.cfg.conf, self.cfg.iou
            net.agnostic = True  # satu kepala cukup satu label: yang skornya tertinggi
            t = time.perf_counter()
            with torch.inference_mode():
                rows = net(rgb, size=self.cfg.img_size).xyxy[0].cpu().numpy()
            ms = (time.perf_counter() - t) * 1000
        dets = []
        for x1, y1, x2, y2, conf, cls in rows:
            c = int(cls)
            dets.append(Detection((int(x1), int(y1), int(x2), int(y2)), float(conf), c,
                                  self.model.names[c], self.model.roles[c]))
        return DetectionResult(dets, ms)


def draw(frame: np.ndarray, result: DetectionResult, fps: float | None = None) -> np.ndarray:
    """Salinan frame dengan kotak, label, status, dan FPS."""
    out = frame.copy()
    s = max(out.shape[:2]) / 1280
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, max(0.45, 0.5 * s), max(1, round(1.5 * s))
    for d in result.detections:
        x1, y1, x2, y2 = d.box
        color = COLORS.get(d.role, (180, 180, 180))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick + 1)
        text = f"{d.class_name} {d.confidence:.0%}"
        (w, h), _ = cv2.getTextSize(text, font, scale, thick)
        top = max(y1, h + 6)
        cv2.rectangle(out, (x1, top - h - 6), (x1 + w + 4, top), color, -1)
        cv2.putText(out, text, (x1 + 2, top - 4), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    bad = result.count(NO_HELMET)
    status = f"HELM: {result.count(HELMET)} | TANPA HELM: {bad}" if result.detections else "TIDAK ADA DETEKSI"
    if fps is not None:
        status += f" | {fps:.1f} FPS"
    cv2.putText(out, status, (10, int(30 * max(s, 1))), font, scale * 1.4, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(out, status, (10, int(30 * max(s, 1))), font, scale * 1.4,
                COLORS[NO_HELMET] if bad else (255, 255, 255), thick, cv2.LINE_AA)
    return out
