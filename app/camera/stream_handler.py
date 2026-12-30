import threading
from collections.abc import Iterator

import cv2

from app.ai.detector import draw
from app.camera.inference_worker import Channel
from app.config import CameraConfig


class StreamHandler:
    """Ubah hasil deteksi jadi JPEG. Encode hanya kalau ada penonton, dan dipakai bersama."""

    def __init__(self, channel: Channel, cfg: CameraConfig):
        self.channel, self.cfg = channel, cfg
        self._lock = threading.Lock()
        self._seq, self._jpeg = 0, None

    def next_jpeg(self, after: int = 0, timeout: float = 1.0) -> tuple[int, bytes | None]:
        seq, item = self.channel.results.get(after, timeout)
        if item is None:
            return after, None
        with self._lock:
            if seq > self._seq:
                image = draw(item.frame.image, item.result, self.channel.fps.value)
                if image.shape[1] > self.cfg.stream_width:
                    s = self.cfg.stream_width / image.shape[1]
                    image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
                if not ok:
                    return after, None
                self._seq, self._jpeg = seq, buf.tobytes()
            return self._seq, self._jpeg

    def mjpeg(self, stop: threading.Event) -> Iterator[bytes]:
        """Potongan multipart untuk <img src>, berhenti saat kamera dimatikan."""
        seq = 0
        while not stop.is_set() and self.channel.worker.running:
            seq, jpeg = self.next_jpeg(seq)
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
