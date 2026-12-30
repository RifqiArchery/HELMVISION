import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum

# TCP lebih tahan paket hilang daripada UDP bawaan
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np

from app.camera.slot import LatestSlot
from app.config import CameraConfig

log = logging.getLogger(__name__)


class CameraType(str, Enum):
    USB = "usb"
    IP = "ip"
    RTSP = "rtsp"
    FILE = "file"


class CameraStatus(str, Enum):
    STOPPED = "stopped"
    CONNECTING = "connecting"
    ONLINE = "online"
    RECONNECTING = "reconnecting"


@dataclass(frozen=True)
class CameraSource:
    id: int
    name: str
    source: str
    type: CameraType
    location: str = ""


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    captured_at: float


def mask_url(text: str) -> str:
    """Sembunyikan user dan password kamera dari log."""
    return re.sub(r"(\w+://)[^/@\s]+@", r"\1***@", text)


class FpsMeter:
    def __init__(self, window: float = 2.0):
        self.window, self._times, self._lock = window, [], threading.Lock()

    def tick(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._times.append(now)
            self._trim(now)

    def _trim(self, now: float) -> None:
        while self._times and now - self._times[0] > self.window:
            self._times.pop(0)

    @property
    def value(self) -> float:
        with self._lock:
            self._trim(time.monotonic())
            if len(self._times) < 2:
                return 0.0
            return (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-6)


def open_capture(cam: CameraSource, cfg: CameraConfig) -> cv2.VideoCapture:
    if cam.type is CameraType.USB:
        cap = cv2.VideoCapture(int(cam.source), cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        # harus setelah ukuran: DirectShow kembali ke YUY2 (10 FPS di 720p) saat ukuran diubah
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(cam.source, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(cfg.open_timeout * 1000),
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(cfg.read_timeout * 1000),
    ])


def test_connection(cam: CameraSource, cfg: CameraConfig | None = None) -> tuple[bool, str]:
    """Coba buka kamera dan baca satu frame."""
    try:
        cap = open_capture(cam, cfg or CameraConfig())
    except (cv2.error, ValueError) as e:
        return False, mask_url(str(e))
    try:
        if not cap.isOpened():
            return False, "Kamera tidak bisa dibuka"
        ok, image = cap.read()
        return (True, f"{image.shape[1]}x{image.shape[0]}") if ok else (False, "Kamera terbuka tetapi tidak mengirim gambar")
    finally:
        cap.release()


class CameraWorker:
    """Satu thread capture per kamera, menyambung ulang sendiri saat terputus."""

    def __init__(self, cam: CameraSource, cfg: CameraConfig | None = None):
        self.cam, self.cfg = cam, cfg or CameraConfig()
        self.frames: LatestSlot[Frame] = LatestSlot()
        self.fps = FpsMeter()
        self.status, self.error, self.reconnects = CameraStatus.STOPPED, "", 0
        self._stop, self._thread = threading.Event(), None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        # event baru per thread, supaya thread lama yang masih menutup tidak ikut hidup lagi
        self._stop, self.error, self.reconnects = threading.Event(), "", 0
        self.status = CameraStatus.CONNECTING
        self._thread = threading.Thread(target=self._run, args=(self._stop,), name=f"camera-{self.cam.id}", daemon=True)
        self._thread.start()

    def request_stop(self) -> None:
        """Beri tanda berhenti tanpa menunggu."""
        self._stop.set()
        self.status = CameraStatus.STOPPED

    def stop(self, timeout: float | None = None) -> bool:
        self.request_stop()
        if self._thread:
            self._thread.join(self.cfg.open_timeout + 2 if timeout is None else timeout)
        done = not self.running
        if not done:
            log.warning("Kamera %s belum berhenti", self.cam.name)
        self.frames.clear()
        return done

    def _run(self, stop: threading.Event) -> None:
        delay = self.cfg.reconnect_min
        while not stop.is_set():
            cap, got_frame, reason = None, False, "Kamera tidak bisa dibuka"
            try:
                cap = open_capture(self.cam, self.cfg)
                if cap.isOpened():
                    got_frame, reason = self._read(cap, stop)
            except Exception as e:
                reason = str(e)
                log.exception("Kamera %s gagal", self.cam.name)
            finally:
                if cap is not None:
                    cap.release()
            if stop.is_set():
                break
            if got_frame:
                delay = self.cfg.reconnect_min
            self.error, self.status = mask_url(reason), CameraStatus.RECONNECTING
            self.reconnects += 1
            log.warning("Kamera %s (%s): %s, coba lagi %.0f detik", self.cam.name, mask_url(self.cam.source), self.error, delay)
            stop.wait(delay)
            delay = min(delay * 2, self.cfg.reconnect_max)

    def _read(self, cap: cv2.VideoCapture, stop: threading.Event) -> tuple[bool, str]:
        is_file, got = self.cam.type is CameraType.FILE, False
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        file_step = 1 / src_fps if is_file and 1 <= src_fps <= 120 else 1 / 25
        min_gap = 1 / self.cfg.max_fps if self.cfg.max_fps > 0 else 0
        next_read, next_frame = time.monotonic(), 0.0
        last_image = time.monotonic()
        while not stop.is_set():
            # grab selalu jalan supaya buffer kamera kosong; decode hanya sesuai batas FPS
            if not cap.grab():
                if is_file and got:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if cap.grab():
                        continue
                return got, "Koneksi terputus" if got else "Kamera tidak mengirim gambar"
            if stop.is_set():
                break
            now = time.monotonic()
            if now >= next_frame - 0.002:
                ok, image = cap.retrieve()
                if not ok or image is None:
                    # webcam yang dicabut bisa tetap "berhasil" di-grab tanpa gambar
                    if now - last_image > self.cfg.read_timeout:
                        return got, "Kamera berhenti mengirim gambar"
                    stop.wait(0.02)
                else:
                    last_image = now
                    self.frames.put(Frame(image, time.time()))
                    self.fps.tick()
                    next_frame = max(next_frame + min_gap, now) if next_frame else now + min_gap
                    if not got:
                        got, self.status, self.error = True, CameraStatus.ONLINE, ""
                        log.info("Kamera %s tersambung %dx%d", self.cam.name, image.shape[1], image.shape[0])
            elif not is_file:
                # grab DirectShow tidak menunggu frame; tanpa jeda ini loop memakan satu inti CPU
                stop.wait(min(next_frame - now, 0.005))
            if is_file:
                next_read = max(next_read + file_step, time.monotonic() - 1)
                stop.wait(max(0, next_read - time.monotonic()))
        return got, ""
