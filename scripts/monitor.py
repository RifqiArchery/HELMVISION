"""Jalankan beberapa kamera sekaligus dan catat FPS, memori, dan sambungan ulang.

python scripts/monitor.py 0 rtsp://user:pass@ip/stream video.mp4 [--show] [--record] [--duration 60]

--record menyimpan pelanggaran ke database dan folder snapshot.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import psutil
import torch

from app.ai.detector import HelmetDetector
from app.camera.camera_manager import CameraManager
from app.camera.camera_worker import CameraSource, CameraType, mask_url
from app.config import StorageConfig
from app.database.database import Database
from app.database.repository import CameraRepository, DetectionLogRepository, ViolationRepository
from app.services.snapshot_service import SnapshotService
from app.services.violation_service import ViolationService


def guess_type(src):
    if src.isdigit():
        return CameraType.USB
    if src.lower().startswith("rtsp"):
        return CameraType.RTSP
    return CameraType.IP if "://" in src else CameraType.FILE


def open_recorder(manager, sources):
    cfg = StorageConfig()
    db = Database(cfg.database_path)
    repo = CameraRepository(db)
    known = {c.source: c for c in repo.all()}
    cams = [known.get(s) or repo.add(mask_url(s), s, guess_type(s)) for s in sources]
    service = ViolationService(ViolationRepository(db), DetectionLogRepository(db), SnapshotService(cfg))
    manager.add_listener(service.on_frame)
    print(f"Menyimpan ke {cfg.database_path} dan {cfg.snapshot_dir}")
    return cams, service, db


def show(manager, seqs, images):
    for s in manager.states():
        seqs[s.id], jpeg = manager.stream(s.id).next_jpeg(seqs.get(s.id, 0), 0.01)
        if jpeg:
            images[s.id] = cv2.resize(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1), (640, 360))
    if images:
        cv2.imshow("Monitoring (q = keluar)", np.hstack(list(images.values())))
    return cv2.waitKey(10) & 0xFF != ord("q")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+")
    p.add_argument("--show", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--stream", action="store_true", help="encode JPEG terus seperti ada penonton")
    p.add_argument("--duration", type=float, default=0, help="detik, 0 = sampai Ctrl+C")
    p.add_argument("--every", type=float, default=5)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manager = CameraManager(HelmetDetector())
    service = db = None
    if a.record:
        cams, service, db = open_recorder(manager, a.sources)
    else:
        cams = [CameraSource(i, f"kamera-{i}", s, guess_type(s)) for i, s in enumerate(a.sources, 1)]
    for cam in cams:
        manager.add(cam)
        manager.start(cam.id)
    proc, start, report = psutil.Process(), time.monotonic(), time.monotonic() + a.every
    proc.cpu_percent()
    seqs, images = {}, {}
    try:
        while not a.duration or time.monotonic() - start < a.duration:
            if a.show:
                if not show(manager, seqs, images):
                    break
            elif a.stream:
                for cam in cams:
                    seqs[cam.id], _ = manager.stream(cam.id).next_jpeg(seqs.get(cam.id, 0), 0.005)
            else:
                time.sleep(0.1)
            if time.monotonic() >= report:
                report += a.every
                cams = " | ".join(f"{s.name} {s.status.value} kamera {s.camera_fps} deteksi {s.detection_fps} FPS, "
                                  f"tunda {s.delay_ms} ms, putus {s.reconnects}" for s in manager.states())
                print(f"[{time.monotonic() - start:5.0f}s] {cams} | RAM {proc.memory_info().rss >> 20} MB, "
                      f"GPU {torch.cuda.memory_reserved() >> 20} MB, CPU {proc.cpu_percent() / psutil.cpu_count():.0f}%, "
                      f"thread {proc.num_threads()}, galat AI {manager.inference.errors}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        manager.shutdown()
        if service:
            service.shutdown()
            t = DetectionLogRepository(db).totals()
            print(f"Total di database: motor {t.motorcycle}, pakai helm {t.helmet}, tanpa helm {t.no_helmet}")
            db.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
