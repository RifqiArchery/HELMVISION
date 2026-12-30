"""Uji helm.pt: python scripts/test_model.py {info,image,video,live,bench} [--source ...]"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch

from app.ai.detector import HelmetDetector, draw
from app.ai.model_loader import HELMET, NO_HELMET
from app.config import BASE_DIR, ModelConfig

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def info(det, a):
    m = det.model
    print(f"model   : {det.cfg.model_path}")
    print(f"kelas   : {m.names}")
    print(f"peran   : {m.roles}")
    print(f"param   : {sum(p.numel() for p in m.net.parameters()):,}")
    print(f"device  : {m.device} | torch {torch.__version__} | CUDA {torch.cuda.is_available()}")


def image(det, a):
    src = Path(a.source)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMAGES) if src.is_dir() else [src]
    a.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"{f.name}: tidak bisa dibaca")
            continue
        r = det.detect(img)
        cv2.imwrite(str(a.out / f"{f.stem}.jpg"), draw(img, r))
        confs = {k: [f"{d.confidence:.2f}" for d in r.detections if d.role == k] for k in (HELMET, NO_HELMET)}
        print(f"{f.name}: helm {confs[HELMET]} | tanpa helm {confs[NO_HELMET]}")


def video(det, a):
    cap = cv2.VideoCapture(a.source)
    if not cap.isOpened():
        sys.exit(f"Video tidak bisa dibuka: {a.source}")
    a.out.mkdir(parents=True, exist_ok=True)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer, n, infer, stats = None, 0, [], []
    start = time.perf_counter()
    while a.max_frames == 0 or n < a.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        r = det.detect(frame)
        infer.append(r.inference_ms)
        stats.append((r.count(HELMET), r.count(NO_HELMET)))
        n += 1
        vis = draw(frame, r, 1000 / np.mean(infer[-30:]))
        if writer is None:
            h, w = vis.shape[:2]
            path = a.out / f"{Path(a.source).stem}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
        writer.write(vis)
    took = time.perf_counter() - start
    cap.release()
    if writer is None:
        sys.exit("Tidak ada frame yang terbaca")
    writer.release()
    s = np.array(stats)
    print(f"{path}\nframe {n} | sumber {src_fps:.1f} FPS | total {n / took:.1f} FPS (termasuk tulis video)")
    print(f"rata-rata helm {s[:, 0].mean():.2f}/frame, tanpa helm {s[:, 1].mean():.2f}/frame, "
          f"frame dengan tanpa helm {(s[:, 1] > 0).mean():.0%}")


def live(det, a):
    """Tampilkan webcam (nomor), RTSP, atau file video. Tekan q untuk berhenti."""
    src = a.source or "0"
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        sys.exit(f"Kamera tidak bisa dibuka: {src}")
    title, n, fps, last = "Deteksi helm (q = keluar)", 0, 0.0, time.perf_counter()
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while a.max_frames == 0 or n < a.max_frames:
        ok, frame = cap.read()
        if not ok:
            print("Frame berhenti masuk")
            break
        vis = draw(frame, det.detect(frame), fps)
        now = time.perf_counter()
        fps, last, n = 0.9 * fps + 0.1 / (now - last) if n else 1 / (now - last), now, n + 1
        cv2.imshow(title, vis)
        if cv2.waitKey(1) & 0xFF == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"{n} frame, {fps:.1f} FPS")


def bench(det, a):
    img = cv2.imread(a.source) if a.source else np.random.randint(0, 255, (720, 1280, 3), np.uint8)
    for _ in range(10):
        det.detect(img)
    ms = [det.detect(img).inference_ms for _ in range(a.max_frames or 200)]
    print(f"{det.model.device} imgsz {det.cfg.img_size}: rata-rata {np.mean(ms):.1f} ms, "
          f"p95 {np.percentile(ms, 95):.1f} ms, {1000 / np.mean(ms):.1f} FPS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["info", "image", "video", "live", "bench"])
    p.add_argument("--source", default="")
    p.add_argument("--model", type=Path)
    p.add_argument("--conf", type=float)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--device")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", type=Path, default=BASE_DIR / "runs")
    a = p.parse_args()
    cfg = ModelConfig()
    cfg.model_path = a.model.resolve() if a.model else cfg.model_path
    cfg.conf = a.conf if a.conf is not None else cfg.conf
    cfg.img_size = a.imgsz or cfg.img_size
    cfg.device = a.device or cfg.device
    globals()[a.mode](HelmetDetector(cfg), a)
