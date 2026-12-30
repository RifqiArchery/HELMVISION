"""Bandingkan model di split test: python scripts/evaluate_model.py helm.pt models/helm_v2.pt"""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from app.ai.detector import HelmetDetector
from app.ai.model_loader import HELMET, MOTORCYCLE, NO_HELMET
from app.config import BASE_DIR, ModelConfig

ROLES = [HELMET, NO_HELMET, MOTORCYCLE]
GROUPS = {"edge": "jalan", "plate": "jalan", "bikes": "foto web", "cctv": "cctv baru"}


def iou(a, b):
    w = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def match(preds, truth, thr=0.5):
    """Cocokkan deteksi (urut skor) ke label; hasil: [(skor, benar)]."""
    free, out = np.ones(len(truth), bool), []
    for box, score in sorted(preds, key=lambda p: -p[1]):
        ok = False
        if len(truth):
            v = iou(box, truth) * free
            k = int(v.argmax())
            if v[k] >= thr:
                free[k], ok = False, True
        out.append((score, ok))
    return out


def ap(hits, total):
    if not hits or not total:
        return 0.0
    ok = np.array([h[1] for h in sorted(hits, key=lambda h: -h[0])], float)
    tp = ok.cumsum()
    rec, prec = tp / total, tp / np.arange(1, len(ok) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.interp(np.linspace(0, 1, 101), np.r_[0, rec], np.r_[1, prec], right=0).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--data", type=Path, default=BASE_DIR / "datasets/helm")
    p.add_argument("--split", default="test")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    files = sorted((a.data / "images" / a.split).glob("*.jpg"))
    for w in a.weights:
        det = HelmetDetector(ModelConfig(model_path=w.resolve(), conf=0.01, img_size=a.imgsz, device=a.device))
        hits, total = collections.defaultdict(list), collections.Counter()
        confusion = collections.Counter()
        for f in files:
            img = cv2.imread(str(f))
            h, wd = img.shape[:2]
            rows = [list(map(float, r.split())) for r in
                    (a.data / "labels" / a.split / f"{f.stem}.txt").read_text().splitlines()]
            found = det.detect(img).detections
            truth = {}
            for c, role in enumerate(ROLES):
                t = np.array([[(x - bw / 2) * wd, (y - bh / 2) * h, (x + bw / 2) * wd, (y + bh / 2) * h]
                              for k, x, y, bw, bh in rows if k == c]).reshape(-1, 4)
                truth[role] = t
                m = match([(d.box, d.confidence) for d in found if d.role == role], t)
                for g in ("semua", GROUPS[f.stem.split("_")[0]]):
                    hits[g, role] += m
                    total[g, role] += len(t)
            # kepala tanpa helm: ketahuan, salah dilabeli helm, atau terlewat
            strong = [d for d in found if d.confidence >= a.conf and d.role in (HELMET, NO_HELMET)]
            for t in truth[NO_HELMET]:
                v = iou(t, np.array([d.box for d in strong], float).reshape(-1, 4)) if strong else np.zeros(0)
                near = [d for d, x in zip(strong, v) if x >= 0.5]
                confusion["terlewat" if not near else max(near, key=lambda d: d.confidence).role] += 1
        print(f"\n== {w.name} | {len(files)} gambar | imgsz {a.imgsz} | P dan R pada conf {a.conf}")
        for g in ("semua", "jalan", "foto web", "cctv baru"):
            for role in ROLES:
                hs, n = hits[g, role], total[g, role]
                keep = [ok for s, ok in hs if s >= a.conf]
                prec = sum(keep) / len(keep) if keep else 0
                print(f"{g:10} {role:11} label {n:5} | AP50 {ap(hs, n):.3f} | P {prec:.3f} | R {sum(keep) / max(n, 1):.3f}")
        print("nasib kepala tanpa helm:", dict(confusion))


if __name__ == "__main__":
    main()
