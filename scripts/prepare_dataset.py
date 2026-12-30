"""Gabungkan dataset mentah (zip) jadi satu dataset YOLO: Helmet, No Helmet, Motorcycle.

Motorcycle = motor beserta pengendaranya. Foto yang mirip selalu masuk split yang sama
supaya data uji tidak bocor ke data latih.
"""
import argparse
import collections
import random
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

NAMES = ["Helmet", "No Helmet", "Motorcycle"]
RAW = BASE / "datasets"
# id kelas asal -> id kelas baru
SOURCES = {
    "edge": (RAW / "zip/edgevision_kg.zip", {0: 2, 1: 1, 2: 0}),
    "cctv": (RAW / "zip2/uzbike.zip", {0: 2, 1: 0, 2: 1}),
    "plate": (RAW / "zip/rider_plate.zip", {0: 0, 1: 1, 2: 2}),
    "bikes": (RAW / "zip/yolofmt.zip", {0: 1, 1: 0}),
}
IMG = (".jpg", ".jpeg", ".png")
MAX_SIDE = 960
CCTV_STEP = 3


def fixed_split(src, stem):
    """CCTV dibagi per kamera, bukan acak: satu kamera khusus uji, sisanya latih."""
    if src != "cctv":
        return None
    return "test" if stem.startswith("ANPR") else "train"


def read_zip(path, mapping):
    f = zipfile.ZipFile(path)
    names = f.namelist()
    labels = {Path(n).stem: n for n in names if n.endswith(".txt")}
    for n in names:
        stem = Path(n).stem
        if not n.lower().endswith(IMG) or stem not in labels:
            continue
        img = cv2.imdecode(np.frombuffer(f.read(n), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = []
        for line in f.read(labels[stem]).decode("utf-8", "replace").splitlines():
            p = line.split()
            if len(p) != 5 or int(p[0]) not in mapping:
                continue
            x, y, w, h = map(float, p[1:])
            b = np.clip([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 0, 1)
            if b[2] - b[0] > 0.002 and b[3] - b[1] > 0.002:
                boxes.append([mapping[int(p[0])], *b])
        yield stem, img, boxes


def add_riders(boxes):
    """Perluas kotak motor (tanpa pengendara) sampai mencakup kepala di atasnya."""
    out = [b[:] for b in boxes]
    for head in (b for b in boxes if b[0] != 2):
        cx, hh = (head[1] + head[3]) / 2, head[4] - head[2]
        near = [(abs((b[1] + b[3]) / 2 - cx) + abs(b[2] - head[4]), i) for i, b in enumerate(boxes)
                if b[0] == 2 and b[1] - 0.3 * (b[3] - b[1]) <= cx <= b[3] + 0.3 * (b[3] - b[1])
                and -hh <= b[2] - head[4] <= 3 * hh]
        if near:
            m = out[min(near)[1]]
            m[1:] = [min(m[1], head[1]), min(m[2], head[2]), max(m[3], head[3]), max(m[4], head[4])]
    return out


class MotorLabeler:
    """Label motor otomatis dengan YOLOv5x COCO untuk sumber yang tidak punya kelas motor."""

    def __init__(self, weights):
        from app.ai.model_loader import load_model
        from app.config import ModelConfig
        cfg = ModelConfig()
        cfg.model_path = weights
        self.net = load_model(cfg).net
        self.net.conf, self.net.classes = 0.35, [0, 3]

    def __call__(self, img):
        h, w = img.shape[:2]
        det = self.net(img[..., ::-1].copy(), size=640).xyxy[0].cpu().numpy()
        people, out = det[det[:, 5] == 0], []
        for x1, y1, x2, y2, *_ in det[det[:, 5] == 3]:
            box = [x1, y1, x2, y2]
            for p in people:
                iw = min(x2, p[2]) - max(x1, p[0])
                ih = min(y2, p[3]) - max(y1, p[1])
                if iw > 0.6 * (p[2] - p[0]) and ih > 0.3 * (p[3] - p[1]) and p[1] < y1 + 0.3 * (y2 - y1):
                    box = [min(box[0], p[0]), min(box[1], p[1]), max(box[2], p[2]), max(box[3], p[3])]
            out.append([2, box[0] / w, box[1] / h, box[2] / w, box[3] / h])
        return out


def dhash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(g[:, 1:] > g[:, :-1])


def group_similar(hashes, limit):
    """Kelompokkan foto yang mirip (jarak hash <= limit dari 256 bit)."""
    h = np.stack(hashes)
    parent = list(range(len(h)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    for i in range(len(h) - 1):
        for j in np.flatnonzero(bits[h[i + 1:] ^ h[i]].sum(1) <= limit):
            parent[find(i + 1 + j)] = find(i)
    groups = collections.defaultdict(list)
    for i in range(len(h)):
        groups[find(i)].append(i)
    return list(groups.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RAW / "helm")
    p.add_argument("--coco-weights", type=Path, default=BASE.parent / "yolov5x.pt")
    p.add_argument("--similar", type=int, default=40)
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    a = p.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    tmp = a.out / "all"
    tmp.mkdir(parents=True)

    items, hashes, labeler = [], [], None
    fixed = {}
    for src in a.sources:
        path, mapping = SOURCES[src]
        for k, (stem, img, boxes) in enumerate(read_zip(path, mapping)):
            if fixed_split(src, stem) == "train" and k % CCTV_STEP:
                continue
            if src == "cctv":
                boxes = add_riders(boxes)
            elif src == "bikes":
                labeler = labeler or MotorLabeler(a.coco_weights)
                boxes += labeler(img)
            name = f"{src}_{len(items):05d}"
            s = MAX_SIDE / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(tmp / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            fixed[len(items)] = fixed_split(src, stem)
            items.append((src, name, boxes))
            hashes.append(dhash(img))
        print(src, sum(i[0] == src for i in items), "gambar", flush=True)

    rng = random.Random(0)
    groups = group_similar(hashes, a.similar)
    print("kelompok", len(groups), "| terbesar", sorted(map(len, groups), reverse=True)[:8])
    # foto web kembar yang label kepalanya bertentangan tidak bisa dipercaya
    def heads(i):
        return tuple(sum(b[0] == c for b in items[i][2]) for c in (0, 1))

    bad = {i for g in groups if len({heads(i) for i in g}) > 1 for i in g if items[i][0] == "bikes"}
    groups = [k for g in groups if (k := [i for i in g if i not in bad])]
    print("dibuang karena label bertentangan:", len(bad))
    split, total = {}, collections.Counter(i[0] for i in items)
    used = collections.Counter()
    rng.shuffle(groups)
    for g in groups:
        src = items[g[0]][0]
        forced = {fixed[i] for i in g} - {None}
        target = "test" if "test" in forced else "train"
        for s in () if forced else ("test", "val"):
            if len(g) <= 0.05 * total[src] and used[src, s] + len(g) <= 0.1 * total[src]:
                target = s
                break
        used[src, target] += len(g)
        split.update({i: target for i in g})

    stats = collections.defaultdict(collections.Counter)
    for i, (src, name, boxes) in enumerate(items):
        if i in bad:
            (tmp / f"{name}.jpg").unlink()
            continue
        s = split[i]
        for kind in ("images", "labels"):
            (a.out / kind / s).mkdir(parents=True, exist_ok=True)
        shutil.move(tmp / f"{name}.jpg", a.out / "images" / s / f"{name}.jpg")
        rows = [f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}" for c, x1, y1, x2, y2 in boxes]
        (a.out / "labels" / s / f"{name}.txt").write_text("\n".join(rows))
        stats[s][f"img:{src}"] += 1
        for b in boxes:
            stats[s][NAMES[b[0]]] += 1
    tmp.rmdir()
    (a.out / "data.yaml").write_text(
        f"path: {a.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    for s in ("train", "val", "test"):
        print(s, dict(stats[s]))


if __name__ == "__main__":
    main()
