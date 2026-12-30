from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def closeness(a: Box, b: Box) -> float:
    """1 = pusat berimpit, 0 = sejauh satu ukuran kotak atau ukurannya beda jauh."""
    wa, ha, wb, hb = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    if min(wa, ha, wb, hb) <= 0 or not 0.4 <= (wa * ha) / (wb * hb) <= 2.5:
        return 0.0
    dx, dy = (a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2
    return max(0.0, 1 - np.hypot(dx / max(wa, wb), dy / max(ha, hb)))


@dataclass
class Track:
    id: int
    box: Box
    first_box: Box
    first_seen: float
    last_seen: float
    hits: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def predict(self, now: float) -> Box:
        return tuple(np.array(self.box) + self.velocity * min(now - self.last_seen, 1.0))

    def update(self, box: Box, now: float) -> None:
        dt = now - self.last_seen
        if dt > 0:
            v = (np.array(box, float) - self.box) / dt
            self.velocity = v if self.hits == 1 else 0.6 * self.velocity + 0.4 * v
        self.box, self.last_seen, self.hits = box, now, self.hits + 1


class Tracker:
    """Pelacak ringan berbasis posisi: setiap motor punya ID tetap selama terlihat."""

    def __init__(self, lost_after: float):
        self.lost_after = lost_after
        self.tracks: list[Track] = []
        self._next = 1

    def update(self, boxes: list[Box], now: float) -> tuple[list[Track], list[Track]]:
        """Kembalikan (track untuk tiap kotak, track yang baru saja hilang)."""
        lost = [t for t in self.tracks if now - t.last_seen > self.lost_after]
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.lost_after]
        pairs = []
        for ti, t in enumerate(self.tracks):
            guess = t.predict(now)
            for bi, b in enumerate(boxes):
                overlap = max(iou(guess, b), iou(t.box, b))
                near = max(closeness(guess, b), closeness(t.box, b))
                if overlap >= 0.2 or near >= 0.3:
                    pairs.append((overlap + near, ti, bi))
        used_t, out = set(), [None] * len(boxes)
        for _, ti, bi in sorted(pairs, reverse=True):
            if ti in used_t or out[bi]:
                continue
            used_t.add(ti)
            self.tracks[ti].update(boxes[bi], now)
            out[bi] = self.tracks[ti]
        for bi, b in enumerate(boxes):
            if out[bi] is None:
                out[bi] = Track(self._next, b, b, now, now)
                self._next += 1
                self.tracks.append(out[bi])
        return out, lost

    def flush(self) -> list[Track]:
        lost, self.tracks = self.tracks, []
        return lost
