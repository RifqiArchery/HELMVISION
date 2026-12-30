from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.ai.detector import Detection, DetectionResult
from app.ai.model_loader import HELMET, MOTORCYCLE, NO_HELMET
from app.ai.tracker import Box, Track, Tracker, closeness
from app.config import ViolationConfig


@dataclass(frozen=True)
class Violation:
    camera_id: int
    track_id: int
    confidence: float
    detected_at: float
    image: np.ndarray
    result: DetectionResult
    box: Box


@dataclass
class Tally:
    """Jumlah motor unik yang selesai dilacak."""
    motorcycle: int = 0
    helmet: int = 0
    no_helmet: int = 0


@dataclass
class Rider:
    """Riwayat pengamatan satu motor."""
    track: Track
    votes: deque
    real: bool = False
    helmet_seen: int = 0
    reported: bool = False
    # kelanjutan jejak yang sudah dilaporkan, jadi tidak dihitung dua kali
    duplicate: bool = False
    look: np.ndarray | None = None
    evidence: Violation | None = None


@dataclass(frozen=True)
class PastEvent:
    box: Box
    seen_at: float
    look: np.ndarray | None


def appearance(image: np.ndarray, box: Box) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in (max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = cv2.resize(image[y1:y2, x1:x2], (48, 96), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)


def similar(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return True
    return cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA) < 0.5


def assign_heads(motors: list[Detection], heads: list[Detection]) -> tuple[list[list[Detection]], list[Detection]]:
    """Pasangkan tiap kepala ke motor di bawahnya; sisanya bukan pengendara motor yang terlihat."""
    groups, alone = [[] for _ in motors], []
    for head in heads:
        cx, cy = (head.box[0] + head.box[2]) / 2, (head.box[1] + head.box[3]) / 2
        best = None
        for i, m in enumerate(motors):
            x1, y1, x2, y2 = m.box
            w, h = x2 - x1, y2 - y1
            if x1 - 0.1 * w <= cx <= x2 + 0.1 * w and y1 - 0.15 * h <= cy <= y1 + 0.55 * h:
                score = abs(cx - (x1 + x2) / 2) / w + abs(head.box[1] - y1) / h
                if best is None or score < best[0]:
                    best = (score, i)
        if best:
            groups[best[1]].append(head)
        else:
            alone.append(head)
    return groups, alone


class ViolationAnalyzer:
    """Satu per kamera. Melaporkan satu pelanggaran per motor setelah terlihat di beberapa frame."""

    def __init__(self, camera_id: int, cfg: ViolationConfig):
        self.camera_id, self.cfg = camera_id, cfg
        self.tracker = Tracker(cfg.track_lost_after)
        self.tally = Tally()
        self._riders: dict[int, Rider] = {}
        self._past: list[PastEvent] = []

    def process(self, image: np.ndarray, result: DetectionResult, now: float) -> list[Violation]:
        motors = [d for d in result.detections if d.role == MOTORCYCLE]
        heads = [d for d in result.detections if d.role in (HELMET, NO_HELMET)]
        groups, alone = assign_heads(motors, heads)
        boxes = [tuple(map(float, m.box)) for m in motors]
        if not self.cfg.require_motorcycle:
            for h in alone:
                x1, y1, x2, y2 = h.box
                w, hh = x2 - x1, y2 - y1
                boxes.append((x1 - w, float(y1), x2 + w, y1 + 5.0 * hh))
                groups.append([h])

        tracks, lost = self.tracker.update(boxes, now)
        for t in lost:
            self._finish(t)
        self._past = [p for p in self._past if now - p.seen_at <= self.cfg.cooldown]

        out = []
        for i, (track, group) in enumerate(zip(tracks, groups)):
            rider = self._riders.get(track.id)
            if rider is None:
                rider = self._riders[track.id] = Rider(track, deque(maxlen=self.cfg.vote_window))
                rider.look = appearance(image, track.box)
                rider.reported = rider.duplicate = self._continues_past_event(rider)
            rider.real |= i < len(motors)
            if rider.reported and track.hits % 10 == 0:
                rider.look = appearance(image, track.box)
            if group:
                violation = self._vote(rider, group, image, result, now)
                if violation:
                    rider.look = appearance(image, track.box)
                    out.append(violation)
        return out

    def _vote(self, rider: Rider, group: list[Detection], image, result, now) -> Violation | None:
        bare = max((h.confidence for h in group if h.role == NO_HELMET), default=0.0)
        rider.helmet_seen += bare == 0
        if rider.reported:
            return None
        rider.votes.append((now, bare))
        if bare and (rider.evidence is None or bare > rider.evidence.confidence):
            rider.evidence = Violation(self.camera_id, rider.track.id, bare, now, image, result, rider.track.box)
        yes = [(t, c) for t, c in rider.votes if c > 0]
        c = self.cfg
        if (len(yes) < c.min_votes or len(yes) / len(rider.votes) < c.vote_ratio
                or yes[-1][0] - yes[0][0] < c.min_duration or rider.evidence.confidence < c.min_confidence):
            return None
        rider.reported = True
        found, rider.evidence = rider.evidence, None  # lepas frame dari memori
        return found

    def _continues_past_event(self, rider: Rider) -> bool:
        for p in self._past:
            if closeness(p.box, rider.track.first_box) >= 0.3 and similar(p.look, rider.look):
                self._past.remove(p)
                return True
        return False

    def _finish(self, track: Track) -> None:
        rider = self._riders.pop(track.id)
        if rider.reported:
            self._past.append(PastEvent(track.box, track.last_seen, rider.look))
        if rider.duplicate or track.hits < 3:
            return
        self.tally.motorcycle += rider.real
        if rider.reported:
            self.tally.no_helmet += 1
        elif rider.helmet_seen >= 3:
            self.tally.helmet += 1

    def flush(self) -> None:
        """Selesaikan semua jejak, misalnya saat kamera dimatikan."""
        for t in self.tracker.flush():
            self._finish(t)

    def take_tally(self) -> Tally:
        out, self.tally = self.tally, Tally()
        return out
