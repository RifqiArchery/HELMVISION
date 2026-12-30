from datetime import datetime

from app.ai.violation_analyzer import Tally
from app.camera.camera_worker import CameraSource, CameraType
from app.database.database import Database
from app.database.models import ViolationRecord


def stamp(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


class CameraRepository:
    def __init__(self, db: Database):
        self.db = db

    def add(self, name: str, source: str, type: CameraType, location: str = "") -> CameraSource:
        with self.db.transaction() as c:
            cur = c.execute("INSERT INTO cameras (name, source, camera_type, location) VALUES (?, ?, ?, ?)",
                            (name, source, type.value, location))
        return CameraSource(cur.lastrowid, name, source, type, location)

    def all(self) -> list[CameraSource]:
        rows = self.db.connect().execute("SELECT * FROM cameras WHERE status != 'deleted' ORDER BY id")
        return [CameraSource(r["id"], r["name"], r["source"], CameraType(r["camera_type"]), r["location"]) for r in rows]

    def active_ids(self) -> list[int]:
        """Kamera yang terakhir dinyalakan user, untuk dinyalakan lagi setelah restart."""
        return [r["id"] for r in self.db.connect().execute("SELECT id FROM cameras WHERE status = 'active' ORDER BY id")]

    def set_status(self, camera_id: int, status: str) -> None:
        """active, stopped, atau deleted. Baris tidak dihapus karena riwayat pelanggaran menunjuk ke sini."""
        with self.db.transaction() as c:
            c.execute("UPDATE cameras SET status = ?, updated_at = datetime('now', 'localtime') WHERE id = ?",
                      (status, camera_id))


class ViolationRepository:
    def __init__(self, db: Database):
        self.db = db

    def next_code(self, detected_at: float) -> str:
        prefix = datetime.fromtimestamp(detected_at).strftime("VIO-%Y%m%d-")
        row = self.db.connect().execute(
            "SELECT MAX(CAST(substr(violation_code, ?) AS INTEGER)) FROM violations WHERE violation_code LIKE ?",
            (len(prefix) + 1, prefix + "%")).fetchone()
        return f"{prefix}{(row[0] or 0) + 1:04d}"

    def add(self, code: str, camera_id: int, type: str, confidence: float, original: str, annotated: str,
            detected_at: float) -> ViolationRecord:
        with self.db.transaction() as c:
            cur = c.execute(
                "INSERT INTO violations (violation_code, camera_id, violation_type, confidence, original_image, "
                "annotated_image, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (code, camera_id, type, round(confidence, 4), original, annotated, stamp(detected_at)))
        return self.get(cur.lastrowid)

    def get(self, id: int) -> ViolationRecord | None:
        row = self.db.connect().execute("SELECT * FROM violations WHERE id = ?", (id,)).fetchone()
        return ViolationRecord(**dict(row)) if row else None

    def recent(self, limit: int = 20) -> list[ViolationRecord]:
        rows = self.db.connect().execute("SELECT * FROM violations ORDER BY id DESC LIMIT ?", (limit,))
        return [ViolationRecord(**dict(r)) for r in rows]


class DetectionLogRepository:
    def __init__(self, db: Database):
        self.db = db

    def add(self, camera_id: int, tally: Tally, at: float) -> None:
        with self.db.transaction() as c:
            c.execute("INSERT INTO detection_logs (camera_id, helmet_count, no_helmet_count, motorcycle_count, detected_at) "
                      "VALUES (?, ?, ?, ?, ?)", (camera_id, tally.helmet, tally.no_helmet, tally.motorcycle, stamp(at)))

    def totals(self) -> Tally:
        r = self.db.connect().execute("SELECT COALESCE(SUM(motorcycle_count), 0), COALESCE(SUM(helmet_count), 0), "
                                      "COALESCE(SUM(no_helmet_count), 0) FROM detection_logs").fetchone()
        return Tally(*r)


class SettingsRepository:
    def __init__(self, db: Database):
        self.db = db

    def all(self) -> dict[str, str]:
        return {r["setting_key"]: r["setting_value"] for r in self.db.connect().execute("SELECT * FROM settings")}

    def set(self, key: str, value: str) -> None:
        with self.db.transaction() as c:
            c.execute("INSERT INTO settings (setting_key, setting_value) VALUES (?, ?) ON CONFLICT(setting_key) DO UPDATE "
                      "SET setting_value = excluded.setting_value, updated_at = datetime('now', 'localtime')", (key, value))
