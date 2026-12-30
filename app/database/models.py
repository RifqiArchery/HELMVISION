from dataclasses import dataclass

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT '',
    camera_type TEXT NOT NULL CHECK (camera_type IN ('usb', 'ip', 'rtsp', 'file')),
    status TEXT NOT NULL DEFAULT 'stopped',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    violation_code TEXT NOT NULL UNIQUE,
    camera_id INTEGER NOT NULL REFERENCES cameras(id) ON DELETE RESTRICT,
    violation_type TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    original_image TEXT NOT NULL,
    annotated_image TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (verification_status IN ('pending', 'confirmed', 'rejected')),
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_violations_detected ON violations(detected_at);
CREATE INDEX IF NOT EXISTS idx_violations_camera ON violations(camera_id, detected_at);
CREATE INDEX IF NOT EXISTS idx_violations_type ON violations(violation_type, detected_at);
CREATE TABLE IF NOT EXISTS detection_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id INTEGER NOT NULL REFERENCES cameras(id) ON DELETE RESTRICT,
    helmet_count INTEGER NOT NULL DEFAULT 0,
    no_helmet_count INTEGER NOT NULL DEFAULT 0,
    motorcycle_count INTEGER NOT NULL DEFAULT 0,
    detected_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_logs_detected ON detection_logs(detected_at);
CREATE INDEX IF NOT EXISTS idx_logs_camera ON detection_logs(camera_id, detected_at);
CREATE TABLE IF NOT EXISTS settings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    setting_key TEXT NOT NULL UNIQUE,
    setting_value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

NO_HELMET_VIOLATION = "no_helmet"


@dataclass(frozen=True)
class ViolationRecord:
    id: int
    violation_code: str
    camera_id: int
    violation_type: str
    confidence: float
    original_image: str
    annotated_image: str
    detected_at: str
    verification_status: str
    created_at: str
