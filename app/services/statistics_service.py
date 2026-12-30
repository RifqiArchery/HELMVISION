from datetime import date, datetime, timedelta
from enum import Enum

from app.database.database import Database


class Period(str, Enum):
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"
    MONTH = "month"


KEYS = {
    Period.HOUR: "substr(detected_at, 1, 13)",
    Period.DAY: "substr(detected_at, 1, 10)",
    Period.WEEK: "date(detected_at, 'weekday 0', '-6 days')",  # tanggal Senin
    Period.MONTH: "substr(detected_at, 1, 7)",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def _day(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]}"


def buckets(period: Period, today: date) -> list[tuple[str, str]]:
    """Daftar (kunci SQL, label): 24 jam, 30 hari, 12 minggu, atau 12 bulan terakhir."""
    if period is Period.HOUR:
        return [(f"{today} {h:02d}", f"{h:02d}.00") for h in range(24)]
    if period is Period.DAY:
        days = [today - timedelta(days=i) for i in range(29, -1, -1)]
        return [(str(d), _day(d)) for d in days]
    if period is Period.WEEK:
        monday = today - timedelta(days=today.weekday())
        weeks = [monday - timedelta(weeks=i) for i in range(11, -1, -1)]
        return [(str(d), _day(d)) for d in weeks]
    months = [divmod(today.year * 12 + today.month - 1 - i, 12) for i in range(11, -1, -1)]
    return [(f"{y}-{m + 1:02d}", f"{MONTHS[m]} {y}") for y, m in months]


class StatisticsService:
    """Semua angka dihitung dari database. Pelanggaran dari `violations`, sisanya dari `detection_logs`."""

    def __init__(self, db: Database):
        self.db = db

    def summary(self, today: date | None = None) -> dict:
        since = str(today or datetime.now().date())
        c = self.db.connect()
        logs = c.execute(
            "SELECT COALESCE(SUM(motorcycle_count), 0) m, COALESCE(SUM(helmet_count), 0) h, "
            "COALESCE(SUM(motorcycle_count) FILTER (WHERE detected_at >= :d), 0) mt, "
            "COALESCE(SUM(helmet_count) FILTER (WHERE detected_at >= :d), 0) ht FROM detection_logs", {"d": since}).fetchone()
        v = c.execute("SELECT COUNT(*) n, COUNT(*) FILTER (WHERE detected_at >= ?) t FROM violations", (since,)).fetchone()
        return {"motorcycles": logs["m"], "motorcycles_today": logs["mt"], "helmet": logs["h"],
                "helmet_today": logs["ht"], "violations": v["n"], "violations_today": v["t"]}

    def chart(self, period: Period, today: date | None = None) -> dict:
        slots = buckets(period, today or datetime.now().date())
        key, first = KEYS[period], slots[0][0]
        c = self.db.connect()
        bad = dict(c.execute(f"SELECT {key} k, COUNT(*) FROM violations WHERE detected_at >= ? GROUP BY k", (first,)).fetchall())
        good = dict(c.execute(f"SELECT {key} k, SUM(helmet_count) FROM detection_logs WHERE detected_at >= ? GROUP BY k",
                              (first,)).fetchall())
        return {"labels": [label for _, label in slots], "violations": [bad.get(k, 0) for k, _ in slots],
                "helmet": [good.get(k, 0) for k, _ in slots]}
