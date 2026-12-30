import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestSlot(Generic[T]):
    """Hanya menyimpan item terbaru, jadi konsumen yang lambat tidak menumpuk frame di memori."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item: T | None = None
        self._seq = 0

    @property
    def seq(self) -> int:
        return self._seq

    def put(self, item: T) -> None:
        with self._cond:
            self._item, self._seq = item, self._seq + 1
            self._cond.notify_all()

    def get(self, after: int = 0, timeout: float | None = 0) -> tuple[int, T | None]:
        """Item yang lebih baru dari `after`, atau (after, None) kalau belum ada."""
        with self._cond:
            if self._cond.wait_for(lambda: self._seq > after, timeout):
                return self._seq, self._item
            return after, None

    def clear(self) -> None:
        with self._cond:
            self._item = None
