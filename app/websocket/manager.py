import asyncio
import logging

from fastapi import WebSocket, WebSocketDisconnect

log = logging.getLogger(__name__)


async def run_until_closed(*jobs) -> None:
    """Jalankan semua job; begitu satu selesai (biasanya koneksi putus), batalkan sisanya."""
    tasks = [asyncio.ensure_future(j) for j in jobs]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            t.cancel()
        for r in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(r, Exception) and not isinstance(r, (WebSocketDisconnect, RuntimeError)):
                log.error("Koneksi WebSocket gagal: %r", r)


class EventHub:
    """Siarkan kejadian ke semua browser. Tiap browser punya antrean sendiri, jadi yang lambat tidak menahan yang lain."""

    def __init__(self):
        self._clients: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def has_clients(self) -> bool:
        return bool(self._clients)

    def publish(self, event: dict) -> None:
        """Aman dipanggil dari thread mana pun."""
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._spread, event)

    def _spread(self, event: dict) -> None:
        for q in self._clients:
            if q.full():
                q.get_nowait()
            q.put_nowait(event)

    async def serve(self, ws: WebSocket) -> None:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)

        async def send():
            while True:
                await ws.send_json(await q.get())

        async def watch():
            while True:
                await ws.receive_text()

        self._clients.add(q)
        try:
            await run_until_closed(send(), watch())
        finally:
            self._clients.discard(q)
