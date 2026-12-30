import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, WebSocket

from app.api.deps import same_origin
from app.websocket.manager import run_until_closed

router = APIRouter()
# menunggu dan meng-encode frame di thread sendiri supaya API lain tidak ikut antre
_pool = ThreadPoolExecutor(32, thread_name_prefix="stream")


@router.websocket("/ws/events")
async def events(ws: WebSocket):
    if not same_origin(ws):
        return await ws.close(1008)
    await ws.accept()
    await ws.app.state.hub.serve(ws)


@router.websocket("/ws/video/{camera_id}")
async def video(ws: WebSocket, camera_id: int):
    """Kirim JPEG satu per satu; frame berikutnya baru dikirim setelah browser selesai menampilkan."""
    if not same_origin(ws):
        return await ws.close(1008)
    await ws.accept()
    manager, shown = ws.app.state.service.manager, asyncio.Event()
    shown.set()

    async def read():
        while True:
            await ws.receive_text()
            shown.set()

    async def send():
        seq, current = 0, None
        while True:
            stream = manager.stream(camera_id)
            if stream is None:
                await asyncio.sleep(0.3)
                continue
            if stream is not current:
                seq, current = 0, stream
            await shown.wait()
            seq, jpeg = await asyncio.get_running_loop().run_in_executor(_pool, stream.next_jpeg, seq, 1.0)
            if jpeg:
                shown.clear()
                await ws.send_bytes(jpeg)

    await run_until_closed(send(), read())
