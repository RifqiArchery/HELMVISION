import asyncio
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api import cameras, dashboard, realtime, settings, violations
from app.api.deps import same_origin
from app.config import BASE_DIR, ServerConfig
from app.services.monitoring_service import MonitoringService
from app.websocket.manager import EventHub

log = logging.getLogger(__name__)
FRONTEND = BASE_DIR / "frontend"
templates = Jinja2Templates(directory=FRONTEND / "templates")


async def broadcast_status(app: FastAPI) -> None:
    """Status kamera ke semua browser tiap detik."""
    while True:
        try:
            if app.state.hub.has_clients:
                states = await asyncio.to_thread(app.state.service.manager.states)
                app.state.hub.publish({"type": "status", "cameras": [asdict(s) for s in states]})
        except Exception:
            log.exception("Gagal mengirim status kamera")
        await asyncio.sleep(1)


def create_app(make_service: Callable[[], MonitoringService] = MonitoringService, cfg: ServerConfig | None = None) -> FastAPI:
    cfg = cfg or ServerConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub = app.state.hub = EventHub()
        hub.bind(asyncio.get_running_loop())
        service = app.state.service = await asyncio.to_thread(make_service)

        def on_violation(record):
            names = {c.id: c.name for c in service.cameras.all()}
            hub.publish({"type": "violation", "violation": violations.view(record, names)})
        service.recorder.add_listener(on_violation)
        ticker = asyncio.create_task(broadcast_status(app))
        try:
            yield
        finally:
            ticker.cancel()
            await asyncio.to_thread(service.shutdown)

    app = FastAPI(title="Smart Helmet Monitoring", lifespan=lifespan)

    @app.middleware("http")
    async def block_other_sites(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and not same_origin(request):
            return JSONResponse({"detail": "Asal permintaan tidak dikenal"}, 403)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=cfg.allowed_hosts)
    for module in (dashboard, cameras, violations, settings, realtime):
        app.include_router(module.router)
    app.mount("/static", StaticFiles(directory=FRONTEND / "static"), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard_page(request: Request):
        return templates.TemplateResponse(request, "dashboard.html", {"page": "dashboard"})

    @app.get("/live", response_class=HTMLResponse, include_in_schema=False)
    def live_page(request: Request):
        return templates.TemplateResponse(request, "live.html", {"page": "live"})

    return app
