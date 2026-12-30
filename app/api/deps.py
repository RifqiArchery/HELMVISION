from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends
from starlette.requests import HTTPConnection

from app.services.monitoring_service import MonitoringService


def same_origin(conn: HTTPConnection) -> bool:
    """Tolak permintaan dari situs lain yang dibuka di browser yang sama."""
    origin = conn.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == conn.headers.get("host")


def get_service(conn: HTTPConnection) -> MonitoringService:
    return conn.app.state.service


Service = Annotated[MonitoringService, Depends(get_service)]
