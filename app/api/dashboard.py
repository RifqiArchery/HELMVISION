from fastapi import APIRouter

from app.api.deps import Service
from app.services.statistics_service import Period

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/summary")
def summary(service: Service):
    return service.statistics.summary()


@router.get("/chart")
def chart(service: Service, period: Period = Period.HOUR):
    return service.statistics.chart(period)
