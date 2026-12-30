from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api.deps import Service

router = APIRouter(prefix="/api/settings", tags=["settings"])


class SettingsIn(BaseModel):
    confidence: Annotated[float, Field(ge=0.1, le=0.95)] | None = None
    sound: bool | None = None


@router.get("")
def read(service: Service):
    return {"confidence": service.model_cfg.conf, "sound": service.sound, "model": service.model_cfg.model_path.name,
            "model_error": service.model_error}


@router.patch("")
def change(body: SettingsIn, service: Service):
    if body.confidence is not None:
        service.set_confidence(body.confidence)
    if body.sound is not None:
        service.set_sound(body.sound)
    return read(service)
