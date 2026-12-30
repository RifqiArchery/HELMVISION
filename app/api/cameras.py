from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StringConstraints, model_validator

from app.api.deps import Service
from app.camera.camera_worker import CameraType, mask_url
from app.services.monitoring_service import ModelUnavailable

router = APIRouter(prefix="/api/cameras", tags=["cameras"])
Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]
PREFIXES = {CameraType.RTSP: ("rtsp://", "rtsps://"), CameraType.IP: ("http://", "https://")}


class CameraIn(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    type: CameraType
    location: Text = ""

    @model_validator(mode="after")
    def check_source(self):
        if self.type is CameraType.USB and not (self.source.isascii() and self.source.isdigit()):
            raise ValueError("Kamera USB memakai nomor, misalnya 0")
        if self.type in PREFIXES and not self.source.lower().startswith(PREFIXES[self.type]):
            raise ValueError(f"Alamat harus diawali {PREFIXES[self.type][0]}")
        return self


def view(cam) -> dict:
    return {"id": cam.id, "name": cam.name, "source": mask_url(cam.source), "type": cam.type, "location": cam.location}


def must_exist(service, camera_id: int) -> None:
    if not service.camera(camera_id):
        raise HTTPException(404, "Kamera tidak ditemukan")


@router.get("")
def list_cameras(service: Service):
    return [view(c) for c in service.cameras.all()]


@router.post("", status_code=201)
def add_camera(body: CameraIn, service: Service):
    try:
        return view(service.add_camera(body.name, body.source, body.type, body.location))
    except ValueError as e:
        raise HTTPException(409, str(e))


@router.post("/{camera_id}/start", status_code=204)
def start_camera(camera_id: int, service: Service):
    must_exist(service, camera_id)
    try:
        service.start_camera(camera_id)
    except ModelUnavailable as e:
        raise HTTPException(503, f"Model belum siap: {e}")


@router.post("/{camera_id}/stop", status_code=204)
def stop_camera(camera_id: int, service: Service):
    must_exist(service, camera_id)
    service.stop_camera(camera_id)


@router.delete("/{camera_id}", status_code=204)
def remove_camera(camera_id: int, service: Service):
    must_exist(service, camera_id)
    service.remove_camera(camera_id)
