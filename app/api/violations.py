from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.api.deps import Service
from app.database.models import ViolationRecord
from app.services.snapshot_service import crop_path

router = APIRouter(prefix="/api/violations", tags=["violations"])


def view(v: ViolationRecord, camera_names: dict[int, str]) -> dict:
    return {"id": v.id, "code": v.violation_code, "camera_id": v.camera_id,
            "camera": camera_names.get(v.camera_id, f"Kamera {v.camera_id}"), "type": v.violation_type,
            "confidence": v.confidence, "detected_at": v.detected_at, "status": v.verification_status}


@router.get("/recent")
def recent(service: Service, limit: Annotated[int, Query(ge=1, le=100)] = 20):
    names = {c.id: c.name for c in service.cameras.all()}
    return [view(v, names) for v in service.violations.recent(limit)]


@router.get("/{violation_id}/image/{kind}")
def image(violation_id: int, kind: Literal["original", "annotated", "crop"], service: Service):
    v = service.violations.get(violation_id)
    if not v:
        raise HTTPException(404, "Pelanggaran tidak ditemukan")
    root = service.storage.snapshot_dir.resolve()
    files = {"original": v.original_image, "annotated": v.annotated_image, "crop": crop_path(v.annotated_image)}
    path = (root / files[kind]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "Foto tidak ditemukan")
    return FileResponse(path, media_type="image/jpeg")
