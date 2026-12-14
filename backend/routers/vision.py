"""Tab 3 API: Vision RAG (YOLOv8 object detection + RAG answering)."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend import config

router = APIRouter(prefix="/api/vision", tags=["vision"])


@router.get("/samples")
def list_samples() -> dict:
    samples = []
    if config.TEST_SAMPLES_DIR.exists():
        for p in sorted(config.TEST_SAMPLES_DIR.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                samples.append({"name": p.name, "url": f"/assets/test_samples/{p.name}"})
    return {"samples": samples}


@router.post("/ask")
async def vision_ask(
    request: Request,
    question: str = Form(...),
    image: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    conf: float = Form(default=0.28),
) -> dict:
    q = question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Введите вопрос по изображению")

    if image is not None:
        image_bytes = await image.read()
    elif sample_name:
        sample_path = config.TEST_SAMPLES_DIR / Path(sample_name).name
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Тестовый образец не найден")
        image_bytes = sample_path.read_bytes()
    else:
        raise HTTPException(status_code=400, detail="Загрузите изображение или выберите пример")

    yolo = request.app.state.yolo
    rag = request.app.state.rag

    det_res = yolo.detect(image_bytes, conf=conf)
    rag_res = rag.ask(
        question=q,
        extra_context=det_res["vision_summary"],
        mode="vision",
    )
    return {
        "question": q,
        "answer": rag_res["answer"],
        "sources": rag_res["sources"],
        "rag_latency_ms": rag_res["latency_ms"],
        "yolo_latency_ms": det_res["latency_ms"],
        "total_objects": det_res["total_objects"],
        "counts": det_res["counts"],
        "counts_en": det_res["counts_en"],
        "detections": det_res["detections"],
        "annotated_image_url": det_res["annotated_image_url"],
        "vision_summary": det_res["vision_summary"],
    }
