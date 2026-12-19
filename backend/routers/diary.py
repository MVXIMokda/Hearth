"""Tab 5 API: Coursework - Intelligent Workout Diary with Voice Input & RAG."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

router = APIRouter(prefix="/api/diary", tags=["diary"])


class LogTextRequest(BaseModel):
    text: str
    workout_date: Optional[str] = None
    speak_feedback: bool = False
    duration_min: Optional[int] = None
    body_weight_kg: Optional[float] = None


class AskDiaryRequest(BaseModel):
    question: str


class PredictNNRequest(BaseModel):
    text: str
    sets: int = 4
    reps: int = 8
    weight_kg: float = 80.0
    rpe: float = 8.0
    prev_1rm: Optional[float] = None
    weekly_sets: int = 10
    sleep_hours: float = 7.5


@router.get("/workouts")
def list_workouts(request: Request) -> dict:
    diary = request.app.state.diary
    return {"workouts": diary.store.list_workouts(limit=50)}


@router.get("/stats")
def get_stats(request: Request) -> dict:
    diary = request.app.state.diary
    return diary.store.get_stats()


@router.post("/log/text")
def log_workout_text(payload: LogTextRequest, request: Request) -> dict:
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Опишите тренировку")
    diary = request.app.state.diary
    return diary.log_workout(
        raw_text=payload.text.strip(),
        workout_date=payload.workout_date,
        speak_feedback=payload.speak_feedback,
        duration_min=payload.duration_min,
        body_weight_kg=payload.body_weight_kg,
    )


@router.post("/log/voice")
async def log_workout_voice(
    request: Request,
    audio: UploadFile = File(...),
    workout_date: Optional[str] = Form(default=None),
    speak_feedback: bool = Form(default=True),
    duration_min: Optional[int] = Form(default=None),
    body_weight_kg: Optional[float] = Form(default=None),
) -> dict:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Аудиофайл пустой")
    stt = request.app.state.stt
    diary = request.app.state.diary
    stt_res = stt.transcribe_bytes(audio_bytes, filename=audio.filename or "diary.webm", language="ru")
    transcript = stt_res["text"].strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="Речь не распознана")
    res = diary.log_workout(
        raw_text=transcript,
        workout_date=workout_date,
        speak_feedback=speak_feedback,
        duration_min=duration_min,
        body_weight_kg=body_weight_kg,
    )
    res["transcript"] = transcript
    res["stt_latency_ms"] = stt_res["latency_ms"]
    return res


@router.post("/ask")
def ask_diary(payload: AskDiaryRequest, request: Request) -> dict:
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Введите вопрос по дневнику")
    diary = request.app.state.diary
    return diary.ask_diary(payload.question.strip())


@router.get("/nn/metrics")
def get_nn_metrics(request: Request) -> dict:
    return request.app.state.workout_nn.get_metrics()


@router.post("/nn/predict")
def predict_nn(payload: PredictNNRequest, request: Request) -> dict:
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Введите описание упражнения")
    return request.app.state.workout_nn.predict(
        text=payload.text.strip(),
        sets=payload.sets,
        reps=payload.reps,
        weight_kg=payload.weight_kg,
        rpe=payload.rpe,
        prev_1rm=payload.prev_1rm,
        weekly_sets=payload.weekly_sets,
        sleep_hours=payload.sleep_hours,
    )


@router.post("/nn/retrain")
def retrain_nn(request: Request) -> dict:
    workouts = request.app.state.diary.store.list_workouts(limit=200)
    return request.app.state.workout_nn.retrain_with_diary(workouts)


@router.delete("/workouts/{workout_id}")
def delete_workout(workout_id: int, request: Request) -> dict:
    diary = request.app.state.diary
    ok = diary.store.delete_workout(workout_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Тренировка не найдена")
    return {"status": "deleted", "id": workout_id}
