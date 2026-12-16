"""Tab 4 API: AI Avatar (Whisper + RAG + F5-TTS + LatentSync / Video Segments)."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

router = APIRouter(prefix="/api/avatar", tags=["avatar"])


class AvatarTextRequest(BaseModel):
    question: str
    mode: str = "segments"
    segment_name: str = "base_talk_1.mp4"
    steps: int = 10


@router.get("/info")
def avatar_info(request: Request) -> dict:
    avatar = request.app.state.avatar
    return avatar.get_info()


@router.post("/upload-photo")
async def upload_avatar_photo(request: Request, file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Файл пустой")
    avatar = request.app.state.avatar
    return avatar.update_avatar_from_media(data, file.filename or "avatar.png")


@router.post("/ask/text")
def ask_avatar_text(payload: AvatarTextRequest, request: Request) -> dict:
    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Вопрос не может быть пустым")

    rag = request.app.state.rag
    tts = request.app.state.tts
    avatar = request.app.state.avatar

    extra_context = None
    if rag.is_personal_diary_query(q):
        diary = getattr(request.app.state, "diary", None)
        if diary is not None:
            extra_context = diary.build_snapshot()

    rag_res = rag.ask(question=q, concise=True, extra_context=extra_context)
    tts_res = tts.synthesize(rag_res["answer"])
    vid_res = avatar.generate_avatar_video(
        audio_path=tts_res["audio_path"],
        mode=payload.mode,
        segment_name=payload.segment_name,
        steps=payload.steps,
    )

    return {
        "question": q,
        "answer": rag_res["answer"],
        "sources": rag_res["sources"],
        "rag_latency_ms": rag_res["latency_ms"],
        "audio_url": tts_res["audio_url"],
        "tts_latency_ms": tts_res["latency_ms"],
        "video_url": vid_res["video_url"],
        "avatar_latency_ms": vid_res["latency_ms"],
        "mode_used": vid_res["mode"],
        "engine": vid_res["engine"],
        "fallback_note": vid_res.get("fallback_note"),
    }


@router.post("/ask/voice")
async def ask_avatar_voice(
    request: Request,
    audio: UploadFile = File(...),
    mode: str = Form(default="segments"),
    segment_name: str = Form(default="base_talk_1.mp4"),
    steps: int = Form(default=10),
) -> dict:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Аудиофайл пустой")

    stt = request.app.state.stt
    rag = request.app.state.rag
    tts = request.app.state.tts
    avatar = request.app.state.avatar

    stt_res = stt.transcribe_bytes(audio_bytes, filename=audio.filename or "avatar_q.webm", language="ru")
    transcript = stt_res["text"].strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="Не удалось распознать речь")

    extra_context = None
    if rag.is_personal_diary_query(transcript):
        diary = getattr(request.app.state, "diary", None)
        if diary is not None:
            extra_context = diary.build_snapshot()

    rag_res = rag.ask(question=transcript, concise=True, extra_context=extra_context)
    tts_res = tts.synthesize(rag_res["answer"])
    vid_res = avatar.generate_avatar_video(
        audio_path=tts_res["audio_path"],
        mode=mode,
        segment_name=segment_name,
        steps=steps,
    )

    return {
        "transcript": transcript,
        "stt_latency_ms": stt_res["latency_ms"],
        "answer": rag_res["answer"],
        "sources": rag_res["sources"],
        "rag_latency_ms": rag_res["latency_ms"],
        "audio_url": tts_res["audio_url"],
        "tts_latency_ms": tts_res["latency_ms"],
        "video_url": vid_res["video_url"],
        "avatar_latency_ms": vid_res["latency_ms"],
        "mode_used": vid_res["mode"],
        "engine": vid_res["engine"],
        "fallback_note": vid_res.get("fallback_note"),
    }
