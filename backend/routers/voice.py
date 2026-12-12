"""Tab 2 API: Voice RAG (Whisper STT -> RAG -> Russian F5-TTS)."""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from backend import config

router = APIRouter(prefix="/api/voice", tags=["voice"])


class SpeakTextRequest(BaseModel):
    text: str


@router.post("/chat")
async def voice_chat(
    request: Request,
    audio: UploadFile = File(...),
    strict_rag: bool = Form(default=False),
    history: Optional[str] = Form(default=None),
) -> dict:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Аудиофайл пустой")

    parsed_history: list[dict] = []
    if history:
        try:
            raw_hist = json.loads(history)
            if isinstance(raw_hist, list):
                parsed_history = [
                    item for item in raw_hist if isinstance(item, dict) and item.get("role") in ("user", "assistant")
                ]
        except Exception:
            parsed_history = []

    stt = request.app.state.stt
    rag = request.app.state.rag
    tts = request.app.state.tts

    stt_res = stt.transcribe_bytes(audio_bytes, filename=audio.filename or "voice.webm", language="ru")
    transcript = stt_res["text"].strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="Не удалось распознать речь. Попробуйте говорить чётче.")

    extra_context = None
    if not strict_rag and rag.is_personal_diary_query(transcript):
        diary = getattr(request.app.state, "diary", None)
        if diary is not None:
            extra_context = diary.build_snapshot()

    rag_res = rag.ask(
        question=transcript,
        history=parsed_history,
        concise=True,
        extra_context=extra_context,
        strict_rag=strict_rag,
    )
    tts_res = tts.synthesize(rag_res["answer"])

    return {
        "transcript": transcript,
        "stt_latency_ms": stt_res["latency_ms"],
        "answer": rag_res["answer"],
        "spoken_text": tts_res.get("spoken_text"),
        "mode_used": rag_res.get("mode_used"),
        "sources": rag_res["sources"],
        "rag_latency_ms": rag_res["latency_ms"],
        "audio_url": tts_res["audio_url"],
        "audio_duration_sec": tts_res["duration_sec"],
        "tts_latency_ms": tts_res["latency_ms"],
        "tts_device": tts_res["device"],
    }


@router.post("/tts")
def synthesize_text(payload: SpeakTextRequest, request: Request) -> dict:
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Текст пустой")
    tts = request.app.state.tts
    return tts.synthesize(payload.text)


@router.post("/reference")
async def upload_reference_voice(
    request: Request,
    audio: UploadFile = File(...),
    ref_text: str = Form(...),
) -> dict:
    raw = await audio.read()
    if not raw or not ref_text.strip():
        raise HTTPException(status_code=400, detail="Нужны аудиофайл и точный текст образца")

    raw_tmp = config.TMP_OUTPUT_DIR / f"ref_raw_{uuid.uuid4().hex}{Path(audio.filename or 'ref.wav').suffix}"
    out_wav = config.CUSTOM_REF_VOICE_DIR / f"ref_{uuid.uuid4().hex}.wav"
    try:
        raw_tmp.write_bytes(raw)
        proc = subprocess.run(
            [
                config.FFMPEG_BIN,
                "-y",
                "-i",
                str(raw_tmp),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-sample_fmt",
                "s16",
                "-t",
                "12",
                str(out_wav),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion error: {proc.stderr[-250:]}")
    finally:
        raw_tmp.unlink(missing_ok=True)

    tts = request.app.state.tts
    tts.set_custom_reference(out_wav, ref_text.strip())
    return {"status": "ok", "ref_audio": out_wav.name, "ref_text": ref_text.strip()}
