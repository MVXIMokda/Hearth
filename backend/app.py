"""FastAPI application entrypoint for Hearth (5-tab ML Labs & Coursework)."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.db.chat_store import ChatStore
from backend.db.diary_store import DiaryStore
from backend.db.vector_store import VectorStore
from backend.routers import avatar, diary, rag, vision, voice
from backend.services.avatar_service import AvatarService
from backend.services.diary_service import DiaryService
from backend.services.rag_service import RAGService
from backend.services.stt_service import STTService
from backend.services.tts_service import TTSService
from backend.services.workout_nn_service import WorkoutNNService
from backend.services.yolo_service import YOLOService


def create_app() -> FastAPI:
    app = FastAPI(title="Hearth — Local Multimodal ML Platform", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    vector_store = VectorStore()
    diary_store = DiaryStore()
    chat_store = ChatStore()

    rag_service = RAGService(store=vector_store)
    stt_service = STTService()
    tts_service = TTSService()
    yolo_service = YOLOService()
    avatar_service = AvatarService(rag=rag_service)
    workout_nn_service = WorkoutNNService()
    diary_service = DiaryService(rag=rag_service, store=diary_store, tts=tts_service, nn_service=workout_nn_service)

    app.state.rag = rag_service
    app.state.chat_store = chat_store
    app.state.stt = stt_service
    app.state.tts = tts_service
    app.state.yolo = yolo_service
    app.state.avatar = avatar_service
    app.state.workout_nn = workout_nn_service
    app.state.diary = diary_service

    app.include_router(rag.router)
    app.include_router(voice.router)
    app.include_router(vision.router)
    app.include_router(avatar.router)
    app.include_router(diary.router)

    app.mount("/outputs", StaticFiles(directory=str(config.OUTPUTS_DIR)), name="outputs")
    app.mount("/assets", StaticFiles(directory=str(config.ASSETS_DIR)), name="assets")
    app.mount("/static", StaticFiles(directory=str(config.FRONTEND_DIR)), name="static")

    @app.get("/api/health")
    def health() -> dict:
        rag_h = app.state.rag.health()
        return {
            "status": "ok" if rag_h.get("ollama_ok") else "degraded",
            "rag": rag_h,
            "models": {
                "whisper_loaded": app.state.stt.is_loaded,
                "f5_tts_loaded": app.state.tts.is_loaded,
                "f5_tts_weights": config.F5_TTS_CKPT.exists(),
                "yolo_loaded": app.state.yolo.is_loaded,
                "latentsync_ready": app.state.avatar.latentsync_available(),
                "workout_nn_trained": app.state.workout_nn.is_trained(),
            },
        }

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(str(config.FRONTEND_DIR / "favicon.svg"), media_type="image/svg+xml")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(config.FRONTEND_DIR / "index.html"))

    return app


app = create_app()
