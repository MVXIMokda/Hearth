"""Central configuration for the FitRAG AI ML platform."""
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "data" / "mpl_cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent.parent / "data" / "yolo_config"))

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
KB_DIR = BASE_DIR / "knowledge_base"
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
THIRD_PARTY_DIR = BASE_DIR / "third_party"
LATENTSYNC_DIR = THIRD_PARTY_DIR / "LatentSync"

OUTPUTS_DIR = DATA_DIR / "outputs"
AUDIO_OUTPUT_DIR = OUTPUTS_DIR / "audio"
VISION_OUTPUT_DIR = OUTPUTS_DIR / "vision"
AVATAR_OUTPUT_DIR = OUTPUTS_DIR / "avatar"
TMP_OUTPUT_DIR = OUTPUTS_DIR / "tmp"

REF_VOICE_DIR = ASSETS_DIR / "ref_voice"
CUSTOM_REF_VOICE_DIR = REF_VOICE_DIR / "custom"
DEFAULT_REF_AUDIO = REF_VOICE_DIR / "default_ru.wav"
DEFAULT_REF_TEXT_PATH = REF_VOICE_DIR / "default_ru.txt"

AVATAR_ASSETS_DIR = ASSETS_DIR / "avatar"
AVATAR_SEGMENTS_DIR = AVATAR_ASSETS_DIR / "segments"
DEFAULT_AVATAR_IMAGE = AVATAR_ASSETS_DIR / "avatar_portrait.png"
TEST_SAMPLES_DIR = ASSETS_DIR / "test_samples"

F5_TTS_DIR = MODELS_DIR / "f5_tts_ru"
F5_TTS_CKPT = F5_TTS_DIR / "model_last_inference.safetensors"
F5_TTS_VOCAB = F5_TTS_DIR / "vocab.txt"

RAG_SQLITE_PATH = DATA_DIR / "rag_vectors.db"
DIARY_SQLITE_PATH = DATA_DIR / "diary.db"
CHATS_SQLITE_PATH = DATA_DIR / "chats.db"
DATASETS_DIR = DATA_DIR / "datasets"
WORKOUT_DATASET_CSV = DATASETS_DIR / "workout_diary_dataset.csv"
WORKOUT_NN_CKPT = MODELS_DIR / "workout_diary_nn.pt"
WORKOUT_NN_METRICS_PATH = DATA_DIR / "nn_training_metrics.json"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "auto")
CHAT_MODEL_PRIORITY = ("qwen2.5:14b", "qwen2.5:7b", "gemma3:12b", "llama3.1:8b", "qwen2.5:3b")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "5m")

USE_PGVECTOR = os.getenv("USE_PGVECTOR", "0") == "1"
PG_CONFIG = dict(
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    dbname=os.getenv("POSTGRES_DB", "ragdb"),
    user=os.getenv("POSTGRES_USER", "raguser"),
    password=os.getenv("POSTGRES_PASSWORD", "password"),
)

FFMPEG_BIN = os.getenv("FFMPEG_BIN", "/opt/homebrew/bin/ffmpeg")
FFPROBE_BIN = os.getenv("FFPROBE_BIN", "/opt/homebrew/bin/ffprobe")
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
F5_TTS_NFE_STEP = int(os.getenv("F5_TTS_NFE_STEP", "16"))
YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", str(MODELS_DIR / "yolov8s.pt"))

for d in (
    DATA_DIR,
    DATASETS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    AUDIO_OUTPUT_DIR,
    VISION_OUTPUT_DIR,
    AVATAR_OUTPUT_DIR,
    TMP_OUTPUT_DIR,
    CUSTOM_REF_VOICE_DIR,
    AVATAR_SEGMENTS_DIR,
):
    d.mkdir(parents=True, exist_ok=True)
