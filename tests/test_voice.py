"""Tests for Tab 2: Voice RAG (Whisper STT -> RAG -> Russian F5-TTS)."""
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend import config
from backend.app import app

client = TestClient(app)


def test_voice_rag_roundtrip():
    # Use the default Russian reference audio or synthesize a quick Russian question via macOS `say`
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        aiff_p = Path(td) / "q.wav"
        wav_p = Path(td) / "question.wav"
        subprocess.run(
            [
                "say",
                "-v",
                "Milena",
                "Сколько белка нужно для восстановления мышц после тренировки?",
                "-o",
                str(aiff_p),
                "--data-format=LEI16@16000",
            ],
            check=True,
        )
        subprocess.run(
            [config.FFMPEG_BIN, "-y", "-i", str(aiff_p), "-ac", "1", "-ar", "16000", str(wav_p)],
            check=True,
            capture_output=True,
        )

        with wav_p.open("rb") as f:
            resp = client.post("/api/voice/chat", files={"audio": ("question.wav", f, "audio/wav")})

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data["transcript"]) >= 5
    assert len(data["answer"]) >= 10
    assert data["audio_duration_sec"] > 0.5
    out_audio = config.OUTPUTS_DIR / data["audio_url"].removeprefix("/outputs/")
    assert out_audio.exists()
    info = sf.info(str(out_audio))
    assert info.duration > 0.5
