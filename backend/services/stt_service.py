"""Whisper Speech-to-Text service via faster-whisper + ffmpeg transcoding."""
from __future__ import annotations

import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional

from backend import config

DEFAULT_INITIAL_PROMPT = (
    "Жим лёжа, приседания со штангой, становая тяга, подтягивания, армейский жим, "
    "тоннаж, КПШ, одноповторный максимум 1ПМ, формула Эпли, RPE, RIR, делоад, "
    "восстановление, белок, вес тела, градиентный спуск, Python, нейросеть, YOLO, RAG."
)


class STTService:
    """Lazy-loaded Russian/multilingual Whisper transcription service."""

    def __init__(self, model_size: str = config.WHISPER_MODEL_SIZE):
        self.model_size = model_size
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    @staticmethod
    def postprocess_transcript(text: str) -> str:
        """Fix frequent Russian phonetic misrecognitions for fitness and ML terms."""
        out = text or ""
        replacements = [
            (r"(?i)(?<!\w)один\s+п[эе]?м(?!\w)", "1ПМ"),
            (r"(?i)(?<!\w)1\s*пм(?!\w)", "1ПМ"),
            (r"(?i)(?<!\w)эр\s*п[эе]\s*[еэ](?!\w)", "RPE"),
            (r"(?i)(?<!\w)ар\s*пи\s*и(?!\w)", "RPE"),
            (r"(?i)(?<!\w)эппли(?!\w)", "Эпли"),
            (r"(?i)(?<!\w)эплей(?!\w)", "Эпли"),
            (r"(?i)(?<!\w)делауд(?!\w)", "делоад"),
            (r"(?i)(?<!\w)делоуд(?!\w)", "делоад"),
            (r"(?i)(?<!\w)разовой\s+максимум(?!\w)", "разовый максимум"),
        ]
        for pattern, repl in replacements:
            out = re.sub(pattern, repl, out)
        return re.sub(r"\s+", " ", out).strip()

    @staticmethod
    def _to_wav16k(input_path: Path, output_path: Path) -> None:
        cmd = [
            config.FFMPEG_BIN,
            "-y",
            "-i",
            str(input_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed converting audio: {proc.stderr[-300:]}")

    def transcribe_file(
        self,
        audio_path: Path,
        language: str = "ru",
        initial_prompt: Optional[str] = None,
    ) -> dict:
        t0 = time.perf_counter()
        tmp_wav = config.TMP_OUTPUT_DIR / f"stt_{uuid.uuid4().hex}.wav"
        try:
            self._to_wav16k(Path(audio_path), tmp_wav)
            model = self._get_model()
            segments, info = model.transcribe(
                str(tmp_wav),
                language=language,
                initial_prompt=initial_prompt if initial_prompt is not None else DEFAULT_INITIAL_PROMPT,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                beam_size=5,
            )
            raw_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            text = self.postprocess_transcript(raw_text)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return {
                "text": text,
                "language": getattr(info, "language", language),
                "duration_sec": round(float(getattr(info, "duration", 0.0)), 2),
                "latency_ms": latency_ms,
            }
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str = "ru",
        initial_prompt: Optional[str] = None,
    ) -> dict:
        suffix = Path(filename).suffix or ".webm"
        raw_path = config.TMP_OUTPUT_DIR / f"upload_{uuid.uuid4().hex}{suffix}"
        try:
            raw_path.write_bytes(audio_bytes)
            return self.transcribe_file(raw_path, language=language, initial_prompt=initial_prompt)
        finally:
            if raw_path.exists():
                raw_path.unlink(missing_ok=True)
