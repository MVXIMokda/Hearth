"""Offline unit tests for Stage 2 voice pipeline (Whisper post-processing, Russian TTS normalization, Voice RAG parity)."""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app import app
from backend.services.stt_service import STTService
from backend.services.tts_service import clean_text_for_tts


def test_stt_postprocess_fixes_fitness_terms():
    raw = "Какой мой один пэм по формуле эппли при эр пэ е 8 и нужен ли делауд?"
    fixed = STTService.postprocess_transcript(raw)
    assert "1ПМ" in fixed
    assert "Эпли" in fixed
    assert "RPE" in fixed
    assert "делоад" in fixed


def test_clean_text_for_tts_expands_numbers_units_and_terms():
    raw = (
        "Вес тела 80.5 кг, изменение -0.9 кг. "
        "Жим 4×8, расчётный 1ПМ = 123.33 кг при RPE 8. "
        "Также RAG и YOLO работают на Python:\n"
        "```python\nprint('secret_code')\n```"
    )
    spoken = clean_text_for_tts(raw)
    assert "secret_code" not in spoken
    assert "```" not in spoken
    assert "восемьдесят целых пять десятых килограмм" in spoken
    assert "минус ноль целых девять десятых килограмм" in spoken
    assert "четыре на восемь" in spoken
    assert "одноповторный максимум" in spoken
    assert "сто двадцать три целых тридцать три сотых килограмм" in spoken
    assert "эр пэ е" in spoken
    assert "раг" in spoken
    assert "йоло" in spoken
    assert "питон" in spoken
    assert spoken.endswith(".")


def test_clean_text_for_tts_handles_decimal_ranges_and_grams():
    spoken = clean_text_for_tts("Потребляйте 1.6–2.2 г белка на килограмм массы тела и 3–5 приёмов пищи.")
    assert "одна целая шесть десятых тире две целых две десятых грамм белка" in spoken
    assert "три тире пять приёмов" in spoken
    assert "один.шесть" not in spoken


def test_voice_chat_forwards_history_and_diary_snapshot():
    orig_stt, orig_rag, orig_tts, orig_diary = (
        app.state.stt,
        app.state.rag,
        app.state.tts,
        app.state.diary,
    )
    captured = {}

    class _StubSTT:
        def transcribe_bytes(self, audio_bytes, filename="audio.webm", language="ru"):
            return {"text": "Какой мой вес тела?", "latency_ms": 12}

    class _StubRAG:
        def is_personal_diary_query(self, q):
            return "вес тела" in q.lower()

        def ask(self, question, history=None, concise=False, extra_context=None, strict_rag=False):
            captured["question"] = question
            captured["history"] = history
            captured["concise"] = concise
            captured["extra_context"] = extra_context
            captured["strict_rag"] = strict_rag
            return {
                "answer": "Ваш текущий вес тела составляет 80.5 кг.",
                "sources": [],
                "mode_used": "hybrid_rag",
                "latency_ms": 30,
            }

    class _StubTTS:
        def synthesize(self, text):
            return {
                "audio_url": "/outputs/audio/stub.wav",
                "spoken_text": clean_text_for_tts(text),
                "duration_sec": 2.1,
                "latency_ms": 50,
                "device": "mps",
            }

    class _StubDiary:
        def build_snapshot(self):
            return "Текущий вес тела пользователя: 80.5 кг."

    app.state.stt = _StubSTT()
    app.state.rag = _StubRAG()
    app.state.tts = _StubTTS()
    app.state.diary = _StubDiary()
    try:
        client = TestClient(app)
        hist = [{"role": "user", "content": "Привет"}, {"role": "assistant", "content": "Привет!"}]
        resp = client.post(
            "/api/voice/chat",
            files={"audio": ("q.webm", b"fake-audio-bytes", "audio/webm")},
            data={"history": json.dumps(hist), "strict_rag": "false"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["mode_used"] == "hybrid_rag"
        assert "восемьдесят целых пять десятых" in data["spoken_text"]
        assert captured["concise"] is True
        assert captured["history"] == hist
        assert "80.5 кг" in captured["extra_context"]
    finally:
        app.state.stt = orig_stt
        app.state.rag = orig_rag
        app.state.tts = orig_tts
        app.state.diary = orig_diary
