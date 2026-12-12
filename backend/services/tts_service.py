"""Russian F5-TTS Text-to-Speech service (Misha24-10/F5-TTS_RUSSIAN)."""
from __future__ import annotations

import re
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from backend import config
from backend.services.rag_service import RAGService

_ONES_M = ("", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять")
_ONES_F = ("", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять")
_TEENS = (
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
)
_TENS = (
    "",
    "",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
)
_HUNDREDS = (
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
)


def _triplet_to_ru(n: int, feminine: bool = False) -> list[str]:
    words: list[str] = []
    if n >= 100:
        words.append(_HUNDREDS[n // 100])
        n %= 100
    if 10 <= n <= 19:
        words.append(_TEENS[n - 10])
    else:
        if n >= 20:
            words.append(_TENS[n // 10])
            n %= 10
        if n > 0:
            words.append(_ONES_F[n] if feminine else _ONES_M[n])
    return words


def _plural_ru(n: int, one: str, few: str, many: str) -> str:
    n100 = abs(n) % 100
    n10 = n100 % 10
    if 11 <= n100 <= 14:
        return many
    if n10 == 1:
        return one
    if 2 <= n10 <= 4:
        return few
    return many


def _int_to_ru_words(n: int, feminine: bool = False) -> str:
    """Convert integer 0..999999 to natural Russian words."""
    if n == 0:
        return "ноль"
    if n < 0:
        return "минус " + _int_to_ru_words(-n, feminine=feminine)
    if n >= 1_000_000:
        return str(n)

    parts: list[str] = []
    thousands, rest = divmod(n, 1000)
    if thousands > 0:
        parts.extend(_triplet_to_ru(thousands, feminine=True))
        parts.append(_plural_ru(thousands, "тысяча", "тысячи", "тысяч"))
    if rest > 0:
        parts.extend(_triplet_to_ru(rest, feminine=feminine))
    return " ".join(parts)


def _number_to_ru_words(num_str: str) -> str:
    """Convert integer or decimal numeric string (dot or comma) to Russian words."""
    raw = num_str.strip().replace(",", ".")
    negative = raw.startswith("-")
    if negative:
        raw = raw[1:]
    if "." not in raw:
        try:
            words = _int_to_ru_words(int(raw))
        except ValueError:
            return num_str
        return ("минус " + words) if negative else words

    int_part_s, frac_part_s = raw.split(".", 1)
    frac_part_s = frac_part_s.rstrip("0")
    try:
        int_val = int(int_part_s) if int_part_s else 0
    except ValueError:
        return num_str

    if not frac_part_s:
        words = _int_to_ru_words(int_val)
        return ("минус " + words) if negative else words

    frac_part_s = frac_part_s[:3]
    try:
        frac_val = int(frac_part_s)
    except ValueError:
        return num_str

    int_words = _int_to_ru_words(int_val, feminine=True)
    whole_unit = _plural_ru(int_val, "целая", "целых", "целых")
    if len(frac_part_s) == 1:
        frac_words = _int_to_ru_words(frac_val, feminine=True)
        frac_unit = _plural_ru(frac_val, "десятая", "десятых", "десятых")
    elif len(frac_part_s) == 2:
        frac_words = _int_to_ru_words(frac_val, feminine=True)
        frac_unit = _plural_ru(frac_val, "сотая", "сотых", "сотых")
    else:
        frac_words = _int_to_ru_words(frac_val, feminine=True)
        frac_unit = _plural_ru(frac_val, "тысячная", "тысячных", "тысячных")

    result = f"{int_words} {whole_unit} {frac_words} {frac_unit}"
    return ("минус " + result) if negative else result


def clean_text_for_tts(text: str) -> str:
    """Normalize LLM markdown, LaTeX, abbreviations, and numbers into spoken Russian."""
    if not text:
        return "Ответ сформирован."

    # Drop fenced code blocks so TTS does not spell out raw source code
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = RAGService._clean_latex(cleaned)
    cleaned = re.sub(r"[#*_`~>\[\]]+", " ", cleaned)

    # Sets x reps (e.g. 4×8, 4x8) -> четыре на восемь
    cleaned = re.sub(
        r"(?<!\d)(?<!\d\.)(?<!\d,)(\d{1,3})\s*[×xх]\s*(\d{1,3})(?!\d)(?!\.\d)(?!,\d)",
        lambda m: f"{_int_to_ru_words(int(m.group(1)))} на {_int_to_ru_words(int(m.group(2)))}",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Numeric ranges (integers and decimals, e.g. 1.6–2.2, 2–4)
    cleaned = re.sub(
        r"(?<!\d)(?<!\d\.)(?<!\d,)(\d+(?:[.,]\d+)?)\s*[–—-]\s*(\d+(?:[.,]\d+)?)(?!\d)(?!\.\d)(?!,\d)",
        lambda m: f"{_number_to_ru_words(m.group(1))} тире {_number_to_ru_words(m.group(2))}",
        cleaned,
    )

    # Fitness & ML abbreviations and English terms
    term_map = [
        (r"(?i)(?<!\w)1\s*(?:пм|рм|rm)(?!\w)", "одноповторный максимум"),
        (r"(?i)(?<!\w)rpe(?!\w)", "эр пэ е"),
        (r"(?i)(?<!\w)rir(?!\w)", "эр и эр"),
        (r"(?i)(?<!\w)кпш(?!\w)", "количество подъёмов штанги"),
        (r"(?i)(?<!\w)deload(?!\w)", "делоад"),
        (r"(?i)(?<!\w)rag(?!\w)", "раг"),
        (r"(?i)(?<!\w)llm(?!\w)", "языковая модель"),
        (r"(?i)(?<!\w)ml(?!\w)", "машинное обучение"),
        (r"(?i)(?<!\w)ai(?!\w)", "искусственный интеллект"),
        (r"(?i)(?<!\w)yolov\d*[a-z]?(?!\w)", "йоло"),
        (r"(?i)(?<!\w)yolo(?!\w)", "йоло"),
        (r"(?i)(?<!\w)python(?!\w)", "питон"),
        (r"(?i)(?<!\w)http(?!\w)", "эйч ти ти пи"),
        (r"(?i)(?<!\w)api(?!\w)", "апи"),
        (r"(?i)(?<!\w)f5[\s-]*tts(?!\w)", "эф пять ти ти эс"),
        (r"(?i)(?<!\w)whisper(?!\w)", "виспер"),
        (r"(?i)(?<!\w)latentsync(?!\w)", "лейтент синк"),
    ]
    for pattern, repl in term_map:
        cleaned = re.sub(pattern, repl, cleaned)

    # Units (check g/kg before standalone kg/g)
    cleaned = re.sub(r"(?i)г\s*/\s*кг", "грамм на килограмм", cleaned)
    cleaned = re.sub(r"(?i)(?<!\w)кг(?!\w)", "килограмм", cleaned)
    cleaned = re.sub(r"(?i)(?<=\s)г\.?(?=\s|$|[.,;:])", "грамм", cleaned)
    cleaned = re.sub(r"(?i)(?<!\w)мин\.?(?!\w)", "минут", cleaned)
    cleaned = re.sub(r"(?i)(?<!\w)мс(?!\w)", "миллисекунд", cleaned)
    cleaned = re.sub(r"%", " процентов", cleaned)

    # Math symbols
    cleaned = cleaned.replace("×", " умножить на ")
    cleaned = cleaned.replace("÷", " разделить на ")
    cleaned = cleaned.replace("=", " равно ")
    cleaned = cleaned.replace("≈", " примерно ")
    cleaned = re.sub(r"\+", " плюс ", cleaned)

    # Expand remaining integers & decimals to Russian words
    cleaned = re.sub(
        r"(?<!\w)-?\d+(?:[.,]\d+)?(?!\w)",
        lambda m: _number_to_ru_words(m.group(0)),
        cleaned,
    )

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > 550:
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        acc = []
        total = 0
        for p in parts:
            if total + len(p) > 520 and acc:
                break
            acc.append(p)
            total += len(p)
        cleaned = " ".join(acc)

    if not cleaned:
        return "Ответ сформирован."
    if cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


class TTSService:
    """Lazy-loaded F5-TTS synthesizer with Apple MPS + CPU fallback and clip cache."""

    def __init__(self, cache_size: int = 24):
        self._model = None
        self._device = "cpu"
        self.custom_ref_audio: Optional[Path] = None
        self.custom_ref_text: Optional[str] = None
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple[str, str], dict] = OrderedDict()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return self._device

    def _load_model(self):
        if self._model is not None:
            return self._model

        import torch
        from f5_tts.api import F5TTS

        if not config.F5_TTS_CKPT.exists() or not config.F5_TTS_VOCAB.exists():
            raise FileNotFoundError(
                f"F5-TTS weights missing at {config.F5_TTS_DIR}. "
                "Download Misha24-10/F5-TTS_RUSSIAN first."
            )

        target_device = "mps" if torch.backends.mps.is_available() else "cpu"
        try:
            self._model = F5TTS(
                model="F5TTS_v1_Base",
                ckpt_file=str(config.F5_TTS_CKPT),
                vocab_file=str(config.F5_TTS_VOCAB),
                device=target_device,
            )
            self._device = target_device
        except Exception:
            self._model = F5TTS(
                model="F5TTS_v1_Base",
                ckpt_file=str(config.F5_TTS_CKPT),
                vocab_file=str(config.F5_TTS_VOCAB),
                device="cpu",
            )
            self._device = "cpu"
        return self._model

    def set_custom_reference(self, audio_path: Path, ref_text: str) -> None:
        self.custom_ref_audio = Path(audio_path)
        self.custom_ref_text = ref_text.strip()

    def get_reference(self) -> tuple[Path, str]:
        if self.custom_ref_audio and self.custom_ref_audio.exists() and self.custom_ref_text:
            return self.custom_ref_audio, self.custom_ref_text
        ref_text = config.DEFAULT_REF_TEXT_PATH.read_text(encoding="utf-8").strip()
        return config.DEFAULT_REF_AUDIO, ref_text

    def synthesize(
        self,
        text: str,
        ref_audio_path: Optional[Path] = None,
        ref_text: Optional[str] = None,
    ) -> dict:
        import soundfile as sf

        t0 = time.perf_counter()
        spoken = clean_text_for_tts(text)
        default_audio, default_text = self.get_reference()
        use_ref_audio = Path(ref_audio_path) if ref_audio_path else default_audio
        use_ref_text = ref_text or default_text

        cache_key = (spoken, str(use_ref_audio))
        cached = self._cache.get(cache_key)
        if cached and Path(cached["audio_path"]).exists():
            self._cache.move_to_end(cache_key)
            return {**cached, "latency_ms": 0, "cached": True}

        out_name = f"tts_{uuid.uuid4().hex}.wav"
        out_path = config.AUDIO_OUTPUT_DIR / out_name
        nfe_step = int(getattr(config, "F5_TTS_NFE_STEP", 16))

        model = self._load_model()
        try:
            model.infer(
                ref_file=str(use_ref_audio),
                ref_text=use_ref_text,
                gen_text=spoken,
                file_wave=str(out_path),
                nfe_step=nfe_step,
                speed=1.0,
            )
        except Exception:
            if self._device != "cpu":
                self._model = None
                from f5_tts.api import F5TTS

                self._model = F5TTS(
                    model="F5TTS_v1_Base",
                    ckpt_file=str(config.F5_TTS_CKPT),
                    vocab_file=str(config.F5_TTS_VOCAB),
                    device="cpu",
                )
                self._device = "cpu"
                self._model.infer(
                    ref_file=str(use_ref_audio),
                    ref_text=use_ref_text,
                    gen_text=spoken,
                    file_wave=str(out_path),
                    nfe_step=nfe_step,
                    speed=1.0,
                )
            else:
                raise

        info = sf.info(str(out_path))
        latency_ms = int((time.perf_counter() - t0) * 1000)
        result = {
            "audio_path": str(out_path),
            "audio_url": f"/outputs/audio/{out_name}",
            "spoken_text": spoken,
            "duration_sec": round(float(info.duration), 2),
            "sample_rate": int(info.samplerate),
            "latency_ms": latency_ms,
            "device": self._device,
            "cached": False,
        }
        self._cache[cache_key] = dict(result)
        self._cache.move_to_end(cache_key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return result
