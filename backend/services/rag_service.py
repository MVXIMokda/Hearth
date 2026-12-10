"""Unified RAG Service (single shared model across all 5 tabs)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

import requests

from backend import config
from backend.db.vector_store import VectorStore

# Ordered muscle-group inference rules (specific multi-word patterns BEFORE generic words)
_ORDERED_MUSCLE_RULES: list[tuple[tuple[str, ...], str]] = [
    (
        (
            "жим ногами",
            "бицепс бедр",
            "ягодичн",
            "мостик",
            "присед",
            "выпад",
            "румынск",
            "икр",
            "квадрицепс",
        ),
        "Ноги",
    ),
    (
        (
            "жим гантелей сидя",
            "жим сидя",
            "жим стоя",
            "армейск",
            "мах",
            "дельт",
            "отведени",
            "тяга к подбородк",
        ),
        "Плечи",
    ),
    (
        (
            "жим лёжа",
            "жим лежа",
            "жим на наклон",
            "жим свенда",
            "свенд",
            "бабочк",
            "пек-дек",
            "пек дек",
            "сведени",
            "разводк",
            "груд",
            "брусь",
            "отжимани",
            "жим штанги",
        ),
        "Грудь",
    ),
    (
        (
            "тяга верхнего блока",
            "тяга горизонтального блока",
            "тяга нижнего блока",
            "тяга блока",
            "тяга штанги",
            "тяга гантели",
            "тяга в наклоне",
            "подтягиван",
            "становая",
            "гиперэкстенз",
            "широчайш",
            "спин",
            "пулловер",
            "тяга",
        ),
        "Спина",
    ),
    (
        (
            "трицепс",
            "бицепс",
            "канат",
            "французск",
            "молотк",
            "предплеч",
        ),
        "Руки",
    ),
    (
        (
            "планк",
            "пресс",
            "скручиван",
            "подъём ног",
            "подъем ног",
            "ролик",
        ),
        "Кор",
    ),
]


def infer_muscle_group(exercise_name: str) -> Optional[str]:
    """Deterministically infer the canonical Russian muscle group from an exercise name."""
    if not exercise_name:
        return None
    low = exercise_name.lower().replace("ё", "е")

    # Disambiguate "разгибание" / "сгибание" between legs and arms first
    if "разгибани" in low or "сгибани" in low:
        if any(tok in low for tok in ("ног", "бедр", "голен")):
            return "Ноги"
        if any(tok in low for tok in ("рук", "штанги", "гантел", "наклон", "трицепс", "бицепс", "канат", "блок")):
            return "Руки"
        if "разгибани" in low and "тренажер" in low:
            return "Ноги"

    for keywords, group in _ORDERED_MUSCLE_RULES:
        for kw in keywords:
            if kw.replace("ё", "е") in low:
                return group

    if "жим" in low:
        return "Грудь"
    return None


# Heuristic keyword -> muscle group mapping (kept for backwards compatibility)
_MUSCLE_HINTS = {
    "жим": "Грудь",
    "свенд": "Грудь",
    "бабочк": "Грудь",
    "разводк": "Грудь",
    "брусь": "Грудь",
    "присед": "Ноги",
    "выпад": "Ноги",
    "румынск": "Ноги",
    "мостик": "Ноги",
    "икр": "Ноги",
    "разгибан": "Ноги",
    "сгибан": "Ноги",
    "становая": "Спина",
    "подтягиван": "Спина",
    "тяга": "Спина",
    "армейск": "Плечи",
    "мах": "Плечи",
    "дельт": "Плечи",
    "бицепс": "Руки",
    "трицепс": "Руки",
    "канат": "Руки",
    "француз": "Руки",
    "планк": "Кор",
    "пресс": "Кор",
}

_QUERY_SYNONYM_GROUPS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (
        ("разов", "максим", "1пм", "1rm", "1рм", "эпли", "на раз"),
        ("1пм", "эпли", "одноповторн", "максимум", "формул"),
    ),
    (
        ("тоннаж", "кпш", "объём", "объем"),
        ("тоннаж", "кпш", "подход", "повторен", "интенсивност"),
    ),
    (
        ("rpe", "рпе", "rir", "рир", "разгруз", "делоад", "deload", "периодизац"),
        ("rpe", "rir", "deload", "разгрузочн", "перегрузк"),
    ),
    (
        ("белок", "белк", "протеин", "питан", "сон", "спат", "восстанов", "перетрен", "вода", "гидрат"),
        ("восстановлен", "питан", "белк", "сон", "перетренирован"),
    ),
    (
        ("разминк", "травм", "боль", "болит", "сустав", "заминк"),
        ("разминк", "травм", "мобилизац", "заминк"),
    ),
    (
        ("жим", "присед", "станов", "подтягив", "армейск", "техник"),
        ("техник", "жим", "приседан", "станов", "подтягиван"),
    ),
]

_DIARY_INTENT_MARKERS = (
    "дневник",
    "мои тренировк",
    "моя тренировк",
    "моих трениров",
    "истори",
    "последн",
    "статистик",
    "динамик",
    "сколько я тренир",
    "мой прогресс",
    "мой вес",
    "вес тела",
    "веса тела",
    "вес моего тела",
    "сколько я вешу",
    "моя масса",
    "моей массы",
)

_RU_STOPWORDS = frozenset(
    {
        "как",
        "что",
        "кто",
        "где",
        "когда",
        "зачем",
        "почему",
        "какой",
        "какая",
        "какие",
        "какое",
        "каких",
        "сколько",
        "нужно",
        "надо",
        "можно",
        "после",
        "перед",
        "если",
        "или",
        "для",
        "при",
        "это",
        "этом",
        "этой",
        "этот",
        "есть",
        "быть",
        "будет",
        "все",
        "всё",
        "его",
        "она",
        "они",
        "мне",
        "меня",
        "мой",
        "моя",
        "мои",
        "мой",
        "про",
        "без",
        "под",
        "над",
        "так",
        "еще",
        "ещё",
        "уже",
        "тоже",
        "очень",
        "только",
        "свой",
        "свои",
        "простыми",
        "словами",
        "напиши",
        "объясни",
        "расскажи",
        "покажи",
        "сделай",
        "помоги",
    }
)


class RAGService:
    """Shared Universal LLM + Hybrid RAG service backed by Ollama (auto-selects best installed chat model)."""

    def __init__(self, store: Optional[VectorStore] = None):
        self.store = store or VectorStore()
        self.ollama_url = config.OLLAMA_URL
        self.embed_model = config.EMBED_MODEL
        self.chat_model = self._resolve_chat_model()

    def _list_ollama_models(self, timeout: float = 2.5) -> list[str]:
        resp = requests.get(f"{self.ollama_url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]

    @staticmethod
    def _pick_best_chat_model(installed: list[str], configured: str) -> str:
        """Select configured model if present, else pick the strongest installed chat model."""
        if not installed:
            return "qwen2.5:3b" if configured == "auto" else configured

        def _matches(candidate: str, model_name: str) -> bool:
            return model_name == candidate or model_name == f"{candidate}:latest"

        if configured and configured != "auto":
            for m in installed:
                if _matches(configured, m):
                    return m

        priority = getattr(
            config,
            "CHAT_MODEL_PRIORITY",
            ("qwen2.5:14b", "qwen2.5:7b", "gemma3:12b", "llama3.1:8b", "qwen2.5:3b"),
        )
        for preferred in priority:
            for m in installed:
                if _matches(preferred, m):
                    return m

        for m in installed:
            low = m.lower()
            if "embed" not in low and "bge" not in low and "nomic" not in low:
                return m
        return installed[0]

    def _resolve_chat_model(self) -> str:
        configured = getattr(config, "CHAT_MODEL", "auto")
        try:
            installed = self._list_ollama_models(timeout=2.0)
            return self._pick_best_chat_model(installed, configured)
        except Exception:
            return "qwen2.5:3b" if configured == "auto" else configured

    def health(self) -> dict:
        try:
            models = self._list_ollama_models(timeout=3.0)
            self.chat_model = self._pick_best_chat_model(models, getattr(config, "CHAT_MODEL", "auto"))
            return {
                "ollama_ok": True,
                "models": models,
                "embed_model": self.embed_model,
                "chat_model": self.chat_model,
                "chunks": self.store.count_chunks(),
                "documents": len(self.store.list_documents()),
            }
        except Exception as exc:
            return {
                "ollama_ok": False,
                "error": str(exc),
                "embed_model": self.embed_model,
                "chat_model": self.chat_model,
                "chunks": self.store.count_chunks(),
                "documents": len(self.store.list_documents()),
            }

    def unload_llm(self) -> None:
        """Unload Ollama LLM from unified memory before heavy diffusion tasks."""
        try:
            requests.post(
                f"{self.ollama_url}/api/generate",
                json={"model": self.chat_model, "keep_alive": 0},
                timeout=5,
            )
        except Exception:
            pass

    def embed(self, text: str) -> list[float]:
        resp = requests.post(
            f"{self.ollama_url}/api/embed",
            json={"model": self.embed_model, "input": text, "keep_alive": config.OLLAMA_KEEP_ALIVE},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["embeddings"][0]

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
        words = text.replace("\r\n", "\n").split()
        if not words:
            return []
        step = max(1, chunk_size - overlap)
        chunks: list[str] = []
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + chunk_size]).strip()
            if piece:
                chunks.append(piece)
            if start + chunk_size >= len(words):
                break
        return chunks

    def index_text(self, title: str, content: str, source: str = "kb") -> int:
        chunks = self.chunk_text(content)
        if not chunks:
            return 0
        embeddings = [self.embed(chunk) for chunk in chunks]
        return self.store.upsert_document(title=title, chunks=chunks, embeddings=embeddings, source=source)

    def index_file(self, path: Path, title: Optional[str] = None, source: str = "kb") -> int:
        content = Path(path).read_text(encoding="utf-8")
        return self.index_text(title=title or Path(path).stem, content=content, source=source)

    @staticmethod
    def _extract_query_stems(text: str) -> set[str]:
        """Extract normalized keyword stems and Russian fitness synonyms (minus stopwords)."""
        low = text.lower()
        tokens = re.findall(r"[а-яёa-z0-9]{3,}", low)
        stems = {tok[:6] for tok in tokens if tok not in _RU_STOPWORDS}
        for triggers, expanded in _QUERY_SYNONYM_GROUPS:
            if any(tr in low for tr in triggers):
                stems.update(expanded)
        return stems

    @staticmethod
    def _lexical_score(query_stems: set[str], title: str, content: str) -> float:
        """Compute normalized overlap of query stems and synonyms in chunk text."""
        if not query_stems:
            return 0.0
        haystack = f"{title} {content}".lower()
        matched = sum(1 for stem in query_stems if stem in haystack)
        return min(1.0, matched / max(1, len(query_stems)))

    @staticmethod
    def _compute_fitness_math_context(question: str) -> Optional[dict]:
        """Compute exact Epley 1RM or tonnage from numeric parameters in the question."""
        low = question.lower()

        one_rm_markers = ("1пм", "1rm", "1рм", "разов", "одноповторн", "максимум", "на раз", "эпли")
        kg_pat = r"(?:кг\.?|килограмм[а-я]*)"
        if any(m in low for m in one_rm_markers):
            w_val: Optional[float] = None
            r_val: Optional[int] = None

            m_wr = re.search(
                rf"(?P<w>\d+(?:[.,]\d+)?)\s*(?:{kg_pat})?\s*(?:на|по|x|х|\*|×)\s*(?P<r>\d+)(?!\s*(?:пм|rm|рм))(?:\s*(?:повтор[а-я]*|раз[а-я]*))?",
                low,
            )
            has_lifting_cue = any(
                cue in low
                for cue in ("кг", "килограм", "повтор", "раз", "жму", "жмёт", "присед", "тян", "подним", "беру", "делаю")
            )
            if m_wr and has_lifting_cue:
                w_val = float(m_wr.group("w").replace(",", "."))
                r_val = int(m_wr.group("r"))
            else:
                m_rw = re.search(
                    rf"(?P<r>\d+)\s*(?:повтор[а-я]*|раз[а-я]*)\s*(?:с\s*весом|по|на|весом|с)?\s*(?P<w>\d+(?:[.,]\d+)?)\s*{kg_pat}",
                    low,
                )
                if m_rw:
                    w_val = float(m_rw.group("w").replace(",", "."))
                    r_val = int(m_rw.group("r"))

            if w_val is not None and r_val is not None and 10.0 <= w_val <= 500.0 and 1 <= r_val <= 30:
                w_str = f"{w_val:g}"
                one_rm = round(w_val, 1) if r_val == 1 else round(w_val * (1.0 + r_val / 30.0), 1)
                ctx = (
                    "Точный расчёт по формуле Эпли (из документа 06_diary_metrics_and_1rm):\n"
                    f"- Данные из вопроса пользователя: рабочий вес W = {w_str} кг, повторения R = {r_val}.\n"
                    "- Формула Эпли: 1ПМ = W × (1 + R / 30).\n"
                    f"- Подстановка: {w_str} × (1 + {r_val} / 30) = {one_rm} кг.\n"
                    f"- Точный расчётный разовый максимум (1ПМ): {one_rm} кг.\n"
                    "- Примечание: формула Эпли наиболее точна при R от 2 до 12 (при R = 1, 1ПМ = W)."
                )
                return {"context": ctx, "source_title": "06_diary_metrics_and_1rm"}

        if any(m in low for m in ("тоннаж", "кпш")):
            m_ton = re.search(
                rf"(?P<s>\d+)\s*(?:подход[а-я]*\s*(?:по)?|по|x|х|\*|×)\s*(?P<r>\d+)\s*(?:повтор[а-я]*)?(?:[^\d]{{0,20}}?)(?P<w>\d+(?:[.,]\d+)?)\s*{kg_pat}",
                low,
            )
            if m_ton:
                sets = int(m_ton.group("s"))
                reps = int(m_ton.group("r"))
                weight = float(m_ton.group("w").replace(",", "."))
                if 1 <= sets <= 30 and 1 <= reps <= 100 and 1.0 <= weight <= 500.0:
                    w_str = f"{weight:g}"
                    kpsh = sets * reps
                    tonnage = round(kpsh * weight, 1)
                    ctx = (
                        "Точный расчёт тренировочного объёма (из документа 06_diary_metrics_and_1rm):\n"
                        f"- Данные из вопроса пользователя: {sets} подх. × {reps} повт. × {w_str} кг.\n"
                        f"- КПШ (количество подъёмов штанги): {sets} × {reps} = {kpsh}.\n"
                        f"- Тоннаж: {sets} × {reps} × {w_str} = {tonnage} кг."
                    )
                    return {"context": ctx, "source_title": "06_diary_metrics_and_1rm"}

        return None

    def retrieve(
        self,
        question: str,
        top_k: int = 4,
        min_score: Optional[float] = None,
        source_filter: Optional[str] = None,
        strict: bool = False,
    ) -> list[dict]:
        """Hybrid vector + Russian lexical/synonym retrieval with empirical domain gating.

        `nomic-embed-text` produces compressed cosine scores (0.66-0.77) even for
        unrelated Russian questions (lexical overlap = 0.0). We gate the query by
        requiring real lexical/synonym evidence in the KB (or multilingual embedding
        high confidence) so general coding/ML/study questions stay clean.
        """
        q_emb = self.embed(question)
        candidate_k = max(top_k * 4, 24)
        hits = self.store.search(q_emb, top_k=candidate_k, source_filter=source_filter)
        if not hits:
            return []

        query_stems = self._extract_query_stems(question)
        wants_diary = any(marker in question.lower() for marker in _DIARY_INTENT_MARKERS)
        is_multilingual = "bge" in self.embed_model.lower() or "e5" in self.embed_model.lower()
        cos_floor = min_score if min_score is not None else (0.52 if is_multilingual else 0.45)

        scored_candidates: list[tuple[dict, float, float]] = []
        max_lex = 0.0
        for h in hits:
            cos = float(h["score"])
            lex = self._lexical_score(query_stems, h["title"], h["content"])
            if lex > max_lex:
                max_lex = lex
            scored_candidates.append((h, cos, lex))

        # Domain gate: reject completely unrelated general queries when using nomic-embed-text
        if not is_multilingual and max_lex < (0.30 if strict else 0.25):
            return []

        kept: list[dict] = []
        for h, cos, lex in scored_candidates:
            if is_multilingual:
                keep = cos >= cos_floor or (lex >= 0.25 and cos >= 0.40)
            else:
                keep = (cos >= cos_floor and (lex >= 0.25 or max_lex >= 0.50)) or (
                    lex >= 0.35 and cos >= 0.20
                )
            if not keep:
                continue
            kb_bonus = 0.04 if (not wants_diary and h.get("source") == "kb") else 0.0
            blended = min(0.999, 0.70 * cos + 0.30 * lex + kb_bonus)
            item = dict(h)
            item["cosine_score"] = round(cos, 4)
            item["lexical_score"] = round(lex, 4)
            item["score"] = round(blended, 4)
            kept.append(item)

        kept.sort(key=lambda item: item["score"], reverse=True)
        return kept[:top_k]

    @staticmethod
    def is_personal_diary_query(question: str) -> bool:
        """Return True when the question refers to the user's diary, history, or body weight."""
        low = question.lower()
        return any(marker in low for marker in _DIARY_INTENT_MARKERS)

    @staticmethod
    def _clean_latex(text: str) -> str:
        """Convert raw LaTeX delimiters/macros produced by small LLMs into clean Unicode text."""
        if not text:
            return text

        def _unwrap_math(inner: str) -> str:
            s = inner
            for _ in range(3):
                s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", s)
                s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1 / \2)", s)
            s = s.replace(r"\times", "×").replace(r"\cdot", "·").replace(r"\div", "÷")
            s = s.replace(r"\approx", "≈").replace(r"\leq", "≤").replace(r"\le", "≤")
            s = s.replace(r"\geq", "≥").replace(r"\ge", "≥").replace(r"\pm", "±")
            s = re.sub(r"\\[,;:!]", " ", s)
            s = s.replace(r"\_", "_")
            s = re.sub(r"[ \t]{2,}", " ", s)
            return s.strip()

        out = re.sub(
            r"\\\[([\s\S]*?)\\\]",
            lambda m: "\n" + _unwrap_math(m.group(1)) + "\n",
            text,
        )
        out = re.sub(
            r"\$\$([\s\S]*?)\$\$",
            lambda m: "\n" + _unwrap_math(m.group(1)) + "\n",
            out,
        )
        out = re.sub(
            r"\\\(([\s\S]*?)\\\)",
            lambda m: _unwrap_math(m.group(1)),
            out,
        )
        out = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", out)
        out = out.replace(r"\times", "×").replace(r"\cdot", "·").replace(r"\div", "÷")
        out = out.replace(r"\approx", "≈").replace(r"\pm", "±")
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()

    def _chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
    ) -> str:
        resolved_ctx = num_ctx if num_ctx is not None else (8192 if len(messages) > 10 else 4096)
        options: dict = {
            "temperature": temperature,
            "num_ctx": resolved_ctx,
            "top_p": 0.9,
            "repeat_penalty": 1.08,
        }
        if num_predict is not None:
            options["num_predict"] = int(num_predict)
        payload = {
            "model": self.chat_model,
            "messages": messages,
            "stream": False,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "options": options,
        }
        resp = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=180)
        if resp.status_code == 404:
            # Configured model missing — refresh available models and retry once.
            try:
                installed = self._list_ollama_models(timeout=3.0)
                fallback = self._pick_best_chat_model(installed, "auto")
                if fallback and fallback != self.chat_model:
                    self.chat_model = fallback
                    payload["model"] = fallback
                    resp = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=180)
            except Exception:
                pass
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def ask(
        self,
        question: str,
        history: Optional[list[dict]] = None,
        concise: bool = False,
        extra_context: Optional[str] = None,
        mode: str = "rag",
        source_filter: Optional[str] = None,
        strict_rag: bool = False,
        top_k: int = 4,
        skip_retrieval: bool = False,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        system_prompt_override: Optional[str] = None,
    ) -> dict:
        t0 = time.perf_counter()
        if skip_retrieval:
            hits = []
        else:
            hits = self.retrieve(
                question,
                top_k=top_k,
                source_filter=source_filter,
                strict=strict_rag,
            )
        math_ctx = self._compute_fitness_math_context(question) if mode == "rag" and not skip_retrieval else None
        has_grounding = bool(hits or extra_context or math_ctx)

        if mode == "rag" and strict_rag and not has_grounding:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return {
                "answer": (
                    "В базе знаний нет достаточной информации для точного ответа на этот вопрос. "
                    "Отключите режим «Только БЗ», чтобы получить общий ответ модели, "
                    "или загрузите соответствующий документ в базу знаний."
                ),
                "sources": [],
                "grounded": False,
                "mode_used": "strict_rag",
                "model": self.chat_model,
                "latency_ms": latency_ms,
            }

        context_parts: list[str] = []
        if math_ctx:
            context_parts.append(
                f"### Точный расчёт по формуле из базы знаний ({math_ctx['source_title']})\n{math_ctx['context']}"
            )
        if extra_context and not math_ctx:
            context_parts.append(f"### Оперативный контекст\n{extra_context}")
        for h in hits:
            if math_ctx and (h.get("source") == "diary" or h.get("title") == "07_athlete_profile_and_plan"):
                continue
            context_parts.append(f"### Документ: {h['title']} (сходство {h['score']:.2f})\n{h['content']}")
        context_block = "\n\n".join(context_parts)

        if mode == "vision":
            system_prompt = (
                "Ты интеллектуальный ассистент с компьютерным зрением и базой знаний RAG. "
                "Используй данные детектора объектов YOLO как точный и достоверный факт о том, "
                "что изображено на картинке и сколько там объектов. Если вопрос касается количества "
                "объектов (например, сколько котят/людей), назови точное число из отчёта YOLO. "
                "Если уместно, дополни ответ рекомендациями из базы знаний. Отвечай на русском языке."
            )
            temperature = 0.2
            mode_used = "vision"
            user_content = (
                f"Контекст:\n{context_block or 'Контекст не найден.'}\n\nВопрос пользователя: {question}"
            )
        elif strict_rag:
            system_prompt = (
                "Ты локальный RAG-ассистент в строгом режиме «Только база знаний». "
                "Отвечай строго по переданному контексту. "
                "Если в контексте есть блок «Точный расчёт по формуле из базы знаний», обязательно укажи формулу "
                "и именно точное вычисленное значение из этого блока — не выдумывай приблизительные диапазоны и не пересчитывай в уме. "
                "Не утверждай, что данные взяты «из вашего дневника тренировок», если пользователь сам привёл цифры в вопросе. "
                "Если ответа в контексте нет, честно скажи, что этих данных нет в базе знаний, и не выдумывай факты. "
                "Отвечай грамотно и чётко на русском языке. Не используй LaTeX-разметку вроде \\[ или \\(."
            )
            temperature = 0.15
            mode_used = "strict_rag"
            user_content = f"Контекст:\n{context_block}\n\nВопрос пользователя: {question}"
        elif has_grounding:
            system_prompt = (
                "Ты умный универсальный ИИ-ассистент с подключённой локальной базой знаний (RAG). "
                "К вопросу найдены релевантные материалы в базе знаний / дневнике — опирайся прежде всего на них. "
                "Если в контексте есть блок «Точный расчёт по формуле из базы знаний», обязательно укажи формулу "
                "и именно точное вычисленное значение из этого блока — не выдумывай приблизительные диапазоны и не пересчитывай в уме. "
                "Не утверждай, что данные взяты «из вашего дневника тренировок», если пользователь сам привёл цифры в вопросе. "
                "Если нужно для ясности, можешь кратко дополнить ответ своими знаниями, не противореча базе знаний. "
                "Отвечай чётко, по делу и на естественном русском языке. Не используй LaTeX-разметку вроде \\[ или \\(."
            )
            temperature = 0.2
            mode_used = "hybrid_rag"
            user_content = f"Контекст:\n{context_block}\n\nВопрос пользователя: {question}"
        else:
            system_prompt = (
                "Ты умный, точный и полезный универсальный ИИ-ассистент. "
                "Ты свободно помогаешь по любым темам: программирование, алгоритмы, математика, "
                "машинное обучение, учёба, тексты, наука, спорт и повседневные вопросы. "
                "Отвечай на грамотном русском языке, структурированно и без воды. "
                "Когда пишешь код, оформляй его в тройных обратных кавычках с указанием языка (например, ```python). "
                "Не используй LaTeX-разметку вроде \\[ или \\( — пиши формулы обычными символами (×, ÷, √, ^). "
                "Если тебя спрашивают об узкоспециализированном или непроверяемом факте, который ты не знаешь точно, "
                "честно скажи об этом и не выдумывай."
            )
            temperature = 0.4
            mode_used = "general"
            user_content = question

        if system_prompt_override:
            system_prompt = system_prompt_override
            temperature = 0.2
            mode_used = "coach_fast" if skip_retrieval else "hybrid_rag"
            user_content = f"Контекст:\n{context_block}\n\nВопрос пользователя: {question}"
        elif concise:
            system_prompt += (
                " Формулируй ответ кратко и естественно для озвучивания голосом (2–4 предложения), "
                "без markdown-разметки, блоков кода, звёздочек, решёток и длинных списков."
            )

        effective_ctx = num_ctx if num_ctx is not None else (2048 if concise else None)
        effective_predict = num_predict if num_predict is not None else (260 if concise else None)

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if history:
            for item in history[-12:]:
                if item.get("role") in ("user", "assistant") and item.get("content"):
                    messages.append({"role": item["role"], "content": item["content"]})

        messages.append({"role": "user", "content": user_content})

        chat_kwargs: dict = {"temperature": temperature}
        if effective_ctx is not None:
            chat_kwargs["num_ctx"] = effective_ctx
        if effective_predict is not None:
            chat_kwargs["num_predict"] = effective_predict
        answer_text = self._clean_latex(self._chat(messages, **chat_kwargs))
        latency_ms = int((time.perf_counter() - t0) * 1000)

        sources = [
            {
                "title": h["title"],
                "source": h["source"],
                "score": round(h["score"], 3),
                "excerpt": h["content"][:180] + ("..." if len(h["content"]) > 180 else ""),
            }
            for h in hits
        ]
        if math_ctx and not any(s["title"] == math_ctx["source_title"] for s in sources):
            sources.insert(
                0,
                {
                    "title": math_ctx["source_title"],
                    "source": "kb",
                    "score": 1.0,
                    "excerpt": math_ctx["context"][:180],
                },
            )
        return {
            "answer": answer_text,
            "sources": sources,
            "grounded": has_grounding,
            "mode_used": mode_used,
            "model": self.chat_model,
            "latency_ms": latency_ms,
        }

    @staticmethod
    def _fast_parse_workout(raw_text: str) -> Optional[dict]:
        """Fast deterministic Russian workout parser that skips Ollama for standard inputs."""
        if not raw_text or not raw_text.strip():
            return None

        global_rpe: Optional[float] = None
        m_rpe = re.search(r"(?:rpe|рпе|эрпэе)\s*[:=]?\s*(\d+(?:[.,]\d+)?)", raw_text, flags=re.IGNORECASE)
        if m_rpe:
            val = float(m_rpe.group(1).replace(",", "."))
            if 1.0 <= val <= 10.0:
                global_rpe = round(val, 1)

        cleaned = re.sub(r"[,;\s]*(?:rpe|рпе|эрпэе)\s*[:=]?\s*\d+(?:[.,]\d+)?", "", raw_text, flags=re.IGNORECASE)
        # Split on comma, semicolon, newline, or " и " when followed by an exercise with sets/reps digits
        clauses = [
            c.strip(" .:")
            for c in re.split(r"[,;\n]+|\s+и\s+(?=[А-Яа-яA-Za-zЁё][^\d,;\n]{2,40}\d)", cleaned)
            if c.strip(" .:")
        ]
        if not clauses:
            return None

        # Pattern 1: <name> <sets> [подх.] [по|x|х|×|*] <reps> [повт.|раз] [по|на|весом|с весом]? <weight> [кг|килограмм...]
        pat_srw = re.compile(
            r"^(?P<name>[А-Яа-яA-Za-zЁё][А-Яа-яA-Za-zЁё\s\-()]{1,60}?)\s+"
            r"(?P<sets>\d+)\s*(?:подход[а-я]*\s*(?:по)?|по|x|х|×|\*)\s*(?P<reps>\d+)"
            r"(?:\s*(?:повтор[а-я]*|повт\.?|раз[а-я]*))?"
            r"(?:\s*(?:по|на|весом|с\s+весом|×|x|х|\*)?\s*(?P<weight>\d+(?:[.,]\d+)?)\s*(?:кг\.?|килограмм[а-я]*)?)?\s*$",
            flags=re.IGNORECASE,
        )
        # Pattern 2: <name> <weight> [кг|килограмм...] <sets> [x|х|×|*|по] <reps>
        pat_wsr = re.compile(
            r"^(?P<name>[А-Яа-яA-Za-zЁё][А-Яа-яA-Za-zЁё\s\-()]{1,60}?)\s+"
            r"(?P<weight>\d+(?:[.,]\d+)?)\s*(?:кг\.?|килограмм[а-я]*)\s*"
            r"(?:на\s*)?(?P<sets>\d+)\s*(?:подход[а-я]*\s*(?:по)?|по|x|х|×|\*)\s*(?P<reps>\d+)"
            r"(?:\s*(?:повтор[а-я]*|повт\.?|раз[а-я]*))?\s*$",
            flags=re.IGNORECASE,
        )
        # Pattern 3: <name> <weight> [кг] на <reps> [раз|повторений] <sets> подхода/подходов/сета
        pat_wrs = re.compile(
            r"^(?P<name>[А-Яа-яA-Za-zЁё][А-Яа-яA-Za-zЁё\s\-()]{1,60}?)\s+"
            r"(?P<weight>\d+(?:[.,]\d+)?)\s*(?:кг\.?|килограмм[а-я]*)?\s*"
            r"(?:на|по)\s*(?P<reps>\d+)\s*(?:повтор[а-я]*|повт\.?|раз[а-я]*)?\s*"
            r"(?P<sets>\d+)\s*(?:подход[а-я]*|сет[а-я]*)\s*$",
            flags=re.IGNORECASE,
        )

        # Strip optional leading workout-day headers like "Верх тела:" or "Низ тела:"
        header_re = re.compile(r"^(?:верх\s+тела|низ\s+тела|тренировка|сегодня)\s*[:\-–]\s*", flags=re.IGNORECASE)
        numeric_clause_re = re.compile(r"\d+\s*(?:x|х|×|\*|по|подход)", flags=re.IGNORECASE)

        exercises: list[dict] = []
        unmatched_numeric = 0
        for raw_clause in clauses:
            clause = header_re.sub("", raw_clause).strip(" .:")
            if not clause:
                continue
            m = pat_wrs.match(clause) or pat_srw.match(clause) or pat_wsr.match(clause)
            if not m:
                if numeric_clause_re.search(clause):
                    unmatched_numeric += 1
                continue

            name = re.sub(r"\s+", " ", m.group("name")).strip(" -:")
            sets = int(m.group("sets"))
            reps = int(m.group("reps"))
            w_raw = m.group("weight")
            if w_raw is not None:
                weight = float(w_raw.replace(",", "."))
            else:
                low_name = name.lower()
                weight = 86.0 if ("подтягиван" in low_name or "брусь" in low_name or "отжиман" in low_name) else 70.0

            if not (1 <= sets <= 30 and 1 <= reps <= 100 and 0.0 <= weight <= 600.0):
                unmatched_numeric += 1
                continue

            mg = infer_muscle_group(name) or "Общая"
            exercises.append(
                {
                    "name": name,
                    "muscle_group": mg,
                    "sets": sets,
                    "reps": reps,
                    "weight_kg": round(weight, 1),
                    "rpe": global_rpe if global_rpe is not None else 7.5,
                }
            )

        if exercises and unmatched_numeric == 0:
            return {"exercises": exercises, "notes": raw_text[:180]}
        return None

    def parse_workout(self, raw_text: str) -> dict:
        """Extract structured exercises, sets, reps, weight_kg, and RPE from Russian text."""
        fast = self._fast_parse_workout(raw_text)
        if fast is not None:
            return fast

        system_prompt = (
            "Ты парсер записей тренировок. Извлеки из текста список упражнений строго в JSON-формате "
            "без пояснений и markdown-обёрток: "
            '{"exercises":[{"name":"...", "muscle_group":"Грудь|Спина|Ноги|Плечи|Руки|Кор", '
            '"sets":4, "reps":8, "weight_kg":80.0, "rpe":8.0}], "notes":"..."}. '
            "Если вес не указан (например, подтягивания со своим весом), укажи 86.0. "
            "Если RPE не указан, укажи 7.5."
        )
        try:
            raw_json = self._chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": raw_text},
                ],
                temperature=0.0,
                num_ctx=2048,
                num_predict=256,
            )
            match = re.search(r"\{.*\}", raw_json, flags=re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed.get("exercises"), list) and parsed["exercises"]:
                    for ex in parsed["exercises"]:
                        canonical = infer_muscle_group(str(ex.get("name", "")))
                        if canonical:
                            ex["muscle_group"] = canonical
                    return parsed
        except Exception:
            pass

        return self._fallback_parse_workout(raw_text)

    @staticmethod
    def _fallback_parse_workout(raw_text: str) -> dict:
        """Regex fallback when LLM JSON output is unavailable or malformed."""
        clauses = [c.strip() for c in re.split(r"[,;\n]+", raw_text) if c.strip()]
        exercises: list[dict] = []
        pattern = re.compile(
            r"(?P<name>[А-Яа-яA-Za-zЁё\s\-]+?)\s+"
            r"(?P<sets>\d+)\s*(?:подход[а-я]*\s*(?:по)?|по|x|х|×|\*)\s*(?P<reps>\d+)"
            r"(?:[^\d]*(?P<weight>\d+(?:[.,]\d+)?)\s*(?:кг|килограмм[а-я]*))?",
            flags=re.IGNORECASE,
        )
        for clause in clauses:
            m = pattern.search(clause)
            if not m:
                continue
            name = m.group("name").strip().capitalize()
            sets = int(m.group("sets"))
            reps = int(m.group("reps"))
            weight = float(m.group("weight").replace(",", ".")) if m.group("weight") else 70.0
            mg = infer_muscle_group(name) or "Общая"
            exercises.append(
                {
                    "name": name,
                    "muscle_group": mg,
                    "sets": sets,
                    "reps": reps,
                    "weight_kg": weight,
                    "rpe": 8.0,
                }
            )
        if not exercises:
            exercises.append(
                {
                    "name": "Силовая тренировка",
                    "muscle_group": "Общая",
                    "sets": 3,
                    "reps": 10,
                    "weight_kg": 60.0,
                    "rpe": 7.5,
                }
            )
        return {"exercises": exercises, "notes": raw_text[:180]}
