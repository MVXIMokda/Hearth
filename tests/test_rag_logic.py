"""Offline unit tests for RAG hybrid retrieval and deterministic math calculator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.rag_service import RAGService


class _DummyStore:
    """In-memory vector store stub for deterministic reranking tests."""

    def __init__(self, rows: list[dict]):
        self._rows = rows

    def search(self, query_embedding, top_k: int = 4, source_filter=None):
        rows = self._rows
        if source_filter:
            rows = [r for r in rows if r["source"] == source_filter]
        return rows[:top_k]


def test_epley_1rm_calculator_bench_press():
    res = RAGService._compute_fitness_math_context(
        "я жму 100 кг на 7 повторений, какой разовый максимум"
    )
    assert res is not None
    assert "123.3 кг" in res["context"]
    assert "100 × (1 + 7 / 30)" in res["context"]
    assert res["source_title"] == "06_diary_metrics_and_1rm"


def test_epley_1rm_calculator_squat_without_kg_label():
    res = RAGService._compute_fitness_math_context("приседаю 120 на 5 раз, какой 1ПМ")
    assert res is not None
    assert "140.0 кг" in res["context"]


def test_epley_1rm_calculator_skips_conceptual_question():
    res = RAGService._compute_fitness_math_context("Как рассчитать 1ПМ по формуле Эпли?")
    assert res is None


def test_tonnage_calculator():
    res = RAGService._compute_fitness_math_context(
        "посчитай тоннаж: 4 подхода по 8 повторений 80 кг"
    )
    assert res is not None
    assert "2560.0 кг" in res["context"]
    assert "32" in res["context"]


def test_calculator_ignores_unrelated_question():
    res = RAGService._compute_fitness_math_context(
        "Кто выиграл чемпионат мира по кёрлингу в 1987 году?"
    )
    assert res is None


def test_hybrid_retrieve_prefers_formula_kb_over_diary_for_general_1rm_question():
    store = _DummyStore(
        [
            {
                "title": "Дневник #10 (2026-12-09)",
                "source": "diary",
                "content": "Жим лёжа 4x8 80 кг, подтягивания 3x10.",
                "score": 0.56,
            },
            {
                "title": "06_diary_metrics_and_1rm",
                "source": "kb",
                "content": "Оценка одноповторного максимума 1ПМ по формуле Эпли: 1ПМ = W * (1 + R / 30).",
                "score": 0.52,
            },
        ]
    )
    rag = RAGService(store=store)
    rag.embed = lambda _q: [0.0] * 768

    hits = rag.retrieve("я жму 100 кг на 7 повторений, какой разовый максимум", top_k=2)
    assert len(hits) == 2
    assert hits[0]["title"] == "06_diary_metrics_and_1rm"


def test_hybrid_mode_answers_general_query_without_refusing():
    rag = RAGService(store=_DummyStore([]))
    rag.retrieve = lambda *args, **kwargs: []
    captured = {}

    def _fake_chat(messages, temperature=0.2):
        captured["messages"] = messages
        captured["temperature"] = temperature
        return "Список изменяем, а кортеж — нет."

    rag._chat = _fake_chat
    res = rag.ask("Чем отличается list от tuple в Python?", strict_rag=False)
    assert res["grounded"] is False
    assert res["mode_used"] == "general"
    assert res["sources"] == []
    assert "Список" in res["answer"]
    assert captured["temperature"] == 0.4
    assert captured["messages"][-1]["content"] == "Чем отличается list от tuple в Python?"


def test_strict_rag_refuses_out_of_domain_without_calling_chat():
    rag = RAGService(store=_DummyStore([]))
    rag.retrieve = lambda *args, **kwargs: []
    called = False

    def _fail_chat(*args, **kwargs):
        nonlocal called
        called = True
        return "should not be called"

    rag._chat = _fail_chat
    res = rag.ask("Кто выиграл чемпионат мира по кёрлингу в 1987 году?", strict_rag=True)
    assert called is False
    assert res["grounded"] is False
    assert res["mode_used"] == "strict_rag"
    assert res["sources"] == []
    assert "базе знаний нет" in res["answer"].lower()


def test_hybrid_mode_grounds_in_math_context():
    rag = RAGService(store=_DummyStore([]))
    rag.retrieve = lambda *args, **kwargs: []
    captured = {}

    def _fake_chat(messages, temperature=0.2):
        captured["messages"] = messages
        captured["temperature"] = temperature
        return "По формуле Эпли ваш 1ПМ составляет 123.3 кг."

    rag._chat = _fake_chat
    res = rag.ask("я жму 100 кг на 7 повторений, какой разовый максимум", strict_rag=False)
    assert res["grounded"] is True
    assert res["mode_used"] == "hybrid_rag"
    assert captured["temperature"] == 0.2
    assert any(s["title"] == "06_diary_metrics_and_1rm" for s in res["sources"])
    assert "123.3 кг" in captured["messages"][-1]["content"]


def test_resolve_chat_model_prefers_larger_installed_model():
    picked = RAGService._pick_best_chat_model(
        ["nomic-embed-text:latest", "qwen2.5:3b", "qwen2.5:7b"],
        configured="auto",
    )
    assert picked == "qwen2.5:7b"

    picked_only_small = RAGService._pick_best_chat_model(
        ["nomic-embed-text:latest", "qwen2.5:3b"],
        configured="auto",
    )
    assert picked_only_small == "qwen2.5:3b"

    picked_explicit = RAGService._pick_best_chat_model(
        ["qwen2.5:3b", "qwen2.5:7b"],
        configured="qwen2.5:3b",
    )
    assert picked_explicit == "qwen2.5:3b"


def test_clean_latex_strips_delimiters_and_macros():
    raw = (
        r"Формула: \[ \text{Тоннаж} = 80 \, \text{кг} \times 4 \times 8 = 2560 \] "
        r"при весе \( W = 100 \) кг и дроби \( \frac{R}{30} \)."
    )
    cleaned = RAGService._clean_latex(raw)
    assert r"\[" not in cleaned
    assert r"\(" not in cleaned
    assert r"\text" not in cleaned
    assert r"\times" not in cleaned
    assert "Тоннаж = 80 кг × 4 × 8 = 2560" in cleaned
    assert "W = 100" in cleaned
    assert "(R / 30)" in cleaned


def test_is_personal_diary_query_detects_body_weight():
    assert RAGService.is_personal_diary_query("нет, какой мой вес, вес моего тела") is True
    assert RAGService.is_personal_diary_query("Сколько я вешу по дневнику?") is True
    assert RAGService.is_personal_diary_query("Напиши бинарный поиск на Python") is False


def test_epley_1rm_calculator_matches_spoken_kilograms():
    r1 = RAGService._compute_fitness_math_context(
        "Я жму 100 килограмм на 10 повторений какой мой разовой максимум."
    )
    assert r1 is not None
    assert "133.3 кг" in r1["context"]

    r2 = RAGService._compute_fitness_math_context("110 килограммов на 10 раз, какой 1ПМ?")
    assert r2 is not None
    assert "146.7 кг" in r2["context"]

    r3 = RAGService._compute_fitness_math_context("4 подхода по 8 повторений 80 килограмм, какой тоннаж?")
    assert r3 is not None
    assert "2560.0 кг" in r3["context"]


def test_math_context_filters_conflicting_profile_and_diary_chunks():
    rag = RAGService(store=_DummyStore([]))
    rag.retrieve = lambda *args, **kwargs: [
        {"title": "07_athlete_profile_and_plan", "source": "kb", "score": 0.90, "content": "Текущий 1ПМ 120 кг."},
        {"title": "Дневник #5 (2026-12-22)", "source": "diary", "score": 0.85, "content": "Жим 100×7."},
        {"title": "06_diary_metrics_and_1rm", "source": "kb", "score": 0.80, "content": "Формула Эпли."},
    ]
    captured = {}

    def _fake_chat(messages, temperature=0.2):
        captured["prompt"] = messages[-1]["content"]
        return "Расчётный 1ПМ: 133.3 кг."

    rag._chat = _fake_chat
    res = rag.ask("Я жму 100 килограмм на 10 повторений какой мой разовой максимум.", strict_rag=False)
    assert res["grounded"] is True
    assert "133.3 кг" in captured["prompt"]
    assert "07_athlete_profile_and_plan" not in captured["prompt"]
    assert "Дневник #5" not in captured["prompt"]
    assert "06_diary_metrics_and_1rm" in captured["prompt"]
