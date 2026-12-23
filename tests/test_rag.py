"""Tests for Tab 1: Shared RAG service."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)


def test_rag_in_domain_question():
    resp = client.post(
        "/api/rag/ask",
        json={"question": "Как рассчитать одноповторный максимум 1ПМ по формуле Эпли и зачем нужен тоннаж?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert len(data["sources"]) >= 1
    ans_low = data["answer"].lower()
    assert any(k in ans_low for k in ("эпли", "1пм", "тоннаж", "повторен", "вес"))


def test_rag_general_knowledge_question():
    resp = client.post(
        "/api/rag/ask",
        json={"question": "Объясни разницу между списком и кортежем в Python"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is False
    assert data["mode_used"] == "general"
    assert data["sources"] == []
    ans_low = data["answer"].lower()
    assert "в базе знаний нет" not in ans_low
    assert any(k in ans_low for k in ("список", "кортеж", "list", "tuple", "изменя"))


def test_rag_out_of_domain_honesty():
    resp = client.post(
        "/api/rag/ask",
        json={
            "question": "Кто выиграл чемпионат мира по кёрлингу среди женщин в 1987 году в Чикаго?",
            "strict_rag": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode_used"] == "strict_rag"
    ans_low = data["answer"].lower()
    assert any(
        phrase in ans_low
        for phrase in (
            "нет",
            "отсутств",
            "не найден",
            "не могу найти",
            "не был приведен",
            "не относится",
            "не указан",
            "не содержит",
            "недостаточн",
            "базе знаний",
        )
    ), f"Unexpected answer: {data['answer']}"
