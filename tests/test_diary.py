"""Tests for Tab 5: Coursework - Intelligent Workout Diary."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)


def test_diary_log_and_analytics():
    before = client.get("/api/diary/stats").json()["total_workouts"]
    # Log a new workout
    resp = client.post(
        "/api/diary/log/text",
        json={
            "text": "Жим штанги лёжа 4 подхода по 6 повторений 85 кг, тяга в наклоне 3 по 10 на 60 кг, RPE 8",
            "speak_feedback": False,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    w = data["workout"]
    try:
        assert w["total_tonnage"] > 0
        assert len(w["exercises"]) >= 1
        assert w["exercises"][0]["estimated_1rm"] > w["exercises"][0]["weight_kg"]
        assert len(w["ai_feedback"]) > 10

        # Verify stats endpoint updates
        stats = client.get("/api/diary/stats").json()
        assert stats["total_workouts"] == before + 1
        assert stats["total_tonnage"] > 0

        # Ask RAG about user's workouts
        ask_resp = client.post(
            "/api/diary/ask",
            json={"question": "Какой у меня сейчас рабочий вес и 1ПМ в жиме лёжа?"},
        )
        assert ask_resp.status_code == 200
        ans = ask_resp.json()["answer"]
        assert len(ans) > 15
    finally:
        # Cleanup test entry
        del_resp = client.delete(f"/api/diary/workouts/{w['id']}")
        assert del_resp.status_code == 200
