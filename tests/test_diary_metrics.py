"""Tests for extended DiaryStore migrations and progress KPI metrics."""
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app import app
from backend.db.diary_store import DiaryStore


def test_diary_store_progress_metrics_and_new_fields():
    with tempfile.TemporaryDirectory() as tmp:
        store = DiaryStore(db_path=Path(tmp) / "test_diary.db")
        stats = store.get_stats()
        assert stats["total_workouts"] >= 5
        assert stats["avg_duration_min"] > 0
        assert stats["strength_delta_pct"] > 0
        assert stats["latest_body_weight_kg"] is not None
        assert "body_weight_delta_kg" in stats
        assert "tonnage_delta_pct" in stats

        created = store.add_workout(
            raw_text="Жим лёжа 4x8 85 кг",
            exercises=[{"name": "Жим штанги лёжа", "muscle_group": "Грудь", "sets": 4, "reps": 8, "weight_kg": 85, "rpe": 8.0}],
            duration_min=52,
            body_weight_kg=80.1,
        )
        assert created["duration_min"] == 52
        assert created["body_weight_kg"] == 80.1
        updated = store.get_stats()
        assert updated["latest_body_weight_kg"] == 80.1


def test_api_diary_stats_includes_progress_keys():
    client = TestClient(app)
    res = client.get("/api/diary/stats")
    assert res.status_code == 200
    data = res.json()
    for key in (
        "avg_duration_min",
        "strength_delta_pct",
        "latest_body_weight_kg",
        "body_weight_delta_kg",
        "tonnage_delta_pct",
    ):
        assert key in data, f"Missing key in /api/diary/stats: {key}"


def test_diary_snapshot_includes_body_weight_and_duration():
    from backend.services.diary_service import DiaryService

    with tempfile.TemporaryDirectory() as tmp:
        store = DiaryStore(db_path=Path(tmp) / "test_diary.db")
        service = DiaryService(rag=None, store=store)
        snap = service.build_snapshot()
        assert "Текущий вес тела пользователя:" in snap
        assert "86.0 кг" in snap
        assert "длительность" in snap


def test_infer_muscle_group_accuracy():
    from backend.services.rag_service import infer_muscle_group

    cases = {
        "жим лежа": "Грудь",
        "Жим лёжа": "Грудь",
        "тяга верхнего блока": "Спина",
        "Тяга горизонтального блока": "Спина",
        "бабочка на грудь": "Грудь",
        "жим ногами": "Ноги",
        "жим Свенда": "Грудь",
        "махи на плечи": "Плечи",
        "трицепс с канатом": "Руки",
        "бицепс на наклонной скамье": "Руки",
        "разгибание в тренажере на бедро": "Ноги",
        "сгибание ног сидя": "Ноги",
        "ягодичный мостик": "Ноги",
        "подъем на икры": "Ноги",
    }
    for name, expected in cases.items():
        assert infer_muscle_group(name) == expected, f"{name}: got {infer_muscle_group(name)}, want {expected}"


def test_fast_parse_workout_exact_user_case():
    from backend.services.rag_service import RAGService

    raw = "жим лежа 3х10 100 кг, тяга верхнего блока 3х8 86 кг, бабочка на грудь 3х10 81 кг"
    parsed = RAGService._fast_parse_workout(raw)
    assert parsed is not None
    exs = parsed["exercises"]
    assert len(exs) == 3

    assert exs[0]["name"].lower() == "жим лежа"
    assert exs[0]["muscle_group"] == "Грудь"
    assert (exs[0]["sets"], exs[0]["reps"], exs[0]["weight_kg"]) == (3, 10, 100.0)

    assert exs[1]["name"].lower() == "тяга верхнего блока"
    assert exs[1]["muscle_group"] == "Спина"
    assert (exs[1]["sets"], exs[1]["reps"], exs[1]["weight_kg"]) == (3, 8, 86.0)

    assert exs[2]["name"].lower() == "бабочка на грудь"
    assert exs[2]["muscle_group"] == "Грудь"
    assert (exs[2]["sets"], exs[2]["reps"], exs[2]["weight_kg"]) == (3, 10, 81.0)

    # User's natural spoken order: <weight> [кг] на <reps> [раз] <sets> подхода
    spoken = "жим лежа 100 на 7 3 подхода, тяга верхнего блока 86 кг на 8 раз 3 подхода, бабочка на грудь 81 кг на 10 раз 3 подхода"
    parsed_spoken = RAGService._fast_parse_workout(spoken)
    assert parsed_spoken is not None
    exs2 = parsed_spoken["exercises"]
    assert len(exs2) == 3
    assert (exs2[0]["name"].lower(), exs2[0]["muscle_group"], exs2[0]["sets"], exs2[0]["reps"], exs2[0]["weight_kg"]) == ("жим лежа", "Грудь", 3, 7, 100.0)
    assert (exs2[1]["name"].lower(), exs2[1]["muscle_group"], exs2[1]["sets"], exs2[1]["reps"], exs2[1]["weight_kg"]) == ("тяга верхнего блока", "Спина", 3, 8, 86.0)
    assert (exs2[2]["name"].lower(), exs2[2]["muscle_group"], exs2[2]["sets"], exs2[2]["reps"], exs2[2]["weight_kg"]) == ("бабочка на грудь", "Грудь", 3, 10, 81.0)


def test_double_progression_never_prescribes_1rm_as_working_weight():
    from backend.services.diary_service import DiaryService

    with tempfile.TemporaryDirectory() as tmp:
        store = DiaryStore(db_path=Path(tmp) / "test_diary.db")
        service = DiaryService(rag=None, store=store)
        exercises = [
            {
                "name": "жим лежа",
                "muscle_group": "Грудь",
                "sets": 3,
                "reps": 10,
                "weight_kg": 100.0,
                "rpe": 7.5,
                "estimated_1rm": 133.3,
            },
            {
                "name": "тяга верхнего блока",
                "muscle_group": "Спина",
                "sets": 3,
                "reps": 8,
                "weight_kg": 86.0,
                "rpe": 7.5,
                "estimated_1rm": 108.9,
            },
            {
                "name": "бабочка на грудь",
                "muscle_group": "Грудь",
                "sets": 3,
                "reps": 10,
                "weight_kg": 81.0,
                "rpe": 7.5,
                "estimated_1rm": 108.0,
            },
        ]
        plan = service.build_progression_plan(exercises, previous_workouts=store.list_workouts(limit=5))
        assert len(plan) == 3

        bench, lat, fly = plan
        # Bench: strength compound, 10 > 8 -> +2.5 kg working weight, reset to 5-6 reps
        assert bench["goal"] == "сила"
        assert bench["next_weight_kg"] == 102.5
        assert bench["target_reps"] == "5–6"
        assert "133" not in bench["recommendation"]
        assert "135" not in bench["recommendation"]

        # Lat pulldown: hypertrophy compound, 8 in 8-12 -> hold 86 kg, push to 12
        assert lat["goal"] == "гипертрофия (база)"
        assert lat["next_weight_kg"] == 86.0
        assert "12" in lat["target_reps"]
        assert "108" not in lat["recommendation"]

        # Chest fly: isolation, 10 in 10-15 -> hold 81 kg, push to 15
        assert fly["goal"] == "гипертрофия (изоляция)"
        assert fly["next_weight_kg"] == 81.0
        assert "15" in fly["target_reps"]
        assert "108" not in fly["recommendation"]
