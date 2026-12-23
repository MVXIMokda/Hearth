"""Tests for custom workout dataset, PyTorch WorkoutDiaryNet, and Tab 5 NN endpoints."""
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config
from backend.app import app
from backend.ml.workout_nn import ACTION_CLASSES, MUSCLE_CLASSES
from backend.services.workout_nn_service import WorkoutNNService


def test_custom_dataset_exists_and_balanced():
    assert config.WORKOUT_DATASET_CSV.exists()
    df = pd.read_csv(config.WORKOUT_DATASET_CSV, encoding="utf-8")
    assert len(df) >= 2400
    assert set(MUSCLE_CLASSES).issubset(set(df["muscle_group"].unique()))
    assert set(ACTION_CLASSES).issubset(set(df["load_action"].unique()))


def test_trained_checkpoint_metrics():
    assert config.WORKOUT_NN_CKPT.exists()
    svc = WorkoutNNService()
    info = svc.get_metrics()
    m = info["metrics"]
    assert m["muscle_accuracy"] >= 0.95
    assert m["action_accuracy"] >= 0.90
    assert m["next_1rm_mae_kg"] <= 2.5
    assert m["next_1rm_r2"] >= 0.98
    assert "baselines" in m
    for key in ("LogisticRegression", "RandomForest", "Ridge"):
        assert key in m["baselines"]


def test_nn_predictions_russian_exercises_and_load_strategy():
    svc = WorkoutNNService()

    bench = svc.predict(
        text="Жим штанги лёжа 4 подхода по 8 повторений 80 кг, отличный запас",
        sets=4,
        reps=8,
        weight_kg=80.0,
        rpe=7.0,
        sleep_hours=8.0,
        weekly_sets=10,
    )
    assert bench["muscle_group"] == "Грудь"
    assert bench["load_action"] == "Повысить нагрузку"
    assert bench["predicted_next_1rm_kg"] > 90.0

    squat = svc.predict(
        text="Приседания со штангой 4 по 6 100 кг, очень тяжело, тянет плечо и не выспался",
        sets=4,
        reps=6,
        weight_kg=100.0,
        rpe=9.5,
        sleep_hours=5.0,
        weekly_sets=20,
    )
    assert squat["muscle_group"] == "Ноги"
    assert squat["load_action"] == "Разгрузка (Deload)"

    pullups = svc.predict(
        text="Подтягивания на турнике 4 по 10, рабочий режим",
        sets=4,
        reps=10,
        weight_kg=86.0,
        rpe=8.5,
    )
    assert pullups["muscle_group"] == "Спина"

    svends = svc.predict(
        text="Жим Свенда 3 по 12 17.5 кг, отличный запас сил",
        sets=3,
        reps=12,
        weight_kg=17.5,
        rpe=7.0,
        sleep_hours=8.0,
        weekly_sets=12,
    )
    assert svends["muscle_group"] == "Грудь"

    pecdeck = svc.predict(
        text="Бабочка на грудь 3 по 10 81 кг, рабочий режим",
        sets=3,
        reps=10,
        weight_kg=81.0,
        rpe=8.0,
    )
    assert pecdeck["muscle_group"] == "Грудь"

    legpress = svc.predict(
        text="Жим ногами 4 по 10 360 кг, отличный запас сил, аппетит отличный",
        sets=4,
        reps=10,
        weight_kg=360.0,
        rpe=7.5,
        sleep_hours=8.0,
        weekly_sets=12,
    )
    assert legpress["muscle_group"] == "Ноги"
    assert 460.0 <= legpress["predicted_next_1rm_kg"] <= 515.0

    glute = svc.predict(
        text="Ягодичный мостик 3 по 10 130 кг, рабочий режим",
        sets=3,
        reps=10,
        weight_kg=130.0,
        rpe=8.0,
    )
    assert glute["muscle_group"] == "Ноги"

    nfor = svc.predict(
        text="Жим лёжа 4 по 6 100 кг, сильный стресс, плохое настроение, нет аппетита",
        sets=4,
        reps=6,
        weight_kg=100.0,
        rpe=9.0,
        sleep_hours=5.8,
        weekly_sets=20,
    )
    assert nfor["muscle_group"] == "Грудь"
    assert nfor["load_action"] == "Разгрузка (Deload)"


def test_diary_nn_api_endpoints():
    client = TestClient(app)

    r_metrics = client.get("/api/diary/nn/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["metrics"]["total_samples"] >= 1200

    r_pred = client.post(
        "/api/diary/nn/predict",
        json={
            "text": "Становая тяга 3 по 5 120 кг, отличный запас сил, лёгкий темп",
            "sets": 3,
            "reps": 5,
            "weight_kg": 120.0,
            "rpe": 7.0,
            "prev_1rm": 135.0,
            "sleep_hours": 8.0,
        },
    )
    assert r_pred.status_code == 200
    pred = r_pred.json()
    assert pred["muscle_group"] == "Спина"
    assert pred["load_action"] == "Повысить нагрузку"
