"""Service wrapper for the custom WorkoutDiaryNet PyTorch model."""
from __future__ import annotations

from threading import Lock
from typing import Optional

from backend import config
from backend.ml.workout_nn import ACTION_CLASSES, MUSCLE_CLASSES, WorkoutNNBundle, train_and_save_workout_nn
from scripts.build_dataset import build_workout_dataset


class WorkoutNNService:
    """Thread-safe lazy loader, predictor, and retrainer for WorkoutDiaryNet."""

    def __init__(self):
        self._lock = Lock()
        self._bundle: Optional[WorkoutNNBundle] = None

    def is_trained(self) -> bool:
        return config.WORKOUT_NN_CKPT.exists()

    def ensure_loaded(self) -> WorkoutNNBundle:
        with self._lock:
            if self._bundle is None:
                if not config.WORKOUT_NN_CKPT.exists():
                    if not config.WORKOUT_DATASET_CSV.exists():
                        build_workout_dataset(config.WORKOUT_DATASET_CSV)
                    train_and_save_workout_nn(
                        dataset_csv=config.WORKOUT_DATASET_CSV,
                        ckpt_path=config.WORKOUT_NN_CKPT,
                        metrics_path=config.WORKOUT_NN_METRICS_PATH,
                        diagrams_dir=config.ASSETS_DIR / "diagrams",
                    )
                self._bundle = WorkoutNNBundle.load(config.WORKOUT_NN_CKPT)
            return self._bundle

    def predict(
        self,
        text: str,
        sets: int = 4,
        reps: int = 8,
        weight_kg: float = 80.0,
        rpe: float = 7.5,
        prev_1rm: Optional[float] = None,
        weekly_sets: int = 10,
        sleep_hours: float = 7.5,
    ) -> dict:
        bundle = self.ensure_loaded()
        return bundle.predict(
            text=text,
            sets=sets,
            reps=reps,
            weight_kg=weight_kg,
            rpe=rpe,
            prev_1rm=prev_1rm,
            weekly_sets=weekly_sets,
            sleep_hours=sleep_hours,
        )

    def get_metrics(self) -> dict:
        bundle = self.ensure_loaded()
        return {
            "status": "ok",
            "checkpoint": str(config.WORKOUT_NN_CKPT),
            "dataset_csv": str(config.WORKOUT_DATASET_CSV),
            "muscle_classes": MUSCLE_CLASSES,
            "action_classes": ACTION_CLASSES,
            "metrics": bundle.metrics,
        }

    def retrain_with_diary(self, workouts: list[dict], epochs: int = 40) -> dict:
        """Append logged user diary exercises to the custom dataset and retrain from scratch."""
        if not config.WORKOUT_DATASET_CSV.exists():
            build_workout_dataset(config.WORKOUT_DATASET_CSV)

        extra_rows: list[dict] = []
        for w in workouts:
            raw_text = str(w.get("raw_text", "")).strip()
            for ex in w.get("exercises", []):
                mg = str(ex.get("muscle_group", "")).strip()
                if mg not in MUSCLE_CLASSES:
                    continue
                sets = max(1, int(ex.get("sets", 3) or 3))
                reps = max(1, int(ex.get("reps", 8) or 8))
                weight = float(ex.get("weight_kg", 60.0) or 60.0)
                rpe = float(ex.get("rpe") or w.get("rpe") or 7.5)
                tonnage = float(ex.get("tonnage") or round(sets * reps * weight, 1))
                est_1rm = float(ex.get("estimated_1rm") or round(weight * (1.0 + reps / 30.0), 1))
                low = raw_text.lower()
                has_pain = any(
                    kw in low
                    for kw in (
                        "болит",
                        "тянет",
                        "дискомфорт",
                        "устал",
                        "отказ",
                        "стресс",
                        "настроен",
                        "аппетит",
                        "нестабильн",
                    )
                )
                if has_pain or rpe >= 9.2:
                    action = "Разгрузка (Deload)"
                    next_1rm = round(est_1rm * 0.97, 1)
                elif rpe <= 8.0:
                    action = "Повысить нагрузку"
                    next_1rm = round(est_1rm * 1.025, 1)
                else:
                    action = "Закрепить вес"
                    next_1rm = round(est_1rm * 1.008, 1)

                extra_rows.append(
                    {
                        "text": f"{ex.get('name', '')} {sets}x{reps} {weight:g} кг, RPE {rpe:g}. {raw_text}",
                        "sets": sets,
                        "reps": reps,
                        "weight_kg": weight,
                        "rpe": rpe,
                        "tonnage": tonnage,
                        "estimated_1rm": est_1rm,
                        "prev_1rm": round(est_1rm * 0.98, 1),
                        "delta_1rm": round(est_1rm * 0.02, 1),
                        "weekly_sets": max(6, sets * 3),
                        "sleep_hours": 7.5,
                        "muscle_group": mg,
                        "load_action": action,
                        "next_1rm_kg": next_1rm,
                    }
                )

        metrics = train_and_save_workout_nn(
            dataset_csv=config.WORKOUT_DATASET_CSV,
            ckpt_path=config.WORKOUT_NN_CKPT,
            metrics_path=config.WORKOUT_NN_METRICS_PATH,
            diagrams_dir=config.ASSETS_DIR / "diagrams",
            extra_rows=extra_rows,
            epochs=epochs,
        )
        with self._lock:
            self._bundle = WorkoutNNBundle.load(config.WORKOUT_NN_CKPT)
        return {
            "status": "retrained",
            "extra_diary_samples": len(extra_rows),
            "metrics": metrics,
        }
