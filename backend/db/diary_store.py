"""SQLite storage for the intelligent workout diary (Tab 5 coursework)."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from backend import config


def compute_epley_1rm(weight_kg: float, reps: int) -> float:
    """Compute estimated 1RM using Epley formula: W * (1 + R / 30)."""
    if weight_kg <= 0 or reps <= 0:
        return 0.0
    if reps == 1:
        return round(float(weight_kg), 1)
    return round(float(weight_kg) * (1.0 + float(reps) / 30.0), 1)


def enrich_exercises(exercises: list[dict]) -> tuple[list[dict], float, int, int]:
    """Normalize exercise fields and compute tonnage, sets, reps, and 1RM."""
    enriched: list[dict] = []
    total_tonnage = 0.0
    total_sets = 0
    total_reps = 0
    for ex in exercises:
        name = str(ex.get("name", "Упражнение")).strip()
        muscle_group = str(ex.get("muscle_group", "Общая")).strip()
        sets = max(1, int(ex.get("sets", 1) or 1))
        reps = max(1, int(ex.get("reps", 1) or 1))
        weight_kg = max(0.0, float(ex.get("weight_kg", 0.0) or 0.0))
        rpe = ex.get("rpe")
        rpe_val = round(float(rpe), 1) if rpe is not None else None
        tonnage = round(sets * reps * weight_kg, 1)
        est_1rm = compute_epley_1rm(weight_kg, reps)
        total_tonnage += tonnage
        total_sets += sets
        total_reps += sets * reps
        enriched.append(
            {
                "name": name,
                "muscle_group": muscle_group,
                "sets": sets,
                "reps": reps,
                "weight_kg": round(weight_kg, 1),
                "rpe": rpe_val,
                "tonnage": tonnage,
                "estimated_1rm": est_1rm,
            }
        )
    return enriched, round(total_tonnage, 1), total_sets, total_reps


class DiaryStore:
    """Persistent workout diary repository with automatic sample seeding."""

    def __init__(self, db_path: Path = config.DIARY_SQLITE_PATH):
        self.db_path = Path(db_path)
        self._init_schema()
        self._seed_if_empty()
        self._backfill_missing_metrics()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workouts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workout_date TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    exercises_json TEXT NOT NULL,
                    total_tonnage REAL NOT NULL DEFAULT 0,
                    total_sets INTEGER NOT NULL DEFAULT 0,
                    total_reps INTEGER NOT NULL DEFAULT 0,
                    rpe REAL,
                    duration_min INTEGER DEFAULT 60,
                    body_weight_kg REAL,
                    notes TEXT DEFAULT '',
                    ai_feedback TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(workouts)").fetchall()}
            if "duration_min" not in cols:
                conn.execute("ALTER TABLE workouts ADD COLUMN duration_min INTEGER DEFAULT 60")
            if "body_weight_kg" not in cols:
                conn.execute("ALTER TABLE workouts ADD COLUMN body_weight_kg REAL")
            conn.commit()

    def _backfill_missing_metrics(self) -> None:
        durations = [140, 90, 138, 92, 142]
        body_weights = [86.4, 86.2, 86.1, 86.0, 86.0]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, duration_min, body_weight_kg FROM workouts ORDER BY workout_date ASC, id ASC"
            ).fetchall()
            changed = False
            for idx, row in enumerate(rows):
                new_dur = row["duration_min"]
                new_bw = row["body_weight_kg"]
                if new_dur is None:
                    new_dur = durations[idx % len(durations)]
                    changed = True
                if new_bw is None:
                    new_bw = body_weights[idx % len(body_weights)]
                    changed = True
                if new_dur != row["duration_min"] or new_bw != row["body_weight_kg"]:
                    conn.execute(
                        "UPDATE workouts SET duration_min = ?, body_weight_kg = ? WHERE id = ?",
                        (int(new_dur), float(new_bw), row["id"]),
                    )
            if changed:
                conn.commit()

    def _seed_if_empty(self) -> None:
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) AS cnt FROM workouts").fetchone()["cnt"]
            if cnt > 0:
                return

        today = date.today()
        seeds = [
            {
                "workout_date": (today - timedelta(days=10)).isoformat(),
                "raw_text": (
                    "Верх тела: жим лёжа 4×6 97.5 кг, жим Свенда 3×12 15 кг, "
                    "тяга верхнего блока 4×10 90 кг, тяга горизонтального блока 3×10 80 кг, "
                    "бабочка на грудь 3×10 78 кг, махи на плечи 3×15 12 кг, "
                    "трицепс с канатом 3×12 32.5 кг, бицепс на наклонной скамье 3×10 16 кг."
                ),
                "exercises": [
                    {"name": "Жим лёжа", "muscle_group": "Грудь", "sets": 4, "reps": 6, "weight_kg": 97.5, "rpe": 8.0},
                    {"name": "Жим Свенда", "muscle_group": "Грудь", "sets": 3, "reps": 12, "weight_kg": 15.0, "rpe": 7.5},
                    {"name": "Тяга верхнего блока", "muscle_group": "Спина", "sets": 4, "reps": 10, "weight_kg": 90.0, "rpe": 8.0},
                    {"name": "Тяга горизонтального блока", "muscle_group": "Спина", "sets": 3, "reps": 10, "weight_kg": 80.0, "rpe": 8.0},
                    {"name": "Бабочка на грудь", "muscle_group": "Грудь", "sets": 3, "reps": 10, "weight_kg": 78.0, "rpe": 8.0},
                    {"name": "Махи на плечи", "muscle_group": "Плечи", "sets": 3, "reps": 15, "weight_kg": 12.0, "rpe": 7.5},
                    {"name": "Трицепс с канатом", "muscle_group": "Руки", "sets": 3, "reps": 12, "weight_kg": 32.5, "rpe": 8.0},
                    {"name": "Бицепс на наклонной скамье", "muscle_group": "Руки", "sets": 3, "reps": 10, "weight_kg": 16.0, "rpe": 8.0},
                ],
                "rpe": 7.9,
                "notes": "Сплит верх/низ (2-1-2-2). Ровный рабочий темп, запас 2 повторения.",
                "ai_feedback": "Отличная тренировка верха: расчётный 1ПМ в жиме лёжа 117.0 кг при RPE 8.0. Готовьте 100 кг на 6–7 повторений.",
            },
            {
                "workout_date": (today - timedelta(days=9)).isoformat(),
                "raw_text": (
                    "Низ тела: жим ногами 4×10 340 кг, разгибание в тренажёре на бедро 3×12 75 кг, "
                    "сгибание ног сидя 3×12 65 кг, сгибание ног лёжа 3×12 55 кг, "
                    "ягодичный мостик 3×10 120 кг, подъём на икры 4×15 110 кг."
                ),
                "exercises": [
                    {"name": "Жим ногами", "muscle_group": "Ноги", "sets": 4, "reps": 10, "weight_kg": 340.0, "rpe": 8.0},
                    {"name": "Разгибание в тренажёре на бедро", "muscle_group": "Ноги", "sets": 3, "reps": 12, "weight_kg": 75.0, "rpe": 8.0},
                    {"name": "Сгибание ног сидя в тренажёре", "muscle_group": "Ноги", "sets": 3, "reps": 12, "weight_kg": 65.0, "rpe": 8.0},
                    {"name": "Сгибание ног лёжа в тренажёре", "muscle_group": "Ноги", "sets": 3, "reps": 12, "weight_kg": 55.0, "rpe": 7.5},
                    {"name": "Ягодичный мостик", "muscle_group": "Ноги", "sets": 3, "reps": 10, "weight_kg": 120.0, "rpe": 8.0},
                    {"name": "Подъём на икры", "muscle_group": "Ноги", "sets": 4, "reps": 15, "weight_kg": 110.0, "rpe": 8.0},
                ],
                "rpe": 7.9,
                "notes": "Хорошая проработка квадрицепса и бицепса бедра на двух тренажёрах.",
                "ai_feedback": "Высокий качественный объём на низ тела. При хорошем сне и аппетите можно добавить +10 кг в жиме ногами.",
            },
            {
                "workout_date": (today - timedelta(days=7)).isoformat(),
                "raw_text": (
                    "Верх тела: жим лёжа 4×6 100 кг, жим Свенда 3×12 17.5 кг, "
                    "тяга верхнего блока 4×10 93 кг, тяга горизонтального блока 3×10 82.5 кг, "
                    "бабочка на грудь 3×10 81 кг, махи на плечи 3×15 14 кг, "
                    "трицепс с канатом 3×12 35 кг, бицепс на наклонной скамье 3×10 18 кг."
                ),
                "exercises": [
                    {"name": "Жим лёжа", "muscle_group": "Грудь", "sets": 4, "reps": 6, "weight_kg": 100.0, "rpe": 8.5},
                    {"name": "Жим Свенда", "muscle_group": "Грудь", "sets": 3, "reps": 12, "weight_kg": 17.5, "rpe": 8.0},
                    {"name": "Тяга верхнего блока", "muscle_group": "Спина", "sets": 4, "reps": 10, "weight_kg": 93.0, "rpe": 8.0},
                    {"name": "Тяга горизонтального блока", "muscle_group": "Спина", "sets": 3, "reps": 10, "weight_kg": 82.5, "rpe": 8.0},
                    {"name": "Бабочка на грудь", "muscle_group": "Грудь", "sets": 3, "reps": 10, "weight_kg": 81.0, "rpe": 8.0},
                    {"name": "Махи на плечи", "muscle_group": "Плечи", "sets": 3, "reps": 15, "weight_kg": 14.0, "rpe": 8.0},
                    {"name": "Трицепс с канатом", "muscle_group": "Руки", "sets": 3, "reps": 12, "weight_kg": 35.0, "rpe": 8.0},
                    {"name": "Бицепс на наклонной скамье", "muscle_group": "Руки", "sets": 3, "reps": 10, "weight_kg": 18.0, "rpe": 8.0},
                ],
                "rpe": 8.1,
                "notes": "Вышел на 100×6 в жиме, бабочка 81×10 и тяга блока 93×10 чисто.",
                "ai_feedback": "Чистая прогрессия в жиме лёжа (1ПМ 120.0 кг), тяге верхнего блока (93 кг) и бабочке (81 кг). Следующий шаг — закрепить 100×7.",
            },
            {
                "workout_date": (today - timedelta(days=4)).isoformat(),
                "raw_text": (
                    "Низ тела: жим ногами 4×10 360 кг, разгибание в тренажёре на бедро 3×12 80 кг, "
                    "сгибание ног сидя 3×12 70 кг, сгибание ног лёжа 3×12 57.5 кг, "
                    "ягодичный мостик 3×10 130 кг, подъём на икры 4×15 120 кг."
                ),
                "exercises": [
                    {"name": "Жим ногами", "muscle_group": "Ноги", "sets": 4, "reps": 10, "weight_kg": 360.0, "rpe": 8.5},
                    {"name": "Разгибание в тренажёре на бедро", "muscle_group": "Ноги", "sets": 3, "reps": 12, "weight_kg": 80.0, "rpe": 8.0},
                    {"name": "Сгибание ног сидя в тренажёре", "muscle_group": "Ноги", "sets": 3, "reps": 12, "weight_kg": 70.0, "rpe": 8.0},
                    {"name": "Сгибание ног лёжа в тренажёре", "muscle_group": "Ноги", "sets": 3, "reps": 12, "weight_kg": 57.5, "rpe": 8.0},
                    {"name": "Ягодичный мостик", "muscle_group": "Ноги", "sets": 3, "reps": 10, "weight_kg": 130.0, "rpe": 8.0},
                    {"name": "Подъём на икры", "muscle_group": "Ноги", "sets": 4, "reps": 15, "weight_kg": 120.0, "rpe": 8.0},
                ],
                "rpe": 8.1,
                "notes": "Жим ногами 360 кг × 10 уверенно. Сон около 7.5 часов.",
                "ai_feedback": "Прогресс в жиме ногами до 360×10 (расчётный 1ПМ 480.0 кг). Следите за сном и аппетитом перед следующим верхом.",
            },
            {
                "workout_date": (today - timedelta(days=1)).isoformat(),
                "raw_text": (
                    "Верх тела: жим лёжа 4×7 100 кг, жим Свенда 3×12 17.5 кг, "
                    "тяга верхнего блока 4×10 93 кг, тяга горизонтального блока 3×10 85 кг, "
                    "бабочка на грудь 3×10 81 кг, махи на плечи 3×15 14 кг, "
                    "трицепс с канатом 3×12 35 кг, бицепс на наклонной скамье 3×10 18 кг."
                ),
                "exercises": [
                    {"name": "Жим лёжа", "muscle_group": "Грудь", "sets": 4, "reps": 7, "weight_kg": 100.0, "rpe": 8.5},
                    {"name": "Жим Свенда", "muscle_group": "Грудь", "sets": 3, "reps": 12, "weight_kg": 17.5, "rpe": 8.0},
                    {"name": "Тяга верхнего блока", "muscle_group": "Спина", "sets": 4, "reps": 10, "weight_kg": 93.0, "rpe": 8.0},
                    {"name": "Тяга горизонтального блока", "muscle_group": "Спина", "sets": 3, "reps": 10, "weight_kg": 85.0, "rpe": 8.0},
                    {"name": "Бабочка на грудь", "muscle_group": "Грудь", "sets": 3, "reps": 10, "weight_kg": 81.0, "rpe": 8.0},
                    {"name": "Махи на плечи", "muscle_group": "Плечи", "sets": 3, "reps": 15, "weight_kg": 14.0, "rpe": 8.0},
                    {"name": "Трицепс с канатом", "muscle_group": "Руки", "sets": 3, "reps": 12, "weight_kg": 35.0, "rpe": 8.0},
                    {"name": "Бицепс на наклонной скамье", "muscle_group": "Руки", "sets": 3, "reps": 10, "weight_kg": 18.0, "rpe": 8.0},
                ],
                "rpe": 8.1,
                "notes": "Настрой отличный, аппетит в норме, расчётный 1ПМ в жиме 123.3 кг — до цели 125 кг осталось немного!",
                "ai_feedback": "Отличная динамика к цели жим 125 кг: 100 кг × 7 дают расчётный 1ПМ 123.3 кг. Следующая ступень — 102.5 кг × 6–7 при RPE 8.0–8.5.",
            },
        ]
        durations = [140, 90, 138, 92, 142]
        body_weights = [86.4, 86.2, 86.1, 86.0, 86.0]
        for idx, s in enumerate(seeds):
            self.add_workout(
                workout_date=s["workout_date"],
                raw_text=s["raw_text"],
                exercises=s["exercises"],
                rpe=s["rpe"],
                duration_min=durations[idx % len(durations)],
                body_weight_kg=body_weights[idx % len(body_weights)],
                notes=s["notes"],
                ai_feedback=s["ai_feedback"],
            )

    def add_workout(
        self,
        raw_text: str,
        exercises: list[dict],
        workout_date: Optional[str] = None,
        rpe: Optional[float] = None,
        duration_min: Optional[int] = None,
        body_weight_kg: Optional[float] = None,
        notes: str = "",
        ai_feedback: str = "",
    ) -> dict:
        w_date = workout_date or date.today().isoformat()
        enriched, total_tonnage, total_sets, total_reps = enrich_exercises(exercises)
        if rpe is None:
            rpes = [e["rpe"] for e in enriched if e.get("rpe") is not None]
            rpe = round(sum(rpes) / len(rpes), 1) if rpes else 7.5
        dur_val = max(5, int(duration_min)) if duration_min is not None else 60
        bw_val = round(float(body_weight_kg), 1) if body_weight_kg is not None else None

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO workouts (
                    workout_date, raw_text, exercises_json,
                    total_tonnage, total_sets, total_reps,
                    rpe, duration_min, body_weight_kg, notes, ai_feedback
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    w_date,
                    raw_text,
                    json.dumps(enriched, ensure_ascii=False),
                    total_tonnage,
                    total_sets,
                    total_reps,
                    rpe,
                    dur_val,
                    bw_val,
                    notes,
                    ai_feedback,
                ),
            )
            conn.commit()
            row_id = cur.lastrowid
        return self.get_workout(row_id)

    def get_workout(self, workout_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM workouts WHERE id = ?", (workout_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_workouts(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workouts ORDER BY workout_date DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def delete_workout(self, workout_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM workouts WHERE id = ?", (workout_id,))
            conn.commit()
            return cur.rowcount > 0

    def get_stats(self) -> dict:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM workouts ORDER BY workout_date ASC, id ASC").fetchall()
        workouts = [self._row_to_dict(r) for r in rows]
        total_workouts = len(workouts)
        total_tonnage = round(sum(w["total_tonnage"] for w in workouts), 1)
        total_sets = sum(w["total_sets"] for w in workouts)
        total_reps = sum(w["total_reps"] for w in workouts)
        rpe_vals = [w["rpe"] for w in workouts if w["rpe"] is not None]
        avg_rpe = round(sum(rpe_vals) / len(rpe_vals), 1) if rpe_vals else 0.0

        tonnage_series = [
            {
                "date": w["workout_date"],
                "tonnage": w["total_tonnage"],
                "rpe": w["rpe"] or 0,
                "sets": w["total_sets"],
            }
            for w in workouts
        ]

        muscle_volume: dict[str, int] = {}
        exercise_progress: dict[str, list[dict]] = {}
        for w in workouts:
            for ex in w["exercises"]:
                mg = ex.get("muscle_group") or "Общая"
                muscle_volume[mg] = muscle_volume.get(mg, 0) + int(ex["sets"])
                ex_name = ex["name"]
                exercise_progress.setdefault(ex_name, []).append(
                    {
                        "date": w["workout_date"],
                        "weight_kg": ex["weight_kg"],
                        "estimated_1rm": ex["estimated_1rm"],
                        "tonnage": ex["tonnage"],
                    }
                )

        # Keep top exercises sorted by appearance count
        sorted_ex = dict(
            sorted(exercise_progress.items(), key=lambda kv: len(kv[1]), reverse=True)[:6]
        )

        # Progress KPIs
        dur_vals = [int(w["duration_min"]) for w in workouts if w.get("duration_min") is not None]
        avg_duration_min = int(round(sum(dur_vals) / len(dur_vals))) if dur_vals else 0

        bw_vals = [float(w["body_weight_kg"]) for w in workouts if w.get("body_weight_kg") is not None]
        latest_body_weight_kg = round(bw_vals[-1], 1) if bw_vals else None
        body_weight_delta_kg = round(bw_vals[-1] - bw_vals[0], 1) if len(bw_vals) >= 2 else 0.0

        ex_deltas: list[float] = []
        for pts in exercise_progress.values():
            if len(pts) >= 2 and pts[0]["estimated_1rm"] > 0:
                delta_pct = (pts[-1]["estimated_1rm"] - pts[0]["estimated_1rm"]) / pts[0]["estimated_1rm"] * 100.0
                ex_deltas.append(delta_pct)
        if ex_deltas:
            strength_delta_pct = round(sum(ex_deltas) / len(ex_deltas), 1)
        elif total_workouts >= 2:
            mid = total_workouts // 2
            first_max = [max((e["estimated_1rm"] for e in w["exercises"]), default=0.0) for w in workouts[:mid]]
            second_max = [max((e["estimated_1rm"] for e in w["exercises"]), default=0.0) for w in workouts[mid:]]
            f_avg = sum(first_max) / len(first_max) if first_max else 0.0
            s_avg = sum(second_max) / len(second_max) if second_max else 0.0
            strength_delta_pct = round(((s_avg - f_avg) / f_avg) * 100.0, 1) if f_avg > 0 else 0.0
        else:
            strength_delta_pct = 0.0

        if total_workouts >= 2:
            prior_mean = sum(w["total_tonnage"] for w in workouts[:-1]) / len(workouts[:-1])
            tonnage_delta_pct = (
                round(((workouts[-1]["total_tonnage"] - prior_mean) / prior_mean) * 100.0, 1)
                if prior_mean > 0
                else 0.0
            )
        else:
            tonnage_delta_pct = 0.0

        return {
            "total_workouts": total_workouts,
            "total_tonnage": total_tonnage,
            "total_sets": total_sets,
            "total_reps": total_reps,
            "avg_rpe": avg_rpe,
            "avg_duration_min": avg_duration_min,
            "strength_delta_pct": strength_delta_pct,
            "latest_body_weight_kg": latest_body_weight_kg,
            "body_weight_delta_kg": body_weight_delta_kg,
            "tonnage_delta_pct": tonnage_delta_pct,
            "tonnage_series": tonnage_series,
            "muscle_volume": muscle_volume,
            "exercise_progress": sorted_ex,
        }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        keys = set(row.keys())
        dur_raw = row["duration_min"] if "duration_min" in keys else None
        bw_raw = row["body_weight_kg"] if "body_weight_kg" in keys else None
        return {
            "id": row["id"],
            "workout_date": row["workout_date"],
            "raw_text": row["raw_text"],
            "exercises": json.loads(row["exercises_json"]),
            "total_tonnage": float(row["total_tonnage"]),
            "total_sets": int(row["total_sets"]),
            "total_reps": int(row["total_reps"]),
            "rpe": float(row["rpe"]) if row["rpe"] is not None else None,
            "duration_min": int(dur_raw) if dur_raw is not None else 60,
            "body_weight_kg": float(bw_raw) if bw_raw is not None else None,
            "notes": row["notes"] or "",
            "ai_feedback": row["ai_feedback"] or "",
            "created_at": row["created_at"],
        }
