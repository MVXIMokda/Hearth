"""Personalized & evidence-based dataset builder for the intelligent workout diary (Coursework).

Combines the athlete's real anthropometry, Upper/Lower (2-1-2-2) split, exercise roster,
working weights, and NFOR recovery signals with peer-reviewed sports science rules:
  - Helms et al. (2016), Zourdos et al. (2016): RPE / RIR autoregulated load progression.
  - Schoenfeld et al. (2017): weekly set volume bands (MEV / MAV / MRV: 10–20 sets/muscle).
  - Meeusen et al. (2013): non-functional overreaching markers (stress, mood, appetite loss, sleep).
  - Epley (1985): 1RM = W * (1 + R / 30).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config

ATHLETE_PROFILE = {
    "weight_kg": 86.0,
    "height_cm": 178,
    "split": "Верх / Низ (2-1-2-2)",
    "upper_duration_min": 140,
    "lower_duration_min": 90,
    "bench_current_1rm_kg": 120.0,
    "bench_goal_1rm_kg": 125.0,
    "next_phase": "Сушка",
    "sleep_avg_hours": 7.5,
    "sleep_stable": False,
    "overreaching_markers": ["стресс", "плохое настроение", "нет аппетита", "нестабильный сон"],
}

# Tuple format: (exercise_name, (w_min, w_max), (r_min, r_max), sampling_weight)
MUSCLE_EXERCISES: dict[str, list[tuple[str, tuple[float, float], tuple[int, int], float]]] = {
    "Грудь": [
        ("жим лёжа", (90.0, 107.5), (4, 8), 2.8),
        ("жим груди", (90.0, 107.5), (4, 8), 1.8),
        ("жим штанги лёжа", (75.0, 110.0), (4, 10), 2.0),
        ("жим Свенда", (10.0, 25.0), (10, 16), 2.5),
        ("бабочка на грудь", (68.0, 90.0), (8, 14), 2.6),
        ("бабочка", (68.0, 90.0), (8, 14), 1.8),
        ("жим гантелей на наклонной скамье", (24.0, 44.0), (6, 12), 1.0),
        ("наклонный жим штанги", (65.0, 100.0), (5, 10), 0.9),
        ("отжимания на брусьях", (80.0, 110.0), (6, 15), 0.9),
        ("разводка гантелей лёжа", (14.0, 26.0), (10, 15), 0.8),
        ("сведение рук в кроссовере", (25.0, 50.0), (10, 16), 0.8),
        ("жим в хаммере на грудь", (55.0, 110.0), (8, 12), 0.8),
    ],
    "Спина": [
        ("тяга верхнего блока", (75.0, 102.5), (8, 12), 3.0),
        ("тяга горизонтального блока", (70.0, 95.0), (8, 12), 2.8),
        ("подтягивания на турнике", (80.0, 96.0), (5, 14), 1.0),
        ("подтягивания с отягощением", (86.0, 112.0), (4, 10), 0.9),
        ("становая тяга", (95.0, 165.0), (3, 8), 1.0),
        ("классическая становая тяга", (95.0, 165.0), (3, 8), 0.8),
        ("тяга штанги в наклоне", (60.0, 105.0), (6, 12), 0.9),
        ("тяга гантели к поясу", (28.0, 50.0), (8, 12), 0.9),
        ("тяга Т-грифа", (55.0, 95.0), (6, 12), 0.8),
        ("гиперэкстензия с блином", (15.0, 35.0), (10, 16), 0.8),
    ],
    "Ноги": [
        ("жим ногами", (300.0, 400.0), (8, 14), 3.0),
        ("жим ногами в тренажёре", (300.0, 400.0), (8, 14), 2.2),
        ("разгибание в тренажёре на бедро", (60.0, 95.0), (10, 15), 2.2),
        ("сгибание в тренажёре на бицепс бедра", (50.0, 85.0), (10, 15), 2.0),
        ("сгибание ног сидя в тренажёре", (50.0, 85.0), (10, 15), 1.8),
        ("ягодичный мостик", (90.0, 160.0), (8, 14), 2.4),
        ("подъём на икры", (80.0, 150.0), (12, 20), 2.0),
        ("икры в тренажёре", (80.0, 150.0), (12, 20), 1.8),
        ("приседания со штангой", (80.0, 145.0), (4, 10), 1.0),
        ("румынская тяга", (70.0, 130.0), (6, 12), 0.9),
        ("выпады со штангой", (45.0, 80.0), (8, 12), 0.8),
    ],
    "Плечи": [
        ("махи на плечи", (10.0, 18.0), (12, 18), 3.0),
        ("махи гантелями в стороны", (10.0, 18.0), (12, 18), 2.6),
        ("армейский жим стоя", (40.0, 75.0), (5, 10), 1.0),
        ("жим гантелей сидя", (20.0, 38.0), (6, 12), 1.0),
        ("протяжка штанги к подбородку", (30.0, 55.0), (8, 12), 0.8),
        ("тяга к лицу на блоке", (20.0, 45.0), (12, 16), 1.0),
        ("махи в наклоне на заднюю дельту", (8.0, 18.0), (12, 18), 1.0),
        ("жим Арнольда сидя", (18.0, 34.0), (8, 12), 0.8),
        ("отведения рук в тренажёре на плечи", (25.0, 60.0), (10, 16), 0.9),
        ("шраги со штангой на трапеции", (65.0, 120.0), (10, 15), 0.8),
    ],
    "Руки": [
        ("трицепс с канатом", (25.0, 45.0), (10, 15), 3.0),
        ("канат на трицепс", (25.0, 45.0), (10, 15), 2.2),
        ("бицепс на наклонной скамье", (14.0, 22.0), (8, 14), 3.0),
        ("подъём гантелей на бицепс на наклонной скамье", (14.0, 22.0), (8, 14), 2.2),
        ("подъём штанги на бицепс", (30.0, 55.0), (6, 12), 1.0),
        ("сгибания рук с EZ-грифом", (25.0, 50.0), (8, 12), 0.9),
        ("молотки с гантелями на бицепс", (14.0, 26.0), (8, 14), 0.9),
        ("французский жим лёжа", (25.0, 47.5), (8, 12), 0.9),
        ("разгибания на трицепс в блоке", (22.5, 45.0), (10, 15), 0.9),
        ("разгибание гантели из-за головы на трицепс", (16.0, 34.0), (8, 14), 0.8),
    ],
    "Кор": [
        ("планка с отягощением на пресс", (10.0, 25.0), (8, 15), 1.0),
        ("скручивания на пресс в блоке", (25.0, 55.0), (12, 20), 1.0),
        ("подъём ног в висе на пресс", (80.0, 96.0), (10, 18), 1.0),
        ("скручивания на римском стуле", (10.0, 25.0), (12, 20), 1.0),
        ("ролик для пресса", (80.0, 92.0), (10, 16), 1.0),
        ("боковая планка с блином", (10.0, 20.0), (10, 15), 1.0),
        ("русские скручивания с гантелью", (12.0, 24.0), (12, 20), 1.0),
        ("молитва на пресс на верхнем блоке", (25.0, 55.0), (12, 20), 1.0),
        ("подъём коленей в упоре на кор", (80.0, 94.0), (12, 20), 1.0),
        ("вакуум и скручивания на коврике", (78.0, 90.0), (12, 20), 1.0),
    ],
}

POSITIVE_NOTES = [
    "отличный запас сил, лёгкий темп",
    "уверенно по технике, можно чуть тяжелее",
    "хорошо восстановился, спал 8 часов, аппетит отличный",
    "работа в запасе, настроение бодрое",
    "стабильный темп, цель жим 125 кг ближе",
]

NEUTRAL_NOTES = [
    "рабочий режим, без запаса",
    "умеренно тяжело на последних повторениях",
    "по графику верх-низ, самочувствие обычное",
    "ровная нагрузка в целевой зоне",
    "нестабильный режим сна, но в зале нормально",
]

FATIGUE_PAIN_NOTES = [
    "сильный стресс, плохое настроение, нет аппетита",
    "нестабильный режим сна, пропал аппетит, тяжело идёт",
    "накопился стресс, плохое настроение, нужен отдых",
    "плохо спал, нет аппетита, упадок сил",
    "очень тяжело, тянет плечо в нижней точке",
    "отказ в последнем подходе, болит локоть",
    "чувствую дискомфорт в пояснице, нужен отдых",
    "накопленное утомление ЦНС, забиты мышцы",
]


def _round_weight(w: float) -> float:
    if w >= 200:
        step = 10.0
    elif w >= 40:
        step = 2.5
    else:
        step = 1.0
    return round(round(w / step) * step, 1)


def build_workout_dataset(
    output_csv: Path = config.WORKOUT_DATASET_CSV,
    n_samples: int = 2400,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a personalized, evidence-based Russian workout dataset."""
    rng = np.random.default_rng(seed)
    muscle_groups = list(MUSCLE_EXERCISES.keys())
    per_group = n_samples // len(muscle_groups)
    rows: list[dict] = []

    for mg in muscle_groups:
        exercises = MUSCLE_EXERCISES[mg]
        raw_w = np.array([e[3] for e in exercises], dtype=np.float64)
        probs = raw_w / raw_w.sum()

        for _idx in range(per_group):
            ex_idx = int(rng.choice(len(exercises), p=probs))
            ex_name, (w_min, w_max), (r_min, r_max), _sw = exercises[ex_idx]
            sets = int(rng.integers(3, 6))
            reps = int(rng.integers(r_min, r_max + 1))
            weight_kg = _round_weight(float(rng.uniform(w_min, w_max)))

            # 3 readiness regimes calibrated to Upper/Lower (2-1-2-2) + NFOR markers
            regime = rng.choice(["progress", "maintain", "deload"], p=[0.42, 0.32, 0.26])
            if regime == "progress":
                rpe = round(float(rng.uniform(6.0, 7.9)) * 2) / 2
                sleep_hours = round(float(rng.uniform(7.2, 9.0)), 1)
                weekly_sets = int(rng.integers(8, 16))
                prev_factor = float(rng.uniform(0.95, 0.992))
                note = str(rng.choice(POSITIVE_NOTES))
                has_nfor_or_pain = False
            elif regime == "maintain":
                rpe = round(float(rng.uniform(8.0, 8.8)) * 2) / 2
                sleep_hours = round(float(rng.uniform(6.4, 8.0)), 1)
                weekly_sets = int(rng.integers(10, 18))
                prev_factor = float(rng.uniform(0.98, 1.015))
                note = str(rng.choice(NEUTRAL_NOTES))
                has_nfor_or_pain = False
            else:
                rpe = round(float(rng.uniform(8.5, 10.0)) * 2) / 2
                sleep_hours = round(float(rng.uniform(4.8, 7.0)), 1)
                weekly_sets = int(rng.integers(15, 24))
                prev_factor = float(rng.uniform(0.995, 1.05))
                note = str(rng.choice(FATIGUE_PAIN_NOTES))
                has_nfor_or_pain = True

            tonnage = round(sets * reps * weight_kg, 1)
            est_1rm = round(weight_kg, 1) if reps == 1 else round(weight_kg * (1.0 + reps / 30.0), 1)
            prev_1rm = round(est_1rm * prev_factor, 1)
            delta_1rm = round(est_1rm - prev_1rm, 1)

            # Ground-truth policy (Helms/Zourdos RPE + Schoenfeld volume + Meeusen NFOR)
            if (
                has_nfor_or_pain
                or rpe >= 9.2
                or (sleep_hours < 6.0 and rpe >= 8.2)
                or (weekly_sets >= 19 and delta_1rm <= 0)
            ):
                load_action = "Разгрузка (Deload)"
                gain_pct = float(rng.uniform(-0.042, -0.018))
            elif (
                (not has_nfor_or_pain)
                and rpe <= 8.0
                and sleep_hours >= 6.8
                and delta_1rm >= -0.5
                and weekly_sets <= 16
            ):
                load_action = "Повысить нагрузку"
                gain_pct = float(rng.uniform(0.018, 0.036))
            else:
                load_action = "Закрепить вес"
                gain_pct = float(rng.uniform(0.002, 0.014))

            # Realistic cycle noise proportional to exercise scale (~0.6% std)
            rel_noise = float(rng.normal(0.0, 0.006))
            next_1rm_kg = round(max(10.0, est_1rm * (1.0 + gain_pct + rel_noise)), 1)

            # Natural Russian phrasing templates
            tpl = int(rng.integers(0, 5))
            if tpl == 0:
                text = f"{ex_name.capitalize()} {sets} подхода по {reps} повторений {weight_kg:g} кг, RPE {rpe:g}, {note}"
            elif tpl == 1:
                text = f"Сегодня делал {ex_name} {sets} на {reps} с весом {weight_kg:g} кг, {note}"
            elif tpl == 2:
                text = f"{ex_name} {sets}x{reps} {weight_kg:g} кг, сон {sleep_hours} ч, {note}"
            elif tpl == 3:
                text = f"Сделал {ex_name}, {sets} рабочих по {reps} раз, {weight_kg:g} кг, тяжелость {rpe:g}, {note}"
            else:
                split_tag = "верх тела" if mg in ("Грудь", "Спина", "Плечи", "Руки") else "низ тела"
                text = f"Тренировка ({split_tag}): {ex_name} {sets} по {reps} {weight_kg:g} кг, {note}"

            # ~1.5% realistic label noise on load_action
            if rng.random() < 0.015:
                load_action = str(rng.choice(["Повысить нагрузку", "Закрепить вес", "Разгрузка (Deload)"]))

            rows.append(
                {
                    "text": text,
                    "sets": sets,
                    "reps": reps,
                    "weight_kg": weight_kg,
                    "rpe": rpe,
                    "tonnage": tonnage,
                    "estimated_1rm": est_1rm,
                    "prev_1rm": prev_1rm,
                    "delta_1rm": delta_1rm,
                    "weekly_sets": weekly_sets,
                    "sleep_hours": sleep_hours,
                    "muscle_group": mg,
                    "load_action": load_action,
                    "next_1rm_kg": next_1rm_kg,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    df_out = build_workout_dataset()
    print(f"Saved {len(df_out)} rows to {config.WORKOUT_DATASET_CSV}")
    print("Muscle groups:", df_out["muscle_group"].value_counts().to_dict())
    print("Load actions:", df_out["load_action"].value_counts().to_dict())
