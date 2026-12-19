"""Intelligent Workout Diary service (Tab 5 Coursework)."""
from __future__ import annotations

import time
from typing import Optional

from backend.db.diary_store import DiaryStore
from backend.services.rag_service import RAGService, infer_muscle_group
from backend.services.tts_service import TTSService
from backend.services.workout_nn_service import WorkoutNNService


def _norm_ex_name(name: str) -> str:
    return " ".join(str(name or "").lower().replace("ё", "е").split())


def _round_to_step(weight_kg: float, step: float = 2.5) -> float:
    if step <= 0:
        return round(weight_kg, 1)
    return round(round(weight_kg / step) * step, 1)


def _fmt_kg(val: float) -> str:
    return f"{val:g}"


def classify_exercise_goal(name: str, muscle_group: str = "") -> dict:
    """Classify an exercise into strength compound, hypertrophy compound, or isolation."""
    low = _norm_ex_name(name)

    strength_keywords = (
        "жим лежа",
        "жим штанги лежа",
        "присед",
        "становая",
    )
    if any(kw in low for kw in strength_keywords) and "ногами" not in low:
        return {
            "goal": "сила",
            "rep_min": 4,
            "rep_max": 8,
            "reset_reps": "5–6",
            "step_kg": 2.5,
            "rest": "3–4 мин",
        }

    hypertrophy_compound_keywords = (
        "жим ногами",
        "тяга верхнего блока",
        "тяга горизонтального блока",
        "тяга нижнего блока",
        "тяга блока",
        "тяга в наклоне",
        "тяга штанги",
        "тяга гантели",
        "подтягиван",
        "ягодичный мостик",
        "мостик",
        "брусь",
        "жим гантелей",
        "жим на наклон",
        "армейск",
        "жим стоя",
        "жим сидя",
    )
    if any(kw in low for kw in hypertrophy_compound_keywords):
        return {
            "goal": "гипертрофия (база)",
            "rep_min": 8,
            "rep_max": 12,
            "reset_reps": "8–10",
            "step_kg": 10.0 if "жим ногами" in low else 2.5,
            "rest": "2–3 мин",
        }

    small_db = any(kw in low for kw in ("мах", "бицепс", "свенд"))
    return {
        "goal": "гипертрофия (изоляция)",
        "rep_min": 10,
        "rep_max": 15,
        "reset_reps": "10–12",
        "step_kg": 1.0 if small_db else 2.5,
        "rest": "1.5–2 мин",
    }


class DiaryService:
    """Combines structured workout parsing, 1RM/tonnage analytics, double progression, PyTorch NN, and RAG coaching."""

    def __init__(
        self,
        rag: RAGService,
        store: Optional[DiaryStore] = None,
        tts: Optional[TTSService] = None,
        nn_service: Optional[WorkoutNNService] = None,
    ):
        self.rag = rag
        self.store = store or DiaryStore()
        self.tts = tts
        self.nn_service = nn_service

    def build_progression_plan(
        self,
        exercises: list[dict],
        previous_workouts: list[dict],
        nn_predictions: Optional[list[dict]] = None,
    ) -> list[dict]:
        """Compute sports-science double-progression prescriptions using working weights (never 1RM)."""
        nn_by_idx = nn_predictions or []
        plan: list[dict] = []

        for idx, ex in enumerate(exercises):
            name = str(ex.get("name", "Упражнение")).strip()
            mg = str(ex.get("muscle_group", "Общая")).strip()
            sets = max(1, int(ex.get("sets", 1) or 1))
            reps = max(1, int(ex.get("reps", 1) or 1))
            weight_kg = max(0.0, float(ex.get("weight_kg", 0.0) or 0.0))
            rpe = float(ex.get("rpe") if ex.get("rpe") is not None else 7.5)
            est_1rm = float(ex.get("estimated_1rm") or 0.0)

            meta = classify_exercise_goal(name, mg)
            nn_pred = nn_by_idx[idx] if idx < len(nn_by_idx) else {}
            nn_action = str(nn_pred.get("load_action", ""))

            # Locate previous occurrence for delta note
            target_norm = _norm_ex_name(name)
            prev_note = ""
            for pw in previous_workouts:
                for pex in pw.get("exercises", []):
                    if _norm_ex_name(pex.get("name", "")) == target_norm:
                        prev_note = f"было {_fmt_kg(float(pex.get('weight_kg', 0)))} кг × {pex.get('reps')}"
                        break
                if prev_note:
                    break

            rep_min = meta["rep_min"]
            rep_max = meta["rep_max"]
            step_kg = meta["step_kg"]
            reset_reps = meta["reset_reps"]

            if rpe >= 9.5 or (nn_action == "Разгрузка (Deload)" and rpe >= 9.0):
                next_weight = _round_to_step(weight_kg * 0.9, 2.5 if step_kg >= 2.5 else 1.0)
                action_label = "Снизить / разгрузка"
                target_reps = f"{rep_min}–{rep_max}"
                recommendation = (
                    f"Снизить рабочий вес до {_fmt_kg(next_weight)} кг (около -10%) "
                    f"или закрепить {_fmt_kg(weight_kg)} кг с запасом RIR 2 для восстановления."
                )
            elif reps > rep_max or (reps >= rep_max and rpe <= 8.5):
                next_weight = round(weight_kg + step_kg, 1)
                action_label = f"+{_fmt_kg(step_kg)} кг"
                target_reps = reset_reps
                recommendation = (
                    f"Повысить рабочий вес с {_fmt_kg(weight_kg)} до {_fmt_kg(next_weight)} кг "
                    f"(+{_fmt_kg(step_kg)} кг) и перейти на {reset_reps} повт."
                )
            else:
                next_weight = round(weight_kg, 1)
                action_label = "Закрепить вес"
                next_rep = min(reps + 1, rep_max)
                target_reps = f"{rep_max}" if next_rep >= rep_max else f"{next_rep}–{rep_max}"
                recommendation = (
                    f"Оставить рабочий вес {_fmt_kg(weight_kg)} кг и добрать повторения до {rep_max} "
                    f"(целевой коридор {rep_min}–{rep_max} повт.), затем добавить +{_fmt_kg(step_kg)} кг."
                )

            plan.append(
                {
                    "exercise": name,
                    "muscle_group": mg,
                    "goal": meta["goal"],
                    "current": f"{sets}×{reps} · {_fmt_kg(weight_kg)} кг",
                    "estimated_1rm": round(est_1rm, 1),
                    "next_weight_kg": next_weight,
                    "target_reps": target_reps,
                    "rest": meta["rest"],
                    "action_label": action_label,
                    "recommendation": recommendation,
                    "prev_note": prev_note,
                }
            )

        return plan

    def log_workout(
        self,
        raw_text: str,
        workout_date: Optional[str] = None,
        speak_feedback: bool = False,
        duration_min: Optional[int] = None,
        body_weight_kg: Optional[float] = None,
    ) -> dict:
        t0 = time.perf_counter()
        previous_workouts = self.store.list_workouts(limit=10)

        parsed = self.rag.parse_workout(raw_text)
        exercises = parsed.get("exercises", [])
        notes = parsed.get("notes", "")

        nn_predictions: list[dict] = []
        for ex in exercises:
            ex_name = str(ex.get("name", "")).strip()
            canonical_mg = infer_muscle_group(ex_name)
            if canonical_mg:
                ex["muscle_group"] = canonical_mg

            if self.nn_service is not None:
                sets = max(1, int(ex.get("sets", 1) or 1))
                reps = max(1, int(ex.get("reps", 1) or 1))
                weight_kg = max(0.0, float(ex.get("weight_kg", 0.0) or 0.0))
                rpe_val = float(ex.get("rpe") or 7.5)
                pred_text = f"{ex_name}. {notes}" if notes and notes != raw_text[:180] else ex_name
                pred = self.nn_service.predict(
                    text=pred_text,
                    sets=sets,
                    reps=reps,
                    weight_kg=weight_kg,
                    rpe=rpe_val,
                )
                if canonical_mg is None and pred["muscle_confidence"] >= 0.70:
                    ex["muscle_group"] = pred["muscle_group"]
                elif canonical_mg is not None:
                    # Keep canonical muscle group aligned in returned NN metadata display
                    pred["canonical_muscle_group"] = canonical_mg
                nn_predictions.append({"exercise": ex_name, **pred})

        workout = self.store.add_workout(
            raw_text=raw_text,
            exercises=exercises,
            workout_date=workout_date,
            duration_min=duration_min,
            body_weight_kg=body_weight_kg,
            notes=notes,
            ai_feedback="",
        )

        progression_plan = self.build_progression_plan(
            workout["exercises"],
            previous_workouts=previous_workouts,
            nn_predictions=nn_predictions,
        )

        # Index workout into the shared RAG vector store so the AI remembers user progress
        summary_lines = [
            f"Тренировка от {workout['workout_date']}: {raw_text}",
            f"Суммарный тоннаж: {workout['total_tonnage']} кг, подходов: {workout['total_sets']}, повторений: {workout['total_reps']}, средний RPE: {workout['rpe']}, длительность: {workout.get('duration_min')} мин, вес тела: {workout.get('body_weight_kg')} кг.",
        ]
        for ex in workout["exercises"]:
            summary_lines.append(
                f"- {ex['name']} ({ex['muscle_group']}): {ex['sets']}×{ex['reps']} × {ex['weight_kg']} кг, "
                f"тоннаж {ex['tonnage']} кг, теорет. 1ПМ (Эпли) = {ex['estimated_1rm']} кг"
            )
        if progression_plan:
            summary_lines.append("Рекомендации по рабочим весам (двойная прогрессия):")
            for item in progression_plan:
                summary_lines.append(
                    f"- {item['exercise']} ({item['goal']}): {item['recommendation']}"
                )
        diary_doc = "\n".join(summary_lines)
        self.rag.index_text(
            title=f"Дневник #{workout['id']} ({workout['workout_date']})",
            content=diary_doc,
            source="diary",
        )

        # Build deterministic working-weight plan (eliminates 3B weight hallucinations)
        stats = self.store.get_stats()
        bw = workout.get("body_weight_kg") or stats.get("latest_body_weight_kg") or 86.0
        protein_low = round(bw * 1.6)
        protein_high = round(bw * 2.0)

        plan_summary = "План по рабочим весам:\n" + "\n".join(
            f"- {p['exercise']} ({p['goal']}): {p['recommendation']} (теорет. 1ПМ {p['estimated_1rm']} кг)"
            for p in progression_plan
        )

        coach_context = (
            f"Атлет: вес тела {bw} кг, цель — жим лёжа 125 кг (сплит верх/низ 2-1-2-2).\n"
            f"Итоги тренировки {workout['workout_date']}: тоннаж {workout['total_tonnage']} кг, "
            f"подходов {workout['total_sets']}, средний RPE {workout['rpe']}, "
            f"длительность {workout.get('duration_min')} мин.\n"
            f"Восстановление: белок {protein_low}–{protein_high} г/сут, сон 7.5–8.5 ч, "
            "отдых 3–4 мин на базе и 1.5–2 мин на изоляции, держать запас RIR 1–2."
        )

        coach_system_prompt = (
            "Ты грамотный силовой тренер по спортивной науке. "
            "Дай ровно 2 коротких практических предложения о восстановлении, отдыхе между подходами, "
            f"запасе RIR (1–2 повторения) и питании/сне под вес тела атлета ({bw} кг, белок {protein_low}–{protein_high} г/сут, цель — жим лёжа 125 кг). "
            "СТРОГО запрещено писать или пересчитывать килограммы рабочих весов, 1ПМ или конкретные упражнения — план весов уже составлен отдельно. "
            "Без markdown-заголовков, списков, звёздочек и воды. Пиши на русском языке."
        )

        coach_resp = self.rag.ask(
            question="Дай короткий совет по восстановлению, отдыху и питанию после этой тренировки.",
            concise=True,
            skip_retrieval=True,
            num_ctx=1024,
            num_predict=110,
            extra_context=coach_context,
            system_prompt_override=coach_system_prompt,
            mode="rag",
        )
        coach_comment = coach_resp["answer"].strip()
        feedback = f"{plan_summary}\n\nСовет тренера: {coach_comment}"

        # Persist AI feedback in SQLite
        with self.store._connect() as conn:
            conn.execute(
                "UPDATE workouts SET ai_feedback = ? WHERE id = ?",
                (feedback, workout["id"]),
            )
            conn.commit()
        workout = self.store.get_workout(workout["id"])

        audio_url = None
        if speak_feedback and self.tts is not None:
            tts_res = self.tts.synthesize(feedback)
            audio_url = tts_res["audio_url"]

        latency_ms = int((time.perf_counter() - t0) * 1000)

        return {
            "workout": workout,
            "progression_plan": progression_plan,
            "coach_comment": coach_comment,
            "nn_predictions": nn_predictions,
            "coach_sources": coach_resp["sources"],
            "audio_url": audio_url,
            "latency_ms": latency_ms,
        }

    def build_snapshot(self) -> str:
        """Build a concise real-time summary of the user's diary, body weight, and progress."""
        recent = self.store.list_workouts(limit=10)
        stats = self.store.get_stats()
        snapshot_lines = []
        latest_bw = stats.get("latest_body_weight_kg")
        if latest_bw is not None:
            bw_delta = stats.get("body_weight_delta_kg")
            delta_str = f" (изменение: {bw_delta:+.1f} кг)" if bw_delta is not None else ""
            snapshot_lines.append(f"Текущий вес тела пользователя: {latest_bw} кг{delta_str}.")
        snapshot_lines.append(
            f"Всего тренировок: {stats['total_workouts']}, общий тоннаж: {stats['total_tonnage']} кг, "
            f"средняя длительность: {stats.get('avg_duration_min')} мин, средний RPE: {stats['avg_rpe']}, "
            f"динамика силовых: {stats.get('strength_delta_pct')}%."
        )
        snapshot_lines.append("Последние тренировки:")
        for w in recent[:6]:
            ex_str = ", ".join(
                f"{e['name']} {e['sets']}x{e['reps']}x{e['weight_kg']}кг (теорет. 1ПМ {e['estimated_1rm']}кг)"
                for e in w["exercises"]
            )
            bw_part = f", вес тела {w['body_weight_kg']} кг" if w.get("body_weight_kg") is not None else ""
            dur_part = f", длительность {w['duration_min']} мин" if w.get("duration_min") is not None else ""
            snapshot_lines.append(
                f"- {w['workout_date']} (тоннаж {w['total_tonnage']} кг, RPE {w['rpe']}{dur_part}{bw_part}): {ex_str}"
            )
        return "\n".join(snapshot_lines)

    def ask_diary(self, question: str) -> dict:
        return self.rag.ask(
            question=question,
            extra_context=self.build_snapshot(),
            mode="rag",
            top_k=4,
        )
