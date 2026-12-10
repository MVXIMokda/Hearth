"""Index all Markdown/TXT files from knowledge_base/ into the shared RAG database."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import config
from backend.db.diary_store import DiaryStore
from backend.services.rag_service import RAGService


def main() -> None:
    parser = argparse.ArgumentParser(description="Индексация базы знаний в векторное хранилище RAG.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Полностью очистить векторную базу перед переиндексацией (нужно при смене модели эмбеддингов).",
    )
    args = parser.parse_args()

    rag = RAGService()
    if args.rebuild:
        removed = rag.store.clear()
        print(f"Очищено старых фрагментов: {removed}")

    files = sorted(
        p for p in config.KB_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not files:
        print("База знаний пуста.")
        return

    total_chunks = 0
    for f in files:
        n = rag.index_file(f, title=f.stem, source="kb")
        total_chunks += n
        print(f"  + {f.name}: {n} фрагм.")

    diary_docs = 0
    diary_chunks = 0
    try:
        workouts = DiaryStore().list_workouts(limit=200)
        for workout in workouts:
            lines = [
                f"Тренировка от {workout['workout_date']}: {workout.get('raw_text', '')}",
                f"Суммарный тоннаж: {workout['total_tonnage']} кг, подходов: {workout['total_sets']}, повторений: {workout['total_reps']}, средний RPE: {workout['rpe']}, длительность: {workout.get('duration_min')} мин, вес тела: {workout.get('body_weight_kg')} кг.",
            ]
            for ex in workout.get("exercises", []):
                lines.append(
                    f"- {ex['name']} ({ex['muscle_group']}): {ex['sets']}×{ex['reps']} × {ex['weight_kg']} кг, "
                    f"тоннаж {ex['tonnage']} кг, расчётный 1ПМ (Эпли) = {ex['estimated_1rm']} кг"
                )
            n = rag.index_text(
                title=f"Дневник #{workout['id']} ({workout['workout_date']})",
                content="\n".join(lines),
                source="diary",
            )
            diary_docs += 1
            diary_chunks += n
    except Exception as exc:
        print(f"Предупреждение при переиндексации дневника: {exc}")

    if diary_docs:
        print(f"  + Дневник тренировок: {diary_docs} записей ({diary_chunks} фрагм.)")
    print(
        f"Готово: проиндексировано {len(files)} документов БЗ ({total_chunks} фрагм.)"
        + (f" и {diary_docs} записей дневника ({diary_chunks} фрагм.)." if diary_docs else ".")
    )


if __name__ == "__main__":
    main()
