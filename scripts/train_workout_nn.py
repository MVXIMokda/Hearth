"""CLI to build the workout diary dataset and train WorkoutDiaryNet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config
from backend.ml.workout_nn import train_and_save_workout_nn
from scripts.build_dataset import build_workout_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom PyTorch WorkoutDiaryNet")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate CSV dataset before training")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    if args.rebuild or not config.WORKOUT_DATASET_CSV.exists():
        df = build_workout_dataset(config.WORKOUT_DATASET_CSV)
        print(f"Dataset ready: {config.WORKOUT_DATASET_CSV} ({len(df)} rows)")

    metrics = train_and_save_workout_nn(
        dataset_csv=config.WORKOUT_DATASET_CSV,
        ckpt_path=config.WORKOUT_NN_CKPT,
        metrics_path=config.WORKOUT_NN_METRICS_PATH,
        diagrams_dir=config.ASSETS_DIR / "diagrams",
        epochs=args.epochs,
    )
    print("Training complete:")
    for key in (
        "total_samples",
        "train_size",
        "val_size",
        "param_count",
        "muscle_accuracy",
        "muscle_macro_f1",
        "action_accuracy",
        "action_macro_f1",
        "next_1rm_mae_kg",
        "next_1rm_r2",
    ):
        print(f"  {key}: {metrics[key]}")


if __name__ == "__main__":
    main()
