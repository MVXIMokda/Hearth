"""Multi-task PyTorch neural network trained on the custom Russian workout dataset."""
from __future__ import annotations

import copy
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent.parent / "data" / "mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from backend import config

MUSCLE_CLASSES = ["Грудь", "Спина", "Ноги", "Плечи", "Руки", "Кор"]
ACTION_CLASSES = ["Повысить нагрузку", "Закрепить вес", "Разгрузка (Deload)"]
NUMERIC_FEATURES = [
    "sets",
    "reps",
    "weight_kg",
    "rpe",
    "tonnage",
    "estimated_1rm",
    "delta_1rm",
    "weekly_sets",
    "sleep_hours",
]


class WorkoutDiaryNet(nn.Module):
    """Dual-branch multi-task PyTorch network (Russian text TF-IDF + numeric load telemetry)."""

    def __init__(self, text_dim: int, num_dim: int, n_muscles: int = 6, n_actions: int = 3):
        super().__init__()
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.num_branch = nn.Sequential(
            nn.Linear(num_dim, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(64 + 32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.head_muscle = nn.Linear(64, n_muscles)
        self.head_action = nn.Linear(64, n_actions)
        self.head_1rm = nn.Linear(64, 1)

    def forward(
        self,
        x_text: torch.Tensor,
        x_num: torch.Tensor,
        est_1rm_scaled: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_feat = self.text_branch(x_text)
        n_feat = self.num_branch(x_num)
        fused = self.fusion(torch.cat([t_feat, n_feat], dim=-1))
        lm = self.head_muscle(fused)
        la = self.head_action(fused)
        if est_1rm_scaled is not None:
            # Residual progression head: predicts relative delta in [-15%, +15%] over Epley 1RM
            delta_pct = torch.tanh(self.head_1rm(fused).squeeze(-1)) * 0.15
            pred_1rm = est_1rm_scaled * (1.0 + delta_pct)
        else:
            pred_1rm = self.head_1rm(fused).squeeze(-1)
        return lm, la, pred_1rm


def _build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=650, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=650, sublinear_tf=True)),
        ]
    )


def _evaluate_baselines(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    y_m_tr: np.ndarray,
    y_m_va: np.ndarray,
    y_a_tr: np.ndarray,
    y_a_va: np.ndarray,
    y_r_tr_kg: np.ndarray,
    y_r_va_kg: np.ndarray,
    seed: int = 42,
) -> dict:
    """Benchmark classical ML baselines on the exact same train/val split."""
    lr_m = LogisticRegression(max_iter=1000, random_state=seed)
    lr_m.fit(X_tr, y_m_tr)
    p_lr_m = lr_m.predict(X_va)

    lr_a = LogisticRegression(max_iter=1000, random_state=seed)
    lr_a.fit(X_tr, y_a_tr)
    p_lr_a = lr_a.predict(X_va)

    rf_m = RandomForestClassifier(n_estimators=120, max_depth=18, random_state=seed, n_jobs=-1)
    rf_m.fit(X_tr, y_m_tr)
    p_rf_m = rf_m.predict(X_va)

    rf_a = RandomForestClassifier(n_estimators=120, max_depth=18, random_state=seed, n_jobs=-1)
    rf_a.fit(X_tr, y_a_tr)
    p_rf_a = rf_a.predict(X_va)

    rf_r = RandomForestRegressor(n_estimators=80, max_depth=18, random_state=seed, n_jobs=-1)
    rf_r.fit(X_tr, y_r_tr_kg)
    p_rf_r = rf_r.predict(X_va)

    ridge_r = Ridge(alpha=1.0, random_state=seed)
    ridge_r.fit(X_tr, y_r_tr_kg)
    p_ridge_r = ridge_r.predict(X_va)

    return {
        "LogisticRegression": {
            "muscle_accuracy": round(float(accuracy_score(y_m_va, p_lr_m)), 4),
            "muscle_macro_f1": round(float(f1_score(y_m_va, p_lr_m, average="macro")), 4),
            "action_accuracy": round(float(accuracy_score(y_a_va, p_lr_a)), 4),
            "action_macro_f1": round(float(f1_score(y_a_va, p_lr_a, average="macro")), 4),
        },
        "RandomForest": {
            "muscle_accuracy": round(float(accuracy_score(y_m_va, p_rf_m)), 4),
            "muscle_macro_f1": round(float(f1_score(y_m_va, p_rf_m, average="macro")), 4),
            "action_accuracy": round(float(accuracy_score(y_a_va, p_rf_a)), 4),
            "action_macro_f1": round(float(f1_score(y_a_va, p_rf_a, average="macro")), 4),
            "next_1rm_mae_kg": round(float(mean_absolute_error(y_r_va_kg, p_rf_r)), 2),
            "next_1rm_r2": round(float(r2_score(y_r_va_kg, p_rf_r)), 4),
        },
        "Ridge": {
            "next_1rm_mae_kg": round(float(mean_absolute_error(y_r_va_kg, p_ridge_r)), 2),
            "next_1rm_r2": round(float(r2_score(y_r_va_kg, p_ridge_r)), 4),
        },
    }


def _render_training_plots(
    history: dict,
    cm_muscle: np.ndarray,
    cm_action: np.ndarray,
    diagrams_dir: Path,
) -> dict[str, Path]:
    diagrams_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # 1. Loss and Accuracy curves (large print-readable typography)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.7), dpi=200)
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#ef233c", lw=2.6)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", color="#2563eb", lw=2.6, linestyle="--")
    ax1.set_title("Функция потерь (Multi-Task Loss)", fontsize=14, fontweight="bold", pad=10)
    ax1.set_xlabel("Эпоха", fontsize=13)
    ax1.set_ylabel("Loss", fontsize=13)
    ax1.tick_params(labelsize=11.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=11.5)

    ax2.plot(epochs, [v * 100 for v in history["val_muscle_acc"]], label="Группа мышц (%)", color="#059669", lw=2.6)
    ax2.plot(epochs, [v * 100 for v in history["val_action_acc"]], label="Нагрузка (%)", color="#d97706", lw=2.6)
    ax2.set_title("Точность на валидации", fontsize=14, fontweight="bold", pad=10)
    ax2.set_xlabel("Эпоха", fontsize=13)
    ax2.set_ylabel("Accuracy (%)", fontsize=13)
    ax2.set_ylim(45, 105)
    ax2.tick_params(labelsize=11.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=11.5, loc="lower right")

    curves_path = diagrams_dir / "nn_training_curves.png"
    fig.tight_layout(pad=1.6)
    fig.savefig(curves_path, dpi=200, facecolor="#ffffff")
    plt.close(fig)

    # 2. Confusion matrices (large print-readable typography)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.2), dpi=200)
    im1 = ax1.imshow(cm_muscle, cmap="Reds")
    ax1.set_title("Матрица ошибок: группа мышц", fontsize=14, fontweight="bold", pad=10)
    ax1.set_xticks(range(len(MUSCLE_CLASSES)))
    ax1.set_yticks(range(len(MUSCLE_CLASSES)))
    ax1.set_xticklabels(MUSCLE_CLASSES, rotation=28, ha="right", fontsize=12)
    ax1.set_yticklabels(MUSCLE_CLASSES, fontsize=12)
    ax1.set_xlabel("Предсказание", fontsize=13)
    ax1.set_ylabel("Истина", fontsize=13)
    thresh1 = cm_muscle.max() / 2.0 if cm_muscle.size else 1.0
    for i in range(cm_muscle.shape[0]):
        for j in range(cm_muscle.shape[1]):
            val = int(cm_muscle[i, j])
            ax1.text(
                j, i, str(val),
                ha="center", va="center",
                color="white" if val > thresh1 else "#111827",
                fontsize=13.5, fontweight="bold",
            )
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=11.5)

    short_actions = ["Повысить", "Закрепить", "Deload"]
    im2 = ax2.imshow(cm_action, cmap="Blues")
    ax2.set_title("Матрица ошибок: нагрузка", fontsize=14, fontweight="bold", pad=10)
    ax2.set_xticks(range(len(short_actions)))
    ax2.set_yticks(range(len(short_actions)))
    ax2.set_xticklabels(short_actions, rotation=18, ha="right", fontsize=12)
    ax2.set_yticklabels(short_actions, fontsize=12)
    ax2.set_xlabel("Предсказание", fontsize=13)
    ax2.set_ylabel("Истина", fontsize=13)
    thresh2 = cm_action.max() / 2.0 if cm_action.size else 1.0
    for i in range(cm_action.shape[0]):
        for j in range(cm_action.shape[1]):
            val = int(cm_action[i, j])
            ax2.text(
                j, i, str(val),
                ha="center", va="center",
                color="white" if val > thresh2 else "#111827",
                fontsize=14, fontweight="bold",
            )
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.ax.tick_params(labelsize=11.5)

    cm_path = diagrams_dir / "nn_confusion_matrix.png"
    fig.tight_layout(pad=1.8)
    fig.savefig(cm_path, dpi=200, facecolor="#ffffff")
    plt.close(fig)

    return {"curves": curves_path, "confusion": cm_path}


def _render_baselines_plot(metrics: dict, diagrams_dir: Path) -> Path:
    diagrams_dir.mkdir(parents=True, exist_ok=True)
    baselines = metrics.get("baselines", {})
    lr = baselines.get("LogisticRegression", {})
    rf = baselines.get("RandomForest", {})
    ridge = baselines.get("Ridge", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.9), dpi=200)

    names_cls = ["LogReg", "Random\nForest", "Workout\nDiaryNet"]
    acc_m = [lr.get("muscle_accuracy", 0) * 100, rf.get("muscle_accuracy", 0) * 100, metrics["muscle_accuracy"] * 100]
    acc_a = [lr.get("action_accuracy", 0) * 100, rf.get("action_accuracy", 0) * 100, metrics["action_accuracy"] * 100]
    x = np.arange(len(names_cls))
    w = 0.36
    ax1.bar(x - w / 2, acc_m, width=w, label="Мышцы (%)", color="#262624")
    ax1.bar(x + w / 2, acc_a, width=w, label="Нагрузка (%)", color="#d97757")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names_cls, fontsize=12)
    ax1.set_ylim(75, 106.5)
    ax1.set_ylabel("Accuracy (%)", fontsize=13)
    ax1.set_title("Сравнение классификаторов (val)", fontsize=14, fontweight="bold", pad=12)
    ax1.tick_params(axis="y", labelsize=11.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=11.5, loc="lower right")
    for i, (vm, va) in enumerate(zip(acc_m, acc_a)):
        ax1.text(i - w / 2, vm + 0.6, f"{vm:.1f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax1.text(i + w / 2, va + 0.6, f"{va:.1f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

    names_reg = ["Ridge", "Random\nForest", "Workout\nDiaryNet"]
    maes = [ridge.get("next_1rm_mae_kg", 0), rf.get("next_1rm_mae_kg", 0), metrics["next_1rm_mae_kg"]]
    colors_reg = ["#7a766e", "#262624", "#d97757"]
    bars = ax2.bar(names_reg, maes, width=0.52, color=colors_reg)
    ax2.set_ylim(0, max(maes) * 1.28)
    ax2.set_ylabel("MAE 1ПМ (кг) — ниже лучше", fontsize=13)
    ax2.set_title("Ошибка прогноза след. 1ПМ (val)", fontsize=14, fontweight="bold", pad=12)
    ax2.tick_params(axis="x", labelsize=12)
    ax2.tick_params(axis="y", labelsize=11.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, maes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(maes) * 0.035,
            f"{val:.2f} кг",
            ha="center", va="bottom", fontsize=12, fontweight="bold",
        )

    out_path = diagrams_dir / "nn_baselines_comparison.png"
    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def train_and_save_workout_nn(
    dataset_csv: Path = config.WORKOUT_DATASET_CSV,
    ckpt_path: Path = config.WORKOUT_NN_CKPT,
    metrics_path: Path = config.WORKOUT_NN_METRICS_PATH,
    diagrams_dir: Optional[Path] = None,
    extra_rows: Optional[list[dict]] = None,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict:
    """Train WorkoutDiaryNet from scratch on CPU, save checkpoint, metrics JSON, and figures."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = pd.read_csv(dataset_csv, encoding="utf-8")
    if extra_rows:
        df_extra = pd.DataFrame(extra_rows)
        df = pd.concat([df, df_extra], ignore_index=True)

    df = df[df["muscle_group"].isin(MUSCLE_CLASSES) & df["load_action"].isin(ACTION_CLASSES)].reset_index(drop=True)

    muscle_to_idx = {c: i for i, c in enumerate(MUSCLE_CLASSES)}
    action_to_idx = {c: i for i, c in enumerate(ACTION_CLASSES)}

    y_muscle = df["muscle_group"].map(muscle_to_idx).to_numpy(dtype=np.int64)
    y_action = df["load_action"].map(action_to_idx).to_numpy(dtype=np.int64)
    est_1rm_all = df["estimated_1rm"].to_numpy(dtype=np.float32) / 100.0
    y_1rm = (df["next_1rm_kg"].to_numpy(dtype=np.float32)) / 100.0

    strata = (df["muscle_group"] + "_" + df["load_action"]).to_numpy()
    _, counts = np.unique(strata, return_counts=True)
    strat_arg = strata if np.all(counts >= 2) else y_muscle

    idx_all = np.arange(len(df))
    idx_tr, idx_va = train_test_split(idx_all, test_size=0.20, random_state=seed, stratify=strat_arg)

    vectorizer = _build_vectorizer()
    X_text_tr = vectorizer.fit_transform(df["text"].iloc[idx_tr].astype(str).tolist()).toarray().astype(np.float32)
    X_text_va = vectorizer.transform(df["text"].iloc[idx_va].astype(str).tolist()).toarray().astype(np.float32)

    scaler = StandardScaler()
    num_all = df[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    X_num_tr = scaler.fit_transform(num_all[idx_tr]).astype(np.float32)
    X_num_va = scaler.transform(num_all[idx_va]).astype(np.float32)

    X_comb_tr = np.hstack([X_text_tr, X_num_tr])
    X_comb_va = np.hstack([X_text_va, X_num_va])
    baselines = _evaluate_baselines(
        X_comb_tr,
        X_comb_va,
        y_muscle[idx_tr],
        y_muscle[idx_va],
        y_action[idx_tr],
        y_action[idx_va],
        y_1rm[idx_tr] * 100.0,
        y_1rm[idx_va] * 100.0,
        seed=seed,
    )

    ds_tr = TensorDataset(
        torch.from_numpy(X_text_tr),
        torch.from_numpy(X_num_tr),
        torch.from_numpy(est_1rm_all[idx_tr]),
        torch.from_numpy(y_muscle[idx_tr]),
        torch.from_numpy(y_action[idx_tr]),
        torch.from_numpy(y_1rm[idx_tr]),
    )
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    t_va_text = torch.from_numpy(X_text_va)
    t_va_num = torch.from_numpy(X_num_va)
    t_va_est = torch.from_numpy(est_1rm_all[idx_va])
    t_va_m = torch.from_numpy(y_muscle[idx_va])
    t_va_a = torch.from_numpy(y_action[idx_va])
    t_va_r = torch.from_numpy(y_1rm[idx_va])

    device = torch.device("cpu")
    model = WorkoutDiaryNet(text_dim=X_text_tr.shape[1], num_dim=X_num_tr.shape[1]).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss()

    history = {"train_loss": [], "val_loss": [], "val_muscle_acc": [], "val_action_acc": []}
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _epoch in range(epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for bx_t, bx_n, b_est, bm, ba, br in loader_tr:
            optimizer.zero_grad()
            pm, pa, pr = model(bx_t.to(device), bx_n.to(device), b_est.to(device))
            loss = ce_loss(pm, bm.to(device)) + ce_loss(pa, ba.to(device)) + 4.0 * reg_loss(pr, br.to(device))
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vm, va, vr = model(t_va_text, t_va_num, t_va_est)
            val_loss = float(ce_loss(vm, t_va_m) + ce_loss(va, t_va_a) + 4.0 * reg_loss(vr, t_va_r))
            m_acc = float((vm.argmax(dim=1) == t_va_m).float().mean().item())
            a_acc = float((va.argmax(dim=1) == t_va_a).float().mean().item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        history["train_loss"].append(round(running_loss / max(1, n_batches), 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_muscle_acc"].append(round(m_acc, 4))
        history["val_action_acc"].append(round(a_acc, 4))

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vm, va, vr = model(t_va_text, t_va_num, t_va_est)
        pred_m = vm.argmax(dim=1).numpy()
        pred_a = va.argmax(dim=1).numpy()
        pred_1rm_kg = vr.numpy() * 100.0
        true_1rm_kg = y_1rm[idx_va] * 100.0

    cm_m = confusion_matrix(y_muscle[idx_va], pred_m, labels=list(range(len(MUSCLE_CLASSES))))
    cm_a = confusion_matrix(y_action[idx_va], pred_a, labels=list(range(len(ACTION_CLASSES))))

    metrics = {
        "model_name": "WorkoutDiaryNet (PyTorch Residual Multi-Task MLP)",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": str(dataset_csv),
        "total_samples": int(len(df)),
        "extra_diary_samples": int(len(extra_rows or [])),
        "train_size": int(len(idx_tr)),
        "val_size": int(len(idx_va)),
        "epochs": int(epochs),
        "text_dim": int(X_text_tr.shape[1]),
        "num_dim": int(X_num_tr.shape[1]),
        "param_count": int(param_count),
        "muscle_accuracy": round(float(accuracy_score(y_muscle[idx_va], pred_m)), 4),
        "muscle_macro_f1": round(float(f1_score(y_muscle[idx_va], pred_m, average="macro")), 4),
        "action_accuracy": round(float(accuracy_score(y_action[idx_va], pred_a)), 4),
        "action_macro_f1": round(float(f1_score(y_action[idx_va], pred_a, average="macro")), 4),
        "next_1rm_mae_kg": round(float(mean_absolute_error(true_1rm_kg, pred_1rm_kg)), 2),
        "next_1rm_r2": round(float(r2_score(true_1rm_kg, pred_1rm_kg)), 4),
        "baselines": baselines,
        "muscle_confusion_matrix": cm_m.tolist(),
        "action_confusion_matrix": cm_a.tolist(),
        "history": history,
    }

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "text_dim": int(X_text_tr.shape[1]),
            "num_dim": int(X_num_tr.shape[1]),
            "vectorizer": vectorizer,
            "scaler": scaler,
            "muscle_classes": MUSCLE_CLASSES,
            "action_classes": ACTION_CLASSES,
            "metrics": metrics,
        },
        ckpt_path,
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    diag_dir = diagrams_dir or (config.ASSETS_DIR / "diagrams")
    _render_training_plots(history, cm_m, cm_a, diag_dir)
    _render_baselines_plot(metrics, diag_dir)
    return metrics


class WorkoutNNBundle:
    """Loaded inference wrapper around WorkoutDiaryNet + TF-IDF + StandardScaler."""

    def __init__(self, ckpt_path: Path):
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.text_dim: int = int(payload["text_dim"])
        self.num_dim: int = int(payload["num_dim"])
        self.vectorizer: FeatureUnion = payload["vectorizer"]
        self.scaler: StandardScaler = payload["scaler"]
        self.muscle_classes: list[str] = list(payload["muscle_classes"])
        self.action_classes: list[str] = list(payload["action_classes"])
        self.metrics: dict = dict(payload.get("metrics", {}))

        self.model = WorkoutDiaryNet(
            text_dim=self.text_dim,
            num_dim=self.num_dim,
            n_muscles=len(self.muscle_classes),
            n_actions=len(self.action_classes),
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

    @classmethod
    def load(cls, ckpt_path: Path = config.WORKOUT_NN_CKPT) -> "WorkoutNNBundle":
        return cls(ckpt_path)

    def predict(
        self,
        text: str,
        sets: int,
        reps: int,
        weight_kg: float,
        rpe: float = 7.5,
        prev_1rm: Optional[float] = None,
        weekly_sets: int = 10,
        sleep_hours: float = 7.5,
    ) -> dict:
        tonnage = round(float(sets) * float(reps) * float(weight_kg), 1)
        est_1rm = round(float(weight_kg), 1) if reps <= 1 else round(float(weight_kg) * (1.0 + float(reps) / 30.0), 1)
        prev_val = est_1rm if prev_1rm is None else float(prev_1rm)
        delta_1rm = round(est_1rm - prev_val, 1)

        num_vec = np.array(
            [[sets, reps, weight_kg, rpe, tonnage, est_1rm, delta_1rm, weekly_sets, sleep_hours]],
            dtype=np.float32,
        )
        x_text = self.vectorizer.transform([text]).toarray().astype(np.float32)
        x_num = self.scaler.transform(num_vec).astype(np.float32)

        with torch.no_grad():
            t_est = torch.tensor([est_1rm / 100.0], dtype=torch.float32)
            lm, la, pred_1rm_scaled = self.model(
                torch.from_numpy(x_text),
                torch.from_numpy(x_num),
                t_est,
            )
            probs_m = torch.softmax(lm, dim=1)[0].numpy()
            probs_a = torch.softmax(la, dim=1)[0].numpy()
            pred_next_1rm = round(float(pred_1rm_scaled.item()) * 100.0, 1)

        idx_m = int(np.argmax(probs_m))
        idx_a = int(np.argmax(probs_a))

        return {
            "muscle_group": self.muscle_classes[idx_m],
            "muscle_confidence": round(float(probs_m[idx_m]), 4),
            "muscle_probs": {c: round(float(p), 4) for c, p in zip(self.muscle_classes, probs_m)},
            "load_action": self.action_classes[idx_a],
            "action_confidence": round(float(probs_a[idx_a]), 4),
            "action_probs": {c: round(float(p), 4) for c, p in zip(self.action_classes, probs_a)},
            "predicted_next_1rm_kg": max(5.0, pred_next_1rm),
            "estimated_1rm_kg": est_1rm,
            "tonnage_kg": tonnage,
        }
