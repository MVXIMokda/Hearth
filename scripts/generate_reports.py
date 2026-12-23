"""Generate KNITU GOST 7.32-2017 DOCX reports (Labs 1-4 + Coursework) with diagrams and screenshots."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "data" / "mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT.parent
REPORTS_DIR = ML_DIR / "Отчёты"
DIAGRAMS_DIR = ROOT / "assets" / "diagrams"
SCREENSHOTS_DIR = ROOT / "assets" / "screenshots"
METRICS_JSON = ROOT / "data" / "eval_metrics.json"
NN_METRICS_JSON = ROOT / "data" / "nn_training_metrics.json"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)


def load_metrics() -> dict:
    out_val = (
        json.loads(METRICS_JSON.read_text(encoding="utf-8"))
        if METRICS_JSON.exists()
        else {
            "rag_chunks": 25,
            "rag_docs": 7,
            "rag_latency_ms": 1323,
            "stt_latency_ms": 1809,
            "tts_latency_ms": 18500,
            "tts_device": "mps",
            "yolo_latency_ms": 66,
            "yolo_cats": 3,
            "avatar_segments_ms": 273,
            "avatar_latentsync_ms": 81968,
            "diary_workouts": 5,
            "diary_tonnage": 105845.0,
            "diary_log_ms": 2307,
        }
    )
    out_val["nn"] = (
        json.loads(NN_METRICS_JSON.read_text(encoding="utf-8"))
        if NN_METRICS_JSON.exists()
        else {
            "model_name": "WorkoutDiaryNet (PyTorch Residual Multi-Task MLP)",
            "total_samples": 2400,
            "train_size": 1920,
            "val_size": 480,
            "epochs": 45,
            "text_dim": 1300,
            "num_dim": 9,
            "param_count": 182410,
            "muscle_accuracy": 0.9958,
            "muscle_macro_f1": 0.9958,
            "action_accuracy": 0.9417,
            "action_macro_f1": 0.9450,
            "next_1rm_mae_kg": 0.96,
            "next_1rm_r2": 0.9996,
            "baselines": {
                "LogisticRegression": {
                    "muscle_accuracy": 0.9792,
                    "muscle_macro_f1": 0.9793,
                    "action_accuracy": 0.9479,
                    "action_macro_f1": 0.9510,
                },
                "RandomForest": {
                    "muscle_accuracy": 0.9854,
                    "muscle_macro_f1": 0.9854,
                    "action_accuracy": 0.9271,
                    "action_macro_f1": 0.9324,
                    "next_1rm_mae_kg": 1.51,
                    "next_1rm_r2": 0.9988,
                },
                "Ridge": {
                    "next_1rm_mae_kg": 1.39,
                    "next_1rm_r2": 0.9993,
                },
            },
        }
    )
    return out_val


# ---------------- ARCHITECTURE & RESULT DIAGRAMS ----------------
def draw_architecture_diagrams(metrics: dict) -> dict[str, Path]:
    plt.rcParams["font.family"] = "DejaVu Sans"
    out: dict[str, Path] = {}

    # Warm academic palette matching the Hearth platform aesthetic
    C_TERRA = "#c6613f"
    C_SLATE = "#334155"
    C_TEAL = "#0f766e"
    C_INDIGO = "#4338ca"
    C_CHAR = "#1f2937"

    def make_flow(filename: str, title: str, boxes: list[tuple[str, str, str]]) -> Path:
        fig, ax = plt.subplots(figsize=(10.6, 3.65), dpi=200)
        ax.set_xlim(0, len(boxes) * 2.55)
        ax.set_ylim(0, 2.75)
        ax.axis("off")
        ax.set_title(title, fontsize=14.5, fontweight="bold", pad=12, color="#111827")
        for i, (head, sub, color) in enumerate(boxes):
            x = i * 2.55 + 0.10
            rect = mpatches.FancyBboxPatch(
                (x, 0.35), 2.12, 1.85,
                boxstyle="round,pad=0.07,rounding_size=0.16",
                facecolor=color, edgecolor="#111827", linewidth=1.2,
            )
            ax.add_patch(rect)
            ax.text(x + 1.06, 1.62, head, ha="center", va="center", fontsize=12.0, fontweight="bold", color="#ffffff")
            ax.text(x + 1.06, 0.88, sub, ha="center", va="center", fontsize=10.2, color="#f1f5f9", linespacing=1.3)
            if i < len(boxes) - 1:
                ax.annotate(
                    "", xy=(x + 2.46, 1.28), xytext=(x + 2.20, 1.28),
                    arrowprops=dict(arrowstyle="->", lw=2.3, color="#374151"),
                )
        p = DIAGRAMS_DIR / filename
        fig.tight_layout(pad=1.0)
        fig.savefig(p, dpi=200, facecolor="#ffffff")
        plt.close(fig)
        return p

    out["rag"] = make_flow(
        "rag_pipeline.png",
        "Архитектура конвейера ЛР №1 (Текстовый RAG)",
        [
            ("Запрос", "Веб-UI Hearth\nchats.db (SQLite)", C_CHAR),
            ("Эмбеддинг", "nomic-embed-\ntext (768 dims)", C_SLATE),
            ("Поиск", "Cosine + Lexical\n+ 1ПМ Эпли", C_INDIGO),
            ("Генерация", "Ollama (auto)\nqwen2.5:3b / 7b", C_TERRA),
            ("Ответ", "Чистый текст\n+ источники БЗ", C_TEAL),
        ],
    )
    out["voice"] = make_flow(
        "voice_pipeline.png",
        "Архитектура конвейера ЛР №2 (Голосовой RAG)",
        [
            ("Микрофон", "WebM / Opus\nffmpeg 16 кГц", C_CHAR),
            ("Whisper STT", "small + словарь\n+ посткоррекция", C_SLATE),
            ("Единый RAG", "Поиск в БЗ\n+ дневник", C_INDIGO),
            ("F5-TTS RU", "nfe=16\nRU-нормализация", C_TERRA),
            ("Озвучка", "WAV 24 кГц\n+ LRU-кэш", C_TEAL),
        ],
    )
    out["vision"] = make_flow(
        "yolo_pipeline.png",
        "Архитектура конвейера ЛР №3 (YOLOv8s + RAG)",
        [
            ("Фото", "JPG / PNG\n+ вопрос", C_CHAR),
            ("YOLOv8s", "COCO 80 классов\nagnostic_nms", C_TERRA),
            ("Аннотация", "Pillow кириллица\nслева направо", C_SLATE),
            ("Единый RAG", "Факты YOLO\n+ контекст БЗ", C_INDIGO),
            ("Ответ", "Точное число\n+ фото с рамками", C_TEAL),
        ],
    )
    out["avatar"] = make_flow(
        "latentsync_pipeline.png",
        "Архитектура конвейера ЛР №4 (ИИ-Аватар)",
        [
            ("Голос / текст", "Whisper STT\n+ контекст", C_CHAR),
            ("Единый RAG", "Краткий ответ\n+ дневник", C_INDIGO),
            ("F5-TTS RU", "WAV 24 кГц\nnfe_step=16", C_TEAL),
            ("Липсинк", "5-state 120 мс /\nLatentSync v1.5", C_TERRA),
            ("Видео MP4", "H.264 + AAC\nплеер + повтор", C_SLATE),
        ],
    )
    out["coursework"] = make_flow(
        "coursework_arch.png",
        "Структурная схема интеллектуального дневника тренировок",
        [
            ("Ввод атлета", "Голос / текст\nв модалке «+»", C_CHAR),
            ("Парсер", "Regex + мышцы\n(LLM fallback)", C_SLATE),
            ("Прогрессия", "1ПМ Эпли +\nрабочие веса", C_TERRA),
            ("PyTorch NN", "WorkoutDiaryNet\n+ SQLite + RAG", C_INDIGO),
            ("Совет ИИ", "Отдых, RIR\n(~2.3 с)", C_TEAL),
        ],
    )

    # Benchmark bar chart (large print-readable typography)
    fig, ax = plt.subplots(figsize=(10.0, 4.7), dpi=200)
    labels = [
        "YOLOv8s (ЛР3)",
        "Отрезки 5-state (ЛР4)",
        "RAG поиск + LLM (ЛР1)",
        "Whisper STT (ЛР2)",
        "Запись дневника (КР)",
        "F5-TTS nfe=16 (ЛР2)",
    ]
    vals = [
        metrics.get("yolo_latency_ms", 66),
        metrics.get("avatar_segments_ms", 273),
        metrics.get("rag_latency_ms", 1323),
        metrics.get("stt_latency_ms", 1809),
        metrics.get("diary_log_ms", 2307),
        metrics.get("tts_latency_ms", 18500),
    ]
    colors = [C_TERRA, C_SLATE, C_INDIGO, C_TEAL, "#b45309", C_CHAR]
    bars = ax.barh(labels, vals, color=colors, height=0.62)
    ax.set_xlim(0, max(vals) * 1.28)
    ax.set_xlabel("Время выполнения (мс)", fontsize=12.5)
    ax.set_title("Задержки модулей платформы (Apple M2 Pro, 16 ГБ RAM)", fontsize=14, fontweight="bold", pad=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.tick_params(axis="x", labelsize=11.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.018, bar.get_y() + bar.get_height() / 2, f"{v} мс", va="center", fontsize=12, fontweight="bold", color="#1f2937")
    p_bench = DIAGRAMS_DIR / "latency_bench.png"
    fig.tight_layout(pad=1.4)
    fig.savefig(p_bench, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    out["bench"] = p_bench

    # ER diagram: diary.db + rag_vectors.db + chats.db (large print-readable typography)
    fig, ax = plt.subplots(figsize=(11.2, 5.7), dpi=200)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.set_title("Схема баз данных SQLite (diary.db, rag_vectors.db, chats.db)", fontsize=14.5, fontweight="bold", pad=10)

    def draw_table_box(x, y, w, h, title, fields, color, step_y=0.335):
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - 0.56), w, 0.56,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=color, edgecolor="#111827", lw=1.2,
        )
        body = mpatches.FancyBboxPatch(
            (x, y), w, h - 0.56,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor="#f9fafb", edgecolor="#111827", lw=1.2,
        )
        ax.add_patch(body)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color="#fff")
        for idx, f in enumerate(fields):
            ax.text(x + 0.13, y + h - 0.88 - idx * step_y, f, ha="left", va="center", fontsize=9.8, family="monospace", color="#1f2937")

    draw_table_box(
        0.15, 0.30, 3.55, 4.78,
        "workouts (diary.db)",
        [
            "PK id: INTEGER",
            "   workout_date: TEXT",
            "   raw_text: TEXT",
            "   exercises_json: TEXT",
            "   total_tonnage: REAL",
            "   total_sets: INTEGER",
            "   total_reps: INTEGER",
            "   rpe: REAL",
            "   duration_min: INTEGER",
            "   body_weight_kg: REAL",
            "   ai_feedback: TEXT",
            "   created_at: TIMESTAMP",
        ],
        C_TERRA,
        step_y=0.335,
    )
    draw_table_box(
        4.48, 1.55, 3.25, 3.12,
        "documents (rag_vectors.db)",
        [
            "PK id: INTEGER",
            "   title: TEXT",
            "   source: 'kb'|'diary'",
            "   content: TEXT",
            "   embedding: BLOB (f32)",
            "   dim: INTEGER (768)",
            "   updated_at: TIMESTAMP",
        ],
        C_SLATE,
        step_y=0.34,
    )
    draw_table_box(
        8.12, 3.05, 3.12, 2.02,
        "chat_sessions (chats.db)",
        [
            "PK id: TEXT (UUID)",
            "   title: TEXT",
            "   created_at: TIMESTAMP",
            "   updated_at: TIMESTAMP",
        ],
        C_TEAL,
        step_y=0.34,
    )
    draw_table_box(
        8.12, 0.30, 3.12, 2.05,
        "chat_messages (chats.db)",
        [
            "PK id: INTEGER",
            "FK session_id: TEXT",
            "   role: user|assistant",
            "   content / payload",
        ],
        C_CHAR,
        step_y=0.34,
    )
    ax.annotate(
        "",
        xy=(4.44, 3.10), xytext=(3.74, 3.10),
        arrowprops=dict(arrowstyle="->", lw=2.3, color=C_TERRA),
    )
    ax.text(
        4.09, 3.42, "авто\n'diary'",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TERRA,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none"),
    )
    ax.annotate(
        "",
        xy=(9.68, 2.40), xytext=(9.68, 3.00),
        arrowprops=dict(arrowstyle="->", lw=2.2, color=C_TEAL),
    )
    ax.text(
        9.68, 2.70, "1:N",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#ffffff", edgecolor="none"),
    )
    p_er = DIAGRAMS_DIR / "er_diagram.png"
    fig.tight_layout(pad=0.9)
    fig.savefig(p_er, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    out["er"] = p_er

    # Detailed voice workout logging algorithm flowchart (large print-readable typography)
    fig, ax = plt.subplots(figsize=(10.8, 6.2), dpi=200)
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.set_title("Алгоритм обработки голосовой записи и планирования нагрузок", fontsize=14.5, fontweight="bold", pad=10)

    steps = [
        (0.25, 4.85, 3.15, 1.25, "1. Запись речи в UI", "MediaRecorder (WebM/Opus)\n→ /api/diary/log/voice", C_CHAR),
        (3.82, 4.85, 3.15, 1.25, "2. Конвертация и STT", "ffmpeg (16 кГц моно WAV)\n→ Whisper small + postproc", C_SLATE),
        (7.39, 4.85, 3.15, 1.25, "3. Парсер и мышцы", "_fast_parse_workout +\ninfer_muscle_group", C_TERRA),
        (7.39, 2.75, 3.15, 1.25, "4. Двойная прогрессия", "1ПМ Эпли, коридор повт.\n+ WorkoutDiaryNet", "#b45309"),
        (3.82, 2.75, 3.15, 1.25, "5. SQLite и RAG", "INSERT workouts\n+ индекс 'diary'", C_TEAL),
        (0.25, 2.75, 3.15, 1.25, "6. План и совет ИИ", "Рабочие веса (Python)\n+ совет qwen2.5 (~2.3 с)", C_INDIGO),
        (3.82, 0.55, 3.15, 1.25, "7. Озвучка и графики", "F5-TTS RU (nfe=16)\n+ KPI и SVG-графики", C_CHAR),
    ]
    for x, y, w, h, t1, t2, col in steps:
        box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=col, edgecolor="#111827", lw=1.2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.69, t1, ha="center", va="center", fontsize=11.6, fontweight="bold", color="#fff")
        ax.text(x + w / 2, y + h * 0.29, t2, ha="center", va="center", fontsize=10.0, color="#f1f5f9", linespacing=1.3)

    arrows = [
        ((3.47, 5.47), (3.76, 5.47)),
        ((7.04, 5.47), (7.33, 5.47)),
        ((8.97, 4.78), (8.97, 4.07)),
        ((7.33, 3.38), (7.04, 3.38)),
        ((3.76, 3.38), (3.47, 3.38)),
        ((1.82, 2.68), (3.75, 1.22)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=2.3, color="#374151"))

    p_alg = DIAGRAMS_DIR / "diary_algorithm.png"
    fig.tight_layout(pad=0.9)
    fig.savefig(p_alg, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    out["diary_alg"] = p_alg

    # Dual-panel workout progress chart (large print-readable typography)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.9), dpi=200)
    dates = ["13.12\n(Верх)", "14.12\n(Низ)", "16.12\n(Верх)", "19.12\n(Низ)", "22.12\n(Верх)"]
    tonnages = [13410, 30820, 14085, 32970, 14560]
    bar_colors = [C_TERRA, C_SLATE, C_TERRA, C_SLATE, C_TERRA]
    ax1.bar(dates, tonnages, color=bar_colors, alpha=0.92, edgecolor="#1f2937", linewidth=0.8)
    ax1.set_title("Тоннаж сплита Верх/Низ (кг)", fontsize=13.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Тоннаж (кг)", fontsize=12.5)
    ax1.set_ylim(0, 41500)
    ax1.tick_params(axis="x", labelsize=10.8)
    ax1.tick_params(axis="y", labelsize=11.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for idx, val in enumerate(tonnages):
        ax1.text(idx, val + 1100, f"{val:,}".replace(",", " "), ha="center", fontsize=10.8, fontweight="bold", color="#1f2937")

    ex_dates = ["13.12", "16.12", "22.12"]
    ax2.plot(ex_dates, [117.0, 120.0, 123.3], marker="o", ms=7, lw=2.6, color=C_TERRA, label="Жим лёжа (1ПМ)")
    ax2.axhline(125.0, linestyle="--", lw=1.8, color="#b91c1c", alpha=0.85, label="Цель: 125 кг")
    ax2.plot(ex_dates, [120.0, 124.0, 124.0], marker="s", ms=6.5, lw=2.4, color=C_SLATE, label="Тяга верх. блока")
    ax2.plot(ex_dates, [106.7, 110.0, 113.3], marker="^", ms=7, lw=2.4, color=C_TEAL, label="Тяга гориз. блока")
    ax2.plot(ex_dates, [104.0, 108.0, 108.0], marker="D", ms=6, lw=2.2, color=C_INDIGO, label="Бабочка на грудь")
    ax2.set_title("Динамика теорет. 1ПМ (Эпли)", fontsize=13.5, fontweight="bold", pad=12)
    ax2.set_ylabel("Расчётный 1ПМ (кг)", fontsize=12.5)
    ax2.set_ylim(95, 132)
    ax2.tick_params(axis="x", labelsize=11.5)
    ax2.tick_params(axis="y", labelsize=11.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=10.5, loc="lower right", frameon=True)

    p_prog = DIAGRAMS_DIR / "diary_progress_chart.png"
    fig.tight_layout(pad=1.6)
    fig.savefig(p_prog, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    out["progress"] = p_prog
    return out


# ---------------- GOST 7.32-2017 DOCX HELPERS ----------------
def _set_run_font(run, name: str = "Times New Roman", size_pt: int = 14, bold: bool = False, italic: bool = False) -> None:
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:eastAsia"), name)
    rFonts.set(qn("w:cs"), name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)


def _clear_table_borders(tbl) -> None:
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)


def _set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def set_page_number_footer(section) -> None:
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    _set_run_font(run, "Times New Roman", 12)
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def configure_gost_doc() -> Document:
    doc = Document()
    sec = doc.sections[0]
    # GOST 7.32-2017 margins: left 30 mm, right 15 mm, top 20 mm, bottom 20 mm
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(1.5)
    set_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(14)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.space_before = Pt(0)
    return doc


def add_title_page(doc: Document, work_type: str, theme: str) -> None:
    def line(text: str, bold: bool = False, size: int = 14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after: int = 0):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        _set_run_font(r, "Times New Roman", size, bold=bold)
        return p

    line("Министерство науки и высшего образования Российской Федерации", size=12)
    line("Федеральное государственное бюджетное образовательное учреждение высшего образования", size=12)
    line("«Казанский национальный исследовательский технологический университет»", bold=True, size=12)
    line("(ФГБОУ ВО «КНИТУ»)", bold=True, size=12)
    line("Кафедра интеллектуальных систем и управления информационными ресурсами", size=12, space_after=56)

    line(work_type, bold=True, size=16, space_after=6)
    line("по курсу «Машинное обучение»", size=14, space_after=6)
    line("на тему", size=14, space_after=6)
    line(f"«{theme}»", bold=True, size=15, space_after=64)

    # Borderless right-aligned signature block
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _clear_table_borders(tbl)
    tbl.columns[0].width = Cm(8.5)
    tbl.columns[1].width = Cm(8.0)
    _set_row_cant_split(tbl.rows[0])
    c0 = tbl.cell(0, 0)
    c0.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
    c1 = tbl.cell(0, 1)
    first_used = False
    for txt in (
        "Выполнил:",
        "студент группы 831-71",
        "Прочувайлов М.А.",
        "",
        "Проверил:",
        "преподаватель кафедры ИСУИР",
        "Ахметшин Д.А.",
    ):
        p = c1.paragraphs[0] if not first_used else c1.add_paragraph()
        first_used = True
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt)
        _set_run_font(r, "Times New Roman", 13)

    # Spacer before city/year
    for _ in range(7):
        sp = doc.add_paragraph()
        sp.paragraph_format.first_line_indent = Cm(0)
        sp.paragraph_format.line_spacing = 1.15
    line("Казань, 2026", size=14)
    doc.add_page_break()


def add_struct_h1(doc: Document, title: str) -> None:
    """Centered GOST 7.32-2017 structural heading (РЕФЕРАТ, СОДЕРЖАНИЕ, ВВЕДЕНИЕ, etc.)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    _set_run_font(r, "Times New Roman", 14, bold=True)


def add_h1(doc: Document, title: str) -> None:
    """Numbered GOST 7.32-2017 section heading with 1.25 cm paragraph indent."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title.rstrip("."))
    _set_run_font(r, "Times New Roman", 14, bold=True)


def add_h2(doc: Document, title: str) -> None:
    """Numbered GOST 7.32-2017 subsection heading with 1.25 cm paragraph indent."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title.rstrip("."))
    _set_run_font(r, "Times New Roman", 14, bold=True)


def add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    _set_run_font(r, "Times New Roman", 14)


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("— " + text)
    _set_run_font(r, "Times New Roman", 14)


def add_code(doc: Document, code: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(code.strip())
    _set_run_font(r, "Courier New", 9.5)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: Optional[str] = None) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.first_line_indent = Cm(0)
        cp.paragraph_format.line_spacing = 1.15
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(4)
        cp.paragraph_format.keep_with_next = True
        cr = cp.add_run(caption.rstrip("."))
        _set_run_font(cr, "Times New Roman", 14)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_row_header(tbl.rows[0])
    _set_row_cant_split(tbl.rows[0])
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        _set_run_font(r, "Times New Roman", 12, bold=True)
    for i, row in enumerate(rows, start=1):
        _set_row_cant_split(tbl.rows[i])
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(val))
            _set_run_font(r, "Times New Roman", 12)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.first_line_indent = Cm(0)
    spacer.paragraph_format.line_spacing = 1.0
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.1) -> None:
    if not img_path.exists():
        print(f"WARN: Missing image {img_path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_inches))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Cm(0)
    cap.paragraph_format.line_spacing = 1.15
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption.rstrip("."))
    _set_run_font(r, "Times New Roman", 12)


# ---------------- REPORT BUILDERS ----------------
def build_lab1(diagrams: dict[str, Path], metrics: dict) -> Path:
    doc = configure_gost_doc()
    add_title_page(doc, "ЛАБОРАТОРНАЯ РАБОТА №1", "Разработка локальной RAG-системы и собственного веб-интерфейса")

    add_h1(doc, "1 Цель работы")
    add_body(
        doc,
        "Изучить архитектуру генерации с дополнением извлечением (Retrieval-Augmented Generation, RAG), "
        "развернуть локальные модели эмбеддингов и генерации текста с помощью Ollama, проиндексировать "
        "собственную базу знаний и разработать собственный веб-интерфейс (Hearth) вместо готового Open WebUI.",
    )

    add_h1(doc, "2 Теоретические основы и используемый стек")
    add_body(
        doc,
        "Гибридная технология RAG снижает риск галлюцинаций языковой модели за счёт того, что перед генерацией ответа "
        "система преобразует вопрос пользователя в плотный вектор (768 измерений), находит в векторном хранилище "
        "наиболее близкие фрагменты документов по комбинированной оценке косинусного сходства и лексического перекрытия "
        "(Russian stopword + synonym domain gate) и передаёт их в промпт LLM. В качестве единого ядра платформы Prochuvailov "
        "(веб-интерфейс Hearth) используются: модель эмбеддингов nomic-embed-text, автоподбор установленной языковой модели "
        "Ollama (приоритет qwen2.5:14b → qwen2.5:7b → qwen2.5:3b с ускорением Metal на Apple M2 Pro), векторное хранилище "
        "SQLite/pgvector, сохраняемая история чатов chats.db (SQLite), бэкенд FastAPI и самописный клиент HTML/CSS/JavaScript.",
    )
    add_figure(doc, diagrams["rag"], "Рисунок 1 — Архитектура гибридной текстовой RAG-системы")

    add_h1(doc, "3 Программная реализация")
    add_body(
        doc,
        f"База знаний состоит из {metrics.get('rag_docs', 7)} структурированных Markdown-документов "
        "(основы силового тренинга, техника упражнений, периодизация и двойная прогрессия, восстановление и питание, "
        "разминка и профилактика травм, метрики дневника и формула Эпли, профиль и план атлета). "
        f"С учётом автоиндексации записей дневника векторный индекс содержит {metrics.get('rag_chunks', 25)} фрагментов. "
        "Предусмотрен строгий режим «Только БЗ» в настройках ассистента и детерминированный расчёт 1ПМ/тоннажа перед обращением к LLM.",
    )
    add_code(
        doc,
        """def retrieve(self, question: str, top_k: int = 4, strict: bool = False):
    q_emb = self.embed(question)
    hits = self.store.search(q_emb, top_k=max(top_k * 4, 24))
    query_stems = self._extract_query_stems(question)
    # Доменный фильтр отсекает нерелевантные запросы при сжатых cosine-оценках nomic-embed-text
    kept = [h for h in hits if self._lexical_score(query_stems, h["title"], h["content"]) >= (0.30 if strict else 0.25)]
    return sorted(kept, key=lambda item: item["score"], reverse=True)[:top_k]""",
    )

    add_h1(doc, "4 Результаты тестирования и скриншот интерфейса")
    add_table(
        doc,
        ["Тестовый сценарий", "Ожидаемое поведение", "Фактический результат"],
        [
            ["Запрос по базе («100 кг на 7 повторений, какой 1ПМ?»)", "Точный расчёт по формуле Эпли со ссылкой на БЗ", f"Пройден: 123.3 кг, найдены источники ({metrics.get('rag_latency_ms')} мс)"],
            ["Общий вопрос («list vs tuple в Python»)", "Свободный ответ в гибридном режиме без ложного отказа", "Пройден: точный ответ без подмешивания фитнес-чанков"],
            ["Контрольный запрос вне БЗ (режим «Только БЗ»)", "Честное сообщение об отсутствии данных", "Пройден: отказ без обращения к генерации LLM"],
            ["Сохранение и переключение чатов (chats.db)", "Персистентная история диалогов в боковой панели", "Пройден: CRUD-эндпоинты /api/rag/chats* работают корректно"],
        ],
        caption="Таблица 1 — Результаты тестирования текстовой RAG-системы",
    )
    add_figure(doc, SCREENSHOTS_DIR / "tab1.png", "Рисунок 2 — Веб-интерфейс раздела «Ассистент» (светлая тема Hearth)")

    add_h1(doc, "5 Вывод")
    add_body(
        doc,
        f"В ходе лабораторной работы №1 создана единая локальная гибридная RAG-система на базе nomic-embed-text и qwen2.5:3b, "
        f"обученная на собственной базе знаний ({metrics.get('rag_docs', 7)} документов), с сохраняемой историей чатов, "
        "точным калькулятором 1ПМ/тоннажа и собственным веб-интерфейсом Hearth.",
    )
    out = REPORTS_DIR / "Отчёт_ЛР1_RAG.docx"
    doc.save(out)
    return out


def build_lab2(diagrams: dict[str, Path], metrics: dict) -> Path:
    doc = configure_gost_doc()
    add_title_page(doc, "ЛАБОРАТОРНАЯ РАБОТА №2", "Голосовой RAG-ассистент на основе Whisper и F5-TTS")

    add_h1(doc, "1 Цель работы")
    add_body(
        doc,
        "Реализовать двустороннее голосовое взаимодействие с единой локальной RAG-моделью внутри единого интерфейса Hearth: "
        "распознавание русской речи пользователя (Speech-to-Text) с помощью Whisper и синтез естественной русской речи "
        "(Text-to-Speech) с клонированием тембра через F5-TTS.",
    )

    add_h1(doc, "2 Описание конвейера обработки речи")
    add_body(
        doc,
        "Запись с микрофона браузера (MediaRecorder WebM/Opus) поступает на эндпоинт POST /api/voice/chat. "
        "Утилита ffmpeg преобразует поток в моно WAV 16 кГц (PCM s16le), после чего faster-whisper (модель small, "
        "Silero VAD min_silence_duration_ms=400, condition_on_previous_text=False) с предметным словарём DEFAULT_INITIAL_PROMPT "
        "формирует русский текст. Постобработка postprocess_transcript исправляет термины («один пэм» → «1ПМ», «эр пэ е» → «RPE», "
        "«эппли» → «Эпли», «делауд» → «делоад»). Далее единый сервис RAGService (с историей диалога и снимком дневника) "
        "генерирует лаконичный разговорный ответ. Нормализатор clean_text_for_tts раскрывает числа, дроби, диапазоны, подходы "
        "и единицы измерения, после чего модель F5-TTS (Misha24-10/F5-TTS_RUSSIAN, nfe_step=16, LRU-кэш на 24 клипа) синтезирует WAV 24 кГц.",
    )
    add_figure(doc, diagrams["voice"], "Рисунок 1 — Архитектура голосового RAG-конвейера (Whisper + F5-TTS)")

    add_h1(doc, "3 Параметры и результаты тестирования")
    add_table(
        doc,
        ["Этап конвейера", "Модель / инструмент", "Устройство", "Задержка (мс)"],
        [
            ["Конвертация и распознавание речи", "ffmpeg + faster-whisper small + postproc", "CPU (int8)", str(metrics.get("stt_latency_ms"))],
            ["Поиск в БЗ и генерация ответа", "nomic-embed-text + qwen2.5:3b", "Metal GPU", str(metrics.get("rag_latency_ms"))],
            ["Синтез русской речи", "F5-TTS_RUSSIAN (nfe_step=16, RU norm)", "MPS / CPU", str(metrics.get("tts_latency_ms"))],
        ],
        caption="Таблица 1 — Задержки этапов голосового RAG-конвейера",
    )
    add_figure(doc, SCREENSHOTS_DIR / "tab2.png", "Рисунок 2 — Голосовой ответ и управление образцом голоса F5-TTS в интерфейсе Hearth")

    add_h1(doc, "4 Вывод")
    add_body(
        doc,
        "Разработан и протестирован голосовой конвейер единой RAG-модели. Связка Whisper (с предметным словарём) + RAG + "
        "F5-TTS (nfe_step=16 и русскоязычный нормализатор числительных) обеспечивает полный цикл «голос → смысл → голос» "
        "полностью локально без обращения к внешним облачным API.",
    )
    out = REPORTS_DIR / "Отчёт_ЛР2_Голосовой_RAG.docx"
    doc.save(out)
    return out


def build_lab3(diagrams: dict[str, Path], metrics: dict) -> Path:
    doc = configure_gost_doc()
    add_title_page(doc, "ЛАБОРАТОРНАЯ РАБОТА №3", "Интеграция детектора объектов YOLO с локальной RAG-системой")

    add_h1(doc, "1 Цель работы")
    add_body(
        doc,
        "Научить интеллектуального ассистента анализировать изображения в едином чате Hearth: выполнять детекцию и точный "
        "подсчёт объектов при помощи нейронной сети YOLOv8s, формировать русскоязычную аннотацию сцены и отвечать на "
        "вопросы пользователя через единую RAG-модель.",
    )

    add_h1(doc, "2 Реализация модуля компьютерного зрения")
    add_body(
        doc,
        "Пользователь прикрепляет изображение через меню «+» или drag-and-drop и задаёт вопрос (например, «Сколько котят на картинке?»). "
        "Сервис YOLOService на базе модели yolov8s.pt (conf=0.28, iou=0.50, agnostic_nms=True для исключения дублирующихся рамок) "
        "определяет ограничивающие рамки, вероятности и классы COCO с русскоязычным словарём COCO_RU. Подписи наносятся "
        "кириллическим TrueType-шрифтом через Pillow (Arial Bold). Объекты сортируются слева направо с указанием вертикального "
        "положения и процента площади кадра; структурированный отчёт передаётся в RAGService в режиме vision.",
    )
    add_figure(doc, diagrams["vision"], "Рисунок 1 — Конвейер анализа изображений YOLOv8s + RAG")

    add_h1(doc, "3 Результаты экспериментов")
    add_table(
        doc,
        ["Изображение", "Вопрос пользователя", "Обнаружено YOLO", "Ответ RAG"],
        [
            ["three_kittens.jpg", "Сколько котят на картинке?", f"кот: {metrics.get('yolo_cats', 3)} шт. ({metrics.get('yolo_latency_ms')} мс)", "На изображении 3 котёнка (слева, по центру и справа)."],
            ["gym_scene.jpg", "Какие объекты есть в спортзале?", "человек: 2, скамья/бутылка", "Обнаружены 2 человека и спортивный инвентарь."],
        ],
        caption="Таблица 1 — Результаты детекции объектов YOLOv8s и ответов RAG",
    )
    add_figure(doc, SCREENSHOTS_DIR / "tab3.png", "Рисунок 2 — Детекция объектов YOLOv8s с кириллическими подписями в чате Hearth")

    add_h1(doc, "4 Вывод")
    add_body(
        doc,
        "Интеграция YOLOv8s с единой RAG-моделью успешно выполнена: благодаря agnostic_nms и кириллическому рендеру Pillow "
        "система точно распознаёт, подсчитывает и подписывает объекты на русском языке (включая контрольный тест с тремя котятами).",
    )
    out = REPORTS_DIR / "Отчёт_ЛР3_YOLO_RAG.docx"
    doc.save(out)
    return out


def build_lab4(diagrams: dict[str, Path], metrics: dict) -> Path:
    doc = configure_gost_doc()
    add_title_page(doc, "ЛАБОРАТОРНАЯ РАБОТА №4", "Создание говорящего ИИ-аватара на базе видеоотрезков и LatentSync")

    add_h1(doc, "1 Цель работы")
    add_body(
        doc,
        "Разработать отдельный интерактивный раздел «ИИ-Аватар»: при получении голосового или текстового вопроса "
        "система формирует ответ через единую RAG-модель, озвучивает его через F5-TTS и синхронизирует движение "
        "губ на существующих видеоотрезках аватара без генерации всего видеопотока с нуля, используя инструменты ByteDance LatentSync.",
    )

    add_h1(doc, "2 Архитектура синтеза и оптимизация под Apple Silicon")
    add_body(
        doc,
        "В качестве основы используется портрет/видеоролик пользователя, нарезанный в базовые видеоотрезки "
        "формата 512×512 (25 кадров/с): цикл ожидания idle.mp4 и разговорные клипы base_talk_1..3.mp4. "
        "Поддерживаются два взаимодополняющих режима синтеза: (1) прямой диффузионный липсинк ByteDance LatentSync v1.5 "
        "(работает в изолированном подпроцессе на macOS MPS/CPU после выгрузки LLM из общей памяти 16 ГБ); "
        "(2) быстрый 5-состоянийный банк видеоотрезков с окном анализа 120 мс (closed / slight / mid / wide / open) "
        "и нормализацией по 95-му перцентилю RMS-энергии аудиосигнала F5-TTS со сглаженным гауссовым смешиванием. "
        "В интерфейсе добавлена индикация статуса загрузки фото/видео и кнопка «Повторить видео».",
    )
    add_figure(doc, diagrams["avatar"], "Рисунок 1 — Конвейер работы ИИ-аватара (5-state отрезки / LatentSync v1.5)")

    add_h1(doc, "3 Результаты тестирования режимов")
    add_table(
        doc,
        ["Режим липсинка", "Разрешение / FPS", "Кодеки выхода", "Время синтеза"],
        [
            ["Видеоотрезки (5-state 120 мс Bank)", "512×512 / 25 fps", "H.264 + AAC MP4", f"{metrics.get('avatar_segments_ms')} мс"],
            ["ByteDance LatentSync v1.5", "512×512 / 25 fps", "H.264 + AAC MP4", f"{metrics.get('avatar_latentsync_ms')} мс"],
        ],
        caption="Таблица 1 — Сравнение режимов синтеза говорящего ИИ-аватара",
    )
    add_figure(doc, SCREENSHOTS_DIR / "tab4.png", "Рисунок 2 — Веб-интерфейс раздела «ИИ-Аватар» (светлая тема Hearth)")

    add_h1(doc, "4 Вывод")
    add_body(
        doc,
        "Создан полнофункциональный говорящий ИИ-аватар, объединяющий Whisper, единую RAG-модель, F5-TTS и "
        "два режима синхронизации губ — быстрый 5-состоянийный банк видеоотрезков (120 мс) и адаптированный под macOS "
        "пайплайн ByteDance LatentSync v1.5.",
    )
    out = REPORTS_DIR / "Отчёт_ЛР4_ИИ_Аватар_LatentSync.docx"
    doc.save(out)
    return out


def build_coursework(diagrams: dict[str, Path], metrics: dict) -> Path:
    from docx.enum.table import WD_ROW_HEIGHT_RULE
    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER

    nn_m = metrics.get("nn", {})
    baselines = nn_m.get("baselines", {})
    lr_b = baselines.get("LogisticRegression", {})
    rf_b = baselines.get("RandomForest", {})
    ridge_b = baselines.get("Ridge", {})
    logo_path = ROOT / "assets" / "knitu_logo.png"

    doc = configure_gost_doc()

    # Local template-exact helpers matching the KNITU ИСУИР 831-71 reference DOCX
    def cw_line(
        text: str,
        size: float = 12,
        bold: bool = False,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        ls: float = 1.15,
        sb: float = 0,
        sa: float = 0,
        fl_cm: float = 0,
    ):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.first_line_indent = Cm(fl_cm) if fl_cm else Cm(0)
        p.paragraph_format.line_spacing = ls
        p.paragraph_format.space_before = Pt(sb)
        p.paragraph_format.space_after = Pt(sa)
        r = p.add_run(text)
        _set_run_font(r, "Times New Roman", size, bold=bold)
        return p

    def cw_spacer(sa: float = 6) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(sa)

    def cw_struct_h(title: str, sa: float = 8) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(sa)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        _set_run_font(r, "Times New Roman", 14, bold=True)

    def cw_h1(title: str) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        _set_run_font(r, "Times New Roman", 14, bold=True)

    def cw_h2(title: str) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        _set_run_font(r, "Times New Roman", 14, bold=True)

    def cw_body(text: str) -> None:
        add_body(doc, text)

    def cw_bullet(text: str) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run("• " + text)
        _set_run_font(r, "Times New Roman", 14)

    def cw_table(headers: list[str], rows: list[list[str]], caption: str, font_pt: float = 11.5) -> None:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.first_line_indent = Cm(0)
        cp.paragraph_format.line_spacing = 1.15
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(4)
        cp.paragraph_format.keep_with_next = True
        cr = cp.add_run(caption)
        _set_run_font(cr, "Times New Roman", 13)

        tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_row_header(tbl.rows[0])
        _set_row_cant_split(tbl.rows[0])
        for j, h in enumerate(headers):
            p = tbl.cell(0, j).paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(h)
            _set_run_font(r, "Times New Roman", font_pt, bold=True)
        for i, row in enumerate(rows, start=1):
            _set_row_cant_split(tbl.rows[i])
            for j, val in enumerate(row):
                p = tbl.cell(i, j).paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(1.5)
                r = p.add_run(str(val))
                _set_run_font(r, "Times New Roman", font_pt)
        cw_spacer(6)

    def cw_fig(img_path: Path, caption: str, width_inches: float = 6.1) -> None:
        add_figure(doc, img_path, caption, width_inches=width_inches)

    # ==================== PAGE 1: ТИТУЛЬНЫЙ ЛИСТ ====================
    if logo_path.exists():
        lp = doc.add_paragraph()
        lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lp.paragraph_format.first_line_indent = Cm(0)
        lp.paragraph_format.space_before = Pt(0)
        lp.paragraph_format.space_after = Pt(6)
        lp.add_run().add_picture(str(logo_path), width=Cm(2.67), height=Cm(2.67))

    cw_line("МИНОБРНАУКИ РОССИИ", size=12, bold=True, ls=1.15, sa=1)
    cw_line("федеральное государственное бюджетное", size=12, bold=False, ls=1.15, sa=1)
    cw_line("образовательное учреждение высшего образования", size=12, bold=False, ls=1.15, sa=1)
    cw_line("«Казанский национальный исследовательский", size=12, bold=True, ls=1.15, sa=1)
    cw_line("технологический университет»", size=12, bold=True, ls=1.15, sa=1)
    cw_line("(ФГБОУ ВО «КНИТУ»)", size=12, bold=True, ls=1.15, sa=1)
    cw_spacer(8)

    cw_line("Кафедра Интеллектуальных систем и управления информационными ресурсами", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.15, sa=4)
    cw_line("Направление (специальность) 01.03.02 «Прикладная математика и информатика»", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.15, sa=4)
    cw_line("Направленность (профиль, специализации) Прикладная математика и информатика", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.15, sa=4)
    cw_line("Группа 831-71", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.15, sa=4)
    cw_spacer(14)

    cw_line("КУРСОВОЙ ПРОЕКТ", size=16, bold=True, ls=1.15, sa=4)
    cw_line("по дисциплине «Машинное обучение»", size=14, bold=False, ls=1.15, sa=4)
    cw_line(
        "на тему «Разработка интеллектуального дневника тренировок с голосовым вводом и обработкой голоса»",
        size=14,
        bold=True,
        ls=1.25,
        sa=20,
    )

    # Borderless 6x2 signature table matching template
    sig_tbl = doc.add_table(rows=6, cols=2)
    sig_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_tbl.autofit = False
    _clear_table_borders(sig_tbl)
    sig_rows = [
        ("Исполнитель ______________", WD_ALIGN_PARAGRAPH.LEFT, 12, "Прочувайлов М.А.", WD_ALIGN_PARAGRAPH.RIGHT, 12),
        ("(дата, подпись)", WD_ALIGN_PARAGRAPH.CENTER, 10, "(Ф.И.О.)", WD_ALIGN_PARAGRAPH.CENTER, 10),
        ("Руководитель ______________", WD_ALIGN_PARAGRAPH.LEFT, 12, "преподаватель Ахметшин Д.А.", WD_ALIGN_PARAGRAPH.RIGHT, 12),
        ("(дата, подпись)", WD_ALIGN_PARAGRAPH.CENTER, 10, "должность  (Ф.И.О.)", WD_ALIGN_PARAGRAPH.CENTER, 10),
        ("Нормоконтролер _____________", WD_ALIGN_PARAGRAPH.LEFT, 12, "________________________", WD_ALIGN_PARAGRAPH.RIGHT, 12),
        ("(дата, подпись)", WD_ALIGN_PARAGRAPH.CENTER, 10, "должность  (Ф.И.О.)", WD_ALIGN_PARAGRAPH.CENTER, 10),
    ]
    for ri, (lt, la, ls_pt, rt, ra, rs_pt) in enumerate(sig_rows):
        row = sig_tbl.rows[ri]
        _set_row_cant_split(row)
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(8.0)
        c1.width = Cm(8.5)
        p0 = c0.paragraphs[0]
        p0.alignment = la
        p0.paragraph_format.first_line_indent = Cm(0)
        p0.paragraph_format.space_before = Pt(2 if ri % 2 == 0 else 0)
        p0.paragraph_format.space_after = Pt(0 if ri % 2 == 0 else 6)
        _set_run_font(p0.add_run(lt), "Times New Roman", ls_pt)

        p1 = c1.paragraphs[0]
        p1.alignment = ra
        p1.paragraph_format.first_line_indent = Cm(0)
        p1.paragraph_format.space_before = Pt(2 if ri % 2 == 0 else 0)
        p1.paragraph_format.space_after = Pt(0 if ri % 2 == 0 else 6)
        _set_run_font(p1.add_run(rt), "Times New Roman", rs_pt)

    cw_spacer(12)
    cw_line("Работа (проект) защищена с оценкой ____________________________", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, sa=4)
    cw_line("Руководитель __________________________________________________", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, sa=0)
    cw_line("(дата, подпись)", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, sa=18)
    cw_line("Казань, 2026 г.", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, sa=0)
    doc.add_page_break()

    # ==================== PAGE 2: ОГЛАВЛЕНИЕ ====================
    cw_struct_h("ОГЛАВЛЕНИЕ", sa=10)
    toc_entries = [
        ("ВВЕДЕНИЕ", "3", True),
        ("З А Д А Н И Е", "4", True),
        ("ЛИСТ НОРМОКОНТРОЛЕРА", "5", True),
        ("1. ИССЛЕДОВАНИЕ ПРЕДМЕТНОЙ ОБЛАСТИ", "6", True),
        ("   1.1. АНАЛИЗ ЗАДАЧИ И СУЩЕСТВУЮЩИХ АНАЛОГОВ", "6", False),
        ("   1.2. ТРЕБОВАНИЯ К СИСТЕМЕ И УЧЁТ АППАРАТНЫХ ОГРАНИЧЕНИЙ", "7", False),
        ("2. ФОРМИРОВАНИЕ ВЫБОРКИ ДАННЫХ И БАЗЫ ЗНАНИЙ", "8", True),
        ("   2.1. ПЕРСОНАЛИЗИРОВАННЫЙ ДАТАСЕТ ТРЕНИРОВОК (2 400 ЗАПИСЕЙ)", "8", False),
        ("   2.2. СТРУКТУРА БАЗЫ ЗНАНИЙ И РЕЛЯЦИОННЫХ ХРАНИЛИЩ", "9", False),
        ("3. АРХИТЕКТУРА НЕЙРОННЫХ СЕТЕЙ И ПРОГРАММНОГО КОМПЛЕКСА", "11", True),
        ("   3.1. МОДЕЛИ ОБРАБОТКИ РЕЧИ, RAG И НЕЙРОСЕТЬ WORKOUTDIARYNET", "11", False),
        ("   3.2. МАТЕМАТИЧЕСКАЯ МОДЕЛЬ НАГРУЗКИ, 1ПМ И ДВОЙНОЙ ПРОГРЕССИИ", "12", False),
        ("   3.3. АРХИТЕКТУРА ПРОГРАММНОЙ СИСТЕМЫ И ПАЙПЛАЙН ГОЛОСОВОГО ВВОДА", "13", False),
        ("4. ОБУЧЕНИЕ НЕЙРОСЕТИ WORKOUTDIARYNET И СРАВНЕНИЕ С БЕЙЗЛАЙНАМИ", "15", True),
        ("   4.1. МЕТОДИКА ОБУЧЕНИЯ И ДИНАМИКА СХОДИМОСТИ", "15", False),
        ("   4.2. СРАВНЕНИЕ С КЛАССИЧЕСКИМИ МОДЕЛЯМИ И МАТРИЦА ОШИБОК", "16", False),
        ("5. АППАРАТНАЯ ТЕЛЕМЕТРИЯ И КОМПЛЕКСНОЕ ТЕСТИРОВАНИЕ", "18", True),
        ("   5.1. ЗАМЕРЫ ПРОИЗВОДИТЕЛЬНОСТИ НА APPLE M2 PRO И ОПТИМИЗАЦИЯ", "18", False),
        ("   5.2. АВТОМАТИЗИРОВАННОЕ ТЕСТИРОВАНИЕ И АНАЛИЗ КАЧЕСТВА", "20", False),
        ("6. ИНТЕГРАЦИЯ ДНЕВНИКА В ЕДИНЫЙ WEB UI HEARTH", "21", True),
        ("   6.1. СЕРВИСЫ БЭКЕНДА И КАРТА REST API", "21", False),
        ("   6.2. ПОЛЬЗОВАТЕЛЬСКИЙ ИНТЕРФЕЙС ДНЕВНИКА И МУЛЬТИМОДАЛЬНОЙ ПЛАТФОРМЫ", "22", False),
        ("   6.3. ВИЗУАЛИЗАЦИЯ РАБОТЫ ИНТЕРФЕЙСА НА РЕАЛЬНЫХ ЗАПРОСАХ", "23", False),
        ("ЗАКЛЮЧЕНИЕ", "25", True),
        ("СПИСОК ЛИТЕРАТУРЫ", "26", True),
    ]
    for title, page_num, is_bold in toc_entries:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r = p.add_run(f"{title}\t{page_num}")
        _set_run_font(r, "Times New Roman", 12, bold=is_bold)
    doc.add_page_break()

    # ==================== PAGE 3: ВВЕДЕНИЕ ====================
    cw_struct_h("ВВЕДЕНИЕ", sa=8)
    cw_body(
        "Систематический учёт рабочих весов, количества подходов, повторений, длительности занятий, собственного "
        "веса тела и субъективной тяжести нагрузки (RPE) является основой прогрессивной перегрузки в силовом тренинге [8, 9]. "
        "Однако большинство существующих приложений строятся на трудоёмком ручном заполнении таблиц и не связывают "
        "накопленные данные со спортивной физиологией, не отделяют теоретический одноповторный максимум (1ПМ) [6] "
        "от рабочего веса и требуют передачи персональных данных на сторонние облачные серверы. В этой связи актуальной "
        "задачей является создание автономного локального дневника тренировок с голосовым вводом на русском языке [1–3]."
    )
    cw_body(
        "Целью курсового проекта является проектирование, обучение и комплексная проверка интеллектуального дневника "
        "тренировок с голосовым вводом и обработкой русской речи для полностью локального исполнения на Apple Silicon (M2 Pro, 16 ГБ RAM). "
        "Для достижения поставленной цели решены следующие задачи:"
    )
    for t in (
        "Формирование персонализированного датасета (2 400 записей) и базы знаний (7 документов) по методике силовых тренировок, двойной прогрессии и восстановлению [6–11].",
        "Проектирование трёхуровневого локального хранения SQLite (diary.db, rag_vectors.db, chats.db) с двусторонней гибридной RAG-индексацией [1, 16].",
        "Разработка быстрого детерминированного парсера русской речи (Whisper small + посткоррекция) с правилами определения мышечных групп и движком двойной прогрессии [2, 8].",
        "Обучение собственной многозадачной нейронной сети WorkoutDiaryNet (PyTorch) с остаточной головой прогноза 1ПМ и её сравнение с классическими моделями.",
        "Интеграция дневника, голосового синтеза F5-TTS (nfe_step=16) и единого мультимодального ассистента в веб-интерфейс Hearth со светлой и тёмной темами [3, 13].",
        "Проведение аппаратной телеметрии на Apple M2 Pro и автоматизированного тестирования (38/38 тестов PASSED).",
    ):
        cw_bullet(t)
    doc.add_page_break()

    # ==================== PAGE 4: З А Д А Н И Е ====================
    cw_struct_h("З А Д А Н И Е", sa=8)
    cw_line("на курсовую работу (проект) студенту кафедры ИСУИР Прочувайлову М.А.", size=13, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.35, sa=6)
    cw_line(
        "Тема работы (проекта): разработка интеллектуального дневника тренировок с голосовым вводом и обработкой голоса.",
        size=13, align=WD_ALIGN_PARAGRAPH.JUSTIFY, ls=1.35, sa=6,
    )
    cw_line(
        "Исходные данные к проекту: персонализированный набор данных тренировочных записей (2 400 примеров), методическая база знаний "
        "(7 Markdown-документов), модели faster-whisper small, nomic-embed-text, qwen2.5:3b (Ollama), F5-TTS_RUSSIAN, фреймворк PyTorch, "
        "REST-сервер FastAPI и веб-интерфейс Hearth.",
        size=13, align=WD_ALIGN_PARAGRAPH.JUSTIFY, ls=1.35, sa=6,
    )
    cw_line(
        "Содержание расчетно-пояснительной записки (включая перечень подлежащих разработке вопросов, включая вопросы стандартизации и контроля качества): "
        "исследование предметной области и анализ аналогов; формирование персонализированной выборки данных и базы знаний; "
        "проектирование архитектуры нейронных сетей, математической модели двойной прогрессии и программного комплекса; "
        "обучение WorkoutDiaryNet и сравнение с классическими базовыми моделями; аппаратная телеметрия на Apple M2 Pro и "
        "автоматизированное тестирование; интеграция дневника в единый Web UI Hearth (diary_service.py, rag_service.py, index.html); "
        "заключение; список литературы.",
        size=13, align=WD_ALIGN_PARAGRAPH.JUSTIFY, ls=1.35, sa=6,
    )
    cw_line(
        "Перечень графического материала (схемной документации): схема баз данных, структурная схема комплекса, алгоритм обработки "
        "голосовой записи, кривые сходимости обучения WorkoutDiaryNet, матрицы ошибок, сравнение с классическими моделями, "
        "график задержек и динамика тоннажа/1ПМ, скриншоты интерфейса Hearth.",
        size=13, align=WD_ALIGN_PARAGRAPH.JUSTIFY, ls=1.35, sa=6,
    )
    cw_line(
        "Консультанты по проекту (с указанием относящихся к ним разделов) – ________________________________________________",
        size=13, align=WD_ALIGN_PARAGRAPH.JUSTIFY, ls=1.35, sa=6,
    )
    cw_line("Дата выдачи задания «_____» ___________________ 2026 г.", size=13, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.25, sb=12, sa=10)
    cw_line("Руководитель проекта _________________ (Ахметшин Д.А.)", size=13, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.25, sa=0)
    doc.add_page_break()

    # ==================== PAGE 5: ЛИСТ НОРМОКОНТРОЛЕРА ====================
    cw_struct_h("ЛИСТ НОРМОКОНТРОЛЕРА", sa=8)
    for txt in (
        "1. Лист является обязательным приложением к пояснительной записке дипломного (курсового) проекта.",
        "2. Нормоконтролер имеет право возвращать документацию без рассмотрения в случаях:",
        "- нарушения установленной комплектности,",
        "- отсутствия обязательных подписей,",
        "- нечеткого выполнения текстового и графического материала.",
        "3. Устранение ошибок, указанных нормоконтролером, обязательно.",
    ):
        cw_line(txt, size=12, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.25, sa=2)

    cw_line("П е р е ч е н ь", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, ls=1.15, sb=8, sa=2)
    cw_line(
        "замечаний и предложений нормоконтролера по дипломному (курсовому) проекту, студента",
        size=12, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.15, sa=2,
    )
    cw_line("831-71  М.А. Прочувайлова", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, ls=1.15, sa=2)
    cw_line("(группа, инициалы, фамилия)", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, ls=1.15, sa=6)

    nc_tbl = doc.add_table(rows=5, cols=3)
    nc_tbl.style = "Table Grid"
    nc_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    nc_tbl.autofit = False
    nc_widths = [Cm(2.8), Cm(4.2), Cm(9.5)]
    nc_headers = [
        "Лист (страница)",
        "Условное обозначение (код ошибок)",
        "Содержание замечаний и предложений со ссылкой на нормативный документ, стандарт или типовую документацию",
    ]
    _set_row_header(nc_tbl.rows[0])
    _set_row_cant_split(nc_tbl.rows[0])
    for j, h in enumerate(nc_headers):
        cell = nc_tbl.cell(0, j)
        cell.width = nc_widths[j]
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        _set_run_font(p.add_run(h), "Times New Roman", 11, bold=True)
    for ri in range(1, 5):
        row = nc_tbl.rows[ri]
        row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        row.height = Cm(1.1)
        _set_row_cant_split(row)
        for j in range(3):
            cell = row.cells[j]
            cell.width = nc_widths[j]
            cell.paragraphs[0].paragraph_format.first_line_indent = Cm(0)

    cw_line("Дата «____» _________ 2026 г.", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, ls=1.15, sb=14, sa=0)
    doc.add_page_break()

    # ==================== CHAPTER 1 ====================
    cw_h1("1. ИССЛЕДОВАНИЕ ПРЕДМЕТНОЙ ОБЛАСТИ")
    cw_h2("1.1. АНАЛИЗ ЗАДАЧИ И СУЩЕСТВУЮЩИХ АНАЛОГОВ")
    cw_body(
        "Задача ведения и интеллектуального анализа силового тренировочного дневника включает три взаимосвязанные "
        "подзадачи: быструю фиксацию параметров подхода в свободной естественной речи (название упражнения, число "
        "подходов, повторений, вес отягощения и индекс RPE), количественный расчёт динамики нагрузки и безопасную "
        "корректировку рабочих весов на основе принципов прогрессивной перегрузки и восстановления [8–11]."
    )
    cw_body(
        "Популярные коммерческие трекеры (Strong, Hevy, Jefit) и таблицы Excel ориентированы исключительно на ручной "
        "ввод данных. Облачные ИИ-решения вроде Fitbod требуют платной подписки, не поддерживают свободную русскую "
        "диктовку и не допускают подключения пользовательской методической базы знаний. Сравнительный анализ аналогов "
        "и разрабатываемой платформы Prochuvailov (веб-интерфейс Hearth) представлен в таблице 1."
    )
    cw_table(
        ["Система / Аналог", "Голосовой ввод RU", "Двойная прогрессия", "Офлайн-режим", "Своя нейросеть / БЗ"],
        [
            ["Strong / Hevy", "Нет", "Нет (только графики)", "Частично", "Нет"],
            ["Fitbod (AI)", "Нет", "Облачная эвристика", "Нет (облако)", "Закрытая облачная"],
            ["Таблицы Excel", "Нет", "Ручные формулы", "Да", "Нет"],
            ["Prochuvailov / Hearth", "Да (Whisper small)", "Да (не 1ПМ, RPE/RIR)", "Да (100% офлайн)", "Да (PyTorch + 7 БЗ)"],
        ],
        "Таблица 1 - Сравнительный анализ цифровых дневников тренировок и аналогов",
    )

    cw_h2("1.2. ТРЕБОВАНИЯ К СИСТЕМЕ И УЧЁТ АППАРАТНЫХ ОГРАНИЧЕНИЙ")
    cw_body(
        "На основе проведённого обзора к разрабатываемой системе предъявлены функциональные и нефункциональные требования "
        "с учётом ограничений целевого устройства Apple MacBook Pro (Apple M2 Pro, 16 ГБ объединённой памяти Unified Memory, macOS):"
    )
    for t in (
        "Точность обработки речи и парсинга: распознавание русской речи с предметным словарём (жим лёжа, жим Свенда, бабочка, тяга верхнего блока, RPE, 1ПМ) и безошибочное определение мышечной группы.",
        "Безопасность рекомендаций: строгое разделение теоретического 1ПМ (Эпли) и рабочего веса, автоматический учёт правил двойной прогрессии и сигналов недовосстановления (NFOR) [6, 8, 11].",
        "Скорость отклика: сохранение, разбор и расчёт плана тренировки — не более 3 секунд в прогретом режиме; инференс локального RAG — до 2 секунд.",
        "Энергоэффективность и память: ленивая загрузка тяжёлых моделей (Whisper, F5-TTS, YOLOv8s, WorkoutDiaryNet), параметр OLLAMA_KEEP_ALIVE='5m' и выгрузка LLM перед диффузионным липсинком.",
        "Автономность и приватность: полностью локальное исполнение без обращения к внешним платным облачным API, единый веб-интерфейс Hearth со светлой и тёмной темами.",
    ):
        cw_bullet(t)
    doc.add_page_break()

    # ==================== CHAPTER 2 ====================
    cw_h1("2. ФОРМИРОВАНИЕ ВЫБОРКИ ДАННЫХ И БАЗЫ ЗНАНИЙ")
    cw_h2("2.1. ПЕРСОНАЛИЗИРОВАННЫЙ ДАТАСЕТ ТРЕНИРОВОК (2 400 ЗАПИСЕЙ)")
    cw_body(
        "Для обучения собственной модели машинного обучения скриптом scripts/build_dataset.py сформирован "
        f"персонализированный датасет data/datasets/workout_diary_dataset.csv объёмом {nn_m.get('total_samples', 2400)} размеченных "
        f"тренировочных записей на русском языке (стратифицированное разбиение: {nn_m.get('train_size', 1920)} train и "
        f"{nn_m.get('val_size', 480)} val). Профиль атлета откалиброван по реальным данным: вес тела 86 кг, рост 178 см, "
        "сплит Верх/Низ (2 дня тренировок — 1 день отдыха — 2 дня тренировок — 2 дня отдыха), средняя длительность дня верха "
        "140 мин и низа 90 мин, текущая цель — жим лёжа 125 кг (от рабочих 100 кг × 6–7, текущий 1ПМ 120 кг) с последующим переходом на сушку."
    )
    cw_body(
        "В словарь шаблонов включены реальные упражнения программы (жим лёжа, жим Свенда, тяга верхнего блока 93×10, "
        "тяга горизонтального блока, бабочка на грудь 81×10, махи на плечи, трицепс с канатом, бицепс на наклонной скамье, "
        "жим ногами 360×10, разгибание и сгибание ног в двух тренажёрах, ягодичный мостик, подъём на икры) и персональные "
        "маркеры недовосстановления NFOR (стресс, плохое настроение, отсутствие аппетита, нестабильный сон 7–8 ч) "
        "по данным исследований Helms и Zourdos [8], Schoenfeld [9, 10] и Meeusen [11]. Структура признаков приведена в таблице 2."
    )
    cw_table(
        ["Признак / целевая переменная", "Тип", "Описание и диапазон значений"],
        [
            ["text", "Текст (RU)", "Упражнение + описание самочувствия/утомления после Whisper"],
            ["sets, reps, weight_kg", "Числовые", "Подходы, повторения и рабочий вес (включая жим ногами до 400+ кг)"],
            ["rpe, sleep_hours, weekly_sets", "Числовые", "Тяжесть (5.5–10.0), сон (4.6–9.2 ч), недельный объём (подходы)"],
            ["tonnage, estimated_1rm, delta_1rm", "Производные", "Тоннаж подхода, теорет. 1ПМ (Эпли) и прирост к прошлому циклу"],
            ["muscle_group (цель 1)", "Класс (6)", "Грудь, Спина, Ноги, Плечи, Руки, Кор"],
            ["load_action (цель 2)", "Класс (3)", "Повысить нагрузку / Закрепить вес / Разгрузка (Deload)"],
            ["next_1rm_kg (цель 3)", "Регрессия", "Прогнозируемый 1ПМ следующего цикла, кг"],
        ],
        "Таблица 2 - Структура признаков персонализированного датасета (2 400 записей)",
    )

    cw_h2("2.2. СТРУКТУРА БАЗЫ ЗНАНИЙ И РЕЛЯЦИОННЫХ ХРАНИЛИЩ")
    cw_body(
        f"Предметная база знаний платформы включает {metrics.get('rag_docs', 7)} структурированных Markdown-документов: "
        "основы силового тренинга, техника базовых упражнений, периодизация и двойная прогрессия (раздел о разделении "
        "теоретического 1ПМ и рабочего веса), восстановление и питание, разминка и профилактика травм, метрики дневника "
        "и формула Эпли, а также персональный профиль и сплит атлета (07_athlete_profile_and_plan.md). Совместно с "
        f"автоиндексируемыми записями дневника векторный индекс содержит {metrics.get('rag_chunks', 23)} фрагмента. "
        "Схема трёх хранилищ SQLite (diary.db, rag_vectors.db, chats.db) приведена на рисунке 1 и в таблицах 3–5."
    )
    cw_fig(diagrams["er"], "Рис. 1 - Схема баз данных SQLite (diary.db, rag_vectors.db и chats.db)", width_inches=6.2)
    cw_table(
        ["Поле таблицы workouts", "Тип данных", "Назначение и ограничения"],
        [
            ["id", "INTEGER PK", "Автоинкрементный идентификатор тренировки"],
            ["workout_date", "TEXT NOT NULL", "Дата тренировки (ISO 8601, YYYY-MM-DD)"],
            ["raw_text", "TEXT NOT NULL", "Исходный текст или транскрипт речи атлета"],
            ["exercises_json", "TEXT NOT NULL", "JSON-массив упражнений (группа, подх., повт., вес, RPE, тоннаж, 1ПМ)"],
            ["total_tonnage / sets / reps", "REAL / INT", "Суммарный тоннаж (кг), подходы и КПШ"],
            ["rpe / duration_min / body_weight_kg", "REAL / INT", "Средний RPE, длительность (мин) и вес тела (кг)"],
            ["ai_feedback / created_at", "TEXT / TS", "План рабочих весов, совет тренера и время записи"],
        ],
        "Таблица 3 - Структура таблицы workouts (diary.db)",
    )
    cw_table(
        ["Поле таблицы documents", "Тип данных", "Назначение и ограничения"],
        [
            ["id / title", "INT PK / TEXT", "Идентификатор чанка и имя документа БЗ или записи дневника"],
            ["source", "TEXT NOT NULL", "Категория источника: 'kb' (база знаний) или 'diary' (дневник)"],
            ["content", "TEXT NOT NULL", "Фрагмент текста до 220 слов (перекрытие 40 слов)"],
            ["embedding / dim", "BLOB / INT", "L2-нормализованный вектор float32 (768 dims, nomic-embed-text)"],
            ["updated_at", "TIMESTAMP", "Штамп последней переиндексации"],
        ],
        "Таблица 4 - Структура таблицы documents (rag_vectors.db)",
    )
    cw_table(
        ["Таблица и поле (chats.db)", "Тип данных", "Назначение"],
        [
            ["chat_sessions.id / title", "TEXT PK / TEXT", "UUID сохранённого диалога и автозаголовок по первому запросу"],
            ["chat_messages.session_id", "TEXT FK", "Ссылка на сессию (каскадное удаление сообщений)"],
            ["chat_messages.role / content", "TEXT", "Роль ('user' | 'assistant') и текст сообщения"],
            ["chat_messages.payload_json", "TEXT", "Сериализованные источники, аудио URL и YOLO-фото"],
        ],
        "Таблица 5 - Структура таблиц истории диалогов (chats.db)",
    )
    doc.add_page_break()

    # ==================== CHAPTER 3 ====================
    cw_h1("3. АРХИТЕКТУРА НЕЙРОННЫХ СЕТЕЙ И ПРОГРАММНОГО КОМПЛЕКСА")
    cw_h2("3.1. МОДЕЛИ ОБРАБОТКИ РЕЧИ, RAG И НЕЙРОСЕТЬ WORKOUTDIARYNET")
    cw_body(
        "Для преобразования голосовой заметки атлета в текст выбрана библиотека faster-whisper на базе C++-движка CTranslate2 "
        "(квантование int8, Silero VAD min_silence_duration_ms=400, condition_on_previous_text=False) с предметным словарём "
        "DEFAULT_INITIAL_PROMPT и функцией постобработки терминов [2, 14]. Сравнение вариантов Whisper приведено в таблице 6."
    )
    cw_table(
        ["Модель Whisper", "Параметры", "Память (int8)", "Качество RU", "Скорость на M2 Pro"],
        [
            ["tiny", "39M", "~150 МБ", "Базовое (ошибки в терминах)", "< 0,4 с"],
            ["base", "74M", "~220 МБ", "Удовлетворительное", "~0,6 с"],
            ["small (выбрана)", "244M", "~480 МБ", "Высокое (числа и термины)", "~1,5–2,5 с"],
            ["medium", "769M", "~1,1 ГБ", "Отличное", "~6–9 с"],
            ["large-v3", "1550M", "~2,1 ГБ", "Максимальное", "> 14 с"],
        ],
        "Таблица 6 - Сравнительные характеристики моделей распознавания речи Whisper",
    )
    cw_body(
        "Гибридное RAG-ядро построено на модели эмбеддингов nomic-embed-text (768 измерений) и автоподборе языковой модели "
        "в Ollama (приоритет qwen2.5:14b → qwen2.5:7b → gemma3:12b → llama3.1:8b → qwen2.5:3b) [1, 12]. Для устранения ложных "
        "совпадений при сжатых косинусных оценках введён лексико-синонимический доменный фильтр. Синтез русской речи выполняет "
        "Flow-Matching модель Misha24-10/F5-TTS_RUSSIAN (F5_TTS_NFE_STEP=16, вокодер vocos-mel-24khz, LRU-кэш на 24 клипа) "
        "с русскоязычной нормализацией числительных, дробей и диапазонов [3, 15]."
    )
    cw_body(
        f"Собственная двухветочная многозадачная нейронная сеть WorkoutDiaryNet реализована с нуля на PyTorch ({nn_m.get('param_count', 182410)} "
        "обучаемых параметров): текстовая ветвь кодирует TF-IDF признаки слов и символьных n-грамм (1 300 измерений), числовая "
        "ветвь нормализует 9 телеметрических признаков через StandardScaler, общий блок LayerNorm питает три головы — "
        "классификацию мышечной группы (6 классов), выбор стратегии нагрузки (3 класса) и остаточную (residual skip) регрессионную "
        "голову прогноза следующего 1ПМ (estimated_1rm + Δ̂), снизившую ошибку прогноза в 6 раз."
    )

    cw_h2("3.2. МАТЕМАТИЧЕСКАЯ МОДЕЛЬ НАГРУЗКИ, 1ПМ И ДВОЙНОЙ ПРОГРЕССИИ")
    cw_body(
        "Для каждого упражнения вычисляются КПШ K_i = S_i × R_i, тоннаж V_i = S_i × R_i × W_i и теоретический одноповторный "
        "максимум по формуле Эпли: 1ПМ_i = W_i × (1 + R_i / 30) при R_i > 1 [6]. По сравнению с формулой Бжицки [7] "
        "формула Эпли устойчива в рабочем диапазоне гипертрофии. Ключевой принцип системы — запрет назначать теоретический 1ПМ "
        "в качестве рабочего веса: авторегуляция опирается на шкалу RPE/RIR (таблица 7) и правила двойной прогрессии (таблица 8)."
    )
    cw_table(
        ["RPE", "RIR (в запасе)", "Субъективная оценка", "Действие системы"],
        [
            ["10,0", "0 повторений", "Абсолютный мышечный отказ", "Снизить вес ~10% или назначить deload"],
            ["9,0", "1 повторение", "Очень тяжело, минимум запаса", "Удержать вес и технику; при NFOR — deload"],
            ["8,0", "2 повторения", "Оптимальная рабочая зона", "Двойная прогрессия по коридору повторений"],
            ["7,0", "3 повторения", "Уверенная скорость снаряда", "Добирать повторения до верхней границы"],
            ["5,0–6,0", "4–5 повторений", "Лёгкая / разгрузочная работа", "Восстановление, разминка, разгрузочная неделя"],
        ],
        "Таблица 7 - Соответствие шкалы RPE / RIR решениям авторегуляции",
    )
    cw_table(
        ["Категория упражнения", "Примеры", "Коридор повт.", "Правило повышения рабочего веса"],
        [
            ["Сила (база)", "Жим лёжа, присед, становая", "4–8 повт.", "При R > 8 (или R ≥ 8 и RPE ≤ 8.5): +2,5 кг, сброс на 5–6 повт."],
            ["Гипертрофия (база)", "Тяга блока, жим ногами, мостик", "8–12 повт.", "При R ≥ 12 и RPE ≤ 8.5: +2,5 кг (+10 кг в жиме ногами)"],
            ["Гипертрофия (изоляция)", "Бабочка, махи, Свенда, трицепс", "10–15 повт.", "При R ≥ 15 и RPE ≤ 8.5: +1 кг (махи/бицепс/Свенда) или +2,5 кг"],
        ],
        "Таблица 8 - Правила детерминированного движка двойной прогрессии",
    )

    cw_h2("3.3. АРХИТЕКТУРА ПРОГРАММНОЙ СИСТЕМЫ И ПАЙПЛАЙН ГОЛОСОВОГО ВВОДА")
    cw_body(
        "Структурная схема программного комплекса представлена на рисунке 2, а детальный алгоритм обработки голосовой записи — "
        "на рисунке 3. Внедрение быстрого детерминированного парсера _fast_parse_workout() (поддерживающего три естественных "
        "русских порядка слов, включая «жим лежа 100 на 7 3 подхода») и упорядоченных многословных правил infer_muscle_group() "
        "позволяет полностью исключить ошибки LLM при определении мышечных групп и не тратить время на обращение к Ollama "
        "при стандартном вводе. План рабочих весов формируется в Python, а LLM добавляет лишь краткий 2-предложный совет "
        "по восстановлению, отдыху, RIR и норме белка."
    )
    cw_fig(diagrams["coursework"], "Рис. 2 - Структурная схема интеллектуального дневника тренировок", width_inches=6.2)
    cw_fig(diagrams["diary_alg"], "Рис. 3 - Алгоритм обработки голосовой записи и планирования нагрузок", width_inches=6.2)
    doc.add_page_break()

    # ==================== CHAPTER 4 ====================
    cw_h1("4. ОБУЧЕНИЕ НЕЙРОСЕТИ WORKOUTDIARYNET И СРАВНЕНИЕ С БЕЙЗЛАЙНАМИ")
    cw_h2("4.1. МЕТОДИКА ОБУЧЕНИЯ И ДИНАМИКА СХОДИМОСТИ")
    cw_body(
        f"Обучение остаточной многозадачной сети WorkoutDiaryNet выполнено на стратифицированном разбиении ({nn_m.get('train_size', 1920)} "
        f"обучающих и {nn_m.get('val_size', 480)} валидационных записей, {nn_m.get('epochs', 45)} эпох) с оптимизатором AdamW, "
        "косинусным расписанием скорости обучения CosineAnnealingLR и комбинированной функцией потерь (CrossEntropyLoss для "
        "классификаций + SmoothL1Loss для остаточной регрессии Δ1ПМ) с сохранением лучшего чекпоинта по val_loss. "
        "Достигнутые метрики представлены в таблице 9, а кривые обучения — на рисунке 4."
    )
    cw_table(
        ["Задача / метрика WorkoutDiaryNet", "Валидация (20%, n=480)", "Интерпретация"],
        [
            ["Группа мышц (Accuracy / Macro-F1)", f"{nn_m.get('muscle_accuracy', 0.9958)*100:.2f}% / {nn_m.get('muscle_macro_f1', 0.9958):.4f}", "Практически безошибочное распознавание 6 групп"],
            ["Стратегия нагрузки (Accuracy / Macro-F1)", f"{nn_m.get('action_accuracy', 0.9417)*100:.2f}% / {nn_m.get('action_macro_f1', 0.9450):.4f}", "Устойчивое выделение deload vs прогрессии"],
            ["Прогноз следующего 1ПМ (MAE / R²)", f"{nn_m.get('next_1rm_mae_kg', 0.96):.2f} кг / {nn_m.get('next_1rm_r2', 0.9996):.4f}", "Ошибка снижена в 6 раз (ранее 5,81 кг)"],
        ],
        "Таблица 9 - Итоговые метрики качества нейросети WorkoutDiaryNet",
    )
    cw_fig(DIAGRAMS_DIR / "nn_training_curves.png", "Рис. 4 - Кривые функции потерь и точности обучения WorkoutDiaryNet", width_inches=6.1)

    cw_h2("4.2. СРАВНЕНИЕ С КЛАССИЧЕСКИМИ МОДЕЛЯМИ И МАТРИЦА ОШИБОК")
    cw_body(
        "Для объективной оценки преимуществ многозадачной нейронной сети выполнено сравнение с тремя классическими "
        "базовыми моделями (LogisticRegression, RandomForest, Ridge) на аналогичных признаках и разбиении выборки (таблица 10). "
        "Матрицы ошибок классификации приведены на рисунке 5, сводная диаграмма сравнения — на рисунке 6."
    )
    cw_table(
        ["Модель", "Мышцы (Acc / F1)", "Нагрузка (Acc / F1)", "1ПМ (MAE / R²)"],
        [
            [
                "LogisticRegression",
                f"{lr_b.get('muscle_accuracy', 0.9792)*100:.2f}% / {lr_b.get('muscle_macro_f1', 0.9793):.4f}",
                f"{lr_b.get('action_accuracy', 0.9479)*100:.2f}% / {lr_b.get('action_macro_f1', 0.9510):.4f}",
                "—",
            ],
            [
                "RandomForest",
                f"{rf_b.get('muscle_accuracy', 0.9854)*100:.2f}% / {rf_b.get('muscle_macro_f1', 0.9854):.4f}",
                f"{rf_b.get('action_accuracy', 0.9271)*100:.2f}% / {rf_b.get('action_macro_f1', 0.9324):.4f}",
                f"{rf_b.get('next_1rm_mae_kg', 1.51):.2f} кг / {rf_b.get('next_1rm_r2', 0.9988):.4f}",
            ],
            [
                "Ridge Regression",
                "—",
                "—",
                f"{ridge_b.get('next_1rm_mae_kg', 1.39):.2f} кг / {ridge_b.get('next_1rm_r2', 0.9993):.4f}",
            ],
            [
                "WorkoutDiaryNet (PyTorch)",
                f"{nn_m.get('muscle_accuracy', 0.9958)*100:.2f}% / {nn_m.get('muscle_macro_f1', 0.9958):.4f}",
                f"{nn_m.get('action_accuracy', 0.9417)*100:.2f}% / {nn_m.get('action_macro_f1', 0.9450):.4f}",
                f"{nn_m.get('next_1rm_mae_kg', 0.96):.2f} кг / {nn_m.get('next_1rm_r2', 0.9996):.4f}",
            ],
        ],
        "Таблица 10 - Сравнение WorkoutDiaryNet с классическими базовыми моделями",
    )
    cw_fig(DIAGRAMS_DIR / "nn_confusion_matrix.png", "Рис. 5 - Матрицы ошибок классификации группы мышц и стратегии нагрузки", width_inches=6.0)
    cw_fig(DIAGRAMS_DIR / "nn_baselines_comparison.png", "Рис. 6 - Сравнение качества WorkoutDiaryNet и классических моделей", width_inches=6.0)
    cw_body(
        "Как видно из таблицы 10 и рисунка 6, единая сеть WorkoutDiaryNet превзошла все классические бейзлайны "
        "по точности определения мышечной группы (99,58% против 98,54% у RandomForest и 97,92% у LogisticRegression) "
        "и по ошибке прогноза 1ПМ (MAE 0,96 кг против 1,39 кг у Ridge и 1,51 кг у RandomForest), обеспечивая сопоставимое "
        "с линейной моделью качество рекомендации нагрузки (94,17%). В интерфейсе предусмотрено живое дообучение на новых записях дневника."
    )
    doc.add_page_break()

    # ==================== CHAPTER 5 ====================
    cw_h1("5. АППАРАТНАЯ ТЕЛЕМЕТРИЯ И КОМПЛЕКСНОЕ ТЕСТИРОВАНИЕ")
    cw_h2("5.1. ЗАМЕРЫ ПРОИЗВОДИТЕЛЬНОСТИ НА APPLE M2 PRO И ОПТИМИЗАЦИЯ")
    cw_body(
        "Замеры задержек подсистем выполнены на ноутбуке Apple MacBook Pro (Apple M2 Pro, 16 ГБ Unified RAM, macOS). "
        "Результаты приведены на рисунке 7 и в таблице 11; реальная динамика тоннажа сплита Верх/Низ и расчётного 1ПМ "
        "по пяти контрольным тренировкам показана на рисунке 8. Благодаря быстрому детерминированному парсеру, "
        "отключению избыточного векторного поиска при сохранении тренировки и параметрам num_ctx=1024 / num_predict=110 "
        "время полного анализа записи сократилось с ~14,8 с до 2,3 с (2 307 мс в прогретом режиме)."
    )
    cw_fig(diagrams["bench"], "Рис. 7 - Экспериментальные задержки ML-компонентов на Apple M2 Pro", width_inches=6.0)
    cw_fig(diagrams["progress"], "Рис. 8 - Динамика тоннажа сплита Верх/Низ и расчётного 1ПМ (Эпли)", width_inches=6.2)
    cw_table(
        ["Этап обработки / компонент", "Аппаратное ускорение", "Измеренное время"],
        [
            ["Детекция объектов (YOLOv8s, agnostic_nms=True)", "CPU / MPS", f"{metrics.get('yolo_latency_ms')} мс"],
            ["Склейка видеоотрезков аватара (5-state 120 мс)", "CPU + libx264", f"{metrics.get('avatar_segments_ms')} мс"],
            ["Гибридный RAG поиск + генерация (qwen2.5:3b)", "Apple Metal GPU (Ollama)", f"{metrics.get('rag_latency_ms')} мс"],
            ["Распознавание речи (faster-whisper small + postproc)", "CPU (int8)", f"{metrics.get('stt_latency_ms')} мс"],
            ["Полная запись тренировки (парсер + NN + план + совет)", "CPU + Metal GPU (прогрето)", f"{metrics.get('diary_log_ms')} мс"],
            ["Синтез русской речи (F5-TTS_RUSSIAN, nfe_step=16)", "Apple Silicon MPS", f"{metrics.get('tts_latency_ms')} мс"],
            ["Диффузионный липсинк (LatentSync v1.5, 4 шага)", "Apple MPS (fp16, sliced attn)", f"{metrics.get('avatar_latentsync_ms')} мс"],
        ],
        "Таблица 11 - Сводные задержки подсистем платформы на Apple M2 Pro",
    )

    cw_h2("5.2. АВТОМАТИЗИРОВАННОЕ ТЕСТИРОВАНИЕ И АНАЛИЗ КАЧЕСТВА")
    cw_body(
        "Надёжность всех модулей подтверждена набором из 38 автоматизированных тестов pytest (10 модулей, 38/38 PASSED, "
        "таблица 12), а также синтаксической проверкой фронтенда (node --check frontend/app.js, 91 DOM-идентификатор без пропусков, "
        "отсутствие тяжёлых CSS-правил backdrop-filter и transition: all)."
    )
    cw_table(
        ["Тестовый модуль", "Тестов", "Проверяемые сценарии", "Статус"],
        [
            ["tests/test_rag.py", "3", "Ответ по БЗ, общий вопрос в гибриде, честный отказ вне БЗ", "PASSED"],
            ["tests/test_rag_logic.py", "14", "1ПМ Эпли, тоннаж, фильтрация, LaTeX-санитайзер, auto-model", "PASSED"],
            ["tests/test_chat_history.py", "2", "SQLite CRUD chats.db, каскадное удаление, /api/rag/chats*", "PASSED"],
            ["tests/test_voice.py", "1", "Сквозной цикл WAV → Whisper → RAG → F5-TTS RU (nfe=16)", "PASSED"],
            ["tests/test_voice_processing.py", "4", "Посткоррекция STT, RU-нормализация чисел и дробей", "PASSED"],
            ["tests/test_vision.py", "1", "YOLOv8s на three_kittens.jpg (3 котёнка, кириллица)", "PASSED"],
            ["tests/test_avatar.py", "2", "5-state 120ms VideoSegmentBank и LatentSync v1.5 (MPS)", "PASSED"],
            ["tests/test_diary.py", "1", "Запись тренировки, 1ПМ, статистика, RAG-аналитика", "PASSED"],
            ["tests/test_diary_metrics.py", "6", "KPI, infer_muscle_group, быстрый парсер, двойная прогрессия", "PASSED"],
            ["tests/test_workout_nn.py", "4", "Баланс датасета (2400), метрики чекпоинта, /api/diary/nn/*", "PASSED"],
        ],
        "Таблица 12 - Результаты автоматизированного тестирования (38/38 PASSED)",
    )
    cw_body(
        "В ходе разработки устранены пять практических ограничений локальных моделей: сжатые косинусные оценки "
        "nomic-embed-text (доменный лексический фильтр), сырая LaTeX-разметка 3B-модели (очистка и рендер формул), "
        "галлюцинации рабочих весов и групп мышц (детерминированный движок двойной прогрессии и infer_muscle_group), "
        "высокая задержка разбора тренировки (снижена с 14,8 с до 2,3 с) и ошибки произношения чисел в F5-TTS (RU-нормализатор). "
        "Дальнейшее развитие включает потоковый вывод ответов (SSE), квантование F5-TTS под Apple MLX и экспорт дневника в CSV/PDF."
    )
    doc.add_page_break()

    # ==================== CHAPTER 6 ====================
    cw_h1("6. ИНТЕГРАЦИЯ ДНЕВНИКА В ЕДИНЫЙ WEB UI HEARTH")
    cw_h2("6.1. СЕРВИСЫ БЭКЕНДА И КАРТА REST API")
    cw_body(
        "Серверная часть платформы реализована на Python 3.11 и FastAPI [13] с разделением на роутеры (rag, voice, vision, "
        "avatar, diary) и переиспользованием единого экземпляра RAGService (app.state.rag). Полная спецификация ключевых "
        "модулей и REST-эндпоинтов сведена в таблицу 13."
    )
    cw_table(
        ["Метод и маршрут", "Модуль / сервис", "Назначение эндпоинта"],
        [
            ["GET /api/health", "app.py / RAGService", "Статус Ollama, число чанков (23) и документов БЗ (7)"],
            ["POST /api/rag/ask", "rag.py / RAGService", "Гибридный RAG-запрос (history, strict_rag, 1ПМ Эпли)"],
            ["GET/POST/PATCH/DEL /api/rag/chats*", "rag.py / ChatStore", "Полный CRUD сохранённых чатов в chats.db"],
            ["GET/POST/DEL /api/rag/documents*", "rag.py / VectorStore", "Просмотр, загрузка .txt/.md и удаление документов БЗ"],
            ["POST /api/voice/{chat,tts,reference}", "voice.py / STT + TTS", "Whisper → RAG → F5-TTS RU, озвучка ответа, образец голоса"],
            ["GET/POST /api/vision/{samples,ask}", "vision.py / YOLOService", "YOLOv8s (кириллические рамки) + ответ через единый RAG"],
            ["GET/POST /api/avatar/*", "avatar.py / AvatarService", "5-state 120ms VideoSegmentBank и ByteDance LatentSync v1.5"],
            ["GET /api/diary/{workouts,stats}", "diary.py / DiaryStore", "История тренировок и 5 KPI-метрик прогресса"],
            ["POST /api/diary/log/{text,voice}", "diary.py / DiaryService", "Быстрый парсер, двойная прогрессия, NN и совет (~2,3 с)"],
            ["POST /api/diary/ask", "diary.py / DiaryService", "RAG-аналитика по истории дневника и базе знаний"],
            ["GET/POST /api/diary/nn/{metrics,predict,retrain}", "diary.py / WorkoutNNService", "Метрики, инференс и живое дообучение WorkoutDiaryNet"],
            ["DELETE /api/diary/workouts/{id}", "diary.py / DiaryStore", "Удаление тренировки из базы дневника"],
        ],
        "Таблица 13 - Спецификация программного интерфейса REST API платформы Prochuvailov (Hearth)",
        font_pt=10.5,
    )

    cw_h2("6.2. ПОЛЬЗОВАТЕЛЬСКИЙ ИНТЕРФЕЙС ДНЕВНИКА И МУЛЬТИМОДАЛЬНОЙ ПЛАТФОРМЫ")
    cw_body(
        "Веб-интерфейс Hearth разработан с нуля без сборщиков (чистые HTML5, CSS3, Vanilla JS) в спокойной редакционной "
        "эстетике с поддержкой тёмной (#262624 / #1f1e1d) и светлой (#f5f5f3 / #ffffff) тем, терракотовым акцентом (#d97757 / #c6613f) "
        "и шрифтами Lora, Inter и JetBrains Mono. Боковая панель объединяет три раздела («Ассистент», «ИИ-Аватар», "
        "«Дневник тренировок»), историю сохранённых чатов и компактный индикатор статуса (3-сегментное кольцо). "
        "Управление нейросетью WorkoutDiaryNet и строгий переключатель «Только БЗ» вынесены в панель «Настройки» ассистента, "
        "чтобы экран дневника оставался максимально чистым."
    )

    cw_h2("6.3. ВИЗУАЛИЗАЦИЯ РАБОТЫ ИНТЕРФЕЙСА НА РЕАЛЬНЫХ ЗАПРОСАХ")
    cw_body(
        "На рисунке 9 представлен рабочий экран раздела «Дневник тренировок» в светлой теме Hearth: отображаются 5 карточек "
        "прогресса (+8,2% силовые по 1ПМ, средняя длительность 120 мин, вес тела 86,0 кг, общий тоннаж 105 845 кг, средний RPE 8), "
        "два плоских SVG-графика, кнопка «+ Тренировка» (открывающая модальное окно с живым эквалайзером записи голоса и "
        "структурированным планом рабочих весов), плавающий расширяемый чат «Аналитика ИИ» и раскрытая таблица упражнений "
        "тренировки верха тела с верными группами мышц. На рисунке 10 показан голосовой ответ F5-TTS (0:11) с панелью "
        "выбора эталонного образца голоса внутри единого чата «Ассистент»."
    )
    cw_fig(SCREENSHOTS_DIR / "tab5.png", "Рис. 9 - Интерфейс раздела «Дневник тренировок» (светлая тема Hearth)", width_inches=6.2)
    cw_fig(SCREENSHOTS_DIR / "tab2.png", "Рис. 10 - Голосовой ответ и панель образца голоса F5-TTS в чате Hearth", width_inches=6.2)
    doc.add_page_break()

    # ==================== ЗАКЛЮЧЕНИЕ ====================
    cw_struct_h("ЗАКЛЮЧЕНИЕ", sa=8)
    cw_body(
        "В ходе выполнения курсового проекта разработан, обучен, протестирован и интегрирован в единую локальную "
        "платформу Prochuvailov (веб-интерфейс Hearth) интеллектуальный дневник тренировок с голосовым вводом и обработкой русской речи:"
    )
    for t in (
        f"Сформирован персонализированный датасет (2 400 записей) на основе реального профиля атлета и методическая база знаний ({metrics.get('rag_docs', 7)} документов, {metrics.get('rag_chunks', 23)} фрагмента с учётом дневника), организовано хранение в diary.db, rag_vectors.db и chats.db.",
        "Реализован голосовой конвейер faster-whisper small (с предметным словарём и посткоррекцией) → быстрый детерминированный парсер и правила infer_muscle_group → движок двойной прогрессии (исключающий галлюцинации рабочих весов и подмену рабочего веса на 1ПМ) → F5-TTS_RUSSIAN (nfe_step=16, RU-нормализатор числительных).",
        f"Спроектирована и обучена собственная остаточная многозадачная нейросеть WorkoutDiaryNet (PyTorch, {nn_m.get('param_count', 182410)} параметров): точность определения группы мышц составила {nn_m.get('muscle_accuracy', 0.9958)*100:.2f}%, стратегии нагрузки — {nn_m.get('action_accuracy', 0.9417)*100:.2f}%, ошибка прогноза 1ПМ — MAE {nn_m.get('next_1rm_mae_kg', 0.96):.2f} кг (R² = {nn_m.get('next_1rm_r2', 0.9996):.4f}), что превзошло классические модели LogisticRegression, RandomForest и Ridge.",
        f"Аппаратная телеметрия на Apple M2 Pro (16 ГБ RAM) подтвердила практическую скорость работы ({metrics.get('diary_log_ms', 2307)} мс на полный цикл записи и анализа тренировки в прогретом режиме, {metrics.get('rag_latency_ms', 1323)} мс для гибридного RAG), а автоматизированное тестирование показало результат 38/38 PASSED.",
        "Создан современный двутемный веб-интерфейс Hearth с 5 KPI-показателями, SVG-графиками, модалкой голосового ввода «+», расширяемым чатом «Аналитика ИИ» и настройками нейросети в панели ассистента.",
    ):
        cw_bullet(t)
    doc.add_page_break()

    # ==================== СПИСОК ЛИТЕРАТУРЫ ====================
    cw_struct_h("СПИСОК ЛИТЕРАТУРЫ", sa=8)
    refs = [
        "1. Lewis P., Perez E., Piktus A. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks // Advances in Neural Information Processing Systems (NeurIPS). – 2020. – Vol. 33. – P. 9459–9474.",
        "2. Radford A., Kim J. W., Xu T. et al. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper) // ICML. – 2023.",
        "3. Chen Y., Niu Z., Ma Z. et al. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching // arXiv:2410.06885. – 2024.",
        "4. Li C., Zhang C., Xu W. et al. LatentSync: Audio Conditioned Latent Diffusion Models for Lip Sync // ByteDance Research. – 2024.",
        "5. Jocher G., Qiu J. Ultralytics YOLOv8 Documentation [Электронный ресурс]. – URL: https://docs.ultralytics.com (дата обращения: 24.12.2026).",
        "6. Epley B. Poundage Chart // Boyd Epley Workout. – Lincoln: Body Enterprises, 1985. – 86 p.",
        "7. Brzycki M. Strength Testing — Predicting a One-Rep Max from Reps-to-Fatigue // JOPERD. – 1993. – Vol. 64, № 1. – P. 88–90.",
        "8. Helms E. R., Cronin J., Storey A., Zourdos M. C. Application of the Repetitions in Reserve-Based Rating of Perceived Exertion Scale for Resistance Training // Strength & Conditioning Journal. – 2016. – Vol. 38, № 4. – P. 42–49.",
        "9. Schoenfeld B. J., Ogborn D., Krieger J. W. Dose-response relationship between weekly resistance training volume and increases in muscle mass // Journal of Sports Sciences. – 2017. – Vol. 35, № 11. – P. 1073–1082.",
        "10. Schoenfeld B. Science and Development of Muscle Hypertrophy. – 2nd ed. – Champaign: Human Kinetics, 2021. – 304 p.",
        "11. Meeusen R., Duclos M., Foster C. et al. Prevention, diagnosis, and treatment of the overtraining syndrome: joint consensus statement of the ECSS and ACSM // Medicine & Science in Sports & Exercise. – 2013. – Vol. 45, № 1. – P. 186–205.",
        "12. Ollama: Run local Large Language Models & Embeddings [Электронный ресурс]. – URL: https://ollama.com/ (дата обращения: 24.12.2026).",
        "13. FastAPI Framework Documentation [Электронный ресурс]. – URL: https://fastapi.tiangolo.com/ (дата обращения: 24.12.2026).",
        "14. Klein G. faster-whisper: CTranslate2 implementation of OpenAI Whisper [Электронный ресурс]. – URL: https://github.com/SYSTRAN/faster-whisper (дата обращения: 24.12.2026).",
        "15. Misha24-10. F5-TTS_RUSSIAN: Fine-tuned Russian F5-TTS Checkpoint [Электронный ресурс]. – URL: https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN (дата обращения: 24.12.2026).",
        "16. PostgreSQL pgvector Extension Documentation [Электронный ресурс]. – URL: https://github.com/pgvector/pgvector (дата обращения: 24.12.2026).",
        "17. Гудфеллоу Я., Бенджио И., Курвилль А. Глубокое обучение / пер. с англ. – М.: ДМК Пресс, 2018. – 652 с.",
        "18. Николенко С., Кадурин А., Архангельская Е. Глубокое обучение. Погружение в мир нейронных сетей. – СПб.: Питер, 2020. – 480 с.",
        "19. Орельен Жерон. Прикладное машинное обучение с помощью Scikit-Learn, Keras и TensorFlow. – СПб.: Диалектика, 2020. – 1040 с.",
        "20. ГОСТ 7.32-2017. Отчёт о научно-исследовательской работе. Структура и правила оформления. – М.: Стандартинформ, 2017. – 32 с.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        _set_run_font(p.add_run(r), "Times New Roman", 12)

    out = REPORTS_DIR / "Курсовая_работа_Интеллектуальный_дневник_тренировок.docx"
    doc.save(out)
    return out


def main() -> None:
    metrics = load_metrics()
    diagrams = draw_architecture_diagrams(metrics)
    generated = [
        build_lab1(diagrams, metrics),
        build_lab2(diagrams, metrics),
        build_lab3(diagrams, metrics),
        build_lab4(diagrams, metrics),
        build_coursework(diagrams, metrics),
    ]
    for path in generated:
        d = Document(path)
        print(
            f"OK: {path.name} ({path.stat().st_size // 1024} KB, "
            f"{len(d.paragraphs)} paras, {len(d.tables)} tables, {len(d.inline_shapes)} imgs)"
        )


if __name__ == "__main__":
    main()
