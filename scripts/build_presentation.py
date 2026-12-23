#!/usr/bin/env python3
"""Generate the 12-slide Hearth ML coursework presentation (HTML + PDF).

Outputs:
  - Отчёты/Презентация_Hearth_Курсовая_ML.html (standalone interactive 16:9 deck)
  - Отчёты/Презентация_Hearth_Курсовая_ML.pdf  (print-ready 12-page 16:9 PDF via Chrome)

Usage:
  .venv/bin/python scripts/build_presentation.py
  .venv/bin/python scripts/build_presentation.py \
      --site-qr path/to/site_qr.png \
      --github-qr path/to/github_qr.png \
      --site-url "https://xxxx-8000.euw.devtunnels.ms" \
      --github-url "https://github.com/user/hearth" \
      --supervisor "доц. Иванов И. И."
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import subprocess
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT.parent / "Отчёты"
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

DEFAULT_HTML_OUT = REPORTS_DIR / "Презентация_Hearth_Курсовая_ML.html"
DEFAULT_PDF_OUT = REPORTS_DIR / "Презентация_Hearth_Курсовая_ML.pdf"

HEARTH_MARK_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M4.5 19.5V11.5a7.5 7.5 0 0 1 15 0v8" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/>'
    '<path d="M12 9C13.1 11.3 15.5 13.1 15.5 15.6A3.5 3.5 0 0 1 8.5 15.6C8.5 13.1 10.9 11.3 12 9Z" fill="currentColor"/>'
    "</svg>"
)

QR_PLACEHOLDER_SVG = (
    '<svg width="78" height="78" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="6" y="6" width="20" height="20" rx="3" stroke="#c6613f" stroke-width="3"/>'
    '<rect x="12" y="12" width="8" height="8" rx="1.5" fill="#1f1e1d"/>'
    '<rect x="38" y="6" width="20" height="20" rx="3" stroke="#c6613f" stroke-width="3"/>'
    '<rect x="44" y="12" width="8" height="8" rx="1.5" fill="#1f1e1d"/>'
    '<rect x="6" y="38" width="20" height="20" rx="3" stroke="#c6613f" stroke-width="3"/>'
    '<rect x="12" y="44" width="8" height="8" rx="1.5" fill="#1f1e1d"/>'
    '<rect x="38" y="38" width="6" height="6" rx="1" fill="#1f1e1d"/>'
    '<rect x="48" y="38" width="10" height="6" rx="1" fill="#c6613f"/>'
    '<rect x="38" y="48" width="10" height="10" rx="1" fill="#c6613f"/>'
    '<rect x="52" y="48" width="6" height="10" rx="1" fill="#1f1e1d"/>'
    "</svg>"
)


def file_to_data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    raw = path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def fmt_int_ru(val: int | float) -> str:
    return f"{int(round(val)):,}".replace(",", " ")


def qr_card_html(label: str, subtitle: str, qr_path: str | None) -> str:
    safe_label = html.escape(label)
    safe_sub = html.escape(subtitle)
    if qr_path:
        p = Path(qr_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"QR image not found: {p}")
        uri = file_to_data_uri(p)
        box_content = f'<img src="{uri}" alt="{safe_label}" class="qr-img" />'
    else:
        box_content = (
            f'<div class="qr-placeholder">'
            f"{QR_PLACEHOLDER_SVG}"
            f'<span class="qr-ph-text">Вставить QR-код</span>'
            f"</div>"
        )
    return f"""
      <div class="qr-card">
        <div class="qr-frame">{box_content}</div>
        <div class="qr-title">{safe_label}</div>
        <div class="qr-sub">{safe_sub}</div>
      </div>
    """


def light_header(section: str, num: int, total: int = 12) -> str:
    return f"""
      <div class="slide-top">
        <div class="slide-brand">
          <span class="mini-mark">{HEARTH_MARK_SVG}</span>
          <span class="mini-name">Hearth</span>
          <span class="top-sep">·</span>
          <span class="top-section">{html.escape(section)}</span>
        </div>
        <div class="slide-num">{num:02d} / {total:02d}</div>
      </div>
    """


def light_footer() -> str:
    return """
      <div class="slide-foot">
        <span>Разработка интеллектуального дневника тренировок с голосовым вводом и обработкой голоса</span>
        <span>КНИТУ · Кафедра ИСУИР · Казань, 2026</span>
      </div>
    """


def build_html(
    site_qr: str | None,
    github_qr: str | None,
    site_url: str,
    github_url: str,
    supervisor: str | None,
) -> str:
    eval_m = load_json(DATA_DIR / "eval_metrics.json")
    nn_m = load_json(DATA_DIR / "nn_training_metrics.json")

    rag_chunks = eval_m.get("rag_chunks", 23)
    rag_docs = eval_m.get("rag_docs", 7)
    rag_ms = fmt_int_ru(eval_m.get("rag_latency_ms", 1323))
    stt_ms = fmt_int_ru(eval_m.get("stt_latency_ms", 1809))
    tts_s = f"{eval_m.get('tts_latency_ms', 18500) / 1000:.1f}".replace(".", ",")
    yolo_ms = fmt_int_ru(eval_m.get("yolo_latency_ms", 66))
    avatar_seg_ms = fmt_int_ru(eval_m.get("avatar_segments_ms", 273))
    diary_ms = fmt_int_ru(eval_m.get("diary_log_ms", 2307))
    diary_s = f"{eval_m.get('diary_log_ms', 2307) / 1000:.1f}".replace(".", ",")
    diary_tonnage = fmt_int_ru(eval_m.get("diary_tonnage", 105845))
    diary_workouts = eval_m.get("diary_workouts", 5)

    total_samples = fmt_int_ru(nn_m.get("total_samples", 2400))
    train_size = fmt_int_ru(nn_m.get("train_size", 1920))
    val_size = fmt_int_ru(nn_m.get("val_size", 480))
    param_count = fmt_int_ru(nn_m.get("param_count", 182410))
    epochs = nn_m.get("epochs", 45)
    muscle_acc = f"{nn_m.get('muscle_accuracy', 0.9958) * 100:.2f}%"
    action_acc = f"{nn_m.get('action_accuracy', 0.9417) * 100:.2f}%"
    action_f1 = f"{nn_m.get('action_macro_f1', 0.945):.3f}"
    mae_kg = f"{nn_m.get('next_1rm_mae_kg', 0.96):.2f}"
    r2_val = f"{nn_m.get('next_1rm_r2', 0.9996):.4f}"

    baselines = nn_m.get("baselines", {})
    rf_muscle = f"{baselines.get('RandomForest', {}).get('muscle_accuracy', 0.9854) * 100:.2f}%"
    lr_muscle = f"{baselines.get('LogisticRegression', {}).get('muscle_accuracy', 0.9792) * 100:.2f}%"
    ridge_mae = f"{baselines.get('Ridge', {}).get('next_1rm_mae_kg', 1.39):.2f}"
    rf_mae = f"{baselines.get('RandomForest', {}).get('next_1rm_mae_kg', 1.51):.2f}"

    # Embed assets as base64 data URIs
    er_uri = file_to_data_uri(ASSETS_DIR / "diagrams" / "er_diagram.png")
    curves_uri = file_to_data_uri(ASSETS_DIR / "diagrams" / "nn_training_curves.png")
    baselines_uri = file_to_data_uri(ASSETS_DIR / "diagrams" / "nn_baselines_comparison.png")
    cm_uri = file_to_data_uri(ASSETS_DIR / "diagrams" / "nn_confusion_matrix.png")
    latency_uri = file_to_data_uri(ASSETS_DIR / "diagrams" / "latency_bench.png")
    tab5_uri = file_to_data_uri(ASSETS_DIR / "screenshots" / "tab5.png")
    tab2_uri = file_to_data_uri(ASSETS_DIR / "screenshots" / "tab2.png")
    tab3_uri = file_to_data_uri(ASSETS_DIR / "screenshots" / "tab3.png")
    tab4_uri = file_to_data_uri(ASSETS_DIR / "screenshots" / "tab4.png")

    supervisor_block = ""
    if supervisor:
        supervisor_block = f"""
          <div class="cover-meta-item">
            <span class="cover-meta-label">Руководитель</span>
            <span class="cover-meta-val">{html.escape(supervisor)}</span>
          </div>
        """

    qr_site = qr_card_html("Live Demo · Hearth", site_url, site_qr)
    qr_gh = qr_card_html("Исходный код · GitHub", github_url, github_qr)

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Hearth — Презентация курсовой работы по ML</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Lora:wght@500;600&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --font-serif: "Lora", Georgia, "Times New Roman", serif;
      --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
      --font-mono: "JetBrains Mono", Menlo, "SF Mono", ui-monospace, monospace;

      --dark-bg: #1f1e1d;
      --dark-surface: #292826;
      --dark-surface-2: #33312e;
      --dark-ink: #eeeae2;
      --dark-muted: #aaa49a;
      --dark-line: rgba(244, 241, 234, 0.12);
      --accent: #d97757;

      --light-bg: #f5f5f3;
      --surface: #ffffff;
      --surface-soft: #ecece8;
      --ink: #171718;
      --muted: #58585f;
      --subtle: #787880;
      --line: rgba(20, 20, 22, 0.12);
      --line-strong: rgba(20, 20, 22, 0.20);
      --accent-light: #c6613f;
      --accent-soft: rgba(198, 97, 63, 0.10);
      --accent-line: rgba(198, 97, 63, 0.36);
      --ok: #15803d;
      --ok-soft: rgba(21, 128, 61, 0.10);
      --warn: #b45309;
      --warn-soft: rgba(180, 83, 9, 0.10);
    }}

    @page {{
      size: 1280px 720px;
      margin: 0;
    }}

    * {{
      box-sizing: border-box;
    }}

    html, body {{
      margin: 0;
      padding: 0;
      font-family: var(--font-sans);
      background: #141413;
      color: var(--ink);
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
      -webkit-font-smoothing: antialiased;
    }}

    /* ===== Slide base (exact 16:9 1280x720) ===== */
    .slide {{
      width: 1280px;
      height: 720px;
      position: relative;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      background: var(--light-bg);
      color: var(--ink);
      page-break-after: always;
      break-after: page;
    }}
    .slide:last-of-type {{
      page-break-after: auto;
      break-after: auto;
    }}
    .slide--dark {{
      background: var(--dark-bg);
      color: var(--dark-ink);
    }}
    .slide--light {{
      padding: 28px 52px 24px;
    }}

    /* ===== Print layout ===== */
    @media print {{
      html, body {{
        background: #ffffff;
        width: 1280px;
      }}
      .deck-viewport {{
        display: block !important;
        padding: 0 !important;
      }}
      .slide {{
        display: flex !important;
        transform: none !important;
        box-shadow: none !important;
        margin: 0 !important;
      }}
      .deck-hud {{
        display: none !important;
      }}
    }}

    /* ===== Screen interactive presentation mode ===== */
    @media screen {{
      html, body {{
        height: 100%;
        overflow: hidden;
        background: #111110;
      }}
      .deck-viewport {{
        width: 100vw;
        height: 100vh;
        display: flex;
        align-items: center;
        justify-content: center;
        position: relative;
      }}
      .slide {{
        display: none;
        transform-origin: center center;
        box-shadow: 0 28px 80px rgba(0, 0, 0, 0.55);
      }}
      .slide.active {{
        display: flex;
      }}
      body.capture-mode {{
        width: 1280px;
        height: 720px;
        background: transparent;
      }}
      body.capture-mode .deck-viewport {{
        width: 1280px;
        height: 720px;
        display: block;
      }}
      body.capture-mode .slide {{
        box-shadow: none;
        transform: none !important;
      }}
      body.capture-mode .deck-hud {{
        display: none !important;
      }}
      .deck-hud {{
        position: fixed;
        right: 20px;
        bottom: 16px;
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 6px 10px;
        border-radius: 999px;
        background: rgba(31, 30, 29, 0.88);
        border: 1px solid rgba(244, 241, 234, 0.14);
        color: #eeeae2;
        font-size: 12px;
        font-family: var(--font-mono);
        z-index: 50;
      }}
      .deck-hud button {{
        background: transparent;
        border: none;
        color: #eeeae2;
        cursor: pointer;
        width: 24px;
        height: 24px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 14px;
        padding: 0;
      }}
      .deck-hud button:hover {{
        background: rgba(244, 241, 234, 0.12);
      }}
      .deck-hud .hud-counter {{
        min-width: 48px;
        text-align: center;
      }}
    }}

    /* ===== Light slide chrome ===== */
    .slide-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--line);
      flex-shrink: 0;
    }}
    .slide-brand {{
      display: flex;
      align-items: center;
      gap: 9px;
      font-size: 13px;
      color: var(--muted);
    }}
    .mini-mark {{
      width: 19px;
      height: 19px;
      color: var(--accent-light);
      display: inline-flex;
    }}
    .mini-mark svg {{
      width: 19px;
      height: 19px;
    }}
    .mini-name {{
      font-family: var(--font-serif);
      font-weight: 600;
      font-size: 14px;
      color: var(--ink);
      letter-spacing: -0.01em;
    }}
    .top-sep {{
      color: var(--subtle);
    }}
    .top-section {{
      font-weight: 500;
      color: var(--muted);
    }}
    .slide-num {{
      font-family: var(--font-mono);
      font-size: 12.5px;
      font-weight: 500;
      color: var(--subtle);
      letter-spacing: 0.04em;
    }}

    .slide-heading {{
      margin: 18px 0 18px;
      flex-shrink: 0;
    }}
    .slide-heading h2 {{
      margin: 0;
      font-family: var(--font-serif);
      font-size: 32px;
      font-weight: 600;
      line-height: 1.16;
      letter-spacing: -0.02em;
      color: var(--ink);
    }}
    .slide-heading p {{
      margin: 6px 0 0;
      font-size: 15.5px;
      color: var(--muted);
      line-height: 1.4;
    }}

    .slide-body {{
      flex: 1;
      min-height: 0;
      display: flex;
      flex-direction: column;
    }}

    .slide-foot {{
      margin-top: 14px;
      padding-top: 10px;
      border-top: 1px solid var(--line);
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11.5px;
      color: var(--subtle);
      flex-shrink: 0;
    }}

    /* ===== Shared cards & tags ===== */
    .card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 18px 20px;
    }}
    .card--accent {{
      border-color: var(--accent-line);
      background: #fff7f4;
    }}
    .card--dark-soft {{
      background: var(--dark-surface);
      border: 1px solid var(--dark-line);
      border-radius: 14px;
      padding: 18px 22px;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-family: var(--font-mono);
      font-size: 11.5px;
      font-weight: 500;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-light);
      border: 1px solid var(--accent-line);
    }}
    .pill--ok {{
      background: var(--ok-soft);
      color: var(--ok);
      border-color: rgba(21, 128, 61, 0.28);
    }}
    .pill--dark {{
      background: rgba(217, 119, 87, 0.14);
      color: #f0a184;
      border: 1px solid rgba(217, 119, 87, 0.36);
    }}
    code, .mono {{
      font-family: var(--font-mono);
      font-size: 0.9em;
    }}
    .img-frame {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      min-height: 0;
      height: 100%;
    }}
    .img-frame img {{
      width: 100%;
      height: 100%;
      min-height: 0;
      min-width: 0;
      object-fit: contain;
      display: block;
      border-radius: 6px;
    }}

    /* ===== SLIDE 1: COVER ===== */
    .cover {{
      padding: 44px 64px 40px;
      justify-content: space-between;
      background: #1f1e1d;
    }}
    .cover-top {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 24px;
      border-bottom: 1px solid var(--dark-line);
      padding-bottom: 20px;
    }}
    .cover-uni {{
      font-size: 13.5px;
      line-height: 1.48;
      color: var(--dark-muted);
    }}
    .cover-uni strong {{
      color: var(--dark-ink);
      font-weight: 600;
    }}
    .cover-brand {{
      display: flex;
      align-items: center;
      gap: 11px;
      flex-shrink: 0;
    }}
    .cover-brand-mark {{
      width: 40px;
      height: 40px;
      color: var(--accent);
      display: inline-flex;
    }}
    .cover-brand-mark svg {{
      width: 40px;
      height: 40px;
    }}
    .cover-brand-name {{
      font-family: var(--font-serif);
      font-size: 27px;
      font-weight: 600;
      letter-spacing: -0.02em;
      color: var(--dark-ink);
    }}

    .cover-center {{
      max-width: 980px;
      margin: auto 0;
      padding: 18px 0;
    }}
    .cover-title {{
      margin: 22px 0 18px;
      font-family: var(--font-serif);
      font-size: 46px;
      font-weight: 600;
      line-height: 1.13;
      letter-spacing: -0.02em;
      color: var(--dark-ink);
    }}
    .cover-sub {{
      margin: 0;
      font-size: 19px;
      line-height: 1.48;
      color: var(--dark-muted);
      max-width: 820px;
    }}
    .cover-sub strong {{
      color: var(--dark-ink);
      font-weight: 500;
    }}

    .cover-foot {{
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      border-top: 1px solid var(--dark-line);
      padding-top: 20px;
      gap: 24px;
    }}
    .cover-meta-row {{
      display: flex;
      align-items: flex-start;
      gap: 44px;
    }}
    .cover-meta-item {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .cover-meta-label {{
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #8b857c;
    }}
    .cover-meta-val {{
      font-size: 16px;
      font-weight: 500;
      color: var(--dark-ink);
    }}
    .cover-city {{
      font-family: var(--font-mono);
      font-size: 14px;
      color: var(--dark-muted);
      letter-spacing: 0.02em;
    }}

    /* ===== SLIDE 2: PROBLEM / GOAL / TASKS ===== */
    .two-col-eq {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
    }}
    .card-kicker {{
      font-family: var(--font-mono);
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--accent-light);
      margin-bottom: 8px;
    }}
    .card h3 {{
      margin: 0 0 10px;
      font-size: 20px;
      font-weight: 600;
      line-height: 1.25;
      color: var(--ink);
    }}
    .clean-list {{
      margin: 0;
      padding-left: 18px;
      display: flex;
      flex-direction: column;
      gap: 9px;
      font-size: 15.5px;
      line-height: 1.42;
      color: #2c2c30;
    }}
    .clean-list li::marker {{
      color: var(--accent-light);
    }}
    .tasks-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
      margin-top: 18px;
      flex: 1;
    }}
    .task-card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 18px 18px 16px;
      display: flex;
      flex-direction: column;
    }}
    .task-num {{
      font-family: var(--font-serif);
      font-size: 30px;
      font-weight: 600;
      color: var(--accent-light);
      line-height: 1;
      margin-bottom: 12px;
    }}
    .task-title {{
      font-size: 16.5px;
      font-weight: 600;
      line-height: 1.25;
      color: var(--ink);
      margin-bottom: 8px;
    }}
    .task-desc {{
      font-size: 14px;
      line-height: 1.45;
      color: var(--muted);
    }}

    /* ===== SLIDE 3: TABLE & REQUIREMENTS ===== */
    .comp-table {{
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: hidden;
      font-size: 15px;
    }}
    .comp-table th {{
      background: #efefe9;
      color: var(--ink);
      font-weight: 600;
      font-size: 13.5px;
      text-align: left;
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
    }}
    .comp-table td {{
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      color: #2f2f34;
      vertical-align: middle;
    }}
    .comp-table tbody tr:last-child td {{
      border-bottom: none;
    }}
    .comp-table tr.row-hearth td {{
      background: #fdf4f0;
      color: var(--ink);
      font-weight: 600;
      border-top: 1.5px solid var(--accent-line);
    }}
    .comp-table tr.row-hearth td:first-child {{
      color: var(--accent-light);
    }}
    .badge-yes {{
      display: inline-block;
      color: var(--ok);
      background: var(--ok-soft);
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 600;
    }}
    .badge-no {{
      color: #7c7c85;
      font-size: 14px;
    }}
    .badge-mid {{
      display: inline-block;
      color: var(--warn);
      background: var(--warn-soft);
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 500;
    }}
    .req-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      margin-top: 22px;
      flex: 1;
    }}
    .req-card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 6px;
    }}
    .req-metric {{
      font-family: var(--font-serif);
      font-size: 26px;
      font-weight: 600;
      color: var(--accent-light);
      line-height: 1.1;
    }}
    .req-title {{
      font-size: 15.5px;
      font-weight: 600;
      color: var(--ink);
    }}
    .req-desc {{
      font-size: 13.8px;
      line-height: 1.42;
      color: var(--muted);
    }}

    /* ===== SLIDE 4: ARCHITECTURE TIERS ===== */
    .arch-stack {{
      display: flex;
      flex-direction: column;
      gap: 0;
      flex: 1;
      justify-content: space-between;
    }}
    .arch-tier {{
      display: grid;
      grid-template-columns: 230px 1fr;
      gap: 18px;
      align-items: stretch;
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 14px 18px;
    }}
    .arch-tier--accent {{
      border-color: var(--accent-line);
      background: #fdf4f0;
    }}
    .arch-tier-label {{
      display: flex;
      flex-direction: column;
      justify-content: center;
      padding-right: 14px;
      border-right: 1px solid var(--line);
    }}
    .arch-tier-num {{
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      color: var(--accent-light);
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }}
    .arch-tier-name {{
      font-size: 17px;
      font-weight: 600;
      color: var(--ink);
      margin-top: 3px;
    }}
    .arch-tier-sub {{
      font-size: 12.5px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .arch-nodes {{
      display: grid;
      gap: 10px;
      align-items: stretch;
    }}
    .cols-3 {{ grid-template-columns: repeat(3, 1fr); }}
    .cols-5 {{ grid-template-columns: repeat(5, 1fr); }}
    .cols-6 {{ grid-template-columns: repeat(6, 1fr); }}
    .arch-node {{
      background: #f5f5f1;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 3px;
    }}
    .arch-node--hi {{
      background: #fdf3ee;
      border-color: var(--accent-line);
    }}
    .arch-node-title {{
      font-size: 13.5px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.22;
    }}
    .arch-node-sub {{
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--muted);
      line-height: 1.25;
    }}
    .arch-arrow-row {{
      display: flex;
      justify-content: center;
      align-items: center;
      height: 22px;
      gap: 80px;
      color: var(--accent-light);
      font-size: 11.5px;
      font-family: var(--font-mono);
    }}
    .arch-arrow-item {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
    }}

    /* ===== SLIDE 5: VOICE PIPELINE + MATH ===== */
    .split-52-48 {{
      display: grid;
      grid-template-columns: 1.08fr 0.92fr;
      gap: 20px;
      flex: 1;
      min-height: 0;
    }}
    .pipe-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      justify-content: space-between;
      height: 100%;
    }}
    .pipe-step {{
      display: grid;
      grid-template-columns: 36px 1fr auto;
      gap: 12px;
      align-items: center;
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 11px 14px;
    }}
    .pipe-step--accent {{
      border-color: var(--accent-line);
      background: #fdf4f0;
    }}
    .pipe-badge {{
      width: 30px;
      height: 30px;
      border-radius: 8px;
      background: var(--ink);
      color: #ffffff;
      font-family: var(--font-mono);
      font-size: 13px;
      font-weight: 600;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .pipe-step--accent .pipe-badge {{
      background: var(--accent-light);
    }}
    .pipe-title {{
      font-size: 15px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.22;
    }}
    .pipe-sub {{
      font-size: 12.8px;
      color: var(--muted);
      margin-top: 2px;
      line-height: 1.3;
    }}
    .pipe-tag {{
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--accent-light);
      background: var(--accent-soft);
      padding: 3px 8px;
      border-radius: 6px;
      white-space: nowrap;
    }}
    .math-col {{
      display: flex;
      flex-direction: column;
      gap: 12px;
      height: 100%;
    }}
    .formula-box {{
      font-family: var(--font-mono);
      font-size: 17px;
      font-weight: 600;
      color: var(--ink);
      background: #f5f5f1;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 11px 14px;
      margin: 8px 0 6px;
      text-align: center;
    }}
    .formula-box--accent {{
      background: #fdf3ee;
      border-color: var(--accent-line);
      color: var(--accent-light);
      font-size: 18px;
    }}
    .rule-rows {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      margin-top: 8px;
    }}
    .rule-row {{
      display: grid;
      grid-template-columns: 162px 1fr;
      gap: 10px;
      align-items: center;
      font-size: 13.5px;
      padding: 7px 10px;
      border-radius: 8px;
      background: #f5f5f1;
    }}
    .rule-cond {{
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 600;
      color: var(--ink);
    }}
    .rule-act {{
      font-weight: 500;
      color: #2f2f34;
    }}

    /* ===== SLIDE 6: DATASET + ER ===== */
    .split-44-56 {{
      display: grid;
      grid-template-columns: 0.44fr 0.56fr;
      gap: 20px;
      flex: 1;
      min-height: 0;
      height: 100%;
      overflow: hidden;
    }}
    .split-44-56 > div {{
      min-height: 0;
    }}
    .stat-mini-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 8px;
    }}
    .stat-mini {{
      background: #f5f5f1;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 8px 11px;
    }}
    .stat-mini-val {{
      font-family: var(--font-serif);
      font-size: 20px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.1;
    }}
    .stat-mini-lbl {{
      font-size: 11.5px;
      color: var(--muted);
      margin-top: 2px;
    }}

    /* ===== SLIDE 7: WORKOUTDIARYNET ===== */
    .split-46-54 {{
      display: grid;
      grid-template-columns: 0.47fr 0.53fr;
      gap: 20px;
      flex: 1;
      min-height: 0;
      height: 100%;
    }}
    .nn-arch {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 10px;
      height: 100%;
    }}
    .nn-branches {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }}
    .nn-box {{
      background: #f5f5f1;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 12px 12px;
      text-align: center;
    }}
    .nn-box--shared {{
      background: #1f1e1d;
      color: #eeeae2;
      border-color: #1f1e1d;
      padding: 14px 16px;
    }}
    .nn-box--shared .nn-sub {{
      color: #b7b1a7;
    }}
    .nn-box--skip {{
      background: #fdf4f0;
      border: 1.5px solid var(--accent-line);
    }}
    .nn-heads {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }}
    .nn-title {{
      font-size: 13.5px;
      font-weight: 600;
      line-height: 1.25;
    }}
    .nn-sub {{
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--muted);
      margin-top: 4px;
      line-height: 1.3;
    }}
    .nn-arrow {{
      text-align: center;
      color: var(--accent-light);
      font-family: var(--font-mono);
      font-size: 13px;
      line-height: 1;
    }}
    .nn-meta-bar {{
      display: flex;
      justify-content: space-between;
      gap: 8px;
      padding-top: 10px;
      border-top: 1px solid var(--line);
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--muted);
    }}

    /* ===== SLIDE 8: KPI + BASELINES + CM ===== */
    .kpi-row-3 {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      margin-bottom: 16px;
      flex-shrink: 0;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px 20px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .kpi-card--accent {{
      border-color: var(--accent-line);
      background: #fdf3ee;
    }}
    .kpi-val {{
      font-family: var(--font-serif);
      font-size: 38px;
      font-weight: 600;
      line-height: 1.05;
      color: var(--ink);
      letter-spacing: -0.02em;
    }}
    .kpi-card--accent .kpi-val {{
      color: var(--accent-light);
    }}
    .kpi-lbl {{
      font-size: 14.5px;
      font-weight: 600;
      color: var(--ink);
    }}
    .kpi-cmp {{
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--muted);
    }}
    .charts-row-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      flex: 1;
      min-height: 0;
      overflow: hidden;
    }}
    .chart-card-cap {{
      font-size: 12px;
      font-weight: 500;
      color: var(--muted);
      text-align: center;
      margin-top: 6px;
      flex-shrink: 0;
    }}

    /* ===== SLIDE 9: TELEMETRY ===== */
    .split-54-46 {{
      display: grid;
      grid-template-columns: 0.56fr 0.44fr;
      gap: 20px;
      flex: 1;
      min-height: 0;
      height: 100%;
      overflow: hidden;
    }}
    .telemetry-col {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      height: 100%;
      min-height: 0;
    }}
    .telemetry-col .card {{
      padding: 14px 18px;
    }}
    .big-inline {{
      font-family: var(--font-serif);
      font-size: 28px;
      font-weight: 600;
      color: var(--accent-light);
      line-height: 1.1;
    }}
    .fixes-chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }}
    .fix-chip {{
      font-size: 12px;
      color: #2c2c30;
      background: #f5f5f1;
      border: 1px solid var(--line);
      border-radius: 7px;
      padding: 4px 8px;
      line-height: 1.25;
    }}

    /* ===== SLIDE 10: DIARY UI SHOWCASE ===== */
    .split-68-32 {{
      display: grid;
      grid-template-columns: 0.69fr 0.31fr;
      gap: 22px;
      flex: 1;
      min-height: 0;
      align-items: center;
    }}
    .shot-browser {{
      background: var(--surface);
      border: 1px solid var(--line-strong);
      border-radius: 14px;
      overflow: hidden;
      height: 100%;
      display: flex;
      flex-direction: column;
    }}
    .shot-bar {{
      height: 28px;
      background: #ecece8;
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: center;
      padding: 0 12px;
      gap: 6px;
      flex-shrink: 0;
    }}
    .shot-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #c8c7c1;
    }}
    .shot-url {{
      margin-left: 10px;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--muted);
    }}
    .shot-img-wrap {{
      flex: 1;
      min-height: 0;
      background: #f5f5f3;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }}
    .shot-img-wrap img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
      object-position: center;
      display: block;
    }}
    .callout-stack {{
      display: flex;
      flex-direction: column;
      gap: 11px;
      height: 100%;
      justify-content: center;
    }}
    .callout-item {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-left: 3.5px solid var(--accent-light);
      border-radius: 10px;
      padding: 13px 15px;
    }}
    .callout-title {{
      font-size: 15px;
      font-weight: 600;
      color: var(--ink);
      margin-bottom: 4px;
    }}
    .callout-desc {{
      font-size: 13.5px;
      line-height: 1.4;
      color: var(--muted);
    }}

    /* ===== SLIDE 11: 3-COL PLATFORM SHOWCASE ===== */
    .modules-3 {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      flex: 1;
      min-height: 0;
    }}
    .mod-card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .mod-shot {{
      height: 256px;
      background: #f5f5f3;
      border-bottom: 1px solid var(--line);
      overflow: hidden;
      padding: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }}
    .mod-shot img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
      border-radius: 6px;
    }}
    .mod-body {{
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex: 1;
      justify-content: center;
    }}
    .mod-kicker {{
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      color: var(--accent-light);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .mod-title {{
      font-size: 17.5px;
      font-weight: 600;
      color: var(--ink);
    }}
    .mod-desc {{
      font-size: 13.5px;
      line-height: 1.4;
      color: var(--muted);
    }}

    /* ===== SLIDE 12: CONCLUSION + QR ===== */
    .final-slide {{
      padding: 36px 56px 32px;
      justify-content: space-between;
      background: #1f1e1d;
    }}
    .final-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--dark-line);
      padding-bottom: 14px;
    }}
    .final-brand {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .final-brand-mark {{
      width: 24px;
      height: 24px;
      color: var(--accent);
      display: inline-flex;
    }}
    .final-brand-mark svg {{
      width: 24px;
      height: 24px;
    }}
    .final-grid {{
      display: grid;
      grid-template-columns: 1.16fr 0.84fr;
      gap: 32px;
      flex: 1;
      align-items: center;
      margin: 18px 0;
    }}
    .final-h2 {{
      margin: 0 0 16px;
      font-family: var(--font-serif);
      font-size: 36px;
      font-weight: 600;
      color: var(--dark-ink);
      letter-spacing: -0.02em;
      line-height: 1.15;
    }}
    .final-list {{
      margin: 0;
      padding: 0;
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .final-list li {{
      display: grid;
      grid-template-columns: 24px 1fr;
      gap: 10px;
      font-size: 16px;
      line-height: 1.4;
      color: #dcd6cb;
      align-items: start;
    }}
    .final-check {{
      width: 20px;
      height: 20px;
      border-radius: 6px;
      background: rgba(217, 119, 87, 0.2);
      color: #f0a184;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 12px;
      font-weight: 700;
      margin-top: 2px;
    }}
    .final-list strong {{
      color: var(--dark-ink);
    }}
    .final-future {{
      margin-top: 18px;
      padding: 11px 14px;
      border-radius: 10px;
      background: rgba(244, 241, 234, 0.05);
      border: 1px solid var(--dark-line);
      font-size: 13.5px;
      color: var(--dark-muted);
    }}
    .final-future strong {{
      color: #f0a184;
    }}

    .qr-pair {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }}
    .qr-card {{
      background: #ffffff;
      color: var(--ink);
      border-radius: 18px;
      padding: 18px 14px 16px;
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
    }}
    .qr-frame {{
      width: 172px;
      height: 172px;
      border-radius: 12px;
      background: #fafaf8;
      border: 1.5px dashed rgba(198, 97, 63, 0.38);
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      margin-bottom: 12px;
    }}
    .qr-img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }}
    .qr-placeholder {{
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 8px;
    }}
    .qr-ph-text {{
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--muted);
    }}
    .qr-title {{
      font-size: 15px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.25;
    }}
    .qr-sub {{
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--muted);
      margin-top: 4px;
      word-break: break-all;
      line-height: 1.3;
    }}

    .final-foot {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-top: 1px solid var(--dark-line);
      padding-top: 16px;
      font-size: 14px;
      color: var(--dark-muted);
    }}
    .final-thanks {{
      font-family: var(--font-serif);
      font-size: 21px;
      color: var(--dark-ink);
    }}
  </style>
</head>
<body>
  <div class="deck-viewport" id="deck">

    <!-- ==================== SLIDE 1: TITLE ==================== -->
    <section class="slide slide--dark cover active" data-slide="1">
      <div class="cover-top">
        <div class="cover-uni">
          <strong>ФГБОУ ВО «Казанский национальный исследовательский технологический университет»</strong><br />
          Кафедра Интеллектуальных систем и управления информационными ресурсами<br />
          Направление 01.03.02 «Прикладная математика и информатика»
        </div>
        <div class="cover-brand">
          <span class="cover-brand-mark">{HEARTH_MARK_SVG}</span>
          <span class="cover-brand-name">Hearth</span>
        </div>
      </div>

      <div class="cover-center">
        <span class="pill pill--dark">КУРСОВОЙ ПРОЕКТ · МАШИННОЕ ОБУЧЕНИЕ</span>
        <h1 class="cover-title">Разработка интеллектуального дневника тренировок с голосовым вводом и обработкой голоса</h1>
        <p class="cover-sub">
          Локальная мультимодальная ML-платформа <strong>Hearth</strong> для распознавания русской речи,
          анализа силовых нагрузок и персонализированных рекомендаций
        </p>
      </div>

      <div class="cover-foot">
        <div class="cover-meta-row">
          <div class="cover-meta-item">
            <span class="cover-meta-label">Выполнил</span>
            <span class="cover-meta-val">Прочувайлов М. А.</span>
          </div>
          <div class="cover-meta-item">
            <span class="cover-meta-label">Группа</span>
            <span class="cover-meta-val">831-71</span>
          </div>
          {supervisor_block}
        </div>
        <div class="cover-city">Казань, 2026</div>
      </div>
    </section>

    <!-- ==================== SLIDE 2: PROBLEM / GOAL / TASKS ==================== -->
    <section class="slide slide--light" data-slide="2">
      {light_header("Актуальность и постановка задачи", 2)}
      <div class="slide-heading">
        <h2>Актуальность, цель и задачи проекта</h2>
        <p>Автоматизация учёта силовых тренировок и безопасного планирования нагрузок без облачных сервисов</p>
      </div>
      <div class="slide-body">
        <div class="two-col-eq">
          <div class="card">
            <div class="card-kicker">Проблема</div>
            <h3>Ограничения существующих решений</h3>
            <ul class="clean-list">
              <li>Традиционные трекеры (Strong, Hevy, Excel) требуют трудоёмкого ручного ввода подходов, весов и RPE.</li>
              <li>Облачные ИИ-тренеры работают по подписке, не поддерживают свободную русскую диктовку и закрывают методику.</li>
              <li>Обычные LLM склонны к галлюцинациям рабочих весов и путают теоретический 1ПМ с весом подхода.</li>
            </ul>
          </div>
          <div class="card card--accent">
            <div class="card-kicker">Цель проекта</div>
            <h3>Единый локальный комплекс Hearth</h3>
            <ul class="clean-list">
              <li>Создать полностью автономный дневник тренировок с голосовым вводом и озвучкой ответов на русском языке.</li>
              <li>Обучить собственную многозадачную нейросеть PyTorch для классификации мышц, оценки нагрузки и прогноза 1ПМ.</li>
              <li>Исключить опасные рекомендации за счёт детерминированной двойной прогрессии и учёта восстановления (NFOR).</li>
            </ul>
          </div>
        </div>

        <div class="tasks-grid">
          <div class="task-card">
            <div class="task-num">01</div>
            <div class="task-title">Данные и база знаний</div>
            <div class="task-desc">Сформировать персонализированный датасет ({total_samples} записей), {rag_docs} документов БЗ и схему SQLite.</div>
          </div>
          <div class="task-card">
            <div class="task-num">02</div>
            <div class="task-title">Офлайн-конвейер речи</div>
            <div class="task-desc">Связать <code>faster-whisper small</code>, быстрый парсер, гибридный RAG и синтез <code>F5-TTS_RUSSIAN</code>.</div>
          </div>
          <div class="task-card">
            <div class="task-num">03</div>
            <div class="task-title">Нейросеть PyTorch</div>
            <div class="task-desc">Спроектировать и обучить остаточную сеть <code>WorkoutDiaryNet</code>, сравнить с 3 бейзлайнами.</div>
          </div>
          <div class="task-card">
            <div class="task-num">04</div>
            <div class="task-title">Web UI и телеметрия</div>
            <div class="task-desc">Встроить дневник в платформу Hearth, измерить задержки на Apple M2 Pro и покрыть тестами.</div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 3: ANALOGS & REQUIREMENTS ==================== -->
    <section class="slide slide--light" data-slide="3">
      {light_header("Сравнительный анализ и требования", 3)}
      <div class="slide-heading">
        <h2>Сравнение с аналогами и ограничения платформы</h2>
        <p>Сочетание голосового ввода на русском языке, двойной прогрессии и 100% локального исполнения</p>
      </div>
      <div class="slide-body">
        <table class="comp-table">
          <thead>
            <tr>
              <th style="width:22%">Система / Аналог</th>
              <th style="width:19%">Голосовой ввод RU</th>
              <th style="width:20%">Двойная прогрессия</th>
              <th style="width:17%">Офлайн-режим</th>
              <th style="width:22%">Своя нейросеть и БЗ</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Strong / Hevy</td>
              <td><span class="badge-no">Нет</span></td>
              <td><span class="badge-no">Только графики</span></td>
              <td><span class="badge-mid">Частично</span></td>
              <td><span class="badge-no">Нет</span></td>
            </tr>
            <tr>
              <td>Fitbod (AI)</td>
              <td><span class="badge-no">Нет</span></td>
              <td><span class="badge-mid">Облачная эвристика</span></td>
              <td><span class="badge-no">Нет (облако)</span></td>
              <td><span class="badge-no">Закрытая облачная</span></td>
            </tr>
            <tr>
              <td>Таблицы Excel</td>
              <td><span class="badge-no">Нет</span></td>
              <td><span class="badge-mid">Ручные формулы</span></td>
              <td><span class="badge-yes">Да</span></td>
              <td><span class="badge-no">Нет</span></td>
            </tr>
            <tr class="row-hearth">
              <td>Hearth (разработка)</td>
              <td><span class="badge-yes">Whisper small</span></td>
              <td><span class="badge-yes">1ПМ + RPE/RIR</span></td>
              <td><span class="badge-yes">100% офлайн</span></td>
              <td><span class="badge-yes">PyTorch + {rag_docs} БЗ</span></td>
            </tr>
          </tbody>
        </table>

        <div class="req-grid">
          <div class="req-card">
            <div class="req-metric">&le; 3 с</div>
            <div class="req-title">Скорость отклика</div>
            <div class="req-desc">Полный цикл разбора и расчёта плана тренировки на прогретом Apple M2 Pro (достигнуто <strong>{diary_s} с</strong>, RAG — <strong>{rag_ms} мс</strong>).</div>
          </div>
          <div class="req-card">
            <div class="req-metric">16 ГБ RAM</div>
            <div class="req-title">Память Apple M2 Pro</div>
            <div class="req-desc">Ленивая загрузка тяжёлых моделей (Whisper, F5-TTS, YOLOv8s, NN), <code>OLLAMA_KEEP_ALIVE=5m</code> и выгрузка LLM перед липсинком.</div>
          </div>
          <div class="req-card">
            <div class="req-metric">0 облаков</div>
            <div class="req-title">Приватность и безопасность</div>
            <div class="req-desc">Никаких платных API и отправки личных данных. Строгий запрет подмены рабочего веса на теоретический 1ПМ, учёт NFOR.</div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 4: ARCHITECTURE ==================== -->
    <section class="slide slide--light" data-slide="4">
      {light_header("Архитектура системы", 4)}
      <div class="slide-heading">
        <h2>Архитектура платформы Hearth</h2>
        <p>Модульный стек из четырёх уровней: от двутемного веб-интерфейса до локальных моделей и SQLite</p>
      </div>
      <div class="slide-body">
        <div class="arch-stack">
          <div class="arch-tier">
            <div class="arch-tier-label">
              <span class="arch-tier-num">Уровень 1</span>
              <span class="arch-tier-name">Web UI Hearth</span>
              <span class="arch-tier-sub">HTML5 · CSS3 · Vanilla JS</span>
            </div>
            <div class="arch-nodes cols-3">
              <div class="arch-node">
                <div class="arch-node-title">Ассистент (ЛР 1–3)</div>
                <div class="arch-node-sub">RAG · голос · фото YOLO · БЗ</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">ИИ-Аватар (ЛР 4)</div>
                <div class="arch-node-sub">5-state клипы · LatentSync v1.5</div>
              </div>
              <div class="arch-node arch-node--hi">
                <div class="arch-node-title">Дневник тренировок (КР)</div>
                <div class="arch-node-sub">5 KPI · SVG-графики · модалка «+»</div>
              </div>
            </div>
          </div>

          <div class="arch-arrow-row">
            <span class="arch-arrow-item">&#8595; HTTP / JSON + WebM аудио</span>
            <span class="arch-arrow-item">&#8593; Ответ, план весов, WAV/MP4</span>
          </div>

          <div class="arch-tier">
            <div class="arch-tier-label">
              <span class="arch-tier-num">Уровень 2</span>
              <span class="arch-tier-name">FastAPI Backend</span>
              <span class="arch-tier-sub">Python 3.11 · app.state.rag</span>
            </div>
            <div class="arch-nodes cols-5">
              <div class="arch-node">
                <div class="arch-node-title">rag</div>
                <div class="arch-node-sub">/api/rag/*</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">voice</div>
                <div class="arch-node-sub">/api/voice/*</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">vision</div>
                <div class="arch-node-sub">/api/vision/*</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">avatar</div>
                <div class="arch-node-sub">/api/avatar/*</div>
              </div>
              <div class="arch-node arch-node--hi">
                <div class="arch-node-title">diary</div>
                <div class="arch-node-sub">/api/diary/*</div>
              </div>
            </div>
          </div>

          <div class="arch-arrow-row">
            <span class="arch-arrow-item">&#8595; Сервисный слой и ленивая загрузка</span>
            <span class="arch-arrow-item">&#8595; Apple Silicon MPS / CPU (int8)</span>
          </div>

          <div class="arch-tier arch-tier--accent">
            <div class="arch-tier-label">
              <span class="arch-tier-num">Уровень 3</span>
              <span class="arch-tier-name">Локальное ML-ядро</span>
              <span class="arch-tier-sub">100% офлайн инференс</span>
            </div>
            <div class="arch-nodes cols-6">
              <div class="arch-node arch-node--hi">
                <div class="arch-node-title">Whisper small</div>
                <div class="arch-node-sub">STT RU · int8</div>
              </div>
              <div class="arch-node arch-node--hi">
                <div class="arch-node-title">WorkoutDiaryNet</div>
                <div class="arch-node-sub">PyTorch Multi-Task</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">Ollama LLM</div>
                <div class="arch-node-sub">qwen2.5 + nomic</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">F5-TTS RU</div>
                <div class="arch-node-sub">nfe=16 · MPS</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">YOLOv8s</div>
                <div class="arch-node-sub">CV · {yolo_ms} мс</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">LatentSync</div>
                <div class="arch-node-sub">v1.5 · diff.</div>
              </div>
            </div>
          </div>

          <div class="arch-arrow-row">
            <span class="arch-arrow-item">&#8595; Чтение / запись</span>
            <span class="arch-arrow-item">&#8595; Автоиндексация записей дневника</span>
          </div>

          <div class="arch-tier">
            <div class="arch-tier-label">
              <span class="arch-tier-num">Уровень 4</span>
              <span class="arch-tier-name">Хранилища SQLite</span>
              <span class="arch-tier-sub">Локальные файлы data/*.db</span>
            </div>
            <div class="arch-nodes cols-3">
              <div class="arch-node arch-node--hi">
                <div class="arch-node-title">diary.db</div>
                <div class="arch-node-sub">workouts: упражнения, 1ПМ, RPE, тоннаж</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">rag_vectors.db</div>
                <div class="arch-node-sub">documents: {rag_chunks} чанков × 768 float32</div>
              </div>
              <div class="arch-node">
                <div class="arch-node-title">chats.db</div>
                <div class="arch-node-sub">chat_sessions · chat_messages (1:N)</div>
              </div>
            </div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 5: VOICE PIPELINE + MATH ==================== -->
    <section class="slide slide--light" data-slide="5">
      {light_header("Голосовой конвейер и математическая модель", 5)}
      <div class="slide-heading">
        <h2>От диктовки к безопасному плану рабочих весов</h2>
        <p>Детерминированный разбор и формулы физиологии исключают галлюцинации языковой модели</p>
      </div>
      <div class="slide-body">
        <div class="split-52-48">
          <div class="pipe-list">
            <div class="pipe-step">
              <div class="pipe-badge">1</div>
              <div>
                <div class="pipe-title">Запись речи в UI Hearth</div>
                <div class="pipe-sub">Модалка «+ Тренировка», MediaRecorder (WebM / Opus) с живым эквалайзером</div>
              </div>
              <span class="pipe-tag">POST /voice</span>
            </div>
            <div class="pipe-step">
              <div class="pipe-badge">2</div>
              <div>
                <div class="pipe-title">Конвертация и распознавание</div>
                <div class="pipe-sub"><code>ffmpeg</code> (16 кГц моно) → <code>faster-whisper small</code> + словарь терминов</div>
              </div>
              <span class="pipe-tag">~{stt_ms} мс</span>
            </div>
            <div class="pipe-step pipe-step--accent">
              <div class="pipe-badge">3</div>
              <div>
                <div class="pipe-title">Быстрый парсер и группы мышц</div>
                <div class="pipe-sub"><code>_fast_parse_workout()</code> (3 порядка слов RU) + <code>infer_muscle_group()</code></div>
              </div>
              <span class="pipe-tag">без LLM</span>
            </div>
            <div class="pipe-step pipe-step--accent">
              <div class="pipe-badge">4</div>
              <div>
                <div class="pipe-title">Прогрессия и WorkoutDiaryNet</div>
                <div class="pipe-sub">Расчёт 1ПМ, прогноз следующего цикла и классификация стратегии нагрузки</div>
              </div>
              <span class="pipe-tag">PyTorch</span>
            </div>
            <div class="pipe-step">
              <div class="pipe-badge">5</div>
              <div>
                <div class="pipe-title">SQLite, автоиндекс RAG и совет ИИ</div>
                <div class="pipe-sub">Сохранение в <code>diary.db</code>, индекс <code>'diary'</code>, краткий совет <code>qwen2.5</code></div>
              </div>
              <span class="pipe-tag">~{diary_ms} мс</span>
            </div>
            <div class="pipe-step">
              <div class="pipe-badge">6</div>
              <div>
                <div class="pipe-title">Озвучка и визуализация</div>
                <div class="pipe-sub"><code>F5-TTS_RUSSIAN</code> (nfe=16, RU-нормализатор чисел) + обновление KPI и графиков</div>
              </div>
              <span class="pipe-tag">MPS</span>
            </div>
          </div>

          <div class="math-col">
            <div class="card">
              <div class="card-kicker">Базовые метрики объёма</div>
              <div class="formula-box">КПШ = S &times; R &nbsp;&nbsp;·&nbsp;&nbsp; Тоннаж = S &times; R &times; W</div>
              <div style="font-size:13px;color:var(--muted);line-height:1.4">
                Где <code>S</code> — число подходов, <code>R</code> — повторений, <code>W</code> — рабочий вес (кг).
              </div>
            </div>

            <div class="card card--accent">
              <div class="card-kicker">Теоретический 1ПМ (Эпли, 1985)</div>
              <div class="formula-box formula-box--accent">1ПМ = W &times; (1 + R / 30)</div>
              <div style="font-size:13.5px;color:#2c2c30;line-height:1.42">
                Пример: жим <strong>100 кг &times; 7</strong> &#8594; 1ПМ <strong>123,3 кг</strong>.<br />
                <strong>Принцип безопасности:</strong> 1ПМ служит только ориентиром силы и <u>никогда</u> не назначается рабочим весом.
              </div>
            </div>

            <div class="card" style="flex:1">
              <div class="card-kicker">Двойная прогрессия и авторегуляция (RPE / RIR)</div>
              <div class="rule-rows">
                <div class="rule-row">
                  <span class="rule-cond">Верх повт. + RPE &le; 8</span>
                  <span class="rule-act" style="color:var(--ok)">+2,5 кг (верх) / +5 кг (низ)</span>
                </div>
                <div class="rule-row">
                  <span class="rule-cond">В коридоре / RPE 8.5–9</span>
                  <span class="rule-act" style="color:var(--warn)">Закрепить вес, +1 повторение</span>
                </div>
                <div class="rule-row">
                  <span class="rule-cond">RPE &ge; 9.5 или NFOR</span>
                  <span class="rule-act" style="color:var(--accent-light)">Разгрузка (Deload &minus;10%)</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 6: DATASET & ER ==================== -->
    <section class="slide slide--light" data-slide="6">
      {light_header("Данные, база знаний и хранилища", 6)}
      <div class="slide-heading">
        <h2>Датасет ({total_samples} записей), RAG и схема SQLite</h2>
        <p>Обучающая выборка откалибрована под реальный профиль атлета и сплит Верх/Низ</p>
      </div>
      <div class="slide-body">
        <div class="split-44-56">
          <div style="display:flex;flex-direction:column;gap:12px;min-height:0">
            <div class="card" style="padding:14px 18px">
              <div class="card-kicker" style="margin-bottom:5px">Персонализированный датасет</div>
              <h3 style="font-size:18px;margin-bottom:6px">workout_diary_dataset.csv</h3>
              <div style="font-size:13px;color:var(--muted);line-height:1.38">
                Профиль: <strong>86 кг, 178 см</strong>, сплит Верх/Низ (2/1/2/2), цель — жим лёжа <strong>125 кг</strong>.
                Включены реальные упражнения программы и маркеры недовосстановления NFOR (сон, стресс, аппетит).
              </div>
              <div class="stat-mini-grid">
                <div class="stat-mini">
                  <div class="stat-mini-val">{total_samples}</div>
                  <div class="stat-mini-lbl">размеченных записей RU</div>
                </div>
                <div class="stat-mini">
                  <div class="stat-mini-val">{train_size} / {val_size}</div>
                  <div class="stat-mini-lbl">train / val (стратифиц.)</div>
                </div>
                <div class="stat-mini">
                  <div class="stat-mini-val">6 групп</div>
                  <div class="stat-mini-lbl">Грудь, Спина, Ноги, Плечи…</div>
                </div>
                <div class="stat-mini">
                  <div class="stat-mini-val">3 цели</div>
                  <div class="stat-mini-lbl">мышцы · нагрузка · след. 1ПМ</div>
                </div>
              </div>
            </div>

            <div class="card card--accent" style="flex:1;padding:14px 18px;min-height:0;overflow:hidden">
              <div class="card-kicker" style="margin-bottom:5px">База знаний и гибридный поиск</div>
              <h3 style="font-size:17.5px;margin-bottom:8px">{rag_docs} Markdown-документов &#8594; {rag_chunks} чанка</h3>
              <ul class="clean-list" style="font-size:13px;gap:5px;line-height:1.35">
                <li>Техника, основы, периодизация и разделение 1ПМ / рабочего веса.</li>
                <li>Восстановление, питание, профилактика травм и персональный профиль.</li>
                <li>Векторы <code>nomic-embed-text</code> (768 float32) + доменный лексический фильтр.</li>
              </ul>
            </div>
          </div>

          <div class="img-frame">
            <img src="{er_uri}" alt="Схема баз данных SQLite: diary.db, rag_vectors.db, chats.db" />
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 7: WORKOUTDIARYNET ==================== -->
    <section class="slide slide--light" data-slide="7">
      {light_header("Собственная модель машинного обучения", 7)}
      <div class="slide-heading">
        <h2>Нейросеть WorkoutDiaryNet (PyTorch)</h2>
        <p>Двухветочная остаточная многозадачная архитектура (Residual Multi-Task MLP)</p>
      </div>
      <div class="slide-body">
        <div class="split-46-54">
          <div class="card nn-arch">
            <div class="card-kicker" style="margin-bottom:0">Топология сети · {param_count} параметров</div>

            <div class="nn-branches">
              <div class="nn-box">
                <div class="nn-title">Текстовая ветвь (RU)</div>
                <div class="nn-sub">TF-IDF слов и char n-grams<br /><strong>1 300 признаков</strong></div>
              </div>
              <div class="nn-box">
                <div class="nn-title">Числовая ветвь</div>
                <div class="nn-sub">StandardScaler: подходы, вес,<br />RPE, сон, 1ПМ (<strong>9 признаков</strong>)</div>
              </div>
            </div>

            <div class="nn-arrow">&#8595; Конкатенация ветвей &#8595;</div>

            <div class="nn-box nn-box--shared">
              <div class="nn-title">Общий латентный блок</div>
              <div class="nn-sub">Linear &#8594; LayerNorm &#8594; GELU &#8594; Dropout</div>
            </div>

            <div class="nn-arrow">&#8595; 3 независимые головы обучения &#8595;</div>

            <div class="nn-heads">
              <div class="nn-box">
                <div class="nn-title">Группа мышц</div>
                <div class="nn-sub">6 классов<br />CrossEntropyLoss</div>
              </div>
              <div class="nn-box">
                <div class="nn-title">Нагрузка</div>
                <div class="nn-sub">3 класса (&#8593; / = / Deload)<br />CrossEntropyLoss</div>
              </div>
              <div class="nn-box nn-box--skip">
                <div class="nn-title">След. 1ПМ (Skip)</div>
                <div class="nn-sub"><code>1ПМ + &Delta;&#770;</code> · SmoothL1<br />ошибка <strong>&minus;6&times;</strong></div>
              </div>
            </div>

            <div class="nn-meta-bar">
              <span>AdamW</span>
              <span>CosineAnnealingLR</span>
              <span>{epochs} эпох</span>
              <span>Best val_loss</span>
            </div>
          </div>

          <div class="img-frame">
            <img src="{curves_uri}" alt="Кривые функции потерь и точности обучения WorkoutDiaryNet" />
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 8: BASELINES & CONFUSION MATRIX ==================== -->
    <section class="slide slide--light" data-slide="8">
      {light_header("Экспериментальные результаты", 8)}
      <div class="slide-heading">
        <h2>Сравнение с бейзлайнами и матрицы ошибок</h2>
        <p>Валидационная выборка ({val_size} записей): единая сеть превосходит классические модели на ключевых задачах</p>
      </div>
      <div class="slide-body">
        <div class="kpi-row-3">
          <div class="kpi-card kpi-card--accent">
            <div class="kpi-val">{muscle_acc}</div>
            <div class="kpi-lbl">Точность группы мышц</div>
            <div class="kpi-cmp">vs {rf_muscle} RandomForest · {lr_muscle} LogReg</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-val">{action_acc}</div>
            <div class="kpi-lbl">Стратегия нагрузки</div>
            <div class="kpi-cmp">Macro-F1 = {action_f1} · 3 класса (&#8593; / = / Deload)</div>
          </div>
          <div class="kpi-card kpi-card--accent">
            <div class="kpi-val">{mae_kg} кг</div>
            <div class="kpi-lbl">MAE прогноза след. 1ПМ</div>
            <div class="kpi-cmp">R&sup2; = {r2_val} · vs {ridge_mae} кг Ridge · {rf_mae} кг RF</div>
          </div>
        </div>

        <div class="charts-row-2">
          <div class="img-frame" style="flex-direction:column;padding:10px 12px 8px">
            <img src="{baselines_uri}" alt="Сравнение WorkoutDiaryNet с классическими бейзлайнами" style="flex:1;min-height:0" />
            <div class="chart-card-cap">Сравнение качества классификации и ошибки регрессии (val)</div>
          </div>
          <div class="img-frame" style="flex-direction:column;padding:10px 12px 8px">
            <img src="{cm_uri}" alt="Матрицы ошибок классификации группы мышц и стратегии нагрузки" style="flex:1;min-height:0" />
            <div class="chart-card-cap">Матрицы ошибок по 6 мышечным группам и 3 стратегиям нагрузки</div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 9: TELEMETRY & TESTS ==================== -->
    <section class="slide slide--light" data-slide="9">
      {light_header("Телеметрия и качество", 9)}
      <div class="slide-heading">
        <h2>Производительность на Apple M2 Pro и тестирование</h2>
        <p>Оптимизация конвейера на ноутбуке с 16 ГБ Unified RAM и автоматизированная проверка модулей</p>
      </div>
      <div class="slide-body">
        <div class="split-54-46">
          <div class="img-frame" style="flex-direction:column;padding:12px 14px 10px">
            <img src="{latency_uri}" alt="Задержки модулей платформы на Apple M2 Pro" style="flex:1;min-height:0" />
            <div class="chart-card-cap">Аппаратный стенд: Apple MacBook Pro · M2 Pro · 16 ГБ Unified RAM · macOS</div>
          </div>

          <div class="telemetry-col">
            <div class="card card--accent">
              <div class="card-kicker">Ускорение анализа записи</div>
              <div class="big-inline">14,8 с &#8594; {diary_s} с (&times;6,4)</div>
              <div style="font-size:13.5px;color:var(--muted);margin-top:6px;line-height:1.4">
                Запись дневника — <strong>{diary_ms} мс</strong>, гибридный RAG — <strong>{rag_ms} мс</strong>,
                Whisper STT — <strong>{stt_ms} мс</strong>, YOLOv8s — <strong>{yolo_ms} мс</strong>, F5-TTS — {tts_s} с (MPS).
              </div>
            </div>

            <div class="card">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:6px">
                <div class="card-kicker" style="margin-bottom:0">Автоматизированное тестирование</div>
                <span class="pill pill--ok">PASSED</span>
              </div>
              <div style="font-size:24px;font-weight:700;font-family:var(--font-serif);color:var(--ink)">38 / 38 тестов pytest</div>
              <div style="font-size:13.5px;color:var(--muted);margin-top:5px;line-height:1.4">
                10 тестовых модулей бэкенда + <code>node --check frontend/app.js</code> (91 DOM-идентификатор, без тяжёлых <code>backdrop-filter</code>).
              </div>
            </div>

            <div class="card" style="flex:1">
              <div class="card-kicker">Устранены 5 ограничений локальных моделей</div>
              <div class="fixes-chips">
                <span class="fix-chip">Сжатый косинус RAG &#8594; доменный фильтр</span>
                <span class="fix-chip">Сырой LaTeX 3B &#8594; очистка формул</span>
                <span class="fix-chip">Галлюцинации весов &#8594; двойная прогрессия</span>
                <span class="fix-chip">Задержка 14,8 с &#8594; быстрый парсер</span>
                <span class="fix-chip">Числа в F5-TTS &#8594; RU-нормализатор</span>
              </div>
            </div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 10: DIARY UI SHOWCASE ==================== -->
    <section class="slide slide--light" data-slide="10">
      {light_header("Интерфейс дневника тренировок", 10)}
      <div class="slide-heading">
        <h2>Веб-интерфейс Hearth: Дневник тренировок</h2>
        <p>Чистая редакционная эстетика со светлой и тёмной темами, без сборщиков (HTML5 / CSS3 / Vanilla JS)</p>
      </div>
      <div class="slide-body">
        <div class="split-68-32">
          <div class="shot-browser">
            <div class="shot-bar">
              <span class="shot-dot"></span>
              <span class="shot-dot"></span>
              <span class="shot-dot"></span>
              <span class="shot-url">http://127.0.0.1:8000 · Hearth · Дневник тренировок</span>
            </div>
            <div class="shot-img-wrap">
              <img src="{tab5_uri}" alt="Интерфейс раздела Дневник тренировок в Hearth" />
            </div>
          </div>

          <div class="callout-stack">
            <div class="callout-item">
              <div class="callout-title">5 KPI-карточек прогресса</div>
              <div class="callout-desc"><strong>+8,2%</strong> по 1ПМ, ср. длительность <strong>120 мин</strong>, вес <strong>86,0 кг</strong>, тоннаж <strong>{diary_tonnage} кг</strong> ({diary_workouts} трен.), ср. <strong>RPE 8</strong>.</div>
            </div>
            <div class="callout-item">
              <div class="callout-title">Плоские SVG-графики</div>
              <div class="callout-desc">Тоннаж по датам и распределение рабочих подходов по группам мышц без сторонних тяжёлых библиотек.</div>
            </div>
            <div class="callout-item">
              <div class="callout-title">Модалка «+ Тренировка»</div>
              <div class="callout-desc">Голосовая диктовка с живым эквалайзером, мгновенный парсинг и структурированный план рабочих весов.</div>
            </div>
            <div class="callout-item">
              <div class="callout-title">Плавающий чат «Аналитика ИИ»</div>
              <div class="callout-desc">Контекстные вопросы по дневнику и базе знаний прямо поверх таблицы упражнений; настройки NN — в Ассистенте.</div>
            </div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 11: UNIFIED PLATFORM (LABS 1-4) ==================== -->
    <section class="slide slide--light" data-slide="11">
      {light_header("Единая мультимодальная платформа", 11)}
      <div class="slide-heading">
        <h2>Интеграция с лабораторными модулями (ЛР 1–4)</h2>
        <p>Все подсистемы разделяют единое RAG-ядро, общую базу знаний и историю диалогов в Hearth</p>
      </div>
      <div class="slide-body">
        <div class="modules-3">
          <div class="mod-card">
            <div class="mod-shot">
              <img src="{tab2_uri}" alt="Текстовый и голосовой RAG-ассистент F5-TTS" />
            </div>
            <div class="mod-body">
              <span class="mod-kicker">ЛР 1–2 · RAG + Голос</span>
              <div class="mod-title">Текстовый и голосовой чат</div>
              <div class="mod-desc"><code>nomic-embed-text</code> + <code>qwen2.5</code> по БЗ и дневнику, озвучка <code>F5-TTS_RUSSIAN</code> с загрузкой своего образца голоса.</div>
            </div>
          </div>

          <div class="mod-card">
            <div class="mod-shot">
              <img src="{tab3_uri}" alt="Компьютерное зрение YOLOv8s и RAG" />
            </div>
            <div class="mod-body">
              <span class="mod-kicker">ЛР 3 · Зрение (YOLO + RAG)</span>
              <div class="mod-title">Детекция объектов на фото</div>
              <div class="mod-desc">Локальный инференс <code>YOLOv8s</code> (<strong>{yolo_ms} мс</strong>) и передача структурированного отчёта в RAG для ответов на вопросы.</div>
            </div>
          </div>

          <div class="mod-card">
            <div class="mod-shot">
              <img src="{tab4_uri}" alt="ИИ-Аватар с Segment Bank и LatentSync" />
            </div>
            <div class="mod-body">
              <span class="mod-kicker">ЛР 4 · ИИ-Аватар</span>
              <div class="mod-title">Говорящий аватар</div>
              <div class="mod-desc">Быстрый режим 5-state <code>Segment Bank</code> (<strong>{avatar_seg_ms} мс</strong>) и диффузионный липсинк <code>LatentSync v1.5</code>.</div>
            </div>
          </div>
        </div>
      </div>
      {light_footer()}
    </section>

    <!-- ==================== SLIDE 12: CONCLUSION & QR ==================== -->
    <section class="slide slide--dark final-slide" data-slide="12">
      <div class="final-top">
        <div class="final-brand">
          <span class="final-brand-mark">{HEARTH_MARK_SVG}</span>
          <span style="font-family:var(--font-serif);font-size:19px;font-weight:600;color:var(--dark-ink)">Hearth</span>
          <span style="color:#78736b">·</span>
          <span style="font-size:13px;color:var(--dark-muted)">Итоги и демонстрация</span>
        </div>
        <div style="font-family:var(--font-mono);font-size:12.5px;color:#8b857c">12 / 12</div>
      </div>

      <div class="final-grid">
        <div>
          <h2 class="final-h2">Основные результаты работы</h2>
          <ul class="final-list">
            <li>
              <span class="final-check">&#10003;</span>
              <span>Собран персонализированный датасет (<strong>{total_samples} записей</strong>), база знаний ({rag_docs} док., {rag_chunks} чанка) и схема SQLite из 3 баз.</span>
            </li>
            <li>
              <span class="final-check">&#10003;</span>
              <span>Реализован офлайн-конвейер <strong>Whisper small &#8594; детерминированный парсер &#8594; двойная прогрессия &#8594; F5-TTS RU</strong> без галлюцинаций весов.</span>
            </li>
            <li>
              <span class="final-check">&#10003;</span>
              <span>Обучена сеть <strong>WorkoutDiaryNet</strong> ({param_count} параметров): <strong>{muscle_acc}</strong> мышцы, <strong>{action_acc}</strong> нагрузка, <strong>MAE {mae_kg} кг</strong> (R&sup2; = {r2_val}).</span>
            </li>
            <li>
              <span class="final-check">&#10003;</span>
              <span>Подтверждена скорость на Apple M2 Pro: <strong>{diary_s} с</strong> полный цикл записи дневника; <strong>38/38 pytest PASSED</strong>.</span>
            </li>
            <li>
              <span class="final-check">&#10003;</span>
              <span>Создан единый двутемный интерфейс <strong>Hearth</strong>, объединивший курсовую и все 4 лабораторные работы.</span>
            </li>
          </ul>
          <div class="final-future">
            <strong>Дальнейшее развитие:</strong> потоковый вывод (SSE), квантование F5-TTS под Apple MLX, экспорт дневника в CSV/PDF.
          </div>
        </div>

        <div class="qr-pair">
          {qr_site}
          {qr_gh}
        </div>
      </div>

      <div class="final-foot">
        <span class="final-thanks">Спасибо за внимание — готов ответить на вопросы</span>
        <span>Прочувайлов М. А. · гр. 831-71 · КНИТУ, 2026</span>
      </div>
    </section>

  </div>

  <div class="deck-hud" id="hud" aria-label="Навигация по слайдам">
    <button type="button" id="prev-btn" title="Назад (&#8592;)">&#8592;</button>
    <span class="hud-counter" id="hud-counter">01 / 12</span>
    <button type="button" id="next-btn" title="Вперёд (&#8594;)">&#8594;</button>
    <button type="button" id="fs-btn" title="Полный экран (F)">&#x26F6;</button>
  </div>

  <script>
    (function () {{
      const slides = Array.from(document.querySelectorAll(".slide"));
      const counter = document.getElementById("hud-counter");
      const total = slides.length;
      const params = new URLSearchParams(window.location.search);
      const captureSlide = parseInt(params.get("slide") || "", 10);
      let idx = 0;

      function pad(n) {{
        return String(n).padStart(2, "0");
      }}

      function scaleActive() {{
        if (document.body.classList.contains("capture-mode")) return;
        const scale = Math.min(window.innerWidth / 1280, window.innerHeight / 720, 1);
        slides.forEach((s) => {{
          s.style.transform = scale < 1 ? `scale(${{scale}})` : "none";
        }});
      }}

      function show(next) {{
        idx = Math.max(0, Math.min(total - 1, next));
        slides.forEach((s, i) => s.classList.toggle("active", i === idx));
        counter.textContent = `${{pad(idx + 1)}} / ${{pad(total)}}`;
      }}

      if (!Number.isNaN(captureSlide) && captureSlide >= 1 && captureSlide <= total) {{
        document.body.classList.add("capture-mode");
        show(captureSlide - 1);
        return;
      }}

      document.getElementById("prev-btn").addEventListener("click", () => show(idx - 1));
      document.getElementById("next-btn").addEventListener("click", () => show(idx + 1));
      document.getElementById("fs-btn").addEventListener("click", () => {{
        if (!document.fullscreenElement) {{
          document.documentElement.requestFullscreen?.();
        }} else {{
          document.exitFullscreen?.();
        }}
      }});

      window.addEventListener("keydown", (e) => {{
        if (e.key === "ArrowRight" || e.key === " " || e.key === "PageDown") {{
          e.preventDefault();
          show(idx + 1);
        }} else if (e.key === "ArrowLeft" || e.key === "PageUp") {{
          e.preventDefault();
          show(idx - 1);
        }} else if (e.key === "Home") {{
          show(0);
        }} else if (e.key === "End") {{
          show(total - 1);
        }} else if (e.key.toLowerCase() === "f") {{
          document.getElementById("fs-btn").click();
        }}
      }});

      window.addEventListener("resize", scaleActive);
      show(0);
      scaleActive();
    }})();
  </script>
</body>
</html>
"""


def export_pdf(html_path: Path, pdf_path: Path) -> None:
    if not Path(CHROME_BIN).exists():
        raise FileNotFoundError(f"Google Chrome not found at {CHROME_BIN}")
    url = "file://" + quote(str(html_path))
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Chrome PDF export failed ({res.returncode}): {res.stderr.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Hearth ML coursework presentation (HTML + PDF).")
    parser.add_argument("--site-qr", default=None, help="Path to PNG/SVG QR image for Live Demo")
    parser.add_argument("--github-qr", default=None, help="Path to PNG/SVG QR image for GitHub")
    parser.add_argument("--site-url", default="VS Code Port Forward · :8000", help="Caption under Live Demo QR")
    parser.add_argument("--github-url", default="github.com/...", help="Caption under GitHub QR")
    parser.add_argument("--supervisor", default=None, help="Optional supervisor name on title slide")
    parser.add_argument("--html-out", default=str(DEFAULT_HTML_OUT), help="Output HTML path")
    parser.add_argument("--pdf-out", default=str(DEFAULT_PDF_OUT), help="Output PDF path")
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF export")
    args = parser.parse_args()

    html_out = Path(args.html_out).resolve()
    pdf_out = Path(args.pdf_out).resolve()
    html_out.parent.mkdir(parents=True, exist_ok=True)

    html_content = build_html(
        site_qr=args.site_qr,
        github_qr=args.github_qr,
        site_url=args.site_url,
        github_url=args.github_url,
        supervisor=args.supervisor,
    )
    html_out.write_text(html_content, encoding="utf-8")
    print(f"HTML saved: {html_out} ({html_out.stat().st_size:,} bytes)")

    if not args.no_pdf:
        pdf_out.parent.mkdir(parents=True, exist_ok=True)
        export_pdf(html_out, pdf_out)
        print(f"PDF saved:  {pdf_out} ({pdf_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
