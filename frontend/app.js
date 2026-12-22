/* Hearth — Unified Multimodal Assistant, AI Avatar & Redesigned Workout Diary */

const state = {
  history: [],
  currentChatId: null,
  chats: [],
  strictRag: false,
  visionFile: null,
  visionSample: null,
  visionPreviewUrl: null,
  recorders: {},
  lastDiaryStats: null,
};

// ==================== Helpers ====================
function escapeHtml(raw) {
  return String(raw ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function cleanLatexText(raw) {
  let s = String(raw ?? "");
  for (let i = 0; i < 3; i++) {
    s = s.replace(/\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}/g, "$1");
    s = s.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, "($1 / $2)");
  }
  return s
    .replace(/\\times/g, "×")
    .replace(/\\cdot/g, "·")
    .replace(/\\div/g, "÷")
    .replace(/\\approx/g, "≈")
    .replace(/\\leq?/g, "≤")
    .replace(/\\geq?/g, "≥")
    .replace(/\\pm/g, "±")
    .replace(/\\[,;:!]/g, " ")
    .replace(/\\_/g, "_")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}

function renderSafeMarkdown(text) {
  const formulaBlocks = [];
  let normalized = String(text || "");
  normalized = normalized.replace(/\\\[([\s\S]*?)\\\]/g, (_m, body) => {
    const idx = formulaBlocks.length;
    formulaBlocks.push(`<div class="md-formula">${escapeHtml(cleanLatexText(body))}</div>`);
    return `\n@@FORMULA_BLOCK_${idx}@@\n`;
  });
  normalized = normalized.replace(/\$\$([\s\S]*?)\$\$/g, (_m, body) => {
    const idx = formulaBlocks.length;
    formulaBlocks.push(`<div class="md-formula">${escapeHtml(cleanLatexText(body))}</div>`);
    return `\n@@FORMULA_BLOCK_${idx}@@\n`;
  });
  normalized = normalized.replace(/\\\(([\s\S]*?)\\\)/g, (_m, body) => cleanLatexText(body));

  const escaped = escapeHtml(normalized);
  const codeBlocks = [];
  const withPlaceholders = escaped.replace(
    /```([a-zA-Z0-9_+-]*)\r?\n([\s\S]*?)```/g,
    (_match, lang, body) => {
      const idx = codeBlocks.length;
      const langLabel = lang ? `<span class="md-code-lang">${lang}</span>` : "";
      codeBlocks.push(`<pre class="md-code">${langLabel}<code>${body.replace(/\n$/, "")}</code></pre>`);
      return `\n@@CODE_BLOCK_${idx}@@\n`;
    }
  );

  const formatInline = (line) =>
    line
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

  const lines = withPlaceholders.split(/\r?\n/);
  const parts = [];
  let listType = null; // "ul" | "ol" | null

  const closeList = () => {
    if (listType) {
      parts.push(`</${listType}>`);
      listType = null;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeList();
      continue;
    }
    const blockMatch = line.match(/^@@CODE_BLOCK_(\d+)@@$/);
    if (blockMatch) {
      closeList();
      parts.push(codeBlocks[Number(blockMatch[1])] || "");
      continue;
    }
    const formulaMatch = line.match(/^@@FORMULA_BLOCK_(\d+)@@$/);
    if (formulaMatch) {
      closeList();
      parts.push(formulaBlocks[Number(formulaMatch[1])] || "");
      continue;
    }
    const headingMatch = line.match(/^(#{2,4})\s+(.+)/);
    if (headingMatch) {
      closeList();
      const tag = headingMatch[1].length >= 4 ? "h4" : "h3";
      parts.push(`<${tag}>${formatInline(headingMatch[2])}</${tag}>`);
      continue;
    }
    const bulletMatch = line.match(/^[-•*]\s+(.+)/);
    if (bulletMatch) {
      if (listType !== "ul") {
        closeList();
        parts.push("<ul>");
        listType = "ul";
      }
      parts.push(`<li>${formatInline(bulletMatch[1])}</li>`);
      continue;
    }
    const orderedMatch = line.match(/^\d+[.)]\s+(.+)/);
    if (orderedMatch) {
      if (listType !== "ol") {
        closeList();
        parts.push("<ol>");
        listType = "ol";
      }
      parts.push(`<li>${formatInline(orderedMatch[1])}</li>`);
      continue;
    }
    closeList();
    parts.push(`<p>${formatInline(line)}</p>`);
  }
  closeList();
  return parts.join("") || `<p>${escaped}</p>`;
}

function formatTimer(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function removeEmptyHero(containerId) {
  const wrap = document.getElementById(containerId);
  const hero = wrap?.querySelector(".empty-hero, .chat-panel-empty");
  if (hero) hero.remove();
}

function createSparkIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "msg-spark");
  svg.setAttribute("width", "20");
  svg.setAttribute("height", "20");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");

  const arch = document.createElementNS(ns, "path");
  arch.setAttribute("d", "M4.5 19.5V11.5a7.5 7.5 0 0 1 15 0v8");
  arch.setAttribute("stroke", "currentColor");
  arch.setAttribute("stroke-width", "2.6");
  arch.setAttribute("stroke-linecap", "round");

  const ember = document.createElementNS(ns, "path");
  ember.setAttribute("d", "M12 9C13.1 11.3 15.5 13.1 15.5 15.6A3.5 3.5 0 0 1 8.5 15.6C8.5 13.1 10.9 11.3 12 9Z");
  ember.setAttribute("fill", "currentColor");

  svg.appendChild(arch);
  svg.appendChild(ember);
  return svg;
}

function setButtonSpinner(btn, active) {
  if (!btn) return;
  if (active) {
    if (!btn.dataset.origHtml) btn.dataset.origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.classList.add("processing");
    btn.innerHTML = `<span class="voice-spinner" aria-hidden="true"></span>`;
  } else {
    btn.disabled = false;
    btn.classList.remove("processing");
    if (btn.dataset.origHtml) btn.innerHTML = btn.dataset.origHtml;
  }
}

function renderInlineLoader(el, label) {
  if (!el) return;
  el.innerHTML = `<span class="inline-loading-row"><span class="voice-spinner" aria-hidden="true"></span><span class="thinking-text">${escapeHtml(label)}</span></span>`;
}

function createThinkingBubble(containerId, stages, opts = {}) {
  removeEmptyHero(containerId);
  const wrap = document.getElementById(containerId);
  const msg = document.createElement("div");
  msg.className = "msg assistant";
  msg.appendChild(createSparkIcon());

  const box = document.createElement("div");
  box.className = "thinking-box";
  box.innerHTML = opts.spinner
    ? `<span class="voice-spinner" aria-hidden="true"></span><span class="thinking-text"></span>`
    : `<span class="thinking-bars" aria-hidden="true"><span></span><span></span><span></span></span><span class="thinking-text"></span>`;
  const textEl = box.querySelector(".thinking-text");
  let idx = 0;
  textEl.textContent = stages[0] || "Обработка запроса…";

  const timer = stages.length > 1
    ? window.setInterval(() => {
        idx = Math.min(idx + 1, stages.length - 1);
        textEl.textContent = stages[idx];
      }, 1500)
    : null;

  msg.appendChild(box);
  wrap.appendChild(msg);
  wrap.scrollTop = wrap.scrollHeight;

  return {
    remove() {
      if (timer) window.clearInterval(timer);
      msg.remove();
    },
    replaceWithError(errText) {
      if (timer) window.clearInterval(timer);
      msg.innerHTML = "";
      msg.appendChild(createSparkIcon());
      const errBubble = document.createElement("div");
      errBubble.className = "msg-bubble";
      errBubble.textContent = errText;
      msg.appendChild(errBubble);
      wrap.scrollTop = wrap.scrollHeight;
    },
  };
}

function appendAssistantMessage(containerId, opts) {
  removeEmptyHero(containerId);
  const wrap = document.getElementById(containerId);
  const {
    text = "",
    sources = [],
    audioUrl = null,
    autoPlayAudio = true,
    visionImage = null,
    visionCounts = null,
    meta = "",
  } = opts;

  const msg = document.createElement("div");
  msg.className = "msg assistant";
  msg.appendChild(createSparkIcon());

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  if (visionImage) {
    const vCard = document.createElement("div");
    vCard.className = "msg-vision-card";
    const img = document.createElement("img");
    img.className = "msg-vision-img";
    img.src = visionImage + "?t=" + Date.now();
    img.alt = "Результат детекции YOLO";
    vCard.appendChild(img);

    if (visionCounts && Object.keys(visionCounts).length) {
      const badgeRow = document.createElement("div");
      badgeRow.className = "badge-row";
      Object.entries(visionCounts).forEach(([cls, cnt]) => {
        const b = document.createElement("span");
        b.className = "count-badge";
        b.textContent = `${cls}: ${cnt}`;
        badgeRow.appendChild(b);
      });
      vCard.appendChild(badgeRow);
    }
    bubble.appendChild(vCard);
  }

  const content = document.createElement("div");
  content.className = "msg-content";
  content.innerHTML = renderSafeMarkdown(text);
  bubble.appendChild(content);

  if (audioUrl) {
    const audio = document.createElement("audio");
    audio.className = "msg-audio";
    audio.controls = true;
    audio.autoplay = Boolean(autoPlayAudio);
    audio.src = audioUrl;
    bubble.appendChild(audio);
  }
  msg.appendChild(bubble);

  // Meta bar: Copy + Collapsible Sources + Latency
  if (text || (sources && sources.length) || meta) {
    const metaBar = document.createElement("div");
    metaBar.className = "msg-meta-bar";

    if (text) {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-btn";
      copyBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg><span class="copy-label">Копировать</span>`;
      const copyLabel = copyBtn.querySelector(".copy-label");
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.classList.add("copied");
          copyLabel.textContent = "Скопировано";
          window.setTimeout(() => {
            copyBtn.classList.remove("copied");
            copyLabel.textContent = "Копировать";
          }, 1600);
        } catch {
          // ignore clipboard restrictions
        }
      });
      metaBar.appendChild(copyBtn);

      if (!audioUrl) {
        const speakBtn = document.createElement("button");
        speakBtn.type = "button";
        speakBtn.className = "copy-btn speak-btn";
        speakBtn.title = "Озвучить ответ через F5-TTS";
        const speakIconHtml = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>`;
        speakBtn.innerHTML = `${speakIconHtml}<span class="speak-label">Озвучить</span>`;
        const speakLabel = speakBtn.querySelector(".speak-label");
        let audioEl = null;

        speakBtn.addEventListener("click", async () => {
          if (audioEl) {
            if (audioEl.paused) {
              audioEl.play().catch(() => {});
            } else {
              audioEl.pause();
            }
            return;
          }
          speakBtn.disabled = true;
          speakBtn.innerHTML = `<span class="voice-spinner sm" aria-hidden="true"></span><span class="speak-label">Синтез...</span>`;
          const curLabel = () => speakBtn.querySelector(".speak-label");
          try {
            const ttsRes = await fetch("/api/voice/tts", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ text }),
            });
            const ttsData = await ttsRes.json();
            if (!ttsRes.ok || !ttsData.audio_url) {
              throw new Error(ttsData.detail || "TTS error");
            }
            speakBtn.innerHTML = `${speakIconHtml}<span class="speak-label">Пауза</span>`;
            audioEl = document.createElement("audio");
            audioEl.className = "msg-audio";
            audioEl.controls = true;
            audioEl.autoplay = true;
            audioEl.src = ttsData.audio_url;
            audioEl.addEventListener("play", () => {
              speakBtn.classList.add("playing");
              if (curLabel()) curLabel().textContent = "Пауза";
            });
            audioEl.addEventListener("pause", () => {
              speakBtn.classList.remove("playing");
              if (curLabel()) curLabel().textContent = "Озвучить";
            });
            audioEl.addEventListener("ended", () => {
              speakBtn.classList.remove("playing");
              if (curLabel()) curLabel().textContent = "Озвучить";
            });
            bubble.appendChild(audioEl);
            wrap.scrollTop = wrap.scrollHeight;
            speakBtn.classList.add("playing");
          } catch {
            speakBtn.innerHTML = `${speakIconHtml}<span class="speak-label">Ошибка TTS</span>`;
            window.setTimeout(() => {
              if (curLabel()) curLabel().textContent = "Озвучить";
            }, 2000);
          } finally {
            speakBtn.disabled = false;
            if (!audioEl && speakBtn.querySelector(".voice-spinner")) {
              speakBtn.innerHTML = `${speakIconHtml}<span class="speak-label">Озвучить</span>`;
            }
          }
        });
        metaBar.appendChild(speakBtn);
      }
    }

    if (sources && sources.length) {
      const details = document.createElement("details");
      details.className = "sources-details";
      const summary = document.createElement("summary");
      summary.textContent = `Источники (${sources.length})`;
      details.appendChild(summary);

      const list = document.createElement("div");
      list.className = "sources-list";
      sources.forEach((s) => {
        const row = document.createElement("div");
        row.className = "source-row";
        row.innerHTML = `
          <div class="source-row-head">
            <span>${escapeHtml(s.title)}</span>
            <span class="source-score">${Math.round((s.score || 0) * 100)}%</span>
          </div>
          ${s.excerpt ? `<div class="source-excerpt">${escapeHtml(s.excerpt)}</div>` : ""}
        `;
        list.appendChild(row);
      });
      details.appendChild(list);
      metaBar.appendChild(details);
    }

    if (meta) {
      const lat = document.createElement("span");
      lat.className = "msg-latency";
      lat.textContent = meta;
      metaBar.appendChild(lat);
    }
    msg.appendChild(metaBar);
  }

  wrap.appendChild(msg);
  wrap.scrollTop = wrap.scrollHeight;
  return msg;
}

function appendUserMessage(containerId, text, imageUrl = null) {
  removeEmptyHero(containerId);
  const wrap = document.getElementById(containerId);
  const msg = document.createElement("div");
  msg.className = "msg user";

  if (imageUrl) {
    const img = document.createElement("img");
    img.className = "msg-user-img";
    img.src = imageUrl;
    img.alt = "Прикреплённое изображение";
    msg.appendChild(img);
  }
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = text;
  msg.appendChild(bubble);

  wrap.appendChild(msg);
  wrap.scrollTop = wrap.scrollHeight;
}

// ==================== Theme Manager ====================
function applyTheme(theme, animate = false) {
  const next = theme === "dark" ? "dark" : "light";
  if (animate) {
    document.documentElement.classList.add("theme-switching");
    window.setTimeout(() => document.documentElement.classList.remove("theme-switching"), 220);
  }
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("theme", next);
  } catch {
    // ignore storage errors
  }
  document.getElementById("theme-btn-light")?.setAttribute("aria-pressed", String(next === "light"));
  document.getElementById("theme-btn-dark")?.setAttribute("aria-pressed", String(next === "dark"));
  if (state.lastDiaryStats) {
    renderDiaryCharts(state.lastDiaryStats);
  }
}

document.getElementById("theme-btn-light")?.addEventListener("click", () => applyTheme("light", true));
document.getElementById("theme-btn-dark")?.addEventListener("click", () => applyTheme("dark", true));

// ==================== Navigation ====================
function positionNavIndicator(activeBtn) {
  const indicator = document.getElementById("nav-indicator");
  if (!indicator || !activeBtn) return;
  indicator.style.transform = `translateY(${activeBtn.offsetTop}px)`;
  indicator.style.height = `${activeBtn.offsetHeight}px`;
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tabId = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    positionNavIndicator(btn);
    document.getElementById(tabId)?.classList.add("active");
    if (tabId === "tab5") loadDiary();
  });
});

window.addEventListener("resize", () => {
  positionNavIndicator(document.querySelector(".nav-btn.active"));
});

// ==================== Health Telemetry ====================
async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const ok = Boolean(data.rag?.ollama_ok);
    const elOllama = document.getElementById("st-ollama");
    elOllama.textContent = ok ? (data.rag?.chat_model || "Online") : "Offline";
    elOllama.className = "dot " + (ok ? "ok" : "warn");
    document.getElementById("st-chunks").textContent = data.rag?.chunks ?? 0;

    const elTts = document.getElementById("st-tts");
    elTts.textContent = data.models?.f5_tts_weights ? "Ready" : "Missing";
    elTts.className = "dot " + (data.models?.f5_tts_weights ? "ok" : "warn");

    const elLs = document.getElementById("st-ls");
    elLs.textContent = data.models?.latentsync_ready ? "Ready" : "Segments";
    elLs.className = "dot " + (data.models?.latentsync_ready ? "ok" : "warn");

    const summaryDot = document.getElementById("st-summary-dot");
    if (summaryDot) {
      summaryDot.className = "status-pill-dot " + (ok && data.models?.f5_tts_weights ? "ok" : "warn");
    }
  } catch {
    // ignore transient poll errors
  }
}

// Compact Status Ring Popover
const statusPopoverBtn = document.getElementById("status-popover-btn");
const statusPopover = document.getElementById("status-popover");

function closeStatusPopover() {
  if (!statusPopover || !statusPopoverBtn) return;
  statusPopover.classList.add("hidden");
  statusPopoverBtn.setAttribute("aria-expanded", "false");
}

if (statusPopoverBtn && statusPopover) {
  statusPopoverBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const willOpen = statusPopover.classList.contains("hidden");
    statusPopover.classList.toggle("hidden", !willOpen);
    statusPopoverBtn.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) refreshHealth();
  });
  document.addEventListener("click", (e) => {
    if (!statusPopover.contains(e.target) && !statusPopoverBtn.contains(e.target)) {
      closeStatusPopover();
    }
  });
}

// ==================== Live Web Audio Voice Recorder ====================
async function toggleRecord(key, onState, onFinished, waveContainerId = null, timerId = null) {
  if (state.recorders[key]) {
    state.recorders[key].recorder.stop();
    return;
  }

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
  const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  const chunks = [];

  // Optional live equalizer
  let audioCtx = null;
  let rafId = null;
  let timerInterval = null;
  const startedAt = Date.now();
  const waveBars = waveContainerId
    ? Array.from(document.querySelectorAll(`#${waveContainerId} .wave-bar`))
    : [];
  const timerEl = timerId ? document.getElementById(timerId) : null;

  if (timerEl) {
    timerEl.textContent = "0:00";
    timerInterval = window.setInterval(() => {
      timerEl.textContent = formatTimer(Math.floor((Date.now() - startedAt) / 1000));
    }, 500);
  }

  if (waveBars.length && (window.AudioContext || window.webkitAudioContext)) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      const src = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 64;
      src.connect(analyser);
      const freq = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        analyser.getByteFrequencyData(freq);
        waveBars.forEach((bar, i) => {
          const val = freq[Math.min(i + 1, freq.length - 1)] / 255;
          const scale = 0.22 + val * 0.92;
          bar.style.transform = `scaleY(${scale.toFixed(2)})`;
        });
        rafId = window.requestAnimationFrame(tick);
      };
      tick();
    } catch {
      // ignore analyser errors
    }
  }

  const cleanup = () => {
    if (rafId) window.cancelAnimationFrame(rafId);
    if (timerInterval) window.clearInterval(timerInterval);
    if (audioCtx) audioCtx.close().catch(() => {});
    waveBars.forEach((bar) => {
      bar.style.transform = "scaleY(0.24)";
    });
    stream.getTracks().forEach((t) => t.stop());
    delete state.recorders[key];
    onState(false);
  };

  recorder.ondataavailable = (e) => {
    if (e.data.size > 0) chunks.push(e.data);
  };
  recorder.onstop = async () => {
    cleanup();
    const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    await onFinished(blob);
  };

  state.recorders[key] = { recorder, cleanup };
  recorder.start();
  onState(true);
}

// ==================== SECTION 1: UNIFIED MULTIMODAL ASSISTANT ====================
function updateAssistantPlaceholder() {
  const inp = document.getElementById("assistant-input");
  if (!inp) return;
  if (state.visionFile || state.visionSample) {
    inp.placeholder = "Спросите о прикреплённом фото (YOLO + RAG)...";
  } else if (state.strictRag) {
    inp.placeholder = "Режим «Только БЗ»: вопрос по загруженным документам...";
  } else {
    inp.placeholder = "Спросите что угодно, прикрепите фото или запишите голос...";
  }
}

const strictRagToggle = document.getElementById("strict-rag-toggle");
const settingsBtn = document.getElementById("toggle-settings-btn");
if (strictRagToggle) {
  strictRagToggle.addEventListener("change", () => {
    state.strictRag = strictRagToggle.checked;
    settingsBtn?.classList.toggle("active-setting", state.strictRag);
    updateAssistantPlaceholder();
  });
}

// Attachment preview bar
function setImageAttachment({ file = null, sample = null, name = "", previewUrl = "" }) {
  state.visionFile = file;
  state.visionSample = sample;
  state.visionPreviewUrl = previewUrl;
  document.getElementById("attachment-thumb").src = previewUrl;
  document.getElementById("attachment-name").textContent = name;
  document.getElementById("attachment-bar").classList.remove("hidden");
  updateAssistantPlaceholder();
  closeAttachPopover();
  document.getElementById("assistant-input").focus();
}

function clearImageAttachment() {
  state.visionFile = null;
  state.visionSample = null;
  state.visionPreviewUrl = null;
  document.getElementById("attachment-bar").classList.add("hidden");
  updateAssistantPlaceholder();
}

document.getElementById("attachment-clear").addEventListener("click", clearImageAttachment);

// + Attachment Popover
const attachBtn = document.getElementById("attach-menu-btn");
const attachPopover = document.getElementById("attach-popover");

function closeAttachPopover() {
  attachPopover.classList.add("hidden");
  attachBtn.setAttribute("aria-expanded", "false");
}

attachBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const willOpen = attachPopover.classList.contains("hidden");
  attachPopover.classList.toggle("hidden", !willOpen);
  attachBtn.setAttribute("aria-expanded", String(willOpen));
});

document.addEventListener("click", (e) => {
  if (!attachPopover.contains(e.target) && e.target !== attachBtn) {
    closeAttachPopover();
  }
});

document.getElementById("menu-attach-image").addEventListener("click", () => {
  closeAttachPopover();
  document.getElementById("vision-file-input").click();
});
document.getElementById("menu-sample-kittens").addEventListener("click", () => {
  setImageAttachment({
    sample: "three_kittens.jpg",
    name: "three_kittens.jpg",
    previewUrl: "/assets/test_samples/three_kittens.jpg",
  });
  document.getElementById("assistant-input").value = "Сколько котят на картинке?";
});
document.getElementById("menu-sample-gym").addEventListener("click", () => {
  setImageAttachment({
    sample: "gym_scene.jpg",
    name: "gym_scene.jpg",
    previewUrl: "/assets/test_samples/gym_scene.jpg",
  });
  document.getElementById("assistant-input").value = "Сколько человек на картинке и какие объекты есть в зале?";
});
document.getElementById("menu-attach-audio").addEventListener("click", () => {
  closeAttachPopover();
  document.getElementById("tab2-audio-file").click();
});
document.getElementById("menu-attach-kb").addEventListener("click", () => {
  closeAttachPopover();
  document.getElementById("kb-file-input").click();
});

document.getElementById("vision-file-input").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  setImageAttachment({ file, name: file.name, previewUrl: URL.createObjectURL(file) });
  e.target.value = "";
});

// Knowledge base drawer & upload
async function loadKBDocuments() {
  const listEl = document.getElementById("kb-doc-list");
  const res = await fetch("/api/rag/documents");
  const data = await res.json();
  if (!data.documents.length) {
    listEl.textContent = "База знаний пуста.";
    return;
  }
  listEl.innerHTML = "";
  data.documents.forEach((doc) => {
    const item = document.createElement("div");
    item.className = "kb-item";
    item.innerHTML = `<span>${escapeHtml(doc.title)} (${doc.chunks})</span>`;
    const del = document.createElement("button");
    del.type = "button";
    del.className = "kb-del";
    del.textContent = "×";
    del.title = "Удалить документ";
    del.onclick = async () => {
      await fetch(`/api/rag/documents/${encodeURIComponent(doc.title)}`, { method: "DELETE" });
      loadKBDocuments();
      refreshHealth();
    };
    item.appendChild(del);
    listEl.appendChild(item);
  });
}

function syncDrawerButtons() {
  const map = [
    ["kb-drawer", "toggle-kb-btn"],
    ["refvoice-drawer", "toggle-refvoice-btn"],
    ["settings-drawer", "toggle-settings-btn"],
  ];
  map.forEach(([drawerId, btnId]) => {
    const isOpen = !document.getElementById(drawerId)?.classList.contains("hidden");
    document.getElementById(btnId)?.classList.toggle("drawer-open", isOpen);
  });
}

document.getElementById("toggle-kb-btn").addEventListener("click", () => {
  document.getElementById("refvoice-drawer").classList.add("hidden");
  document.getElementById("settings-drawer").classList.add("hidden");
  const drawer = document.getElementById("kb-drawer");
  drawer.classList.toggle("hidden");
  syncDrawerButtons();
  if (!drawer.classList.contains("hidden")) loadKBDocuments();
});

async function uploadKBFile(file) {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/rag/documents/upload", { method: "POST", body: fd });
  if (res.ok) {
    loadKBDocuments();
    refreshHealth();
    document.getElementById("kb-drawer").classList.remove("hidden");
    syncDrawerButtons();
  }
}

document.getElementById("kb-file-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (file) await uploadKBFile(file);
  e.target.value = "";
});

// Reference voice drawer
document.getElementById("toggle-refvoice-btn").addEventListener("click", () => {
  document.getElementById("kb-drawer").classList.add("hidden");
  document.getElementById("settings-drawer").classList.add("hidden");
  document.getElementById("refvoice-drawer").classList.toggle("hidden");
  syncDrawerButtons();
});

// Assistant settings drawer
document.getElementById("toggle-settings-btn").addEventListener("click", () => {
  document.getElementById("kb-drawer").classList.add("hidden");
  document.getElementById("refvoice-drawer").classList.add("hidden");
  const drawer = document.getElementById("settings-drawer");
  drawer.classList.toggle("hidden");
  syncDrawerButtons();
  if (!drawer.classList.contains("hidden")) loadNNMetrics();
});

document.getElementById("refvoice-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("refvoice-file").files[0];
  const refText = document.getElementById("refvoice-text").value.trim();
  if (!file || !refText) return;
  const fd = new FormData();
  fd.append("audio", file);
  fd.append("ref_text", refText);
  const st = document.getElementById("refvoice-status");
  st.textContent = "Сохранение образца голоса...";
  const res = await fetch("/api/voice/reference", { method: "POST", body: fd });
  const data = await res.json();
  st.textContent = res.ok ? `Активен образец: ${data.ref_audio}` : data.detail;
});

// Drag & Drop inside Assistant
const tab1Panel = document.getElementById("tab1");
const dropOverlay = document.getElementById("drop-overlay");
let dragDepth = 0;

tab1Panel.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth++;
  dropOverlay.classList.remove("hidden");
});
tab1Panel.addEventListener("dragover", (e) => e.preventDefault());
tab1Panel.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropOverlay.classList.add("hidden");
});
tab1Panel.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.add("hidden");
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (file.type.startsWith("image/")) {
    setImageAttachment({ file, name: file.name, previewUrl: URL.createObjectURL(file) });
  } else if (/\.(txt|md)$/i.test(file.name)) {
    await uploadKBFile(file);
  }
});

// Clear chat ("Новый чат")
const initialHeroHTML = document.getElementById("tab1-messages").innerHTML;
function bindHeroChips() {
  document.querySelectorAll("#tab1-messages .prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (chip.dataset.action === "sample") {
        const sample = chip.dataset.sample;
        setImageAttachment({
          sample,
          name: sample,
          previewUrl: `/assets/test_samples/${sample}`,
        });
        submitAssistantPrompt(chip.dataset.q);
      } else {
        submitAssistantPrompt(chip.dataset.q);
      }
    });
  });
}
bindHeroChips();

function renderChatHistory() {
  const listEl = document.getElementById("chat-history-list");
  if (!listEl) return;
  if (!state.chats.length) {
    listEl.innerHTML = '<div class="chat-history-empty">История пока пуста</div>';
    return;
  }
  listEl.innerHTML = "";
  state.chats.forEach((chat) => {
    const item = document.createElement("div");
    item.className = "chat-history-item" + (chat.id === state.currentChatId ? " active" : "");

    const titleBtn = document.createElement("button");
    titleBtn.type = "button";
    titleBtn.className = "chat-history-title";
    titleBtn.textContent = chat.title || "Новый чат";
    titleBtn.title = chat.title || "Новый чат";
    titleBtn.addEventListener("click", () => openSavedChat(chat.id));

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "chat-del-btn";
    delBtn.title = "Удалить чат";
    delBtn.setAttribute("aria-label", "Удалить чат");
    delBtn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>`;
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteSavedChat(chat.id);
    });

    item.appendChild(titleBtn);
    item.appendChild(delBtn);
    listEl.appendChild(item);
  });
}

async function loadChatHistory() {
  try {
    const res = await fetch("/api/rag/chats");
    if (!res.ok) return;
    const data = await res.json();
    state.chats = data.chats || [];
    renderChatHistory();
  } catch {
    // ignore transient fetch errors
  }
}

async function persistChatTurn(userMsg, assistantMsg) {
  try {
    const targetId = state.currentChatId || "new";
    const res = await fetch(`/api/rag/chats/${encodeURIComponent(targetId)}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: [userMsg, assistantMsg] }),
    });
    if (!res.ok) return;
    const data = await res.json();
    if (data.id) state.currentChatId = data.id;
    await loadChatHistory();
  } catch {
    // keep chat responsive even if persistence fails
  }
}

function resetToNewChat() {
  state.currentChatId = null;
  state.history = [];
  clearImageAttachment();
  document.getElementById("tab1-messages").innerHTML = initialHeroHTML;
  bindHeroChips();
  renderChatHistory();
  const tab1Btn = document.querySelector('.nav-btn[data-tab="tab1"]');
  if (tab1Btn && !tab1Btn.classList.contains("active")) {
    tab1Btn.click();
  }
  document.getElementById("assistant-input")?.focus();
}

async function openSavedChat(chatId) {
  try {
    const res = await fetch(`/api/rag/chats/${encodeURIComponent(chatId)}`);
    if (!res.ok) return;
    const session = await res.json();
    state.currentChatId = session.id;
    state.history = [];
    clearImageAttachment();

    const wrap = document.getElementById("tab1-messages");
    wrap.innerHTML = "";
    const msgs = session.messages || [];
    if (!msgs.length) {
      wrap.innerHTML = initialHeroHTML;
      bindHeroChips();
    } else {
      msgs.forEach((m) => {
        const p = m.payload || {};
        if (m.role === "user") {
          appendUserMessage("tab1-messages", m.content, p.imageUrl || null);
          state.history.push({ role: "user", content: m.content });
        } else {
          appendAssistantMessage("tab1-messages", {
            text: m.content,
            sources: p.sources || [],
            audioUrl: p.audioUrl || null,
            autoPlayAudio: false,
            visionImage: p.visionImage || null,
            visionCounts: p.visionCounts || null,
            meta: p.meta || "",
          });
          state.history.push({ role: "assistant", content: m.content });
        }
      });
    }

    renderChatHistory();
    const tab1Btn = document.querySelector('.nav-btn[data-tab="tab1"]');
    if (tab1Btn && !tab1Btn.classList.contains("active")) {
      tab1Btn.click();
    }
    wrap.scrollTop = wrap.scrollHeight;
  } catch {
    // ignore transient load errors
  }
}

async function deleteSavedChat(chatId) {
  try {
    const res = await fetch(`/api/rag/chats/${encodeURIComponent(chatId)}`, { method: "DELETE" });
    if (!res.ok) return;
    if (state.currentChatId === chatId) {
      resetToNewChat();
    }
    await loadChatHistory();
  } catch {
    // ignore transient delete errors
  }
}

document.getElementById("assistant-clear-btn").addEventListener("click", resetToNewChat);

// Smart multimodal prompt submission
async function submitAssistantPrompt(rawQuestion) {
  const q = rawQuestion.trim();
  const hasImage = Boolean(state.visionFile || state.visionSample);
  if (!q && !hasImage) return;

  const question = q || "Опиши, что изображено на картинке и сколько там объектов.";
  const inp = document.getElementById("assistant-input");
  inp.value = "";
  inp.style.height = "auto";

  if (hasImage) {
    const file = state.visionFile;
    const sample = state.visionSample;
    const preview = state.visionPreviewUrl;
    appendUserMessage("tab1-messages", question, preview);
    clearImageAttachment();

    const thinking = createThinkingBubble("tab1-messages", [
      "YOLOv8s: детекция объектов…",
      "RAG: анализ изображения…",
    ]);
    try {
      const fd = new FormData();
      fd.append("question", question);
      if (file) fd.append("image", file);
      else if (sample) fd.append("sample_name", sample);

      const res = await fetch("/api/vision/ask", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Ошибка анализа изображения");
      thinking.remove();
      const metaText = `YOLO ${data.yolo_latency_ms} мс · RAG ${data.rag_latency_ms} мс`;
      appendAssistantMessage("tab1-messages", {
        text: data.answer,
        visionImage: data.annotated_image_url,
        visionCounts: data.counts,
        meta: metaText,
      });
      state.history.push({ role: "user", content: question }, { role: "assistant", content: data.answer });
      const persistImg = preview && !preview.startsWith("blob:") ? preview : null;
      persistChatTurn(
        { role: "user", content: question, payload: persistImg ? { imageUrl: persistImg } : {} },
        {
          role: "assistant",
          content: data.answer,
          payload: {
            visionImage: data.annotated_image_url,
            visionCounts: data.counts,
            meta: metaText,
          },
        }
      );
    } catch (err) {
      thinking.replaceWithError("Ошибка: " + err.message);
    }
    return;
  }

  appendUserMessage("tab1-messages", question);

  const thinking = createThinkingBubble(
    "tab1-messages",
    state.strictRag
      ? ["Поиск в базе знаний…", "Проверка контекста…"]
      : ["Анализ запроса…", "Генерация ответа…"]
  );
  try {
    const res = await fetch("/api/rag/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: state.history,
        strict_rag: state.strictRag,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ошибка RAG");
    thinking.remove();
    const metaText = data.latency_ms ? `${data.latency_ms} мс` : "";
    appendAssistantMessage("tab1-messages", {
      text: data.answer,
      sources: data.sources || [],
      meta: metaText,
    });
    state.history.push({ role: "user", content: question }, { role: "assistant", content: data.answer });
    persistChatTurn(
      { role: "user", content: question, payload: {} },
      {
        role: "assistant",
        content: data.answer,
        payload: { sources: data.sources || [], meta: metaText },
      }
    );
  } catch (err) {
    thinking.replaceWithError("Ошибка: " + err.message);
  }
}

document.getElementById("assistant-form").addEventListener("submit", (e) => {
  e.preventDefault();
  submitAssistantPrompt(document.getElementById("assistant-input").value);
});

const assistantInput = document.getElementById("assistant-input");
assistantInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitAssistantPrompt(assistantInput.value);
  }
});
assistantInput.addEventListener("input", () => {
  assistantInput.style.height = "auto";
  assistantInput.style.height = `${Math.min(140, assistantInput.scrollHeight)}px`;
});

// Voice recording / audio upload in Assistant
async function submitVoiceRAG(blob, filename = "voice.webm") {
  const micBtn = document.getElementById("assistant-mic-btn");
  setButtonSpinner(micBtn, true);
  const thinking = createThinkingBubble(
    "tab1-messages",
    [
      "Whisper: расшифровываю голос…",
      "Анализ запроса…",
      "F5-TTS: озвучиваю ответ…",
    ],
    { spinner: true }
  );
  const fd = new FormData();
  fd.append("audio", blob, filename);
  fd.append("strict_rag", String(state.strictRag));
  fd.append("history", JSON.stringify(state.history.slice(-12)));
  try {
    const res = await fetch("/api/voice/chat", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ошибка голосового RAG");
    thinking.remove();
    const metaText = `Whisper ${data.stt_latency_ms} мс · RAG ${data.rag_latency_ms} мс · F5-TTS ${data.tts_latency_ms} мс`;
    appendUserMessage("tab1-messages", data.transcript);
    appendAssistantMessage("tab1-messages", {
      text: data.answer,
      sources: data.sources || [],
      audioUrl: data.audio_url,
      meta: metaText,
    });
    state.history.push({ role: "user", content: data.transcript }, { role: "assistant", content: data.answer });
    persistChatTurn(
      { role: "user", content: data.transcript, payload: {} },
      {
        role: "assistant",
        content: data.answer,
        payload: {
          sources: data.sources || [],
          audioUrl: data.audio_url,
          meta: metaText,
        },
      }
    );
  } catch (err) {
    thinking.replaceWithError("Ошибка: " + err.message);
  } finally {
    setButtonSpinner(micBtn, false);
  }
}

document.getElementById("assistant-mic-btn").addEventListener("click", () => {
  const btn = document.getElementById("assistant-mic-btn");
  const recPill = document.getElementById("assistant-rec-pill");
  toggleRecord(
    "assistant",
    (rec) => {
      btn.classList.toggle("recording", rec);
      recPill.classList.toggle("hidden", !rec);
    },
    (blob) => submitVoiceRAG(blob, "assistant_mic.webm"),
    "assistant-wave",
    "assistant-rec-timer"
  ).catch((err) => alert("Нет доступа к микрофону: " + err.message));
});

document.getElementById("tab2-audio-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) submitVoiceRAG(file, file.name);
  e.target.value = "";
});

// ==================== SECTION 2: STANDALONE AI AVATAR ====================
let lastAvatarVideoUrl = null;

function playAvatarVideoUrl(url) {
  const vid = document.getElementById("avatar-video");
  vid.loop = false;
  vid.muted = false;
  vid.src = url + "?t=" + Date.now();
  vid.play().catch(() => {});
  vid.onended = () => {
    vid.onended = null;
    vid.loop = true;
    vid.muted = true;
    vid.src = "/assets/avatar/segments/idle.mp4?t=" + Date.now();
    vid.play().catch(() => {});
  };
}

function playAvatarResponse(data) {
  const card = document.getElementById("avatar-response-card");
  card.classList.remove("hidden");
  document.getElementById("avatar-user-said").textContent = data.transcript
    ? `Вы сказали: «${data.transcript}»`
    : `Вопрос: «${data.question}»`;
  document.getElementById("avatar-reply-text").textContent = data.answer;
  const note = data.fallback_note ? ` · ${data.fallback_note}` : "";
  document.getElementById("avatar-meta").textContent =
    `Движок: ${data.engine} · RAG ${data.rag_latency_ms} мс · F5-TTS ${data.tts_latency_ms} мс · Видео ${data.avatar_latency_ms} мс${note}`;

  lastAvatarVideoUrl = data.video_url;
  document.getElementById("avatar-replay-btn")?.classList.remove("hidden");
  playAvatarVideoUrl(data.video_url);
}

document.getElementById("avatar-replay-btn").addEventListener("click", () => {
  if (lastAvatarVideoUrl) playAvatarVideoUrl(lastAvatarVideoUrl);
});

document.getElementById("avatar-media-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const statusEl = document.getElementById("avatar-upload-status");
  renderInlineLoader(statusEl, "Обновляю сегменты аватара…");
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/avatar/upload-photo", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ошибка загрузки");
    document.getElementById("avatar-video").src = "/assets/avatar/segments/idle.mp4?t=" + Date.now();
    statusEl.textContent = "Аватар обновлён";
    window.setTimeout(() => {
      if (statusEl.textContent === "Аватар обновлён") statusEl.textContent = "";
    }, 3000);
  } catch (err) {
    statusEl.textContent = "Ошибка: " + err.message;
  }
  e.target.value = "";
});

document.getElementById("tab4-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = document.getElementById("tab4-input");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  const mode = document.getElementById("avatar-mode").value;
  const segment = document.getElementById("avatar-segment").value;

  const card = document.getElementById("avatar-response-card");
  card.classList.remove("hidden");
  document.getElementById("avatar-user-said").textContent = `Вопрос: «${q}»`;
  renderInlineLoader(
    document.getElementById("avatar-reply-text"),
    mode === "latentsync"
      ? "RAG → F5-TTS → LatentSync v1.5…"
      : "RAG → F5-TTS → видеоотрезки…"
  );

  const res = await fetch("/api/avatar/ask/text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: q, mode, segment_name: segment, steps: 8 }),
  });
  const data = await res.json();
  if (res.ok) playAvatarResponse(data);
  else document.getElementById("avatar-reply-text").textContent = "Ошибка: " + (data.detail || "fail");
});

document.getElementById("tab4-mic-btn").addEventListener("click", () => {
  const btn = document.getElementById("tab4-mic-btn");
  const wave = document.getElementById("tab4-wave");
  toggleRecord(
    "tab4",
    (rec) => {
      btn.classList.toggle("recording", rec);
      wave.classList.toggle("hidden", !rec);
    },
    async (blob) => {
      const mode = document.getElementById("avatar-mode").value;
      const segment = document.getElementById("avatar-segment").value;
      const card = document.getElementById("avatar-response-card");
      card.classList.remove("hidden");
      setButtonSpinner(btn, true);
      renderInlineLoader(
        document.getElementById("avatar-reply-text"),
        "Whisper: расшифровываю голос → RAG → видео…"
      );

      try {
        const fd = new FormData();
        fd.append("audio", blob, "avatar_voice.webm");
        fd.append("mode", mode);
        fd.append("segment_name", segment);
        fd.append("steps", "8");
        const res = await fetch("/api/avatar/ask/voice", { method: "POST", body: fd });
        const data = await res.json();
        if (res.ok) playAvatarResponse(data);
        else document.getElementById("avatar-reply-text").textContent = "Ошибка: " + (data.detail || "fail");
      } catch (err) {
        document.getElementById("avatar-reply-text").textContent = "Ошибка: " + err.message;
      } finally {
        setButtonSpinner(btn, false);
      }
    },
    "tab4-wave"
  ).catch((err) => alert("Нет доступа к микрофону: " + err.message));
});

// ==================== SECTION 3: REDESIGNED WORKOUT DIARY ====================
function renderBarChart(containerId, items, labelKey, valKey) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!items.length) {
    el.innerHTML = '<div class="muted-note">Нет данных</div>';
    return;
  }
  const styles = getComputedStyle(document.documentElement);
  const barColor = styles.getPropertyValue("--chart-bar").trim() || "#2d2d34";
  const accentColor = styles.getPropertyValue("--accent").trim() || "#d97757";
  const labelColor = styles.getPropertyValue("--chart-label").trim() || "#8e8e96";
  const valueColor = styles.getPropertyValue("--chart-value").trim() || "#f3f3f1";
  const gridColor = styles.getPropertyValue("--chart-grid").trim() || "rgba(255,255,255,0.07)";

  const w = 440, h = 192, sidePad = 20, topPad = 28, bottomPad = 28;
  const usableH = h - topPad - bottomPad;
  const maxV = Math.max(...items.map((x) => x[valKey]), 1);
  const slot = (w - sidePad * 2) / items.length;
  const bw = Math.max(22, Math.min(48, Math.floor(slot) - 14));

  const gridLines = [0.25, 0.5, 0.75, 1]
    .map((f) => {
      const y = h - bottomPad - Math.round(f * usableH);
      return `<line x1="${sidePad}" x2="${w - sidePad}" y1="${y}" y2="${y}" stroke="${gridColor}" stroke-width="1" />`;
    })
    .join("");

  const bars = items
    .map((item, idx) => {
      const x = sidePad + idx * slot + (slot - bw) / 2;
      const val = item[valKey] || 0;
      const bh = Math.max(4, Math.round((val / maxV) * usableH));
      const y = h - bottomPad - bh;
      const lbl = String(item[labelKey]).slice(-5);
      const fill = val === maxV ? accentColor : barColor;
      return `
        <rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="4" fill="${fill}" />
        <text x="${x + bw / 2}" y="${y - 8}" fill="${valueColor}" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11" font-weight="500" text-anchor="middle">${Math.round(val)}</text>
        <text x="${x + bw / 2}" y="${h - 9}" fill="${labelColor}" font-size="11" text-anchor="middle">${escapeHtml(lbl)}</text>
      `;
    })
    .join("");
  el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="192">${gridLines}${bars}</svg>`;
}

function renderDiaryCharts(stats) {
  renderBarChart("chart-tonnage", stats.tonnage_series || [], "date", "tonnage");
  const mgItems = Object.entries(stats.muscle_volume || {}).map(([name, sets]) => ({ name, sets }));
  renderBarChart("chart-muscles", mgItems, "name", "sets");
}

async function loadNNMetrics() {
  const lineEl = document.getElementById("nn-metrics-line");
  if (!lineEl) return;
  try {
    const res = await fetch("/api/diary/nn/metrics");
    const data = await res.json();
    const m = data.metrics || {};
    const mAcc = Math.round((m.muscle_accuracy || 0) * 1000) / 10;
    const aAcc = Math.round((m.action_accuracy || 0) * 1000) / 10;
    lineEl.textContent = `Датасет ${m.total_samples ?? 0} · Мышцы ${mAcc}% · Нагрузка ${aAcc}% · 1ПМ MAE ${m.next_1rm_mae_kg ?? 0} кг (R² ${m.next_1rm_r2 ?? 0})`;
  } catch {
    lineEl.textContent = "Модель не загружена.";
  }
}

async function loadDiary() {
  const [statsRes, listRes] = await Promise.all([fetch("/api/diary/stats"), fetch("/api/diary/workouts")]);
  const stats = await statsRes.json();
  const listData = await listRes.json();
  loadNNMetrics();

  // 5 Progress KPIs
  const sd = Number(stats.strength_delta_pct || 0);
  const elSd = document.getElementById("kpi-strength-delta");
  elSd.textContent = `${sd > 0 ? "+" : ""}${sd.toFixed(1)}%`;
  elSd.className = sd > 0 ? "delta-up" : sd < 0 ? "delta-down" : "";

  document.getElementById("kpi-avg-duration").textContent = `${stats.avg_duration_min ?? 0} мин`;

  const bw = stats.latest_body_weight_kg;
  document.getElementById("kpi-body-weight").textContent = bw != null ? `${bw.toFixed(1)} кг` : "—";
  const bwd = Number(stats.body_weight_delta_kg || 0);
  document.getElementById("kpi-bw-delta").textContent =
    bwd !== 0 ? `${bwd > 0 ? "+" : ""}${bwd.toFixed(1)} кг за период` : "Без изменений";

  document.getElementById("kpi-tonnage").textContent = `${Math.round(stats.total_tonnage || 0)} кг`;
  document.getElementById("kpi-workouts-sub").textContent = `${stats.total_workouts ?? 0} тренировок`;
  document.getElementById("kpi-rpe").textContent = stats.avg_rpe ?? 0;

  state.lastDiaryStats = stats;
  renderDiaryCharts(stats);

  // Scannable Workout History with Expandable "Подробнее"
  const workouts = listData.workouts || [];
  document.getElementById("history-count-label").textContent = `${workouts.length} записей`;
  const histEl = document.getElementById("diary-history");
  histEl.innerHTML = "";

  workouts.forEach((w) => {
    const row = document.createElement("div");
    row.className = "workout-row";

    const groups = [...new Set((w.exercises || []).map((e) => e.muscle_group).filter(Boolean))].join(", ");
    const exCount = (w.exercises || []).length;
    const durStr = w.duration_min ? `${w.duration_min} мин` : "—";

    const summary = document.createElement("div");
    summary.className = "workout-summary";
    summary.innerHTML = `
      <div class="workout-summary-left">
        <div class="workout-title-line">
          <span class="workout-date">${escapeHtml(w.workout_date)}</span>
          <span class="workout-groups">${escapeHtml(groups || "Тренировка")}</span>
        </div>
        <div class="workout-metrics-line">
          <span>Тоннаж ${Math.round(w.total_tonnage)} кг</span>
          <span>${durStr}</span>
          <span>RPE ${w.rpe ?? "—"}</span>
          <span>Упражнений: ${exCount}</span>
        </div>
      </div>
      <div class="workout-summary-actions">
        <button type="button" class="btn-secondary btn-sm" data-toggle-details>Подробнее</button>
        <button type="button" class="icon-btn" data-del-w="${w.id}" title="Удалить тренировку" aria-label="Удалить тренировку">×</button>
      </div>
    `;

    const details = document.createElement("div");
    details.className = "workout-details hidden";
    const tableRows = (w.exercises || [])
      .map(
        (ex) => `
          <tr>
            <td>${escapeHtml(ex.name)}</td>
            <td>${escapeHtml(ex.muscle_group || "—")}</td>
            <td class="num">${ex.sets}×${ex.reps}</td>
            <td class="num">${ex.weight_kg} кг</td>
            <td class="num">${ex.estimated_1rm} кг</td>
          </tr>
        `
      )
      .join("");

    details.innerHTML = `
      <table class="ex-table">
        <thead>
          <tr>
            <th>Упражнение</th>
            <th>Группа</th>
            <th>Подходы</th>
            <th>Вес</th>
            <th>1ПМ (Эпли)</th>
          </tr>
        </thead>
        <tbody>${tableRows}</tbody>
      </table>
      ${w.raw_text ? `<div class="muted-note">${escapeHtml(w.raw_text)}</div>` : ""}
      ${w.ai_feedback ? `<div class="coach-note">${renderSafeMarkdown(w.ai_feedback)}</div>` : ""}
    `;

    summary.querySelector("[data-toggle-details]").addEventListener("click", (e) => {
      const opening = details.classList.contains("hidden");
      details.classList.toggle("hidden", !opening);
      e.currentTarget.textContent = opening ? "Скрыть" : "Подробнее";
    });

    summary.querySelector("[data-del-w]").addEventListener("click", async () => {
      await fetch(`/api/diary/workouts/${w.id}`, { method: "DELETE" });
      loadDiary();
    });

    row.appendChild(summary);
    row.appendChild(details);
    histEl.appendChild(row);
  });
}

// Add Workout Modal Sheet
const workoutModal = document.getElementById("workout-modal");
function openWorkoutModal() {
  workoutModal.classList.remove("hidden");
  document.getElementById("diary-latest-feedback").classList.add("hidden");
  document.getElementById("diary-log-input").focus();
}
function closeWorkoutModal() {
  if (state.recorders["diary"]) {
    state.recorders["diary"].recorder.stop();
  }
  workoutModal.classList.add("hidden");
}

document.getElementById("open-workout-modal-btn").addEventListener("click", openWorkoutModal);
document.getElementById("close-workout-modal-btn").addEventListener("click", closeWorkoutModal);
workoutModal.addEventListener("click", (e) => {
  if (e.target === workoutModal) closeWorkoutModal();
});

function showDiaryFeedback(resData) {
  const fb = document.getElementById("diary-latest-feedback");
  fb.classList.remove("hidden");

  const w = resData.workout || {};
  const latMs = Number(resData.latency_ms || 0);
  const latPart = latMs > 0 ? ` · ${latMs >= 1000 ? (latMs / 1000).toFixed(1) + " с" : latMs + " мс"}` : "";
  const headHtml = `<div class="diary-fb-head">Сохранено (${escapeHtml(w.workout_date || "")}, тоннаж ${Math.round(w.total_tonnage || 0)} кг${latPart})</div>`;

  const plan = Array.isArray(resData.progression_plan) ? resData.progression_plan : [];
  let planHtml = "";
  if (plan.length) {
    const items = plan
      .map(
        (item) => `
          <div class="diary-fb-plan-item">
            <div class="diary-fb-plan-row">
              <span class="diary-fb-ex">${escapeHtml(item.exercise)} · ${escapeHtml(item.muscle_group)}</span>
              <span class="diary-fb-tag">${escapeHtml(item.action_label)} · ${escapeHtml(String(item.next_weight_kg))} кг × ${escapeHtml(item.target_reps)}</span>
            </div>
            <div class="diary-fb-rec">${escapeHtml(item.recommendation)} Теорет. 1ПМ: ${escapeHtml(String(item.estimated_1rm))} кг.</div>
          </div>
        `
      )
      .join("");
    planHtml = `<div class="diary-fb-plan"><div class="diary-fb-plan-title">План на следующую тренировку (рабочие веса)</div>${items}</div>`;
  }

  const adviceText = plan.length ? (resData.coach_comment || "") : (w.ai_feedback || "");
  const adviceHtml = adviceText
    ? `<div class="diary-fb-advice">${renderSafeMarkdown(adviceText)}</div>`
    : "";

  document.getElementById("diary-latest-text").innerHTML = headHtml + planHtml + adviceHtml;

  const audio = document.getElementById("diary-latest-audio");
  if (resData.audio_url) {
    audio.classList.remove("hidden");
    audio.src = resData.audio_url;
    audio.play().catch(() => {});
  } else {
    audio.classList.add("hidden");
  }
}

document.getElementById("diary-log-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = document.getElementById("diary-log-input");
  const text = inp.value.trim();
  if (!text) return;
  const speak = document.getElementById("diary-speak-chk").checked;
  const durVal = Number(document.getElementById("diary-duration-input").value) || null;
  const bwRaw = document.getElementById("diary-bw-input").value.trim();
  const bwVal = bwRaw ? Number(bwRaw) : null;

  const fb = document.getElementById("diary-latest-feedback");
  fb.classList.remove("hidden");
  document.getElementById("diary-latest-text").textContent = "Парсинг упражнения, расчёт 1ПМ и прогноз нейросети…";

  const res = await fetch("/api/diary/log/text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      speak_feedback: speak,
      duration_min: durVal,
      body_weight_kg: bwVal,
    }),
  });
  const data = await res.json();
  if (res.ok) {
    inp.value = "";
    showDiaryFeedback(data);
    loadDiary();
    refreshHealth();
  } else {
    document.getElementById("diary-latest-text").textContent = "Ошибка: " + (data.detail || "fail");
  }
});

document.getElementById("diary-mic-btn").addEventListener("click", () => {
  const micBtn = document.getElementById("diary-mic-btn");
  const zone = document.getElementById("diary-voice-zone");
  const statusEl = document.getElementById("diary-mic-status");
  toggleRecord(
    "diary",
    (rec) => {
      zone.classList.toggle("recording", rec);
      statusEl.textContent = rec ? "Идёт запись… нажмите, чтобы отправить" : "Надиктовать голосом";
    },
    async (blob) => {
      const speak = document.getElementById("diary-speak-chk").checked;
      const durVal = document.getElementById("diary-duration-input").value.trim();
      const bwVal = document.getElementById("diary-bw-input").value.trim();
      const fb = document.getElementById("diary-latest-feedback");
      fb.classList.remove("hidden");
      zone.classList.add("processing");
      setButtonSpinner(micBtn, true);
      statusEl.textContent = "Расшифровываю голос…";
      renderInlineLoader(
        document.getElementById("diary-latest-text"),
        "Whisper: расшифровываю голос → парсинг → 1ПМ → нейросеть…"
      );

      try {
        const fd = new FormData();
        fd.append("audio", blob, "diary_voice.webm");
        fd.append("speak_feedback", speak ? "true" : "false");
        if (durVal) fd.append("duration_min", durVal);
        if (bwVal) fd.append("body_weight_kg", bwVal);
        const res = await fetch("/api/diary/log/voice", { method: "POST", body: fd });
        const data = await res.json();
        if (res.ok) {
          document.getElementById("diary-log-input").value = data.transcript || "";
          showDiaryFeedback(data);
          loadDiary();
          refreshHealth();
        } else {
          document.getElementById("diary-latest-text").textContent = "Ошибка: " + (data.detail || "fail");
        }
      } catch (err) {
        document.getElementById("diary-latest-text").textContent = "Ошибка: " + err.message;
      } finally {
        zone.classList.remove("processing");
        setButtonSpinner(micBtn, false);
        statusEl.textContent = "Надиктовать голосом";
      }
    },
    "diary-wave",
    "diary-rec-timer"
  ).catch((err) => alert("Нет доступа к микрофону: " + err.message));
});

// Floating Diary Analytics Chat
const chatFab = document.getElementById("diary-chat-fab");
const chatPanel = document.getElementById("diary-chat-panel");

function toggleDiaryChat(forceOpen) {
  const open = typeof forceOpen === "boolean" ? forceOpen : chatPanel.classList.contains("hidden");
  chatPanel.classList.toggle("hidden", !open);
  chatFab.setAttribute("aria-expanded", String(open));
  if (open) document.getElementById("diary-ask-input").focus();
}

chatFab.addEventListener("click", () => toggleDiaryChat());
document.getElementById("diary-chat-close").addEventListener("click", () => toggleDiaryChat(false));

const chatExpandBtn = document.getElementById("diary-chat-expand");
const EXPAND_SVG = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" x2="14" y1="3" y2="10"/><line x1="3" x2="10" y1="21" y2="14"/></svg>`;
const COLLAPSE_SVG = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/><line x1="14" x2="21" y1="10" y2="3"/><line x1="3" x2="10" y1="21" y2="14"/></svg>`;

if (chatExpandBtn) {
  chatExpandBtn.addEventListener("click", () => {
    const expanded = chatPanel.classList.toggle("expanded");
    chatExpandBtn.setAttribute("aria-expanded", String(expanded));
    chatExpandBtn.setAttribute("aria-label", expanded ? "Свернуть чат" : "Развернуть чат");
    chatExpandBtn.innerHTML = expanded ? COLLAPSE_SVG : EXPAND_SVG;
  });
}

async function sendDiaryAnalyticsQuestion(question) {
  const q = question.trim();
  if (!q) return;
  appendUserMessage("diary-chat-messages", q);
  const thinking = createThinkingBubble("diary-chat-messages", [
    "Анализирую историю тренировок…",
    "Сопоставляю с базой знаний…",
  ]);
  try {
    const res = await fetch("/api/diary/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ошибка аналитики");
    thinking.remove();
    appendAssistantMessage("diary-chat-messages", {
      text: data.answer,
      sources: data.sources || [],
    });
  } catch (err) {
    thinking.replaceWithError("Ошибка: " + err.message);
  }
}

document.getElementById("diary-ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const inp = document.getElementById("diary-ask-input");
  const q = inp.value;
  inp.value = "";
  sendDiaryAnalyticsQuestion(q);
});

document.querySelectorAll("[data-diary-q]").forEach((btn) => {
  btn.addEventListener("click", () => sendDiaryAnalyticsQuestion(btn.dataset.diaryQ));
});

// NN retrain & refresh
document.getElementById("diary-refresh-btn").addEventListener("click", loadDiary);

document.getElementById("nn-retrain-btn").addEventListener("click", async () => {
  const lineEl = document.getElementById("nn-metrics-line");
  lineEl.textContent = "Обучение WorkoutDiaryNet на датасете и записях дневника…";
  try {
    const res = await fetch("/api/diary/nn/retrain", { method: "POST" });
    const data = await res.json();
    const m = data.metrics || {};
    const mAcc = Math.round((m.muscle_accuracy || 0) * 1000) / 10;
    const aAcc = Math.round((m.action_accuracy || 0) * 1000) / 10;
    lineEl.textContent = `Переобучено (всего ${m.total_samples ?? 0}, +дневник ${data.extra_diary_samples ?? 0}) · Мышцы ${mAcc}% · Нагрузка ${aAcc}% · 1ПМ R² ${m.next_1rm_r2 ?? 0}`;
  } catch (err) {
    lineEl.textContent = "Ошибка переобучения: " + err.message;
  }
});

// Global Escape closes modal, popover, floating chat
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeAttachPopover();
    closeStatusPopover();
    if (!workoutModal.classList.contains("hidden")) closeWorkoutModal();
    if (!chatPanel.classList.contains("hidden")) toggleDiaryChat(false);
  }
});

// ==================== Boot ====================
applyTheme(document.documentElement.dataset.theme || "dark");
requestAnimationFrame(() => positionNavIndicator(document.querySelector(".nav-btn.active")));
refreshHealth();
setInterval(refreshHealth, 15000);
loadChatHistory();
loadDiary();
