"use strict";

const CS = 18; // canvas pixels per cell
const ROLE_COLOR = { sweeper: "#3ccf8e", mopper: "#4f8dff", arm: "#f2c94c" };
const DIRT_COLOR = { dry: "#c79a5b", wet: "#39b6ff", mixed: "#b07cff" };
const OBS_COLOR = { box: "#d9822b", cart: "#9aa7b8", pallet: "#8a6a43", cable: "#f2c94c" };
const YOLO_COLOR = { ...DIRT_COLOR, ...OBS_COLOR };
const YOLO_LABEL = { dry: "乾垃圾", wet: "液體", mixed: "混合髒污", box: "紙箱", cart: "推車", pallet: "棧板", cable: "電線" };
const ZONE_INDEX = {};
const ZONE_TINT = ["#2b3a52", "#2f3d3a", "#3a3346", "#26303d", "#33402f", "#2c3540", "#3d3a2c",
                   "#2f3a4a", "#40332f", "#2e3f46", "#3a2e3d"];
const STATE_LABEL = { idle: "待命", moving: "移動中", waiting: "讓行等待", cleaning: "清潔中",
                      grasping: "夾取中", placing: "放置中", charging: "充電中", fault: "異常停機", teleop: "手動駕駛" };
const LOG_CATS = { map: "建圖", voice: "語音", llm: "LLM", dispatch: "派工", vision: "辨識", obstacle: "障礙",
                   energy: "電量", conflict: "衝突", fault: "故障", clean: "清潔", env: "環境" };
const PRESETS = {
  sweeper: ["去掃貨架A區", "幫我找目前最髒的區域並去清理", "這裡有人打翻飲料，處理一下", "先清理生鮮區，避開地上的電線，最後再掃收銀區", "10秒後去掃收銀區"],
  mopper: ["入口地板濕了，拖一下", "找離我最近的液體去拖", "開啟掃拖跟隨模式", "促銷區和入口同時拖地", "把那邊拖一下"],
  arm: ["貨架B區有紙箱擋路，請搬開", "去巡查促銷區有沒有障礙物"],
  common: [
    "開啟掃拖跟隨；切到 Dijkstra 全域規劃；清理最髒的區域",
    "現在哪裡還沒掃？",
    "回報電量跟水箱",
    "把促銷區圍起來當施工禁區",
    "解除促銷區禁區",
    "前往座標 (24, 15) 清理",
    "停下來",
    "繼續工作",
    "全部回充電站待命",
    "急停",
  ],
};
const TTS_PROFILE = {
  A1: { pitch: 0.85, rate: 1.02 },
  M1: { pitch: 1.18, rate: 1.05 },
  S1: { pitch: 1.02, rate: 1.08 },
  S2: { pitch: 1.28, rate: 1.08 },
};

const canvas = document.getElementById("map");
let ctx = canvas.getContext("2d");
let MAP = null;
let STATE = null;
let logFilter = new Set(Object.keys(LOG_CATS).filter((c) => c !== "clean"));
let lastLogKey = "";
let selected = null;
let lastChatKey = "";
let lastSpokenKey = "";
let lastAgentKey = "";
let lastTeleopKey = "";
let toggleVoiceFn = null;
const DISP = {};
const HIST = {};
const CLOCK = { tps: 0, rate: 6, win: null, tick: 0, anchor: null, rt: null, lastMs: null };
let mapLayer = null;
let mapKey = "";
let drag = null;
let drawKind = "zone"; // "zone" | "nogo"

// Timeline replay state
let replayMode = false;
let replayPlaying = false;
let replayTimer = null;
let replayIndex = 0;

async function api(path, body) {
  const opt = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opt);
  return r.json();
}

// ------------------------------------------------------------------ setup
async function init() {
  await loadMapInfo();
  setupMic();
  setupScene();
  setupCameras();
  setupLogFilters();
  setupControls();
  setupMapMouse();
  setupReplay();
  poll();
  requestAnimationFrame(frame);
}

async function loadMapInfo() {
  MAP = await api("/api/map");
  canvas.width = MAP.w * CS;
  canvas.height = MAP.h * CS;
  mapLayer = null;
  mapKey = "";
  for (const k in HIST) delete HIST[k];
  for (const k in DISP) delete DISP[k];

  // Layout dropdown
  const sel = document.getElementById("layout-select");
  sel.innerHTML = (MAP.layouts || [{ name: MAP.layout, label: MAP.layout_label || MAP.layout }])
    .map((l) => `<option value="${l.name}" ${l.name === MAP.layout ? "selected" : ""}>${escapeHtml(l.label)}</option>`)
    .join("");

  // Talk tabs
  const tabs = document.getElementById("talk-tabs");
  tabs.innerHTML = "";
  MAP.fleet.forEach((r, i) => {
    const b = document.createElement("button");
    b.className = "talk-tab";
    b.dataset.id = r.id;
    b.style.setProperty("--tab-color", ROLE_COLOR[r.role]);
    b.title = `數字鍵 ${i + 1}`;
    b.innerHTML = `<span class="top"><i class="dot" style="background:${ROLE_COLOR[r.role]}"></i>${r.id}</span>
      <span class="sub">${r.label}</span>`;
    b.onclick = () => selectRobot(r.id);
    tabs.append(b);
  });
  const first = MAP.fleet.find((r) => r.role === "sweeper") || MAP.fleet[0];
  selectRobot(selected && MAP.fleet.some((f) => f.id === selected) ? selected : first.id, false);
}

function setupLogFilters() {
  const filter = document.getElementById("log-filter");
  filter.innerHTML = "";
  for (const [cat, label] of Object.entries(LOG_CATS)) {
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" ${logFilter.has(cat) ? "checked" : ""}> ${label}`;
    l.querySelector("input").onchange = (e) => {
      e.target.checked ? logFilter.add(cat) : logFilter.delete(cat);
      lastLogKey = "";
      renderLog();
    };
    filter.append(l);
  }
}

function isTypingField() {
  const el = document.activeElement;
  if (!el) return false;
  const tag = (el.tagName || "").toUpperCase();
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

function selectedRobotObj() {
  return STATE && STATE.robots ? STATE.robots.find((r) => r.id === selected) : null;
}

async function triggerEstop(rid = null) {
  const out = await api("/api/teleop", { action: "estop", robot: rid });
  setTeleopNotice(out.message || "已緊急停止", true);
}

function setTeleopNotice(text, warn = false) {
  const el = document.getElementById("teleop-msg");
  if (!el) return;
  el.textContent = text;
  el.classList.toggle("warn", !!warn);
}

async function sendTeleopStep(dx, dy) {
  const r = selectedRobotObj();
  if (!r) return;
  if (r.control_mode !== "teleop") {
    setTeleopNotice(`防呆鎖定：${r.id} 目前為 AUTO 自動模式，已阻擋手動移動！請先切至 TELEOP 模式。`, true);
    return;
  }
  const v = dy !== 0 ? (dy < 0 ? 0.42 : -0.32) : 0.0;
  const w = dx !== 0 ? (dx < 0 ? 1.2 : -1.2) : 0.0;
  const out = await api("/api/teleop", { action: "move", robot: r.id, dx, dy, v, w });
  setTeleopNotice(out.message || (out.ok ? "已移動" : "無法移動"), !out.ok);
}

async function sendTeleopWork() {
  const r = selectedRobotObj();
  if (!r) return;
  if (r.control_mode !== "teleop") {
    setTeleopNotice(`防呆鎖定：${r.id} 目前為 AUTO 自動模式，請先切至 TELEOP 模式。`, true);
    return;
  }
  const out = await api("/api/teleop", { action: "work", robot: r.id });
  setTeleopNotice(out.message || "", !out.ok);
}

function setupControls() {
  document.addEventListener("keydown", (e) => {
    // Alt+V toggles Chinese voice input anywhere
    if (e.altKey && e.key.toLowerCase() === "v") {
      e.preventDefault();
      if (toggleVoiceFn) toggleVoiceFn();
      return;
    }
    const typing = isTypingField();
    if (!typing && e.code === "Space") {
      e.preventDefault();
      triggerEstop(null);
      return;
    }
    const n = Number(e.key);
    if ((!typing || e.altKey) && n >= 1 && n <= MAP.fleet.length) {
      e.preventDefault();
      selectRobot(MAP.fleet[n - 1].id, false);
      return;
    }
    if (typing) return;
    const k = e.key.toLowerCase();
    const moveMap = {
      w: [0, -1], arrowup: [0, -1],
      s: [0, 1], arrowdown: [0, 1],
      a: [-1, 0], arrowleft: [-1, 0],
      d: [1, 0], arrowright: [1, 0],
    };
    if (moveMap[k]) {
      e.preventDefault();
      sendTeleopStep(moveMap[k][0], moveMap[k][1]);
    } else if (k === "e") {
      e.preventDefault();
      sendTeleopWork();
    }
  });
  document.getElementById("cmd-send").onclick = sendCommand;
  document.getElementById("cmd-text").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendCommand();
    }
  });
  document.getElementById("btn-estop").onclick = () => triggerEstop(null);
  document.getElementById("btn-pause").onclick = () => api("/api/control", { action: STATE && STATE.paused ? "resume" : "pause" });
  document.getElementById("events-on").onchange = (e) => api("/api/control", { action: "events", on: e.target.checked });
  document.getElementById("btn-event").onclick = () => api("/api/control", { action: "events", fire: true });
  document.getElementById("people-on").onchange = (e) => api("/api/policy", { people: e.target.checked });
  document.getElementById("btn-step").onclick = () => api("/api/control", { action: "step" });
  document.getElementById("btn-reset").onclick = () => { lastLogKey = ""; lastChatKey = ""; exitReplay(); api("/api/control", { action: "reset" }); };
  const speed = document.getElementById("speed");
  speed.oninput = () => {
    document.getElementById("speed-val").textContent = speed.value;
    api("/api/control", { action: "speed", value: Number(speed.value) });
  };

  // Layout switcher & saver
  document.getElementById("layout-select").onchange = async (e) => {
    exitReplay();
    lastLogKey = "";
    await api("/api/layout", { action: "switch", layout: e.target.value });
    await loadMapInfo();
  };
  document.getElementById("btn-save-layout").onclick = async () => {
    const name = prompt("請輸入新場地的英文代號（例：my_store）：", `${MAP.layout}_edit`);
    if (!name) return;
    const label = prompt("請輸入顯示名稱（例：自訂賣場）：", name) || name;
    const out = await api("/api/layout", { action: "save", name, label });
    if (out.ok) await loadMapInfo();
  };

  // Live policy & algorithm selectors
  document.getElementById("pol-global").onchange = (e) => api("/api/policy", { global_planner: e.target.value });
  document.getElementById("pol-path").onchange = (e) => api("/api/policy", { path: e.target.value });
  document.getElementById("pol-local").onchange = (e) => api("/api/policy", { local_controller: e.target.value });
  document.getElementById("pol-patrol").onchange = (e) => api("/api/policy", { patrol: e.target.value });
  document.getElementById("pol-dispatch").onchange = (e) => api("/api/policy", { dispatch: e.target.value });
  document.getElementById("pol-tandem").onchange = (e) => api("/api/policy", { tandem_follow: e.target.checked });
  document.getElementById("pol-selfheal").onchange = (e) => api("/api/policy", { self_heal: e.target.checked });
  document.getElementById("show-search").onchange = (e) => api("/api/policy", { track_search: e.target.checked });
  document.getElementById("pol-drop").onchange = (e) => api("/api/policy", { drop_rate: Number(e.target.value) });

  // Agent model hot-switch & FIFO queue controls
  document.getElementById("btn-refresh-models").onclick = () => api("/api/agent/model", { refresh: true });
  document.getElementById("btn-queue-clear").onclick = () => api("/api/agent/queue", { action: "clear" });
  document.getElementById("btn-queue-abort").onclick = () => api("/api/agent/queue", { action: "abort" });
  document.getElementById("agent-autoclear").onchange = (e) =>
    api("/api/agent/queue", { action: "config", auto_clear_context: e.target.checked });

  // Teleop & Safety Interlock controls
  document.getElementById("btn-mode-auto").onclick = async () => {
    const out = await api("/api/teleop", { action: "mode", robot: selected, mode: "auto" });
    setTeleopNotice(out.message || "", !out.ok);
  };
  document.getElementById("btn-mode-teleop").onclick = async () => {
    const out = await api("/api/teleop", { action: "mode", robot: selected, mode: "teleop" });
    setTeleopNotice(out.message || "", !out.ok);
  };
  document.getElementById("btn-teleop-estop").onclick = () => triggerEstop(selected);
  document.getElementById("dpad-stop").onclick = () => triggerEstop(null);
  document.getElementById("btn-teleop-work").onclick = sendTeleopWork;
  for (const b of document.querySelectorAll(".dpad button[data-dx]")) {
    b.onclick = () => sendTeleopStep(Number(b.dataset.dx), Number(b.dataset.dy));
  }

  // Remap two-click guard
  const remap = document.getElementById("btn-remap");
  let armed = null;
  remap.onclick = () => {
    if (!armed) {
      remap.textContent = "再按一次確認";
      remap.classList.add("danger");
      armed = setTimeout(() => { armed = null; remap.textContent = "重新建圖"; remap.classList.remove("danger"); }, 3000);
      return;
    }
    clearTimeout(armed);
    armed = null;
    remap.textContent = "重新建圖";
    remap.classList.remove("danger");
    lastLogKey = "";
    exitReplay();
    api("/api/control", { action: "remap" });
  };
}

window.switchModel = (model) => {
  api("/api/agent/model", { model, background: true });
};
window.removeQueueItem = (id) => {
  api("/api/agent/queue", { action: "remove", id });
};

// ------------------------------------------------------------------ replay & exports
function setupReplay() {
  const btnMode = document.getElementById("btn-replay-mode");
  const btnPlay = document.getElementById("btn-replay-play");
  const slider = document.getElementById("replay-slider");
  const bar = document.getElementById("replay-bar");

  btnMode.onclick = async () => {
    if (replayMode) {
      exitReplay();
      return;
    }
    const max = Number(slider.max) || 0;
    if (max <= 0) return;
    replayMode = true;
    replayIndex = max;
    slider.value = String(replayIndex);
    slider.disabled = false;
    btnPlay.hidden = false;
    btnMode.textContent = "⏹ 返回即時";
    bar.classList.add("active");
    await loadReplayFrame(replayIndex);
  };

  slider.oninput = async () => {
    if (!replayMode) return;
    stopReplayPlay();
    replayIndex = Number(slider.value);
    await loadReplayFrame(replayIndex);
  };

  btnPlay.onclick = () => {
    if (replayPlaying) return stopReplayPlay();
    replayPlaying = true;
    btnPlay.textContent = "⏸ 暫停回放";
    if (replayIndex >= Number(slider.max)) replayIndex = 0;
    replayTimer = setInterval(async () => {
      if (!replayMode) return stopReplayPlay();
      const max = Number(slider.max) || 0;
      if (replayIndex > max) return stopReplayPlay();
      slider.value = String(replayIndex);
      await loadReplayFrame(replayIndex);
      replayIndex++;
    }, 180);
  };

  document.getElementById("btn-export-replay").onclick = () => { window.location.href = "/api/replay/export"; };
  document.getElementById("btn-export-csv").onclick = () => { window.location.href = "/api/export/csv"; };

  const fileIn = document.getElementById("replay-file");
  document.getElementById("btn-import-replay").onclick = () => fileIn.click();
  fileIn.onchange = async () => {
    const f = fileIn.files && fileIn.files[0];
    if (!f) return;
    try {
      const data = JSON.parse(await f.text());
      const out = await api("/api/replay/import", data);
      if (out.ok && out.replay.count > 0) {
        replayMode = true;
        replayIndex = 0;
        slider.max = String(out.replay.count - 1);
        slider.value = "0";
        slider.disabled = false;
        btnPlay.hidden = false;
        btnMode.textContent = "⏹ 返回即時";
        bar.classList.add("active");
        await loadReplayFrame(0);
      }
    } catch (err) {
      console.error(err);
    }
    fileIn.value = "";
  };
}

function stopReplayPlay() {
  replayPlaying = false;
  if (replayTimer) { clearInterval(replayTimer); replayTimer = null; }
  document.getElementById("btn-replay-play").textContent = "▶ 播放";
}

function exitReplay() {
  stopReplayPlay();
  replayMode = false;
  document.getElementById("replay-slider").disabled = true;
  document.getElementById("btn-replay-play").hidden = true;
  document.getElementById("btn-replay-mode").textContent = "⏪ 回放時間軸";
  document.getElementById("replay-bar").classList.remove("active");
}

async function loadReplayFrame(idx) {
  const fr = await api(`/api/replay/frame?i=${idx}`);
  if (!fr || fr.ok === false) return;
  STATE = fr;
  for (const r of STATE.robots) DISP[r.id] = { x: r.x, y: r.y };
  render();
}

// ------------------------------------------------------------------ voice, chat & TTS
async function sendCommand() {
  const input = document.getElementById("cmd-text");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  await api("/api/command", { text, robot: selected });
}

function speakReply(rid, text) {
  if (!document.getElementById("tts-on").checked || !window.speechSynthesis) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "zh-TW";
    const prof = TTS_PROFILE[rid] || { pitch: 1.0, rate: 1.05 };
    u.pitch = prof.pitch;
    u.rate = prof.rate;
    window.speechSynthesis.speak(u);
  } catch (_) {}
}

function selectRobot(rid, focusInput = true) {
  selected = rid;
  const r = MAP.fleet.find((f) => f.id === rid);
  if (!r) return;
  for (const b of document.querySelectorAll(".talk-tab")) b.classList.toggle("active", b.dataset.id === rid);
  for (const t of document.querySelectorAll(".cam-thumb")) t.classList.toggle("active", t.dataset.id === rid);
  const camLabel = document.getElementById("cam-label");
  if (camLabel) camLabel.textContent = `${rid} ${r.label}`;
  const input = document.getElementById("cmd-text");
  input.placeholder = `對 ${rid}（${r.label}）說…`;
  const presets = document.getElementById("presets");
  presets.innerHTML = "";
  for (const text of [...PRESETS[r.role], ...PRESETS.common]) {
    const b = document.createElement("button");
    b.textContent = text;
    b.onclick = () => { input.value = text; sendCommand(); };
    presets.append(b);
  }
  lastChatKey = "";
  lastTeleopKey = "";
  if (STATE) render();
  if (focusInput) input.focus();
}

// ------------------------------------------------------------------ cameras (Webots only)
const MAIN_FPS = 5;
const THUMB_FPS = 1;

function setupScene() {
  if (!MAP.cameras) return;
  document.getElementById("scene-panel").hidden = false;
  const img = document.getElementById("scene-img");
  const on = document.getElementById("scene-on");
  on.onchange = () => { img.parentElement.hidden = !on.checked; };
  let url = null;
  const tick = async () => {
    if (on.checked && !document.hidden) {
      try {
        const r = await fetch("/api/scene.jpg", { cache: "no-store" });
        if (!r.ok) throw new Error(r.status);
        const next = URL.createObjectURL(await r.blob());
        img.src = next;
        if (url) URL.revokeObjectURL(url);
        url = next;
        img.classList.remove("nosignal");
      } catch (e) {
        img.classList.add("nosignal");
      }
    }
    setTimeout(tick, 500);
  };
  tick();
}

function setupCameras() {
  if (!MAP.cameras) return;
  document.getElementById("cam-panel").hidden = false;
  const thumbsOn = document.getElementById("cam-thumbs-on");
  const box = document.getElementById("cam-thumbs");
  for (const r of MAP.fleet) {
    const fig = document.createElement("div");
    fig.className = "cam-thumb";
    fig.dataset.id = r.id;
    fig.innerHTML = `<img alt=""><span>${r.id}</span>`;
    fig.onclick = () => selectRobot(r.id, false);
    box.append(fig);
    streamCamera(fig.querySelector("img"), () => r.id, THUMB_FPS, () => thumbsOn.checked && selected !== r.id);
  }
  const main = document.getElementById("cam-main");
  let shown = 0, since = performance.now();
  streamCamera(main, () => selected, MAIN_FPS, () => true, (det) => {
    drawDetections(det);
    shown++;
    const dt = (performance.now() - since) / 1000;
    if (dt > 2) {
      document.getElementById("cam-info").textContent = `（${selected} 第一人稱，約 ${(shown / dt).toFixed(1)} 張/秒）`;
      shown = 0; since = performance.now();
    }
  });
}

function drawDetections(header) {
  const c = document.getElementById("cam-boxes");
  const tag = document.getElementById("cam-yolo");
  const det = header && header !== "off" ? JSON.parse(header) : null;
  const g = c.getContext("2d");
  if (!det) {
    g.clearRect(0, 0, c.width, c.height);
    tag.textContent = "YOLO 未啟動";
    return;
  }
  const [w, h] = det.size;
  if (c.width !== w * 2) { c.width = w * 2; c.height = h * 2; }
  g.setTransform(2, 0, 0, 2, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = "bold 9px -apple-system, 'PingFang TC', sans-serif";
  for (const b of det.boxes) {
    const [x1, y1, x2, y2] = b.xyxy;
    const color = YOLO_COLOR[b.cls] || "#fff";
    g.strokeStyle = color; g.lineWidth = 1.5;
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const text = `${YOLO_LABEL[b.cls] || b.cls} ${b.conf.toFixed(2)}`;
    const tw = g.measureText(text).width + 6;
    const ty = y1 >= 12 ? y1 - 12 : y2;
    g.fillStyle = color; g.fillRect(x1, ty, tw, 12);
    g.fillStyle = "#0b0f14"; g.fillText(text, x1 + 3, ty + 9);
  }
  tag.textContent = `YOLO：${det.boxes.length} 個目標・${det.ms} ms${det.stale ? "（上一張）" : ""}`;
}

function streamCamera(img, robotId, fps, active, onFrame) {
  let url = null;
  const tick = async () => {
    const t0 = performance.now();
    if (active()) {
      try {
        const r = await fetch(`/api/camera/${robotId()}.jpg?fps=${fps}`, { cache: "no-store" });
        if (!r.ok) throw new Error(r.status);
        const next = URL.createObjectURL(await r.blob());
        img.src = next;
        if (url) URL.revokeObjectURL(url);
        url = next;
        img.classList.remove("nosignal");
        if (onFrame) onFrame(r.headers.get("X-Detections"));
      } catch (e) {
        img.classList.add("nosignal");
      }
    }
    setTimeout(tick, Math.max(50, 1000 / fps - (performance.now() - t0)));
  };
  tick();
}

function setupMic() {
  const btn = document.getElementById("mic");
  const input = document.getElementById("cmd-text");
  const micSel = document.getElementById("mic-select");
  const detectBtn = document.getElementById("btn-detect-mic");
  const meterFill = document.getElementById("mic-meter-fill");
  const interimEl = document.getElementById("voice-interim");
  const autoSendEl = document.getElementById("voice-autosend");
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const canRecord = !!(navigator.mediaDevices && window.MediaRecorder);
  let useWhisper = MAP.asr_audio && canRecord;
  let stopRecording = null;
  let meterStop = null;

  const setInterim = (text) => { if (interimEl) interimEl.textContent = text; };
  const setMeter = (pct) => { if (meterFill) meterFill.style.width = `${Math.max(0, Math.min(100, pct))}%`; };

  async function refreshMicrophones(askPerm = false) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      setInterim("瀏覽器不支援列舉麥克風裝置。");
      return;
    }
    try {
      if (askPerm && navigator.mediaDevices.getUserMedia) {
        const s = await navigator.mediaDevices.getUserMedia({ audio: true });
        s.getTracks().forEach((t) => t.stop());
      }
      const devs = await navigator.mediaDevices.enumerateDevices();
      const mics = devs.filter((d) => d.kind === "audioinput");
      const prev = micSel.value;
      micSel.innerHTML = `<option value="">🎙️ 系統預設麥克風</option>` + mics.map((m, i) =>
        `<option value="${escapeHtml(m.deviceId)}">${escapeHtml(m.label || `麥克風 #${i + 1}`)}</option>`
      ).join("");
      if (mics.some((m) => m.deviceId === prev)) micSel.value = prev;
      if (askPerm) setInterim(`已偵測到 ${mics.length} 組麥克風裝置，可於選單切換後按 🎤 或 Alt+V 說話。`);
    } catch (e) {
      setInterim("無法存取麥克風：請於瀏覽器網址列允許麥克風權限。");
    }
  }
  if (detectBtn) detectBtn.onclick = () => refreshMicrophones(true);
  refreshMicrophones(false);

  function startAudioMeter(stream) {
    try {
      const ctxA = new AudioContext();
      const analyser = ctxA.createAnalyser();
      analyser.fftSize = 512;
      ctxA.createMediaStreamSource(stream).connect(analyser);
      const buf = new Float32Array(analyser.fftSize);
      const iv = setInterval(() => {
        analyser.getFloatTimeDomainData(buf);
        const rms = Math.sqrt(buf.reduce((a, v) => a + v * v, 0) / buf.length);
        setMeter(Math.min(100, rms * 420));
      }, 60);
      return () => { clearInterval(iv); setMeter(0); ctxA.close().catch(() => {}); };
    } catch (_) {
      return () => setMeter(0);
    }
  }

  const idle = () => {
    btn.classList.remove("listening", "busy");
    btn.textContent = "🎤 語音輸入";
    if (meterStop) { meterStop(); meterStop = null; }
    setMeter(0);
    const r = MAP.fleet.find((f) => f.id === selected);
    if (r) input.placeholder = `對 ${selected}（${r.label}）說…（Enter 送出，Shift+Enter 換行，分號 ； 可批次排隊）`;
  };
  const title = () => {
    btn.title = useWhisper ? "按一下或 Alt+V 開始說話，停頓約 1 秒自動送出（本機 Whisper 辨識，不上網）"
                           : "按一下或 Alt+V 使用瀏覽器繁體中文語音辨識";
  };
  title();

  function audioConstraints() {
    const devId = micSel && micSel.value ? { exact: micSel.value } : undefined;
    return { audio: { ...(devId ? { deviceId: devId } : {}), channelCount: 1, echoCancellation: true, noiseSuppression: true } };
  }

  async function recordWithWhisper() {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia(audioConstraints());
    } catch (e) {
      setInterim("無法使用麥克風：請允許瀏覽器存取麥克風。");
      return;
    }
    const rid = selected;
    const rec = new MediaRecorder(stream);
    const chunks = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const ctxA = new AudioContext();
    const analyser = ctxA.createAnalyser();
    ctxA.createMediaStreamSource(stream).connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    let spoke = false, quietSince = performance.now();
    const started = performance.now();
    const watch = setInterval(() => {
      analyser.getFloatTimeDomainData(buf);
      const rms = Math.sqrt(buf.reduce((a, v) => a + v * v, 0) / buf.length);
      setMeter(Math.min(100, rms * 420));
      const now = performance.now();
      if (rms > 0.02) { spoke = true; quietSince = now; }
      if ((spoke && now - quietSince > 1100) || now - started > 10000 || (!spoke && now - started > 5000)) finish();
    }, 80);
    function finish() { if (rec.state === "recording") rec.stop(); }
    stopRecording = finish;
    rec.onstop = async () => {
      clearInterval(watch); stopRecording = null;
      stream.getTracks().forEach((t) => t.stop()); ctxA.close().catch(() => {});
      setMeter(0);
      if (!spoke) { setInterim("未偵測到人聲，請再試一次。"); return idle(); }
      btn.classList.remove("listening"); btn.classList.add("busy");
      btn.textContent = "⏳ 辨識中…";
      setInterim("本機 Whisper 離線語音辨識中…");
      try {
        const res = await fetch(`/api/voice?robot=${encodeURIComponent(rid)}`, {
          method: "POST", body: new Blob(chunks, { type: rec.mimeType }) });
        const out = await res.json();
        if (res.status === 503 || res.status === 409) {
          useWhisper = false; title(); idle();
          setInterim("本機 Whisper 未開啟，已切換為瀏覽器語音辨識，請再按一次 🎤。");
          return;
        }
        idle();
        if (out.text) setInterim(`Whisper 辨識完成（${out.ms}ms）：「${out.text}」`);
        else setInterim("沒有聽清楚，請再說一次。");
      } catch (e) { idle(); setInterim("語音送出失敗。"); }
    };
    rec.start();
    btn.classList.add("listening");
    btn.textContent = "⏹ 停止錄音";
    setInterim("錄音中…請說話，停頓約 1 秒自動送出。");
  }

  async function recognizeInBrowser() {
    if (!SR) return setInterim("這個瀏覽器不支援語音辨識，請使用 Chrome 或改用打字輸入。");
    let meterStream = null;
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        meterStream = await navigator.mediaDevices.getUserMedia(audioConstraints());
        meterStop = startAudioMeter(meterStream);
      } catch (_) {}
    }
    const rec = new SR();
    rec.lang = "zh-TW"; rec.interimResults = true;
    let finalText = "";
    rec.onresult = (e) => {
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const t = e.results[i][0].transcript;
        if (e.results[i].isFinal) finalText += t;
        else interim += t;
      }
      setInterim(`辨識中：${finalText || interim}`);
      if (finalText) {
        input.value = finalText.trim();
        if (autoSendEl && autoSendEl.checked) {
          sendCommand();
          finalText = "";
        }
      }
    };
    const cleanup = () => {
      if (meterStream) { meterStream.getTracks().forEach((t) => t.stop()); meterStream = null; }
      stopRecording = null;
      idle();
    };
    rec.onend = cleanup;
    rec.onerror = (ev) => { setInterim(`語音辨識提示：${ev.error}`); cleanup(); };
    stopRecording = () => rec.stop();
    btn.classList.add("listening");
    btn.textContent = "⏹ 停止收音";
    setInterim("聆聽中（繁體中文 zh-TW）…請對麥克風說話。");
    rec.start();
  }

  if (!useWhisper && !SR) { btn.disabled = true; return; }
  const toggleVoice = () => {
    if (btn.classList.contains("busy")) return;
    if (stopRecording) return stopRecording();
    if (useWhisper) recordWithWhisper(); else recognizeInBrowser();
  };
  toggleVoiceFn = toggleVoice;
  btn.onclick = toggleVoice;
}

// ------------------------------------------------------------------ map interaction (click, drag zone/nogo, paint wall)
function currentTool() {
  return document.querySelector("input[name=tool]:checked").value;
}
function cellAt(e) {
  const rect = canvas.getBoundingClientRect();
  return [Math.max(0, Math.min(MAP.w - 1, Math.floor(((e.clientX - rect.left) / rect.width) * MAP.w))),
          Math.max(0, Math.min(MAP.h - 1, Math.floor(((e.clientY - rect.top) / rect.height) * MAP.h)))];
}
function dragRect() {
  return [Math.min(drag.x0, drag.x1), Math.min(drag.y0, drag.y1), Math.max(drag.x0, drag.x1), Math.max(drag.y0, drag.y1)];
}
function labeling() {
  return STATE && STATE.map.phase === "done" && STATE.map.pending_zones.length > 0;
}

function setupMapMouse() {
  const form = document.getElementById("zone-form");
  const nameInput = document.getElementById("zone-name");
  const submitBtn = document.getElementById("zone-submit");
  const msg = document.getElementById("zone-msg");
  const closeForm = () => { form.hidden = true; drag = null; msg.textContent = ""; };
  let paintingWall = null;

  canvas.addEventListener("mousedown", (e) => {
    if (replayMode) return;
    if (!form.hidden) closeForm();
    const [x, y] = cellAt(e);
    const tool = currentTool();
    if (tool === "wall:add" || tool === "wall:del") {
      paintingWall = tool.split(":")[1];
      api("/api/spawn", { kind: "wall", type: paintingWall, x, y });
      return;
    }
    drag = { x0: x, y0: y, x1: x, y1: y, moved: false };
  });

  canvas.addEventListener("mousemove", (e) => {
    if (paintingWall) {
      const [x, y] = cellAt(e);
      api("/api/spawn", { kind: "wall", type: paintingWall, x, y });
      return;
    }
    const tool = currentTool();
    const canDrag = labeling() || tool === "draw:zone" || tool === "draw:nogo";
    if (!drag || !canDrag) return;
    const [x, y] = cellAt(e);
    drag.x1 = x; drag.y1 = y;
    drag.moved = drag.moved || x !== drag.x0 || y !== drag.y0;
  });

  window.addEventListener("mouseup", (e) => {
    if (paintingWall) { paintingWall = null; return; }
    if (!drag) return;
    if (!drag.moved) { drag = null; if (e.target === canvas) onMapClick(e); return; }
    const tool = currentTool();
    drawKind = tool === "draw:nogo" ? "nogo" : "zone";
    const [x0, y0, x1, y1] = dragRect();
    const wrap = form.parentElement.getBoundingClientRect(), r = canvas.getBoundingClientRect();
    const sx = r.width / canvas.width;
    form.style.left = `${Math.min(r.left - wrap.left + (x1 + 1) * CS * sx + 6, wrap.width - 310)}px`;
    form.style.top = `${r.top - wrap.top + y0 * CS * sx}px`;
    document.getElementById("zone-form-rect").textContent =
      `${((x1 - x0 + 1) * MAP.cell_m).toFixed(1)} × ${((y1 - y0 + 1) * MAP.cell_m).toFixed(1)} m`;
    if (drawKind === "nogo") {
      document.getElementById("zone-names").innerHTML = "";
      nameInput.placeholder = "禁區名稱（例：施工區）";
      nameInput.value = "施工禁區";
      submitBtn.textContent = "設禁區";
    } else {
      document.getElementById("zone-names").innerHTML =
        STATE.map.pending_zones.map((z) => `<option value="${z}">`).join("");
      nameInput.placeholder = "自訂或預設區域名稱";
      nameInput.value = STATE.map.pending_zones.length === 1 && tool !== "draw:zone" ? STATE.map.pending_zones[0] : "";
      submitBtn.textContent = "標註";
    }
    form.hidden = false;
    nameInput.focus();
  });

  document.getElementById("zone-cancel").onclick = closeForm;
  form.onsubmit = async (e) => {
    e.preventDefault();
    const name = nameInput.value.trim();
    if (!name) return;
    if (drawKind === "nogo") {
      const out = await api("/api/nogo", { action: "add", name, rect: dragRect() });
      if (out.ok) closeForm();
      return;
    }
    const isCustom = currentTool() === "draw:zone" || !labeling();
    const out = await api("/api/zone", { name, rect: dragRect(), custom: isCustom });
    if (out.ok) closeForm();
    else msg.textContent = out.message;
  };
}

let mapStatusKey = "";

function renderMapStatus(s) {
  const el = document.getElementById("map-status");
  const m = s.map;
  let cls = "map-status", html = "";
  if (m.phase === "exploring") {
    const pct = Math.round(100 * (m.closure || 0));
    html = `<b>建圖中</b><span>${(m.elapsed_s / 60).toFixed(1)} 分鐘</span>` +
      `<span>已建出 <b>${m.free_m2}</b> m² 地面</span><span>探索邊界 <b>${m.frontiers.length}</b> 格</span>` +
      `<span class="bar"><div style="width:${pct}%"></div></span><span>邊界封閉 <b>${pct}%</b></span>`;
  } else if (labeling()) {
    cls = "map-status labeling";
    html = `<b>地圖已建好</b><span>請在地圖上<b>拖曳框出</b>區域並命名，尚待標註：<b>${m.pending_zones.join("、")}</b></span>` +
      `<button class="primary" id="btn-auto-zones" title="用預設範圍一次標好所有待標註區域">一鍵標註</button>`;
  }
  if (cls + html !== mapStatusKey) {
    mapStatusKey = cls + html;
    el.className = cls;
    el.innerHTML = html;
    el.hidden = !html;
    const auto = document.getElementById("btn-auto-zones");
    if (auto) auto.onclick = () => { auto.disabled = true; api("/api/zone", { auto: true }); };
  }
}

async function onMapClick(e) {
  if (replayMode) return;
  const rect = canvas.getBoundingClientRect();
  const fx = ((e.clientX - rect.left) / rect.width) * MAP.w;
  const fy = ((e.clientY - rect.top) / rect.height) * MAP.h;
  const hit = STATE && STATE.robots.find((r) => Math.hypot(r.x + 0.5 - fx, r.y + 0.5 - fy) < 0.8);
  if (hit) return selectRobot(hit.id);
  const tool = currentTool();
  if (tool === "none" || tool.startsWith("draw:")) return;
  const x = Math.floor(fx);
  const y = Math.floor(fy);
  if (tool === "goto:clean") {
    const out = await api("/api/goto", { robot: selected, x, y, clean_around: true });
    if (!out.ok) setTeleopNotice(out.message || "無法前往該座標", true);
    return;
  }
  const [kind, type] = tool.split(":");
  await api("/api/spawn", { kind, type, x, y });
}

// ------------------------------------------------------------------ smooth motion & polling
function trackRobots() {
  const now = performance.now() / 1000, tick = STATE.tick, setTps = STATE.tps || 6;
  const c = CLOCK;
  const fresh = c.tps !== setTps || !c.anchor || tick < c.tick || STATE.paused;
  if (tick < c.tick) for (const k in HIST) delete HIST[k];
  if (c.tps !== setTps) { c.rate = setTps; c.measured = false; }
  if (fresh || !c.win || now - c.win.t > 5) {
    c.win = { t: now, tick };
  } else if (now - c.win.t >= (c.measured ? 1.5 : 0.6)) {
    const r = Math.min((tick - c.win.tick) / (now - c.win.t), setTps * 1.1);
    if (r > 0.2 * setTps) { c.rate = c.measured ? c.rate + 0.5 * (r - c.rate) : r; c.measured = true; }
    c.win = { t: now, tick };
  }
  const predicted = c.anchor ? c.anchor.tick + (now - c.anchor.t) * c.rate : tick;
  if (fresh || Math.abs(tick - predicted) > 3 + 0.5 * c.rate) c.anchor = { t: now, tick };
  else c.anchor = { t: now, tick: predicted + 0.05 * (tick - predicted) };
  c.tps = setTps; c.tick = tick;
  for (const r of STATE.robots) {
    const h = HIST[r.id] || (HIST[r.id] = []);
    const last = h[h.length - 1];
    if (last && last.tick === tick) continue;
    if (last && last.x === r.x && last.y === r.y && h.length > 1 && h[h.length - 2].x === r.x && h[h.length - 2].y === r.y) {
      last.tick = tick;
    } else {
      h.push({ tick, x: r.x, y: r.y });
    }
    if (h.length > 80) h.splice(0, h.length - 80);
  }
}

function placeRobots(nowMs) {
  if (replayMode) return;
  const c = CLOCK;
  if (!c.anchor) return;
  const delay = 1 / c.rate + 0.15;
  const target = c.anchor.tick + (nowMs / 1000 - c.anchor.t - delay) * c.rate;
  const dt = (nowMs - (c.lastMs ?? nowMs)) / 1000;
  let rt = c.rt ?? target;
  if (Math.abs(target - rt) > 3 + c.rate * 0.5) rt = target;
  else rt = Math.min(rt + dt * c.rate * 1.3, Math.max(rt + dt * c.rate * 0.7, target));
  c.rt = rt; c.lastMs = nowMs;
  for (const [id, h] of Object.entries(HIST)) {
    let i = h.length - 1;
    while (i > 0 && h[i].tick > rt) i--;
    const a = h[i], b = h[i + 1];
    if (!b || rt <= a.tick) { DISP[id] = { x: a.x, y: a.y }; continue; }
    const steps = Math.abs(b.x - a.x) + Math.abs(b.y - a.y);
    if (steps > b.tick - a.tick + 1) { DISP[id] = { x: a.x, y: a.y }; continue; }
    const f = steps * Math.min(1, (rt - a.tick) / (b.tick - a.tick));
    const dx = Math.abs(b.x - a.x), sx = Math.sign(b.x - a.x), sy = Math.sign(b.y - a.y);
    DISP[id] = f <= dx ? { x: a.x + sx * f, y: a.y } : { x: b.x, y: a.y + sy * (f - dx) };
  }
}

function frame(t) {
  if (STATE && MAP) {
    placeRobots(t);
    drawMap();
    drawState();
  }
  requestAnimationFrame(frame);
}

async function poll() {
  try {
    if (!replayMode) {
      STATE = await api("/api/state");
      if (STATE.map && STATE.map.layout && STATE.map.layout !== MAP.layout) {
        await loadMapInfo();
      }
      trackRobots();
      render();
    }
  } catch (err) {
    console.error(err);
  }
  setTimeout(poll, 80);
}

// ------------------------------------------------------------------ map rendering
function cellRect(x, y, pad = 0) {
  return [x * CS + pad, y * CS + pad, CS - 2 * pad, CS - 2 * pad];
}

function drawMap() {
  const m = STATE.map;
  const key = m.occ + JSON.stringify(m.zones);
  if (!mapLayer || mapKey !== key || mapLayer.width !== canvas.width) {
    const real = ctx;
    mapLayer = mapLayer && mapLayer.width === canvas.width ? mapLayer : document.createElement("canvas");
    mapLayer.width = canvas.width; mapLayer.height = canvas.height;
    ctx = mapLayer.getContext("2d");
    try { paintMap(m); } finally { ctx = real; }
    mapKey = key;
  }
  ctx.drawImage(mapLayer, 0, 0);
}

function paintMap(m) {
  const occ = m.occ;
  ctx.fillStyle = "#1a212c";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  m.zones.forEach((z) => {
    const [x0, y0, x1, y1] = z.rect;
    const i = Object.keys(ZONE_INDEX).length;
    ctx.fillStyle = ZONE_TINT[(ZONE_INDEX[z.name] ??= i) % ZONE_TINT.length];
    ctx.globalAlpha = 0.55;
    ctx.fillRect(x0 * CS, y0 * CS, (x1 - x0 + 1) * CS, (y1 - y0 + 1) * CS);
    ctx.globalAlpha = 1;
    if (z.custom) {
      ctx.strokeStyle = "rgba(130,220,255,0.45)";
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(x0 * CS + 1, y0 * CS + 1, (x1 - x0 + 1) * CS - 2, (y1 - y0 + 1) * CS - 2);
      ctx.setLineDash([]);
    }
  });

  for (let y = 0; y < MAP.h; y++) {
    for (let x = 0; x < MAP.w; x++) {
      const ch = occ[y * MAP.w + x];
      if (ch === "#") { ctx.fillStyle = "#475468"; ctx.fillRect(...cellRect(x, y)); }
      else if (ch === "?") { ctx.fillStyle = "#07090d"; ctx.fillRect(...cellRect(x, y)); }
    }
  }

  ctx.strokeStyle = "rgba(255,255,255,0.035)";
  ctx.lineWidth = 1;
  for (let x = 0; x <= MAP.w; x++) { ctx.beginPath(); ctx.moveTo(x * CS + 0.5, 0); ctx.lineTo(x * CS + 0.5, canvas.height); ctx.stroke(); }
  for (let y = 0; y <= MAP.h; y++) { ctx.beginPath(); ctx.moveTo(0, y * CS + 0.5); ctx.lineTo(canvas.width, y * CS + 0.5); ctx.stroke(); }

  ctx.font = "bold 12px -apple-system, 'PingFang TC', sans-serif";
  ctx.fillStyle = "rgba(225,232,242,0.75)";
  m.zones.forEach((z) => {
    const [x0, y0, x1] = z.rect;
    if (x1 - x0 < 3) {
      [...z.name].forEach((ch, i) => ctx.fillText(ch, x0 * CS + 6, y0 * CS + 30 + i * 14));
    } else {
      ctx.fillText(z.name, x0 * CS + 4, y0 * CS + 13);
    }
  });

  for (const [x, y] of MAP.drop_cells) {
    if (occ[y * MAP.w + x] !== ".") continue;
    ctx.strokeStyle = "rgba(242,201,76,0.5)";
    ctx.setLineDash([3, 3]);
    ctx.strokeRect(...cellRect(x, y, 2));
    ctx.setLineDash([]);
  }
  MAP.docks.forEach(([x, y]) => {
    ctx.fillStyle = "#2e3b2a";
    ctx.fillRect(...cellRect(x, y, 1));
    ctx.fillStyle = "#9be38a";
    ctx.font = "10px sans-serif";
    ctx.fillText("⚡", x * CS + 4, y * CS + 13);
  });
}

function drawMapping(s) {
  const m = s.map;
  const showTruth = document.getElementById("show-truth").checked;
  if (m.phase === "exploring" && showTruth) {
    ctx.strokeStyle = "rgba(160,180,210,0.18)";
    ctx.lineWidth = 1;
    for (const [x, y] of MAP.walls) {
      if (m.occ[y * MAP.w + x] !== "#") ctx.strokeRect(x * CS + 2.5, y * CS + 2.5, CS - 5, CS - 5);
    }
  }
  ctx.fillStyle = "rgba(79,209,232,0.85)";
  for (const [x, y] of m.frontiers) ctx.fillRect(x * CS + 5, y * CS + 5, CS - 10, CS - 10);

  if (document.getElementById("show-lidar").checked) {
    for (const r of s.robots) {
      if (!r.scan || !r.scan.length) continue;
      const p = DISP[r.id] || r;
      const ox = p.x * CS + CS / 2, oy = p.y * CS + CS / 2;
      ctx.strokeStyle = ROLE_COLOR[r.role];
      ctx.globalAlpha = m.phase === "exploring" ? 0.16 : 0.07;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const [x, y] of r.scan) { ctx.moveTo(ox, oy); ctx.lineTo(x * CS, y * CS); }
      ctx.stroke();
      ctx.globalAlpha = m.phase === "exploring" ? 0.8 : 0.35;
      ctx.fillStyle = ROLE_COLOR[r.role];
      for (const [x, y] of r.scan) ctx.fillRect(x * CS - 1.5, y * CS - 1.5, 3, 3);
      ctx.globalAlpha = 1;
    }
  }

  if (drag && drag.moved) {
    const [x0, y0, x1, y1] = dragRect();
    const isNogo = currentTool() === "draw:nogo";
    ctx.fillStyle = isNogo ? "rgba(255,93,93,0.22)" : "rgba(245,200,90,0.18)";
    ctx.fillRect(x0 * CS, y0 * CS, (x1 - x0 + 1) * CS, (y1 - y0 + 1) * CS);
    ctx.strokeStyle = isNogo ? "#ff6b6b" : "#f5c85a";
    ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
    ctx.strokeRect(x0 * CS + 1, y0 * CS + 1, (x1 - x0 + 1) * CS - 2, (y1 - y0 + 1) * CS - 2);
    ctx.setLineDash([]);
  }
}

function drawState() {
  const s = STATE;
  const showTruth = document.getElementById("show-truth").checked;

  // Learned dirt heatmap overlay
  if (document.getElementById("show-heatmap").checked && s.heatmap && s.heatmap.length) {
    const maxC = Math.max(1, ...s.heatmap.map((h) => h[2]));
    for (const [x, y, cnt] of s.heatmap) {
      const a = 0.15 + 0.55 * (cnt / maxC);
      ctx.fillStyle = `rgba(255, 110, 40, ${a.toFixed(2)})`;
      ctx.fillRect(...cellRect(x, y));
    }
  }

  // Path search expanded nodes overlay (A* vs Dijkstra visual comparison)
  if (document.getElementById("show-search").checked) {
    const selR = s.robots.find((r) => r.id === selected) || s.robots[0];
    const exp = selR && selR.search_explored ? selR.search_explored : [];
    if (exp.length) {
      ctx.fillStyle = "rgba(168, 85, 247, 0.22)";
      for (const [x, y] of exp) ctx.fillRect(...cellRect(x, y, 2));
    }
  }

  // Freshly mopped drying wet floor
  if (s.wet_floor && s.wet_floor.length) {
    for (const [x, y, rem] of s.wet_floor) {
      const a = Math.min(0.4, 0.08 + rem / 80);
      ctx.fillStyle = `rgba(57, 182, 255, ${a.toFixed(2)})`;
      ctx.fillRect(...cellRect(x, y, 1));
    }
  }

  // Temporary custom forbidden zones
  if (s.custom_no_go && s.custom_no_go.length) {
    ctx.fillStyle = "rgba(235, 64, 84, 0.30)";
    for (const [x, y] of s.custom_no_go) ctx.fillRect(...cellRect(x, y));
  }
  for (const fz of (s.map.forbidden_zones || [])) {
    const [x0, y0, x1, y1] = fz.rect;
    ctx.strokeStyle = "#ff6b7a"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 3]);
    ctx.strokeRect(x0 * CS + 1, y0 * CS + 1, (x1 - x0 + 1) * CS - 2, (y1 - y0 + 1) * CS - 2);
    ctx.setLineDash([]);
    ctx.fillStyle = "#ffb8c0"; ctx.font = "bold 10px sans-serif";
    ctx.fillText(`⛔ ${fz.name}`, x0 * CS + 3, y0 * CS + 11);
  }

  ctx.fillStyle = "rgba(255,170,60,0.28)";
  for (const [x, y] of s.no_go_buffer) ctx.fillRect(...cellRect(x, y));
  ctx.fillStyle = "rgba(255,93,93,0.45)";
  for (const [x, y] of s.no_go_core) ctx.fillRect(...cellRect(x, y));
  drawMapping(s);

  for (const d of s.dirt) {
    if (!d.known && !showTruth) continue;
    ctx.globalAlpha = d.known ? 1 : 0.35;
    ctx.fillStyle = DIRT_COLOR[d.kind];
    const cx = d.x * CS + CS / 2, cy = d.y * CS + CS / 2;
    if (d.kind === "wet") {
      ctx.beginPath(); ctx.ellipse(cx, cy, 7, 5, 0, 0, Math.PI * 2); ctx.fill();
    } else if (d.kind === "mixed") {
      ctx.beginPath(); ctx.ellipse(cx, cy, 7, 5, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#e9d7ff"; ctx.fillRect(cx - 4, cy - 2, 3, 3); ctx.fillRect(cx + 2, cy, 3, 3);
    } else {
      ctx.fillRect(cx - 4, cy - 3, 4, 4); ctx.fillRect(cx + 1, cy + 1, 4, 3); ctx.fillRect(cx - 1, cy - 6, 3, 3);
    }
    if (d.known && d.known !== d.kind) {
      ctx.strokeStyle = "#ff5d5d"; ctx.lineWidth = 1.5; ctx.strokeRect(...cellRect(d.x, d.y, 1));
    }
    ctx.globalAlpha = 1;
  }

  for (const o of s.obstacles) {
    if (!o.known && !showTruth) continue;
    ctx.globalAlpha = o.known ? 1 : 0.35;
    const [x, y, w, h] = cellRect(o.x, o.y, 2);
    if (o.kind === "cable") {
      ctx.strokeStyle = OBS_COLOR.cable; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(x, y + h / 2);
      for (let i = 1; i <= 4; i++) ctx.lineTo(x + (w * i) / 4, y + (i % 2 ? 2 : h - 2));
      ctx.stroke();
    } else {
      ctx.fillStyle = OBS_COLOR[o.kind] || "#999";
      ctx.fillRect(x, y, w, h);
      if (o.kind === "box") { ctx.strokeStyle = "#7a4515"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, y + h / 2); ctx.lineTo(x + w, y + h / 2); ctx.stroke(); }
    }
    ctx.globalAlpha = 1;
  }

  // Dynamic shoppers & staff
  for (const p of (s.people || [])) {
    const cx = p.x * CS + CS / 2, cy = p.y * CS + CS / 2;
    ctx.fillStyle = p.kind === "staff" ? "#38bdf8" : "#f472b6";
    ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
    if (p.wet_shoes > 0) {
      ctx.strokeStyle = "#39b6ff"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.fillStyle = "#0b0f14";
    ctx.beginPath(); ctx.arc(cx + Math.cos(p.heading) * 3.2, cy + Math.sin(p.heading) * 3.2, 1.5, 0, Math.PI * 2); ctx.fill();
  }

  const at = (r) => DISP[r.id] || r;
  // Tandem follow tether (M1 -> active sweeper)
  for (const r of s.robots) {
    if (r.follow_target) {
      const leader = s.robots.find((x) => x.id === r.follow_target);
      if (leader) {
        const p1 = at(r), p2 = at(leader);
        ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(p1.x * CS + CS / 2, p1.y * CS + CS / 2);
        ctx.lineTo(p2.x * CS + CS / 2, p2.y * CS + CS / 2);
        ctx.stroke(); ctx.setLineDash([]);
      }
    }
  }
  for (const r of s.robots) {
    if (r.path && r.path.length) {
      ctx.strokeStyle = ROLE_COLOR[r.role]; ctx.globalAlpha = 0.45; ctx.lineWidth = 2; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(at(r).x * CS + CS / 2, at(r).y * CS + CS / 2);
      ctx.lineTo(r.x * CS + CS / 2, r.y * CS + CS / 2);
      for (const [x, y] of r.path) ctx.lineTo(x * CS + CS / 2, y * CS + CS / 2);
      ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      const [nx, ny] = r.path[0];
      ctx.strokeStyle = ROLE_COLOR[r.role]; ctx.lineWidth = 1; ctx.strokeRect(...cellRect(nx, ny, 1));
    }
  }
  const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 160);
  for (const r of s.robots) {
    const { x: rx, y: ry } = at(r);
    const cx = rx * CS + CS / 2, cy = ry * CS + CS / 2;
    if (r.id === selected) {
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, cy, 12, 0, Math.PI * 2); ctx.stroke();
    }
    if (r.control_mode === "teleop") {
      ctx.strokeStyle = "#fb923c"; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(cx, cy, 14, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#fdba74"; ctx.font = "bold 9px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("手動", cx, cy - 16); ctx.textAlign = "left";
    }
    if (r.yield_info) {
      ctx.strokeStyle = `rgba(250, 204, 21, ${(0.5 + 0.5 * pulse).toFixed(2)})`;
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(cx, cy, 13 + pulse * 3, 0, Math.PI * 2); ctx.stroke();
      const yLbl = r.yield_info.reason === "person" ? "禮讓顧客" : `讓行 ${r.yield_info.other}`;
      ctx.fillStyle = "#fde047"; ctx.font = "bold 9.5px sans-serif"; ctx.textAlign = "center";
      ctx.fillText(yLbl, cx, cy - 15); ctx.textAlign = "left";
    }
    if (document.getElementById("show-view").checked && r.view) drawView(r, cx, cy);
    ctx.fillStyle = r.fault ? "#ff5d5d" : ROLE_COLOR[r.role];
    ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = r.battery < 25 || r.fault ? "#ff5d5d" : "#0b0f14";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 8, -Math.PI / 2, -Math.PI / 2 + (Math.PI * 2 * r.battery) / 100); ctx.stroke();
    ctx.fillStyle = "#0b0f14"; ctx.font = "bold 9px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(r.fault ? "!" : r.id, cx, cy + 3); ctx.textAlign = "left";
    if (r.carrying) { ctx.fillStyle = OBS_COLOR[r.carrying]; ctx.fillRect(cx + 4, cy - 12, 8, 8); }
  }
}

// ------------------------------------------------------------------ panels & analytics chart
function meter(value, color, text) {
  return `<div class="meter"><div style="width:${Math.max(0, Math.min(100, value))}%;background:${color}"></div><span>${text}</span></div>`;
}

window.injectFault = (rid, fault) => {
  api("/api/fault", { robot: rid, fault });
};
window.removeNoGo = (name) => {
  api("/api/nogo", { action: "remove", name });
};

let lastRobotsKey = "";
function renderRobots() {
  const tasks = Object.fromEntries(STATE.tasks.map((t) => [t.id, t]));
  const key = JSON.stringify(STATE.robots.map((r) => [r.id, r.state, r.mode, r.control_mode, r.follow_target,
    r.task, Math.round(r.battery),
    r.water === null ? null : Math.round(r.water), r.dustbin === null ? null : Math.round(r.dustbin),
    r.carrying, r.held, r.fault]));
  if (key === lastRobotsKey) return;
  lastRobotsKey = key;
  document.getElementById("robots").innerHTML = STATE.robots.map((r) => {
    const t = r.task && tasks[r.task];
    const doing = (r.fault ? `⚠ 異常（${r.fault}）　` : "") +
      (r.control_mode === "teleop" ? "🎮 TELEOP 手動接管　" : "") +
      (r.follow_target ? `🔗 跟隨 ${r.follow_target} 接力拖地　` : "") +
      (r.held && r.control_mode !== "teleop" ? "⏸ 待命中　" : "") +
      (r.mode === "charge" ? "回充電站補給" : t ? `${r.task} ${t.title}` : r.mode === "park" ? "停靠" : "");
    const bat = r.battery < 25 ? "#ff5d5d" : "#3ccf8e";
    const binCol = (r.dustbin || 0) >= 80 ? "#ff9b5d" : "#c79a5b";
    const fVal = r.fault || "none";
    return `<div class="robot ${r.fault ? "faulted" : ""}" onclick="selectRobot('${r.id}')" style="cursor:pointer">
      <div class="badge" style="background:${ROLE_COLOR[r.role]}">${r.id}</div>
      <div class="name">${r.label} <span class="state">${STATE_LABEL[r.state] || r.state}</span>
        <select class="fault-sel" onclick="event.stopPropagation()" onchange="injectFault('${r.id}', this.value)" title="故障注入／修復">
          <option value="none" ${fVal === "none" ? "selected" : ""}>正常</option>
          <option value="stuck" ${fVal === "stuck" ? "selected" : ""}>卡死</option>
          <option value="offline" ${fVal === "offline" ? "selected" : ""}>斷線</option>
          <option value="sensor" ${fVal === "sensor" ? "selected" : ""}>感測異常</option>
          <option value="battery_drain" ${fVal === "battery_drain" ? "selected" : ""}>異常耗電</option>
        </select>
      </div>
      <div class="meters">${meter(r.battery, bat, `電量 ${r.battery.toFixed(0)}%`)}
        ${r.water !== null ? meter(r.water, "#39b6ff", `水箱 ${r.water.toFixed(0)}%`) : ""}
        ${r.dustbin !== null ? meter(r.dustbin, binCol, `集塵盒 ${r.dustbin.toFixed(0)}%`) : ""}</div>
      <div class="state">${doing}${r.carrying ? "（搬運中）" : ""}</div>
    </div>`;
  }).join("");
}

function renderTasks() {
  const open = STATE.tasks.filter((t) => t.status === "pending" || t.status === "assigned");
  document.getElementById("task-count").textContent = `（進行中/排隊 ${open.length}）`;
  const sched = STATE.scheduled || [];
  document.getElementById("scheduled-box").innerHTML = sched.length
    ? `⏰ 排程待執行：` + sched.map((s) => `${s.id} ${s.zone}(${s.in_s}s後)`).join("、")
    : "";
  const doneIds = new Set(STATE.tasks.filter((t) => t.status === "done").map((t) => t.id));
  const rows = STATE.tasks.map((t) => {
    const waiting = t.status === "pending" && t.depends_on.length && !t.depends_on.every((d) => doneIds.has(d));
    const cls = waiting ? "waiting" : t.status;
    const label = waiting ? `等 ${t.depends_on.join(",")}` : { pending: "排隊", assigned: "執行中", done: "完成" }[t.status];
    return `<tr><td>${t.id}${t.source === "voice" ? ' <span class="voice">🎤</span>' : ""}</td>
      <td>${t.title}</td><td>${t.assignee || "—"}</td><td><span class="st ${cls}">${label}</span></td></tr>`;
  });
  document.getElementById("tasks").innerHTML =
    `<table><tr><th>ID</th><th>任務</th><th>機器</th><th>狀態</th></tr>${rows.join("")}</table>`;
}

function renderTelemetryChart() {
  const kpi = STATE.kpi || {};
  document.getElementById("kpi-strip").innerHTML =
    `<span class="kpi-chip">MTTD <b>${kpi.mttd_s ?? "—"}s</b></span>` +
    `<span class="kpi-chip">MTTR <b>${kpi.mttr_s ?? "—"}s</b></span>` +
    `<span class="kpi-chip">稼動率 <b>${kpi.utilization_pct ?? 0}%</b></span>` +
    `<span class="kpi-chip">總里程 <b>${kpi.total_dist_m ?? 0}m</b></span>` +
    `<span class="kpi-chip">能效 <b>${kpi.cleaned_per_pct_bat ?? 0}</b> 格/%電</span>` +
    `<span class="kpi-chip">搜尋展開 <b>${kpi.avg_search_expanded ?? 0}</b> 格</span>` +
    `<span class="kpi-chip">讓行 <b>${kpi.yields ?? 0}</b>（行人 ${kpi.person_yields ?? 0}）</span>` +
    `<span class="kpi-chip">閉環自癒 <b>${kpi.self_heals ?? 0}</b></span>`;

  const c = document.getElementById("chart-telemetry");
  const g = c.getContext("2d");
  const w = c.width, h = c.height;
  g.clearRect(0, 0, w, h);
  const data = STATE.telemetry || [];
  if (data.length < 2) {
    g.fillStyle = "#6e7a8b"; g.font = "12px sans-serif";
    g.fillText("等待遙測數據累積…", 14, 62);
    return;
  }
  const padL = 34, padR = 34, padT = 16, padB = 18;
  const pw = w - padL - padR, ph = h - padT - padB;
  // Grid lines
  g.strokeStyle = "rgba(255,255,255,0.06)"; g.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = padT + (ph * i) / 3;
    g.beginPath(); g.moveTo(padL, y); g.lineTo(w - padR, y); g.stroke();
  }
  const maxDirt = Math.max(10, ...data.map((d) => d.dirt_left));
  const plot = (getY, maxV, color) => {
    g.strokeStyle = color; g.lineWidth = 1.8; g.beginPath();
    data.forEach((d, i) => {
      const x = padL + (i / (data.length - 1)) * pw;
      const y = padT + ph - (Math.max(0, Math.min(maxV, getY(d))) / maxV) * ph;
      i === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
    });
    g.stroke();
  };
  plot((d) => d.dirt_left, maxDirt, "#f59e0b");
  plot((d) => d.avg_battery, 100, "#3ccf8e");
  plot((d) => d.people, 15, "#f472b6");
  // Legend & axis labels
  g.font = "10.5px sans-serif";
  g.fillStyle = "#f59e0b"; g.fillText(`待清髒污 (${data[data.length - 1].dirt_left})`, padL + 4, 12);
  g.fillStyle = "#3ccf8e"; g.fillText(`平均電量 (${data[data.length - 1].avg_battery}%)`, padL + 110, 12);
  g.fillStyle = "#f472b6"; g.fillText(`顧客數 (${data[data.length - 1].people})`, padL + 235, 12);
  g.fillStyle = "#7a889c";
  g.fillText(`${data[0].t}s`, padL, h - 4);
  g.fillText(`${data[data.length - 1].t}s`, w - padR - 28, h - 4);
}

function renderLog() {
  const entries = STATE.log.filter((e) => logFilter.has(e.cat));
  const key = entries.length + ":" + (entries.length ? entries[entries.length - 1].tick + entries[entries.length - 1].text : "");
  if (key === lastLogKey) return;
  lastLogKey = key;
  const box = document.getElementById("log");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
  box.innerHTML = entries.map((e) =>
    `<div class="row"><span class="t">${(e.tick * 0.5).toFixed(1).padStart(6)}s</span><span class="c ${e.cat}">${LOG_CATS[e.cat] || e.cat}</span>${escapeHtml(e.text)}</div>`
  ).join("");
  if (atBottom) box.scrollTop = box.scrollHeight;
}

function renderAgentPanels() {
  const ag = STATE.agent || {};
  const key = JSON.stringify([ag.state, ag.detail, ag.model, ag.available_models, ag.switching,
    ag.active_command, ag.queue, ag.auto_clear_context, ag.last_latency_ms, ag.llm_online]);
  if (key === lastAgentKey) return;
  lastAgentKey = key;

  const mBadge = document.getElementById("agent-model-badge");
  const sBadge = document.getElementById("agent-state-badge");
  if (mBadge) mBadge.textContent = ag.model || "rule";
  if (sBadge) {
    const st = ag.state || "READY";
    sBadge.textContent = ag.last_latency_ms ? `${st} (${ag.last_latency_ms}ms)` : st;
    sBadge.className = "pill " + (st === "READY" ? "ok" : st === "OFFLINE" || st === "ERROR" ? "err" : "warn");
  }

  const avail = Array.from(new Set(["rule", ...(ag.available_models || []), ...(ag.model && ag.model !== "rule" ? [ag.model] : [])]));
  const pills = document.getElementById("model-pills");
  if (pills) {
    pills.innerHTML = avail.map((m) =>
      `<button class="model-pill ${m === ag.model ? "active" : ""}" ${ag.switching ? "disabled" : ""} onclick="switchModel('${escapeHtml(m)}')">${escapeHtml(m)}</button>`
    ).join("");
  }
  const det = document.getElementById("model-detail");
  if (det) det.textContent = ag.detail || "點選上方膠囊即時切換本機模型或規則引擎。";

  const qCount = document.getElementById("queue-count");
  const qList = document.getElementById("queue-list");
  const active = ag.active_command;
  const q = ag.queue || [];
  if (qCount) qCount.textContent = `待執行 ${q.length}`;
  if (qList) {
    const rows = [];
    if (active) {
      rows.push(`<div class="queue-item active"><span>▶ [${escapeHtml(active.robot)}] ${escapeHtml(active.text)}</span><span>執行中</span></div>`);
    }
    q.forEach((it, idx) => {
      rows.push(`<div class="queue-item"><span>${idx + 1}. [${escapeHtml(it.robot)}] ${escapeHtml(it.text)}</span>` +
        `<button class="q-rm" onclick="removeQueueItem('${escapeHtml(it.id)}')" title="移除此筆">✕</button></div>`);
    });
    qList.innerHTML = rows.length ? rows.join("") : `<div class="queue-empty">佇列空閒：可用換行或分號（；）一次送出多筆指令依序執行。</div>`;
  }
  const ac = document.getElementById("agent-autoclear");
  if (ac && document.activeElement !== ac) ac.checked = ag.auto_clear_context !== false;
}

function renderTeleop() {
  const r = selectedRobotObj();
  if (!r) return;
  const isTeleop = r.control_mode === "teleop";
  const key = `${r.id}:${isTeleop}:${r.state}:${r.fault}`;
  if (key === lastTeleopKey) return;
  lastTeleopKey = key;

  const tgt = document.getElementById("teleop-target");
  const badge = document.getElementById("teleop-badge");
  const bAuto = document.getElementById("btn-mode-auto");
  const bTeleop = document.getElementById("btn-mode-teleop");
  const bWork = document.getElementById("btn-teleop-work");
  if (tgt) tgt.textContent = `（${r.id} ${r.label}）`;
  if (badge) {
    badge.textContent = isTeleop ? "TELEOP 手動駕駛中" : "AUTO 鎖定中";
    badge.className = "pill " + (isTeleop ? "warn" : "info");
  }
  if (bAuto) bAuto.classList.toggle("primary", !isTeleop);
  if (bTeleop) bTeleop.classList.toggle("primary", isTeleop);
  for (const b of document.querySelectorAll(".dpad button[data-dx]")) b.disabled = !isTeleop;
  if (bWork) bWork.disabled = !isTeleop;
}

function renderTraceHtml(trace) {
  if (!trace || !trace.events || !trace.events.length) return "";
  const items = [];
  for (const ev of trace.events) {
    if (ev.type === "thought" && ev.thought) {
      items.push(`<div class="trace-item t-thought">💭 [Step ${ev.step}] ${escapeHtml(ev.thought)}${ev.latency_ms ? ` (${ev.latency_ms}ms)` : ""}</div>`);
    } else if (ev.type === "tool_call") {
      items.push(`<div class="trace-item t-tool">🔧 [Step ${ev.step}] ${escapeHtml(ev.action)}(${escapeHtml(JSON.stringify(ev.args || {}))})</div>`);
    } else if (ev.type === "observation") {
      const ok = ev.result && ev.result.ok !== false;
      const msg = (ev.result && (ev.result.message || ev.result.error)) || JSON.stringify(ev.result || {});
      items.push(`<div class="trace-item ${ok ? "t-ok" : "t-err"}">${ok ? "✅" : "❌"} 觀測：${escapeHtml(String(msg).slice(0, 140))}</div>`);
    }
  }
  if (!items.length) return "";
  return `<details class="trace-box"><summary>🔍 展開 AI 推理與工具呼叫時間軸（${items.length} 步）</summary><div class="trace-list">${items.join("")}</div></details>`;
}

function renderTalk() {
  for (const b of document.querySelectorAll(".talk-tab")) {
    const r = STATE.robots.find((x) => x.id === b.dataset.id);
    if (!r) continue;
    const sub = b.querySelector(".sub");
    const label = MAP.fleet.find((f) => f.id === r.id).label;
    const tag = r.control_mode === "teleop" ? "手動駕駛" : r.follow_target ? `跟隨 ${r.follow_target}` : r.fault ? "異常" : r.held ? "待命中" : (STATE_LABEL[r.state] || r.state);
    sub.textContent = `${label}・${tag}`;
    b.classList.toggle("held", r.held || !!r.fault);
  }
  const msgs = STATE.chat.filter((m) => m.robot === selected);
  const traces = (STATE.agent && STATE.agent.traces) || {};
  const heals = (STATE.agent_events || []).filter((e) => e.type === "self_heal").slice(-3);
  const key = selected + ":" + msgs.length + ":" + (msgs.length ? msgs[msgs.length - 1].text : "") + ":" + heals.length;
  if (key !== lastChatKey) {
    lastChatKey = key;
    const box = document.getElementById("chat");
    const bubbles = msgs.map((m) => {
      const meta = m.meta || {};
      const tags = [];
      if (meta.model) tags.push(`<span class="tag">${escapeHtml(meta.model)}</span>`);
      if (meta.fast_path) tags.push(`<span class="tag fast">0ms 安全快道</span>`);
      else if (meta.ms !== undefined) tags.push(`<span class="tag">${meta.ms}ms</span>`);
      if (meta.prompt_tokens) tags.push(`<span class="tag">${meta.prompt_tokens}+${meta.completion_tokens || 0} tok</span>`);
      if (meta.context_cleared) tags.push(`<span class="tag ctx">已清上下文</span>`);
      const traceHtml = meta.mission_id && traces[meta.mission_id] ? renderTraceHtml(traces[meta.mission_id]) : "";
      return `<div class="bubble ${m.from}"><span class="meta">${m.from === "user" ? `你 → ${m.robot}` : m.robot}・${(m.tick * 0.5).toFixed(1)}s ${tags.join("")}</span>${escapeHtml(m.text)}${traceHtml}</div>`;
    });
    for (const h of heals) {
      bubbles.push(`<div class="bubble heal"><b>🩹 閉環自癒｜${escapeHtml(h.title || "自動恢復")}</b><br>${escapeHtml(h.message || "")}</div>`);
    }
    box.innerHTML = bubbles.length ? bubbles.join("") : `<div class="empty">還沒對 ${selected} 說過話。<br>可下達清潔、感測查最髒區域、切換演算法、批次排隊、預約排程或多輪追問指令。</div>`;
    box.scrollTop = box.scrollHeight;
  }
  // Browser TTS for newest robot reply (only in live mode)
  if (!replayMode && STATE.chat.length) {
    const last = STATE.chat[STATE.chat.length - 1];
    const spKey = `${last.tick}:${last.robot}:${last.text}`;
    if (last.from === "robot" && !(last.meta && last.meta.pending) && spKey !== lastSpokenKey) {
      if (lastSpokenKey !== "") speakReply(last.robot, last.text);
      lastSpokenKey = spKey;
    }
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
}

const VIEW_FOV = 1.2, VIEW_RANGE = 8;
function drawView(r, cx, cy) {
  ctx.fillStyle = ROLE_COLOR[r.role]; ctx.globalAlpha = 0.09;
  for (const [x, y] of r.view) ctx.fillRect(x * CS, y * CS, CS, CS);
  ctx.globalAlpha = 0.35; ctx.strokeStyle = ROLE_COLOR[r.role]; ctx.lineWidth = 1;
  const R = (VIEW_RANGE + 0.5) * CS;
  ctx.beginPath(); ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, R, r.heading - VIEW_FOV / 2, r.heading + VIEW_FOV / 2); ctx.closePath(); ctx.stroke();
  ctx.globalAlpha = 1;
}

function render() {
  const s = STATE;
  document.getElementById("clock").textContent =
    `${replayMode ? "⏪ 回放 " : ""}t = ${s.time_s.toFixed(1)} s（tick ${s.tick}）${s.paused && !replayMode ? "・已暫停" : ""}` +
    `${s.held.length === s.robots.length ? "・全體待命" : ""}${s.thinking ? "・LLM 規劃中…" : ""}`;
  document.getElementById("backends").innerHTML =
    `<span>規劃器 ${s.backends.planner}</span><span>ASR ${s.backends.asr}</span><span>偵測 ${s.backends.detector}</span>`;
  document.getElementById("btn-pause").textContent = s.paused ? "繼續" : "暫停";
  document.getElementById("btn-remap").hidden = s.map.phase === "given";

  // Sync checkboxes & policy selectors without fighting user focus
  const syncCheck = (id, val) => { const el = document.getElementById(id); if (el && document.activeElement !== el) el.checked = !!val; };
  const syncVal = (id, val) => { const el = document.getElementById(id); if (el && document.activeElement !== el && val !== undefined) el.value = val; };
  syncCheck("events-on", s.stats.events && s.stats.events.on);
  if (s.policies) {
    syncCheck("people-on", s.policies.people);
    syncVal("pol-global", s.policies.global_planner);
    syncVal("pol-path", s.policies.path);
    syncVal("pol-local", s.policies.local_controller);
    syncVal("pol-patrol", s.policies.patrol);
    syncVal("pol-dispatch", s.policies.dispatch);
    syncCheck("pol-tandem", s.policies.tandem_follow);
    syncCheck("pol-selfheal", s.policies.self_heal);
    syncCheck("show-search", s.policies.track_search);
  }

  // Update replay bar metadata
  if (s.replay) {
    const slider = document.getElementById("replay-slider");
    slider.max = String(Math.max(0, s.replay.count - 1));
    if (!replayMode) slider.value = slider.max;
    document.getElementById("replay-info").textContent = replayMode
      ? `回放幀 ${replayIndex + 1}/${s.replay.count}（${s.time_s.toFixed(1)}s）`
      : `已錄製 ${s.replay.count} 幀（${s.replay.first_t}s–${s.replay.last_t}s）`;
  }

  renderMapStatus(s);
  const st = s.stats;
  document.getElementById("stats").innerHTML =
    `場上髒污 <b>${st.dirt_left}</b>（已知 <b>${st.dirt_known}</b>）・已清除 <b>${st.cleaned}</b> 格・` +
    `搬走障礙 <b>${st.obstacles_cleared}</b>・顧客 <b>${st.people_count ?? 0}</b>・` +
    `碰撞 <b>${st.collisions}</b>（行人 ${st.person_collisions ?? 0}）・訊息 <b>${st.messages}</b>` +
    `${st.dropped_messages ? `（掉包 ${st.dropped_messages}）` : ""}・避讓：${s.avoid.join(", ")}`;

  // Removable temporary forbidden zone pills
  const fzs = s.map.forbidden_zones || [];
  document.getElementById("nogo-pills").innerHTML = fzs.map((z) =>
    `<span class="nogo-pill">⛔ 臨時禁區：${escapeHtml(z.name)}<button onclick="removeNoGo('${escapeHtml(z.name)}')" title="解除禁區">✕</button></span>`
  ).join("");

  renderTelemetryChart();
  renderAgentPanels();
  renderTeleop();
  renderRobots();
  renderTalk();
  renderTasks();
  renderLog();
}

init();
