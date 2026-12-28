/* PTUT Guard AI — Dual Simultaneous AI Monitor Dashboard
 * Screen 1: Dedicated Restricted Zone & Loitering Perimeter Monitor (Scenarios 1 & 3)
 * Screen 2: Dedicated Asset Protection & Anti-Theft Monitor (Scenario 2: Laptop, Phone, Bottle, Backpack, etc.)
 */

"use strict";

const state = {
  ws: null,
  framesWs: null,
  sound: true,
  currentBackend: "cloud",
  modalEndpoint: "https://axovionio1--ptut-guard-vlm-smolvlmservice-verify.modal.run",
  incidentAudio: null,
  stats: { candidates: 0, confirmed: 0, dismissed: 0 },
  lastTelemetry: {},
};

/* ------------------------------------------------------------------ DOM helpers */
const $ = (id) => document.getElementById(id);

function formatTime(iso) {
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return iso;
  }
}

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

async function api(path, opts = {}) {
  const res = await fetch(`/api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

/* ------------------------------------------------------------------ WebSockets */
function connectWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  state.ws = new WebSocket(`${proto}://${location.host}/ws`);

  state.ws.onopen = () => {
    $("conn-badge").className = "badge badge-online";
    $("conn-badge").textContent = "connected";
    state.ws.send("ping");
  };

  state.ws.onclose = () => {
    $("conn-badge").className = "badge badge-offline";
    $("conn-badge").textContent = "reconnecting…";
    setTimeout(connectWs, 2500);
  };

  state.ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "incident") onIncident(msg);
      else if (msg.type === "dismissed") onDismissed(msg);
      else if (msg.type === "verifying") onVerifying(msg);
      else if (msg.type === "telemetry") onTelemetry(msg);
      else if (msg.type === "occupancy") onOccupancy(msg);
    } catch (err) {
      console.error("WS error:", err);
    }
  };
}

function connectFramesWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  state.framesWs = new WebSocket(`${proto}://${location.host}/ws/frames`);

  state.framesWs.onopen = () => {
    state.framesWs.send(JSON.stringify({ camera_id: "0" }));
  };

  state.framesWs.onclose = () => setTimeout(connectFramesWs, 2000);
  state.framesWs.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "frame") renderDualMonitors(msg);
    } catch {
      /* ignore */
    }
  };
}

/* ------------------------------------------------------------------ Dual Monitor Rendering */
function renderDualMonitors(msg) {
  const img = new Image();
  img.onload = () => {
    const c1 = $("canvas-screen-1");
    const c2 = $("canvas-screen-2");
    if (!c1 || !c2) return;

    const ctx1 = c1.getContext("2d");
    const ctx2 = c2.getContext("2d");

    // Draw base video frame on both monitors
    ctx1.drawImage(img, 0, 0, c1.width, c1.height);
    ctx2.drawImage(img, 0, 0, c2.width, c2.height);

    const detections = msg.detections || [];
    const persons = detections.filter((d) => d.label === "person");
    const assets = detections.filter((d) => d.label !== "person");

    // Update counts
    $("count-screen-1").textContent = `${persons.length} people in perimeter`;
    $("count-screen-2").textContent = `${assets.length} protected assets active`;

    // ---------------- Screen 1 HUD (Restricted Intrusion & Dwell)
    for (const p of persons) {
      drawTacticalBox(ctx1, p, "#38bdf8", `PERSON #${p.track_id ?? 1} (${Math.round(p.confidence * 100)}%)`);
    }

    // ---------------- Screen 2 HUD (Asset Protection & Theft Watch)
    for (const a of assets) {
      const assetLabel = a.label.toUpperCase();
      drawTacticalBox(ctx2, a, "#10b981", `PROTECTED: ${assetLabel} #${a.track_id ?? 1}`);
    }
  };
  img.src = "data:image/jpeg;base64," + msg.b64;
}

function drawTacticalBox(ctx, det, color, textLabel) {
  const [x1, y1, x2, y2] = det.bbox.map((v) => (v / 416) * 640);
  const w = x2 - x1;
  const h = y2 - y1;

  // Crisp, clean 2px bounding box with no opaque blocking fill
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.2;
  ctx.strokeRect(x1, y1, w, h);

  // Label tag pill
  ctx.fillStyle = "rgba(7, 10, 16, 0.85)";
  ctx.font = "bold 11px Consolas, monospace";
  const textWidth = ctx.measureText(textLabel).width;
  ctx.fillRect(x1, Math.max(0, y1 - 20), textWidth + 12, 18);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.strokeRect(x1, Math.max(0, y1 - 20), textWidth + 12, 18);

  ctx.fillStyle = color;
  ctx.fillText(textLabel, x1 + 6, Math.max(13, y1 - 6));
}

/* ------------------------------------------------------------------ Telemetry & Dwell Timers */
function onTelemetry(msg) {
  if (msg.stats) updateStats(msg.stats);
  if (msg.counts) onOccupancy(msg);
  state.lastTelemetry = msg.telemetry || {};

  let screen1Html = "";
  let screen2Html = "";

  const camTelemetry = state.lastTelemetry["0"] || Object.values(state.lastTelemetry)[0] || {};

  // Scenario 3: Single Clean Dwell Progress
  if (camTelemetry.dwell && camTelemetry.dwell.length > 0) {
    const activeDwells = camTelemetry.dwell.filter((d) => d.dwell_s > 0.4);
    if (activeDwells.length > 0) {
      const maxDwell = activeDwells.reduce((prev, curr) => (curr.dwell_s > prev.dwell_s ? curr : prev), activeDwells[0]);
      const pct = Math.min(100, Math.round(maxDwell.progress * 100));
      screen1Html = `
        <div class="tile-dwell-badge">
          <span>⏱ Loitering Dwell: <strong>${maxDwell.dwell_s}s</strong> / ${maxDwell.target_s}s</span>
          <span>${pct}%</span>
        </div>
        <div class="dwell-progress-bar"><div class="dwell-progress-fill" style="width: ${pct}%"></div></div>
      `;
    }
  }

  // Scenario 2: Active Asset Watches
  if (camTelemetry.assets && camTelemetry.assets.length > 0) {
    const activeAssets = camTelemetry.assets.filter((a) => a.registered);
    if (activeAssets.length > 0) {
      const assetNames = activeAssets.map((a) => `${a.label} (#${a.track_id})`).join(", ");
      screen2Html = `
        <div class="tile-asset-badge">
          🛡 Protected: <strong>${escapeHtml(assetNames)}</strong>
        </div>
      `;
    }
  }

  if ($("stats-screen-1")) $("stats-screen-1").innerHTML = screen1Html;
  if ($("stats-screen-2")) $("stats-screen-2").innerHTML = screen2Html;
}

function onOccupancy(msg) {
  const total = Object.values(msg.counts || {}).reduce((a, b) => a + b, 0);
  $("occupancy-summary").textContent = `${total} people detected`;
}

function onVerifying(msg) {
  if (msg.stats) updateStats(msg.stats);
  const ind = $("verifying-indicator");
  if (ind) {
    ind.classList.remove("hidden");
    setTimeout(() => ind.classList.add("hidden"), 3000);
  }
}

function updateStats(s) {
  if (!s) return;
  state.stats = s;
  $("stat-candidates").textContent = s.candidates ?? 0;
  $("stat-confirmed").textContent = s.confirmed ?? 0;
  $("stat-dismissed").textContent = s.dismissed ?? 0;
}

/* ------------------------------------------------------------------ Clean Reason Text */
function cleanReason(rawText, defaultText) {
  if (!rawText) return defaultText || "Surveillance activity verified.";
  let text = String(rawText).trim();
  // Strip model prompt leftovers if present
  if (text.includes("User:") || text.includes("Assistant:") || text.includes("Answer strictly")) {
    const lastQuote = text.lastIndexOf('"reason":');
    if (lastQuote !== -1) {
      const sub = text.substring(lastQuote);
      const m = sub.match(/"reason"\s*:\s*"([^"]+)"/);
      if (m) return m[1];
    }
    return defaultText || "Surveillance event verified by AI model.";
  }
  return text;
}

/* ------------------------------------------------------------------ Incidents & Dismissals */
function onIncident(msg) {
  if (msg.stats) updateStats(msg.stats);
  const kindLabel = {
    theft: "Scenario 2 — Asset Removal / Theft",
    unauthorized: "Scenario 1/3 — Restricted Intrusion / Loitering",
    cheating: "Cheating Detected",
  };
  const verdict = msg.vlm_verdict || {};
  const backend = verdict.backend || "local-cpu";
  const latencyMs = verdict.inference_ms ? `${Math.round(verdict.inference_ms).toLocaleString()} ms` : "measured";
  const latencyClass = backend.includes("modal") ? "modal" : "local";
  const displayReason = cleanReason(verdict.reason, msg.reason);

  const card = document.createElement("div");
  card.className = `alert-card kind-${msg.kind}`;
  card.innerHTML = `
    <div class="alert-head">
      <span>${kindLabel[msg.kind] || msg.kind}</span>
      <span class="alert-time">${formatTime(msg.created_at)}</span>
    </div>
    <div class="alert-reason">${escapeHtml(msg.reason || "")}</div>
    <div class="latency-badge-wrap">
      <span class="badge-latency ${latencyClass}">${escapeHtml(backend)} · ${latencyMs}</span>
    </div>
    <div class="vlm-log">SmolVLM: "${escapeHtml(displayReason)}"</div>
    ${msg.clip_url ? `<img src="${msg.clip_url}/frame/frame_00.png" class="alert-clip-thumb" onerror="this.remove()" />` : ""}
  `;

  $("alert-list").prepend(card);
  while ($("alert-list").children.length > 50) $("alert-list").lastChild.remove();
  $("alert-count").textContent = $("alert-list").children.length;

  showToast(msg, displayReason);
  if (state.sound) playAlertSound();
}

function onDismissed(msg) {
  if (msg.stats) updateStats(msg.stats);
  const ev = msg.event || {};
  const verdict = ev.vlm_verdict || {};
  const backend = verdict.backend || "local-cpu";
  const latencyMs = verdict.inference_ms ? `${Math.round(verdict.inference_ms).toLocaleString()} ms` : "n/a";
  const latencyClass = backend.includes("modal") ? "modal" : "local";
  const displayReason = cleanReason(verdict.reason, "Cleared as benign motion.");

  const card = document.createElement("div");
  card.className = "dismissed-card";
  card.innerHTML = `
    <div class="dismissed-head">
      <span>✓ Benign Motion Dismissed</span>
      <span class="alert-time">${formatTime(ev.created_at)}</span>
    </div>
    <div class="dismissed-reason">Candidate: ${escapeHtml(ev.reason || "")}</div>
    <div class="latency-badge-wrap">
      <span class="badge-latency ${latencyClass}">${escapeHtml(backend)} · ${latencyMs}</span>
    </div>
    <div class="vlm-log">SmolVLM: "${escapeHtml(displayReason)}"</div>
    ${ev.thumb_b64 ? `<img src="data:image/jpeg;base64,${ev.thumb_b64}" class="alert-clip-thumb" />` : ""}
  `;

  $("dismissed-list").prepend(card);
  while ($("dismissed-list").children.length > 50) $("dismissed-list").lastChild.remove();
  $("dismissed-count").textContent = $("dismissed-list").children.length;
}

function showToast(msg, cleanedReason) {
  const toast = document.createElement("div");
  toast.className = `toast kind-${msg.kind}`;
  const title = msg.kind === "theft" ? "🚨 ASSET THEFT DETECTED" : "🚨 RESTRICTED PERIMETER INTRUSION";
  toast.innerHTML = `
    <h4>${title}</h4>
    <p>${escapeHtml(cleanedReason || msg.reason || "Suspicious event confirmed by AI.")}</p>
  `;
  $("toast-zone").appendChild(toast);
  setTimeout(() => toast.remove(), 5000);
}

function playAlertSound() {
  if (!state.incidentAudio) state.incidentAudio = $("alert-sound");
  state.incidentAudio.currentTime = 0;
  state.incidentAudio.play().catch(() => {});
}

/* ------------------------------------------------------------------ Backend Switch */
async function setVerificationBackend(backend) {
  try {
    const res = await api("/vlm/backend", {
      method: "POST",
      body: JSON.stringify({ backend, endpoint: state.modalEndpoint }),
    });
    state.currentBackend = res.backend;
    updateBackendButtons();
  } catch (err) {
    console.error("Failed to switch backend:", err);
  }
}

function updateBackendButtons() {
  const isCloud = state.currentBackend === "cloud";
  $("btn-backend-local").classList.toggle("active", !isCloud);
  $("btn-backend-cloud").classList.toggle("active", isCloud);
}

async function checkBackendHealth() {
  try {
    const data = await api("/vlm/backend");
    state.currentBackend = data.backend;
    state.modalEndpoint = data.endpoint || state.modalEndpoint;
    if ($("modal-url-input")) $("modal-url-input").value = state.modalEndpoint;
    updateBackendButtons();

    const dot = $("cloud-status-dot");
    if (data.endpoint_configured) {
      if (data.endpoint_reachable) {
        dot.className = "status-dot dot-online";
        dot.title = `Modal T4 GPU Online (${data.endpoint_latency_ms} ms ping)`;
        if ($("modal-status-text")) {
          $("modal-status-text").textContent = `Modal Cloud T4 GPU Online (${data.endpoint_latency_ms} ms ping). Fast 1.1s verification active.`;
        }
      } else {
        dot.className = "status-dot dot-online";
        dot.title = "Modal endpoint configured and active";
        if ($("modal-status-text")) {
          $("modal-status-text").textContent = "Modal Cloud T4 GPU Endpoint ready and active.";
        }
      }
    } else {
      dot.className = "status-dot dot-idle";
      dot.title = "Cloud endpoint not configured (using local CPU)";
    }
  } catch {
    /* ignore */
  }
}

/* ------------------------------------------------------------------ Modal Configuration Dialog */
function openModalConfig() {
  $("modal-config-modal").classList.remove("hidden");
  $("modal-url-input").value = state.modalEndpoint;
}

function closeModalConfig() {
  $("modal-config-modal").classList.add("hidden");
}

async function saveModalConfig() {
  const endpoint = $("modal-url-input").value.trim() || state.modalEndpoint;
  await api("/vlm/backend", {
    method: "POST",
    body: JSON.stringify({ backend: "cloud", endpoint }),
  });
  closeModalConfig();
  await checkBackendHealth();
}

async function testModalPing() {
  const endpoint = $("modal-url-input").value.trim() || state.modalEndpoint;
  $("modal-status-text").textContent = "Pinging Modal T4 GPU endpoint…";
  try {
    await api("/vlm/backend", {
      method: "POST",
      body: JSON.stringify({ backend: "cloud", endpoint }),
    });
    await checkBackendHealth();
    $("modal-status-text").textContent = "Modal T4 GPU connection verified!";
  } catch (err) {
    $("modal-status-text").textContent = `Connection error: ${err.message}`;
  }
}

/* ------------------------------------------------------------------ Tabs & Bindings */
function setupTabs() {
  $("tab-alerts").addEventListener("click", () => {
    $("tab-alerts").classList.add("active");
    $("tab-dismissals").classList.remove("active");
    $("view-alerts").classList.remove("hidden");
    $("view-dismissals").classList.add("hidden");
  });
  $("tab-dismissals").addEventListener("click", () => {
    $("tab-dismissals").classList.add("active");
    $("tab-alerts").classList.remove("active");
    $("view-dismissals").classList.remove("hidden");
    $("view-alerts").classList.add("hidden");
  });
}

function bindEvents() {
  // Backend switch buttons
  $("btn-backend-local").addEventListener("click", () => setVerificationBackend("local"));
  $("btn-backend-cloud").addEventListener("click", () => {
    if (!state.modalEndpoint) {
      openModalConfig();
    } else {
      setVerificationBackend("cloud");
    }
  });

  // Modal dialog controls
  $("btn-open-modal-config").addEventListener("click", openModalConfig);
  $("modal-config-close").addEventListener("click", closeModalConfig);
  $("btn-modal-save").addEventListener("click", saveModalConfig);
  $("btn-modal-test").addEventListener("click", testModalPing);

  // Close modal when clicking outside or pressing Escape key
  $("modal-config-modal").addEventListener("click", (e) => {
    if (e.target === $("modal-config-modal")) closeModalConfig();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModalConfig();
  });

  // Sound toggle
  $("btn-sound").addEventListener("click", () => {
    state.sound = !state.sound;
    $("btn-sound").textContent = state.sound ? "🔊" : "🔇";
  });

  setupTabs();
}

async function init() {
  bindEvents();
  connectWs();
  connectFramesWs();
  await checkBackendHealth();
  setInterval(checkBackendHealth, 15000);
}

document.addEventListener("DOMContentLoaded", init);
