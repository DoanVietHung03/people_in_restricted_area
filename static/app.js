const state = {
  activeTab: "zone",
  points: [],
  image: null,
  canvasSize: { width: 0, height: 0 },
  referenceFrame: window.APP_CONFIG?.defaultReferenceFrame || 0,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const canvas = $("#zoneCanvas");
const ctx = canvas.getContext("2d");
const streamImage = $("#streamImage");
let referenceFrameTimer = null;

function setStatus(status) {
  const pill = $("#statusPill");
  const fps = $("#fpsBadge");
  const source = $("#sourceBadge");
  const running = status.running;
  const hasError = Boolean(status.last_error);

  pill.className = `status-pill ${hasError ? "error" : running ? "running" : "idle"}`;
  pill.textContent = hasError ? "Error" : running ? "Running" : "Idle";
  fps.textContent = `${status.fps || 0} FPS`;
  source.textContent =
    status.last_error || status.active_source || status.rtsp_url || window.APP_CONFIG.rtspUrl;
  source.title = source.textContent;
  updatePipelineStatus(status.pipeline || {});
}

async function fetchStatus() {
  const response = await fetch("/api/status");
  const status = await response.json();
  setStatus(status);
  return status;
}

function activateTab(name) {
  state.activeTab = name;
  $$(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  $$(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === name));
  if (name === "crops") {
    loadCrops();
  }
  if (name === "history") {
    loadHistory();
  }
  if (name === "zone") {
    drawZoneCanvas();
  }
}

function setMetric(name, value) {
  const node = document.querySelector(`[data-status="${name}"]`);
  if (node) {
    node.textContent = String(value);
  }
}

function updatePipelineStatus(pipeline) {
  setMetric("frames_captured", pipeline.frames_captured || 0);
  setMetric("frames_processed", pipeline.frames_processed || 0);
  setMetric("frames_dropped", pipeline.frames_dropped || 0);
  setMetric("queue_size", `${pipeline.queue_size || 0}/${pipeline.queue_max_size || 0}`);
  setMetric("reconnects", pipeline.reconnects || 0);
  setMetric(
    "warmup",
    pipeline.warming_up ? "warming" : pipeline.warmup_complete ? "ready" : "idle",
  );
}

function canvasPointFromEvent(event) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: Math.round((event.clientX - rect.left) * scaleX),
    y: Math.round((event.clientY - rect.top) * scaleY),
  };
}

function drawZoneCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (state.image) {
    ctx.drawImage(state.image, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = "#111316";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  if (state.points.length === 0) {
    return;
  }

  ctx.lineWidth = 3;
  ctx.strokeStyle = "#2f6bff";
  ctx.fillStyle = "rgba(47, 107, 255, 0.2)";
  ctx.beginPath();
  state.points.forEach((point, index) => {
    if (index === 0) {
      ctx.moveTo(point.x, point.y);
    } else {
      ctx.lineTo(point.x, point.y);
    }
  });
  if (state.points.length >= 3) {
    ctx.closePath();
    ctx.fill();
  }
  ctx.stroke();

  state.points.forEach((point, index) => {
    ctx.beginPath();
    ctx.arc(point.x, point.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = index === 0 ? "#1d9a63" : "#ffffff";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#2f6bff";
    ctx.stroke();
  });
}

async function loadZone() {
  const response = await fetch("/api/zone");
  const zone = await response.json();
  state.points = zone.points || [];
  drawZoneCanvas();
}

function updateFrameLabel() {
  const seek = $("#frameSeek");
  const label = $("#frameLabel");
  state.referenceFrame = Number(seek.value || 0);
  const fps = Number(window.APP_CONFIG.testVideoFps || 0);
  const seconds = fps > 0 ? ` - ${(state.referenceFrame / fps).toFixed(1)}s` : "";
  label.textContent = `frame ${state.referenceFrame}${seconds}`;
}

function syncSeekAvailability() {
  const source = $("#referenceSource").value;
  const enabled = source === "file" || source === "auto";
  $("#frameSeek").disabled = !enabled;
  $("#frameSeekField").classList.toggle("disabled", !enabled);
}

function scheduleReferenceFrameLoad() {
  updateFrameLabel();
  clearTimeout(referenceFrameTimer);
  referenceFrameTimer = setTimeout(loadReferenceFrame, 180);
}

async function loadReferenceFrame() {
  const source = $("#referenceSource").value;
  const image = new Image();
  image.onload = () => {
    state.image = image;
    canvas.width = image.naturalWidth || window.APP_CONFIG.processWidth;
    canvas.height = image.naturalHeight || Math.round(canvas.width * 0.5625);
    state.canvasSize = { width: canvas.width, height: canvas.height };
    canvas.style.setProperty("--frame-ratio", String(canvas.width / canvas.height));
    canvas.style.setProperty("--frame-aspect", `${canvas.width} / ${canvas.height}`);
    drawZoneCanvas();
  };
  image.onerror = () => {
    state.image = null;
    drawZoneCanvas();
  };

  const params = new URLSearchParams({
    source,
    t: String(Date.now()),
  });
  if (source === "file" || source === "auto") {
    params.set("frame", String(state.referenceFrame));
  }
  image.src = `/reference_frame?${params.toString()}`;
}

async function saveZone() {
  const response = await fetch("/api/zone", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      points: state.points,
      frame_size: state.canvasSize,
    }),
  });
  if (!response.ok) {
    const payload = await response.json();
    alert(payload.error || "Cannot save zone");
    return;
  }
  await loadZone();
}

async function clearZone() {
  state.points = [];
  drawZoneCanvas();
  await saveZone();
}

async function startStream() {
  const sourceMode = $("#sourceMode").value;
  await fetch("/api/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source_mode: sourceMode }),
  });
  streamImage.src = `/video_feed?t=${Date.now()}`;
  activateTab("live");
  await fetchStatus();
}

async function stopStream() {
  await fetch("/api/stop", { method: "POST" });
  streamImage.removeAttribute("src");
  await fetchStatus();
}

function formatTime(value) {
  if (!value) {
    return "";
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

async function loadCrops() {
  const response = await fetch(`/api/crops?t=${Date.now()}`);
  const payload = await response.json();
  const events = payload.events || [];
  const grid = $("#cropGrid");
  const template = $("#cropCardTemplate");
  grid.innerHTML = "";
  $("#cropCount").textContent = `${events.length} events`;

  events.forEach((event) => {
    const node = template.content.cloneNode(true);
    const img = node.querySelector("img");
    const title = node.querySelector("strong");
    const meta = node.querySelector("span");
    img.src = `${event.image_url}?t=${Date.now()}`;
    title.textContent = `ID ${event.tracker_id} - ${Math.round(event.confidence * 100)}%`;
    meta.textContent = `${formatTime(event.timestamp)} - ${event.source}`;
    grid.appendChild(node);
  });
}

async function loadHistory() {
  const response = await fetch(`/api/history?t=${Date.now()}`);
  const payload = await response.json();
  const events = payload.events || [];
  const rows = $("#historyRows");
  rows.innerHTML = "";
  $("#historyCount").textContent = `${events.length} rows`;

  events.forEach((event) => {
    const row = document.createElement("tr");
    const values = [
      formatTime(event.timestamp),
      `#${event.tracker_id ?? ""}`,
      `${Math.round((event.confidence || 0) * 100)}%`,
      event.source || "",
      (event.bbox || []).join(", "),
    ];
    values.forEach((value, index) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (index === 1 || index === 4) {
        cell.className = "mono";
      }
      row.appendChild(cell);
    });
    const imageCell = document.createElement("td");
    const image = document.createElement("img");
    image.src = `${event.image_url}?t=${Date.now()}`;
    image.alt = "Event crop";
    imageCell.appendChild(image);
    row.appendChild(imageCell);
    rows.appendChild(row);
  });
}

$$(".tab").forEach((tab) => {
  tab.addEventListener("click", () => activateTab(tab.dataset.tab));
});

canvas.addEventListener("click", (event) => {
  state.points.push(canvasPointFromEvent(event));
  drawZoneCanvas();
});

$("#refreshFrameBtn").addEventListener("click", loadReferenceFrame);
$("#undoPointBtn").addEventListener("click", () => {
  state.points.pop();
  drawZoneCanvas();
});
$("#clearZoneBtn").addEventListener("click", clearZone);
$("#saveZoneBtn").addEventListener("click", saveZone);
$("#startBtn").addEventListener("click", startStream);
$("#stopBtn").addEventListener("click", stopStream);
$("#refreshCropsBtn").addEventListener("click", loadCrops);
$("#refreshHistoryBtn").addEventListener("click", loadHistory);
$("#referenceSource").addEventListener("change", () => {
  syncSeekAvailability();
  loadReferenceFrame();
});
$("#frameSeek").addEventListener("input", scheduleReferenceFrameLoad);

setInterval(fetchStatus, 2000);
setInterval(() => {
  if (state.activeTab === "crops") {
    loadCrops();
  }
  if (state.activeTab === "history") {
    loadHistory();
  }
}, 3500);

$("#frameSeek").value = String(state.referenceFrame);
updateFrameLabel();
syncSeekAvailability();
loadReferenceFrame();
loadZone();
fetchStatus();
