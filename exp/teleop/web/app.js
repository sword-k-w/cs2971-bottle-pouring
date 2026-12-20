"use strict";

const byId = (id) => document.getElementById(id);
const client = sessionStorage.getItem("x1-console-tab") || crypto.randomUUID();
sessionStorage.setItem("x1-console-tab", client);
const token = document.querySelector("meta[name=console-token]").content;
const validKeys = new Set(["w", "a", "s", "d", "q", "e", "j", "k", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
const held = new Set();
let deadman = false, enabled = false, enabling = false, state = {};
let leaseRequest = false, leaseDirty = false, leaseTimer = 0;
let localMessage = "";
let recordingError = "", recordingRequest = false;
const selected = () => document.querySelector("input[name=arm]:checked").value;
const speed = () => Number(byId("speed").value);

async function post(kind, payload = {}, keepalive = false) {
  const res = await fetch("/api/control", {
    method: "POST", keepalive,
    headers: { "Content-Type": "application/json", "X-Console-Token": token },
    body: JSON.stringify({ client, kind, ...payload }),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(detail.error || "控制台连接失败");
  }
}

function render() {
  const connected = Object.hasOwn(state, "armed");
  const reading = state[selected()];
  const armed = enabled && state.armed;
  byId("demo").hidden = !state.demo;
  byId("status").textContent = armed ? "控制已启用" : connected ? "只读" : "连接中断";
  byId("status").dataset.active = String(Boolean(armed));
  byId("message").textContent = localMessage || state.message || "等待本地控制台";
  byId("enable").disabled = !connected || !state.motion_available || enabled || enabling || !byId("confirmed").checked;
  byId("execute").disabled = !armed || state.busy || !reading;
  byId("load").disabled = !reading;
  byId("frame").textContent = reading?.frame || "等待位姿";
  byId("pose").textContent = reading ? reading.xyz.map((v) => v.toFixed(4)).join(", ") : "—";
  byId("grip").textContent = reading ? `${reading.grip.toFixed(3)} rad` : "—";
  byId("deadman").dataset.active = String(deadman && armed && !state.busy);
  renderRecording();
}

function renderRecording() {
  const current = state.recording;
  const last = state.last_recording;
  const pending = last && !last.finished;
  const isMine = current && state.record_owner;
  byId("recording-status").textContent = current ? "录制中" : pending ? "保存中" : "";
  byId("instruction").disabled = Boolean(current || recordingRequest);
  byId("record-start").hidden = Boolean(current);
  byId("record-start").disabled = !Object.hasOwn(state, "armed") || Boolean(recordingRequest || pending);
  for (const id of ["record-success", "record-failure"]) {
    byId(id).hidden = !isMine;
    byId(id).disabled = recordingRequest;
  }
  const record = current || last;
  const labels = { success: "成功", failure: "失败", aborted: "中断" };
  byId("recording-message").textContent = recordingError || (!record ? "" :
    record.error ? `保存异常：${record.error}` :
    current ? (isMine ? `已录制到 ${record.directory}` : "另一个页面正在录制") :
    pending ? "正在写入剩余帧…" :
    `已保存（${labels[record.result]}）${record.dropped ? `，漏存 ${record.dropped} 帧` : ""}：${record.directory}`);
}

async function record(kind, payload) {
  recordingRequest = true;
  recordingError = "";
  renderRecording();
  try {
    await post(kind, payload);
  } catch (error) {
    recordingError = error.message;
  } finally {
    recordingRequest = false;
    renderRecording();
  }
}

async function refresh() {
  try {
    const response = await fetch("/api/state", { headers: { "X-Console-Client": client } });
    if (!response.ok) throw new Error();
    state = await response.json();
    if (enabled && !state.armed && !state.busy && !enabling) {
      enabled = deadman = false;
      held.clear();
    }
  } catch {
    state = {};
    enabled = deadman = false;
    held.clear();
  }
  render();
  setTimeout(refresh, 250);
}

async function lease() {
  if (!enabled && !enabling) return;
  if (leaseRequest) {
    leaseDirty = true;
    return;
  }
  leaseRequest = true;
  clearTimeout(leaseTimer);
  try {
    await post("lease", { side: selected(), speed: Number.isFinite(speed()) && speed() >= 5 && speed() <= 35 ? speed() : 15,
                          keys: deadman && !state.busy && document.hasFocus() && !document.hidden ? [...held] : [] });
  } catch (e) {
    if (enabled && !enabling) {
      enabled = deadman = false;
      held.clear();
      localMessage = state.message || e.message;
    }
  } finally {
    leaseRequest = false;
    const delay = leaseDirty ? 0 : 160;
    leaseDirty = false;
    if (enabled || enabling) leaseTimer = setTimeout(lease, delay);
  }
}

function releaseKeys() {
  held.clear();
  deadman = false;
  lease();
  render();
}

function stop() {
  const notify = enabled || enabling;
  enabled = enabling = deadman = false;
  clearTimeout(leaseTimer);
  held.clear();
  if (notify) {
    post("stop", {}, true).catch(() => {});
    byId("confirmed").checked = false;
    localMessage = "已请求停止下发。已接受的单步动作可能走完";
  }
  render();
}

byId("enable").onclick = async () => {
  localMessage = "";
  enabling = true;
  render();
  try {
    await post("enable", { confirmed: byId("confirmed").checked });
    if (!enabling || document.hidden || !document.hasFocus()) {
      await post("stop", {}, true);
      return;
    }
    enabled = true;
    byId("keyboard").focus({ preventScroll: true });
    await lease();
  } catch (e) {
    localMessage = e.message;
  } finally {
    enabling = false;
    render();
  }
};
byId("stop").onclick = stop;
byId("record-form").onsubmit = (event) => {
  event.preventDefault();
  record("record_start", { instruction: byId("instruction").value });
};
byId("record-success").onclick = () => record("record_end", { result: "success" });
byId("record-failure").onclick = () => record("record_end", { result: "failure" });
byId("confirmed").onchange = render;
document.querySelectorAll("input[name=arm]").forEach((radio) => radio.onchange = () => {
  releaseKeys();
  for (const axis of ["x", "y", "z"]) byId(axis).value = "";
});
byId("load").onclick = () => {
  const position = state[selected()]?.xyz;
  if (position) ["x", "y", "z"].forEach((axis, i) => { byId(axis).value = position[i].toFixed(4); });
};
byId("move").onsubmit = async (event) => {
  event.preventDefault();
  localMessage = "";
  byId("execute").disabled = true;
  releaseKeys();
  try {
    const xyz = ["x", "y", "z"].map((axis) => byId(axis).valueAsNumber);
    if (!xyz.every(Number.isFinite)) throw new Error("请填写三个坐标");
    await post("move", { side: selected(), speed: speed(), xyz });
  } catch (e) {
    localMessage = e.message;
    render();
  }
};

window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    stop();
    return;
  }
  if (!enabled || event.metaKey || event.ctrlKey || event.altKey ||
      event.target.closest?.("input,textarea,select,button,[contenteditable=true]")) return;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (key === " ") {
    event.preventDefault();
    deadman = true;
    render();
  } else if (validKeys.has(key)) {
    event.preventDefault();
    held.add(key);
  } else return;
  lease();
});
window.addEventListener("keyup", (event) => {
  if (event.key === " ") releaseKeys();
  if (held.delete(event.key.length === 1 ? event.key.toLowerCase() : event.key)) lease();
});
document.addEventListener("focusin", (event) => {
  if (event.target.closest?.("input,textarea,select,[contenteditable=true]")) releaseKeys();
});
window.addEventListener("blur", stop);
window.addEventListener("pagehide", stop);
document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });

for (const tile of document.querySelectorAll("[data-camera]")) {
  const img = tile.querySelector("img");
  const status = tile.querySelector(".feed-state");
  const load = () => { img.src = `/api/camera/${tile.dataset.camera}?t=${Date.now()}`; };
  img.onload = () => {
    tile.dataset.live = "true";
    status.textContent = "实时";
    setTimeout(load, 150);
  };
  img.onerror = () => {
    tile.dataset.live = "false";
    status.textContent = "等待画面";
    setTimeout(load, 600);
  };
  load();
}
refresh();
