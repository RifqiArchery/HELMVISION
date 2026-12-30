import { $, api, bus, settings, STATUS } from "./common.js";
import { VideoPanel } from "./video.js";

const cards = new Map();
const el = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};

function addCard(cam) {
  const state = el("span", { className: "state", textContent: STATUS.stopped });
  const toggle = el("button", { className: "btn btn-sm btn-outline-secondary", textContent: "Nyalakan" });
  const remove = el("button", { className: "btn btn-sm btn-outline-danger", textContent: "Hapus" });
  const stats = el("div", { className: "stats" }), error = el("div", { className: "text-danger" });
  const title = el("h2", { textContent: cam.location ? `${cam.name}, ${cam.location}` : cam.name, title: cam.source });
  const root = el("section", { className: "panel camera" },
    el("div", { className: "panel-head" }, el("div", {}, title, state), el("div", { className: "actions" }, toggle, remove)));
  const panel = new VideoPanel(root);
  root.append(stats, error);
  $("cameras").append(root);
  panel.watch(cam.id);
  const card = { status: "stopped", busy: false };

  const act = async (fn) => {
    card.busy = toggle.disabled = remove.disabled = true;
    error.textContent = "";
    try { await fn(); } catch (e) { error.textContent = e.message; }
    card.busy = toggle.disabled = remove.disabled = false;
  };
  toggle.onclick = () => act(() => api(`cameras/${cam.id}/${card.status === "stopped" ? "start" : "stop"}`, "POST"));
  let armed;
  remove.onclick = () => {
    if (!armed) {
      remove.textContent = "Yakin hapus?";
      armed = setTimeout(() => { armed = null; remove.textContent = "Hapus"; }, 4000);
      return;
    }
    act(() => api(`cameras/${cam.id}`, "DELETE").then(loadCameras));
  };
  card.update = (s) => {
    card.status = s.status;
    panel.update(s);
    state.textContent = STATUS[s.status];
    state.className = `state ${s.status}`;
    if (!card.busy) toggle.textContent = s.status === "stopped" ? "Nyalakan" : "Matikan";
    const items = [["Kamera", `${s.camera_fps} FPS`], ["Deteksi", `${s.detection_fps} FPS`], ["Jeda", `${s.delay_ms} ms`],
      ["Motor", s.motorcycle], ["Pakai helm", s.helmet], ["Tanpa helm", s.no_helmet], ["Terputus", `${s.reconnects} kali`]];
    stats.replaceChildren(...items.map(([k, v]) => el("span", {}, `${k} `, el("b", { textContent: v }))));
  };
  card.destroy = () => { panel.destroy(); root.remove(); };
  return card;
}

async function loadCameras() {
  const list = await api("cameras");
  for (const [id, card] of cards) if (!list.some((c) => c.id === id)) { card.destroy(); cards.delete(id); }
  for (const cam of list) if (!cards.has(cam.id)) cards.set(cam.id, addCard(cam));
  $("no-camera").hidden = list.length > 0;
}

bus.addEventListener("connected", () => loadCameras().catch(console.error));
bus.addEventListener("status", (e) => e.detail.forEach((s) => cards.get(s.id)?.update(s)));

const slider = $("confidence"), showValue = () => { $("confidence-value").textContent = `${slider.value}%`; };
settings.then((s) => { slider.value = s.confidence * 100; showValue(); });
slider.oninput = showValue;
slider.onchange = () => api("settings", "PATCH", { confidence: slider.value / 100 })
  .catch((e) => { $("confidence-value").textContent = `gagal disimpan: ${e.message}`; });

const form = $("add");
$("add-toggle").onclick = () => {
  form.hidden = !form.hidden;
  $("add-toggle").setAttribute("aria-expanded", !form.hidden);
};
const samples = { usb: "0", rtsp: "rtsp://user:password@192.168.1.10/stream1", ip: "http://192.168.1.10:8080/video", file: "C:\\video\\jalan.mp4" };
form.type.onchange = () => { form.source.value = form.type.value === "usb" ? "0" : ""; form.source.placeholder = samples[form.type.value]; };
form.onsubmit = async (e) => {
  e.preventDefault();
  const button = form.querySelector("button");
  $("add-error").textContent = "";
  button.disabled = true;
  try {
    const cam = await api("cameras", "POST", Object.fromEntries(new FormData(form)));
    form.reset();
    $("add-toggle").click();
    await loadCameras();
    await api(`cameras/${cam.id}/start`, "POST");
  } catch (err) {
    $("add-error").textContent = err.message;
    form.hidden = false;
  }
  button.disabled = false;
};
