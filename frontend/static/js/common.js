export const $ = (id) => document.getElementById(id);
export const bus = new EventTarget();
export const STATUS = { stopped: "Mati", connecting: "Menyambung", online: "Tersambung", reconnecting: "Menyambung ulang" };
export const percent = (x) => `${Math.round(x * 100)}%`;

export async function api(path, method = "GET", body) {
  const res = await fetch(`/api/${path}`, {
    method, headers: body ? { "Content-Type": "application/json" } : {}, body: body && JSON.stringify(body),
  });
  if (!res.ok) {
    const { detail } = await res.json().catch(() => ({}));
    const text = Array.isArray(detail) ? detail.map((d) => d.msg.replace("Value error, ", "")).join(", ") : detail;
    throw new Error(text || `Server menjawab ${res.status}`);
  }
  return res.status === 204 ? null : res.json();
}

const photoUrl = (v, kind = "annotated") => `/api/violations/${v.id}/image/${kind}`;

function openPhoto(v) {
  const box = $("photo");
  box.querySelector("img").src = photoUrl(v);
  box.querySelector("p").textContent = `${v.code}, ${v.camera}, ${v.detected_at}, keyakinan ${percent(v.confidence)}`;
  box.showModal();
}

export function renderViolations(list, items) {
  list.replaceChildren(...items.map((v) => {
    const li = document.createElement("li"), button = document.createElement("button"), text = document.createElement("div");
    const img = Object.assign(new Image(), { src: photoUrl(v, "crop"), alt: "", loading: "lazy" });
    text.append(v.code, ...[`${v.camera}, ${percent(v.confidence)}`, v.detected_at].map((t) =>
      Object.assign(document.createElement("span"), { textContent: t })));
    button.append(img, text);
    button.onclick = () => openPhoto(v);
    li.append(button);
    return li;
  }));
  if (!items.length) list.append(Object.assign(document.createElement("li"), { className: "none", textContent: "Belum ada pelanggaran." }));
}

export let recent = [];
let soundOn = false, audio, alarmTimer;
const seen = () => Number(localStorage.getItem("seen") || 0);

function markSeen() {
  if (recent.length) localStorage.setItem("seen", recent[0].id);
  renderNotices();
}

function renderNotices() {
  const n = recent.filter((v) => v.id > seen()).length;
  $("unread").hidden = !n;
  $("unread").textContent = n >= 50 ? "50+" : n;
  renderViolations($("notice-list"), recent);
  bus.dispatchEvent(new CustomEvent("recent", { detail: recent }));
}

async function loadRecent() {
  recent = await api("violations/recent?limit=50");
  // database baru: nomor mulai dari awal lagi
  if (seen() > (recent[0]?.id ?? 0)) localStorage.setItem("seen", recent[0]?.id ?? 0);
  renderNotices();
}

function beep() {
  if (!soundOn || !audio || audio.state !== "running") return;
  [0, 0.25, 0.5].forEach((at) => {
    const osc = audio.createOscillator(), gain = audio.createGain(), t = audio.currentTime + at;
    osc.type = "square";
    osc.frequency.value = 880;
    gain.gain.setValueAtTime(0.12, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
    osc.connect(gain).connect(audio.destination);
    osc.start(t);
    osc.stop(t + 0.2);
  });
}

function showAlarm(v) {
  $("alarm-photo").src = photoUrl(v, "crop");
  $("alarm-photo").onclick = () => openPhoto(v);
  $("alarm-code").textContent = v.code;
  $("alarm-info").textContent = `${v.camera}, ${v.detected_at}, keyakinan ${percent(v.confidence)}`;
  $("alarm").hidden = false;
  clearTimeout(alarmTimer);
  alarmTimer = setTimeout(() => { $("alarm").hidden = true; }, 15000);
  beep();
}

function showSound() {
  // browser baru mengizinkan suara setelah halaman diklik
  const waiting = soundOn && audio?.state !== "running";
  $("sound").textContent = !soundOn ? "Suara mati" : waiting ? "Suara: klik untuk aktifkan" : "Suara nyala";
  $("sound").setAttribute("aria-pressed", soundOn);
}

async function unlockAudio() {
  audio ??= new AudioContext();
  if (audio.state === "suspended") await audio.resume();
  showSound();
}

function connect(delay = 1000) {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/events`);
  ws.onopen = () => {
    delay = 1000;
    $("link-state").textContent = "Server tersambung";
    $("link-state").className = "link-state state online";
    loadRecent().catch(console.error);
    bus.dispatchEvent(new Event("connected"));
  };
  ws.onmessage = ({ data }) => {
    const event = JSON.parse(data);
    if (event.type === "status") bus.dispatchEvent(new CustomEvent("status", { detail: event.cameras }));
    if (event.type === "violation" && !recent.some((v) => v.id === event.violation.id)) {
      recent = [event.violation, ...recent].slice(0, 50);
      renderNotices();
      showAlarm(event.violation);
      bus.dispatchEvent(new CustomEvent("violation", { detail: event.violation }));
    }
  };
  ws.onclose = () => {
    $("link-state").textContent = "Server terputus";
    $("link-state").className = "link-state state lost";
    bus.dispatchEvent(new Event("disconnected"));
    setTimeout(() => connect(Math.min(delay * 2, 10000)), delay);
  };
}

$("alarm-close").onclick = () => { $("alarm").hidden = true; };
$("bell").onclick = () => {
  const open = $("notices").hidden;
  $("notices").hidden = !open;
  $("bell").setAttribute("aria-expanded", open);
  if (open) markSeen();
};
$("sound").onclick = async () => {
  const locked = soundOn && audio?.state !== "running";
  await unlockAudio();
  if (!locked) soundOn = (await api("settings", "PATCH", { sound: !soundOn })).sound;
  showSound();
  beep();
};
document.addEventListener("click", (e) => { if (soundOn && e.target !== $("sound")) unlockAudio(); });

export const settings = api("settings").then((s) => {
  soundOn = s.sound;
  showSound();
  $("model-error").hidden = !s.model_error;
  $("model-error").textContent = `Model gagal dimuat, kamera tidak bisa dinyalakan. ${s.model_error}`;
  return s;
});
connect();
