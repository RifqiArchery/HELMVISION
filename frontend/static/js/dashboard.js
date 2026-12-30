import { $, api, bus, renderViolations } from "./common.js";
import { VideoPanel } from "./video.js";

const panel = new VideoPanel($("live"));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const RANGE = { hour: "Hari ini, per jam", day: "30 hari terakhir", week: "12 minggu terakhir, label = hari Senin", month: "12 bulan terakhir" };
let period = "hour";

function makeChart(id, datasets) {
  const surface = css("--surface"), muted = css("--muted");
  return new Chart($(id), {
    type: "bar",
    data: { labels: [], datasets: datasets.map(([label, color]) => ({
      label, data: [], backgroundColor: css(color), hoverBackgroundColor: css(color), maxBarThickness: 24,
      borderRadius: { topLeft: 4, topRight: 4 }, borderColor: surface, borderWidth: { left: 1, right: 1 } })) },
    options: {
      responsive: true, maintainAspectRatio: false, animation: { duration: 250 },
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { display: false }, border: { color: css("--line") }, ticks: { color: muted, maxRotation: 0, autoSkipPadding: 14 } },
        y: { beginAtZero: true, suggestedMax: 4, grid: { color: css("--line") }, border: { display: false }, ticks: { color: muted, precision: 0 } },
      },
      plugins: { legend: { display: datasets.length > 1, align: "start", labels: { color: muted, boxWidth: 10, boxHeight: 10 } } },
    },
  });
}

const charts = [makeChart("chart-violations", [["Pelanggaran", "--series-violation"]]),
  makeChart("chart-compare", [["Pakai helm", "--series-helmet"], ["Pelanggaran", "--series-violation"]])];

async function loadNumbers() {
  const asked = period;
  const [sum, data] = await Promise.all([api("dashboard/summary"), api(`dashboard/chart?period=${asked}`)]);
  for (const [key, value] of Object.entries(sum)) $(key).textContent = value.toLocaleString("id-ID");
  if (asked !== period) return;
  [[data.violations], [data.helmet, data.violations]].forEach((series, i) => {
    charts[i].data.labels = data.labels;
    series.forEach((values, j) => { charts[i].data.datasets[j].data = values; });
    charts[i].update();
  });
  document.querySelectorAll(".range").forEach((p) => { p.textContent = RANGE[period]; });
  $("chart-table").replaceChildren(...data.labels.map((label, i) => {
    const tr = document.createElement("tr");
    [label, data.helmet[i], data.violations[i]].forEach((v) => { tr.insertCell().textContent = v; });
    return tr;
  }));
}

$("period").onclick = (e) => {
  const button = e.target.closest("[data-period]");
  if (!button) return;
  period = button.dataset.period;
  $("period").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === button));
  loadNumbers().catch(console.error);
};

const select = $("camera");
select.onchange = () => { localStorage.setItem("camera", select.value); panel.watch(Number(select.value)); };

bus.addEventListener("status", ({ detail: cams }) => {
  const key = cams.map((c) => `${c.id}:${c.name}`).join();
  if (select.dataset.key !== key) {
    select.dataset.key = key;
    const want = select.value || localStorage.getItem("camera");
    select.replaceChildren(...cams.map((c) => new Option(c.name, c.id)));
    const pick = cams.find((c) => String(c.id) === want) ?? cams.find((c) => c.status === "online") ?? cams[0];
    if (pick) { select.value = pick.id; panel.watch(pick.id); }
  }
  select.hidden = !cams.length;
  $("active-cameras").textContent = cams.filter((c) => c.status === "online").length;
  $("camera-total").textContent = `dari ${cams.length} kamera`;
  const cam = cams.find((c) => c.id === Number(select.value));
  $("fps").textContent = cam ? cam.detection_fps : "–";
  if (cam) panel.update(cam);
  else panel.showCover("Belum ada kamera. Tambahkan di Live Monitoring.");
});
bus.addEventListener("recent", (e) => renderViolations($("recent"), e.detail.slice(0, 8)));
bus.addEventListener("connected", () => loadNumbers().catch(console.error));
bus.addEventListener("violation", () => loadNumbers().catch(console.error));
setInterval(() => loadNumbers().catch(console.error), 10000);
