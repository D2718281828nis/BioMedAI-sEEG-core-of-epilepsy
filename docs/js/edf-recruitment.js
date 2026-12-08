const TEXT = {
  ru: {
    title: "Интерактивный EDF recruitment", lead: "97 каналов в исходном data-derived порядке; 13–80 Hz energy, robust median/MAD z-score.",
    notice: "Это предрассчитанная матрица панели A. Фильтры меняют только отображение, не пересчитывая recruitment и не выбирая новый top N.",
    role: "Роль канала", all: "Все роли", earliest: "Earliest", priorEarly: "Prior early", later: "Later recruited",
    search: "Поиск канала", start: "Начало, с", end: "Конец, с", zmax: "Максимум шкалы z",
    reset: "Сбросить фильтры", visible: "Показано каналов", selected: "Выбранный канал",
    onset: "Recruitment latency", peak: "Пиковый z", prior: "Входит в clinical prior", yes: "да", no: "нет",
    channelTable: "Таблица каналов и доступная альтернатива тепловой карте", channel: "Канал",
    roleLabel: "Роль", source: "seeg_agent_output/sEEG-HFOs-8/none/analysis.json",
    time: "Время от события, с", zscore: "13–80 Hz z-score", clickHint: "Наведите или нажмите на ячейку для точного значения.",
    annotations: "Метки EDF+", tau: "Глобальное τmin", simultaneity: "Окно одновременности", priorWindow: "Prior window",
    loading: "Загрузка recruitment…", error: "Ошибка загрузки recruitment",
  },
  en: {
    title: "Interactive EDF recruitment", lead: "97 channels in the original data-derived order; 13–80 Hz energy, robust median/MAD z-score.",
    notice: "This is the precomputed panel-A matrix. Filters change only the display; they do not recompute recruitment or select a new top N.",
    role: "Channel role", all: "All roles", earliest: "Earliest", priorEarly: "Prior early", later: "Later recruited",
    search: "Search channel", start: "Start, s", end: "End, s", zmax: "Maximum z scale",
    reset: "Reset filters", visible: "Channels shown", selected: "Selected channel",
    onset: "Recruitment latency", peak: "Peak z", prior: "In clinical prior", yes: "yes", no: "no",
    channelTable: "Channel table and accessible heatmap alternative", channel: "Channel",
    roleLabel: "Role", source: "seeg_agent_output/sEEG-HFOs-8/none/analysis.json",
    time: "Time from event, s", zscore: "13–80 Hz z-score", clickHint: "Hover or click a cell for the exact value.",
    annotations: "EDF+ markers", tau: "Global τmin", simultaneity: "Simultaneity window", priorWindow: "Prior window",
    loading: "Loading recruitment…", error: "Recruitment loading error",
  },
};
let data;
let language = "ru";
let selectedId = "EEG R1";
let hoverText = "";
const byId = (id) => document.getElementById(id);
const t = (key) => TEXT[language][key] ?? TEXT.en[key] ?? key;
const fmt = (value, digits = 3) => value === null || value === undefined ? "—" : new Intl.NumberFormat(language === "ru" ? "ru-RU" : "en-US", { maximumFractionDigits: digits }).format(value);
const esc = (value) => String(value).replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[character]));
const roleText = (role) => t(role === "prior_early" ? "priorEarly" : role === "later_recruited" ? "later" : "earliest");
const COLORS = [[0, 0, 4], [40, 11, 84], [86, 28, 129], [137, 49, 125], [183, 65, 105], [221, 87, 70], [245, 132, 38], [252, 194, 100], [252, 255, 164]];

function colorFor(value) {
  const scaled = Math.max(0, Math.min(0.999, value)) * (COLORS.length - 1);
  const index = Math.floor(scaled);
  const fraction = scaled - index;
  return COLORS[index].map((channel, axis) => Math.round(channel + (COLORS[Math.min(index + 1, COLORS.length - 1)][axis] - channel) * fraction));
}

function applyLanguage() {
  document.querySelectorAll("[data-recruitment-i18n]").forEach((element) => { element.textContent = t(element.dataset.recruitmentI18n); });
  if (data) render();
}

function filters() {
  return {
    role: byId("recruitment-role").value,
    query: byId("recruitment-search").value.trim().toLowerCase(),
    start: Number(byId("recruitment-start").value),
    end: Number(byId("recruitment-end").value),
    zmax: Number(byId("recruitment-zmax").value),
  };
}

function visibleChannels() {
  const current = filters();
  return data.channels.filter((channel) => (current.role === "all" || channel.role === current.role)
    && (!current.query || channel.id.toLowerCase().includes(current.query)));
}

function timeIndices() {
  const current = filters();
  const first = Math.max(0, data.times_seconds.findIndex((time) => time >= current.start));
  let last = data.times_seconds.length - 1;
  while (last > first && data.times_seconds[last] > current.end) last -= 1;
  return { first, last };
}

function render() {
  const channels = visibleChannels();
  const { first, last } = timeIndices();
  renderCanvas(channels, first, last);
  renderTable(channels);
  renderDetails();
  byId("recruitment-visible").textContent = `${channels.length} / ${data.channels.length}`;
}

function renderCanvas(channels, first, last) {
  const canvas = byId("recruitment-canvas");
  const context = canvas.getContext("2d");
  const styles = getComputedStyle(document.documentElement);
  context.fillStyle = styles.getPropertyValue("--surface");
  context.fillRect(0, 0, canvas.width, canvas.height);
  const left = 155;
  const top = 36;
  const width = 910;
  const height = 510;
  const current = filters();
  const offscreen = document.createElement("canvas");
  offscreen.width = Math.max(1, last - first + 1);
  offscreen.height = Math.max(1, channels.length);
  const offContext = offscreen.getContext("2d");
  const image = offContext.createImageData(offscreen.width, offscreen.height);
  channels.forEach((channel, row) => {
    for (let column = first; column <= last; column += 1) {
      const value = Math.min(channel.z[column] / current.zmax, 1);
      const [red, green, blue] = colorFor(value);
      const offset = (row * offscreen.width + column - first) * 4;
      image.data[offset] = red;
      image.data[offset + 1] = green;
      image.data[offset + 2] = blue;
      image.data[offset + 3] = 255;
    }
  });
  offContext.putImageData(image, 0, 0);
  context.imageSmoothingEnabled = false;
  context.drawImage(offscreen, left, top, width, height);
  const start = data.times_seconds[first];
  const end = data.times_seconds[last];
  const x = (time) => left + (time - start) / Math.max(end - start, 1e-9) * width;
  context.fillStyle = "rgba(255,215,0,.10)";
  context.fillRect(x(data.earliest_latency_seconds), top, Math.max(1, x(data.earliest_latency_seconds + data.prior_window_seconds) - x(data.earliest_latency_seconds)), height);
  context.fillStyle = "rgba(0,255,100,.12)";
  context.fillRect(x(data.earliest_latency_seconds), top, Math.max(1, x(data.earliest_latency_seconds + data.simultaneity_window_seconds) - x(data.earliest_latency_seconds)), height);
  for (const [onset] of data.annotations) {
    const marker = onset - data.event.time_seconds;
    if (marker < start || marker > end) continue;
    context.strokeStyle = "#00b8b8";
    context.setLineDash([5, 4]);
    context.beginPath();
    context.moveTo(x(marker), top);
    context.lineTo(x(marker), top + height);
    context.stroke();
  }
  context.setLineDash([]);
  context.strokeStyle = "#ffe119";
  context.beginPath();
  context.moveTo(x(data.earliest_latency_seconds), top);
  context.lineTo(x(data.earliest_latency_seconds), top + height);
  context.stroke();
  const selectedIndex = channels.findIndex((channel) => channel.id === selectedId);
  if (selectedIndex >= 0) {
    const rowHeight = height / channels.length;
    context.strokeStyle = "#f0ad28";
    context.lineWidth = 2;
    context.strokeRect(left, top + selectedIndex * rowHeight, width, Math.max(rowHeight, 4));
  }
  context.fillStyle = styles.getPropertyValue("--text");
  context.font = "10px system-ui";
  const labelEvery = Math.max(1, Math.ceil(channels.length / 24));
  channels.forEach((channel, row) => {
    if (row % labelEvery !== 0 && channel.id !== selectedId) return;
    const y = top + (row + 0.5) * height / channels.length;
    context.textAlign = "right";
    context.fillText(`${channel.in_prior ? "◆ " : ""}${channel.id}`, left - 7, y + 3);
  });
  context.textAlign = "center";
  for (const time of [-30, -20, -10, 0, 5, 8]) {
    if (time < start || time > end) continue;
    context.fillText(`${time} s`, x(time), top + height + 25);
  }
  context.fillText(t("time"), left + width / 2, top + height + 48);
  context.textAlign = "left";
  context.fillText(`${t("zscore")}: 0…${current.zmax}`, left, 18);
  canvas.dataset.ready = "true";
  canvas.dataset.rows = String(channels.length);
  canvas.onmousemove = (event) => {
    if (!channels.length) return;
    const rectangle = canvas.getBoundingClientRect();
    const px = (event.clientX - rectangle.left) * canvas.width / rectangle.width;
    const py = (event.clientY - rectangle.top) * canvas.height / rectangle.height;
    if (px < left || px > left + width || py < top || py > top + height) return;
    const row = Math.min(channels.length - 1, Math.floor((py - top) / height * channels.length));
    const column = Math.min(last, Math.max(first, first + Math.floor((px - left) / width * (last - first + 1))));
    const channel = channels[row];
    hoverText = `${channel.id} · ${fmt(data.times_seconds[column], 3)} s · z=${fmt(channel.z[column], 3)}`;
    byId("recruitment-hover").textContent = hoverText;
  };
  canvas.onclick = (event) => {
    if (!channels.length) return;
    const rectangle = canvas.getBoundingClientRect();
    const py = (event.clientY - rectangle.top) * canvas.height / rectangle.height;
    if (py < top || py > top + height) return;
    const row = Math.min(channels.length - 1, Math.floor((py - top) / height * channels.length));
    selectedId = channels[row].id;
    render();
  };
}

function renderTable(channels) {
  byId("recruitment-table").querySelector("tbody").innerHTML = channels.map((channel) => `<tr data-recruitment-channel="${esc(channel.id)}" tabindex="0" class="${channel.id === selectedId ? "selected" : ""}"><td>${channel.in_prior ? "◆ " : ""}${esc(channel.id)}</td><td>${roleText(channel.role)}</td><td>${fmt(channel.onset_latency_seconds, 5)}</td><td>${fmt(channel.peak_z, 3)}</td></tr>`).join("");
  byId("recruitment-table").querySelectorAll("tr[data-recruitment-channel]").forEach((row) => {
    const select = () => { selectedId = row.dataset.recruitmentChannel; render(); };
    row.addEventListener("click", select);
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(); }
    });
  });
}

function renderDetails() {
  const channel = data.channels.find((item) => item.id === selectedId) ?? data.channels[0];
  byId("recruitment-detail").innerHTML = `<h3>${t("selected")}: ${esc(channel.id)}</h3><dl class="definition-list"><dt>${t("roleLabel")}</dt><dd>${roleText(channel.role)}</dd><dt>${t("onset")}</dt><dd>${fmt(channel.onset_latency_seconds, 6)} s</dd><dt>${t("peak")}</dt><dd>${fmt(channel.peak_z, 4)}</dd><dt>${t("prior")}</dt><dd>${t(channel.in_prior ? "yes" : "no")}</dd></dl><span class="source">${esc(data.source)}</span>`;
  byId("recruitment-annotations").innerHTML = `<strong>${t("annotations")}</strong>: ${data.annotations.map(([onset, label]) => `${esc(label)} = ${fmt(onset - data.event.time_seconds, 3)} s`).join(" · ")}<br><strong>${t("tau")}</strong> = ${fmt(data.earliest_latency_seconds, 5)} s · <strong>${t("simultaneity")}</strong> = ${fmt(data.simultaneity_window_seconds, 2)} s · <strong>${t("priorWindow")}</strong> = ${fmt(data.prior_window_seconds, 2)} s`;
}

function reset() {
  byId("recruitment-role").value = "all";
  byId("recruitment-search").value = "";
  byId("recruitment-start").value = -30;
  byId("recruitment-end").value = 8;
  byId("recruitment-zmax").value = 50;
  byId("recruitment-zmax-output").value = 50;
  render();
}

function bind() {
  for (const id of ["recruitment-role", "recruitment-search", "recruitment-start", "recruitment-end"]) {
    byId(id).addEventListener("input", render);
  }
  byId("recruitment-zmax").addEventListener("input", (event) => {
    byId("recruitment-zmax-output").value = event.target.value;
    render();
  });
  byId("recruitment-reset").addEventListener("click", reset);
  document.addEventListener("lab-language", (event) => { language = event.detail; applyLanguage(); });
}

export function initEdfRecruitment() {
  bind();
  applyLanguage();
  fetch("data/edf-recruitment.json")
    .then((response) => {
      if (!response.ok) throw new Error(`${response.status}: edf-recruitment.json`);
      return response.json();
    })
    .then((payload) => {
      data = payload;
      if (!data.channels.some((channel) => channel.id === selectedId)) selectedId = data.channels[0].id;
      render();
    })
    .catch((error) => { byId("recruitment-hover").textContent = `${t("error")}: ${error.message}`; });
}
