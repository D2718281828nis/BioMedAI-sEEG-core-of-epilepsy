// Section: interactive EDF recruitment heatmap, cascade raster, latency histogram and shaft summary.
import { checkboxGroup, dualRange, searchableListbox } from "./controls.js";
import { colormap, cssVar, esc, bindTooltips, linearScale, niceTicks } from "./chart-utils.js";
import { params, setParams, listParam, numberListParam, registerState } from "./url-state.js";

const TEXT = {
  ru: {
    title: "Интерактивный EDF recruitment", lead: "97 каналов в исходном data-derived порядке; 13–80 Hz energy, robust median/MAD z-score.",
    notice: "Это предрассчитанная матрица панели A. Фильтры и сортировка меняют только отображение, не пересчитывая recruitment и не выбирая новый top N.",
    role: "Роль канала", all: "все", none: "нет", earliest: "Earliest", priorEarly: "Prior early", later: "Later recruited",
    hemisphere: "Полушарие", right: "Правое", left: "Левое", priorOnly: "Только clinical prior (◆)",
    shafts: "Стволы (ничего не выбрано = все)", searchShaft: "Поиск ствола", selectGroup: "все стволы", selectedCount: "Выбрано",
    search: "Поиск канала", time: "Время от события, с", timeRange: "Интервал времени, с", zRange: "Шкала z (min–max)",
    sort: "Сортировка", sortData: "Исходный порядок", sortOnset: "Recruitment latency", sortPeak: "Пиковый z", sortName: "Имя", sortShaft: "Ствол",
    colormap: "Цветовая карта", reset: "Сбросить фильтры", visible: "Показано каналов", selected: "Выбранный канал",
    onset: "Recruitment latency", peak: "Пиковый z", prior: "Входит в clinical prior", yes: "да", no: "нет",
    channelTable: "Таблица каналов и доступная альтернатива тепловой карте", channel: "Канал",
    roleLabel: "Роль", zscore: "13–80 Hz z-score", clickHint: "Наведите или нажмите на ячейку для точного значения. Щелчок выбирает канал и делает его активным в секции sEEG / CWT.",
    annotations: "Метки EDF+", tau: "Глобальное τmin", simultaneity: "Окно одновременности", priorWindow: "Prior window",
    loading: "Загрузка recruitment…", error: "Ошибка загрузки recruitment", showInSeeg: "Показать в sEEG / CWT ↓",
    rasterTitle: "Каскад recruitment", rasterLead: "Каналы упорядочены по recruitment latency; точка — onset канала, цвет — роль.",
    histTitle: "Распределение latency по полушариям", histLead: "Число каналов в интервалах по 1 с.",
    shaftTitle: "Сводка по стволам", shaftLead: "Самый ранний onset и максимальный пиковый z среди видимых каналов ствола.",
    earliestOnset: "Самый ранний onset, с", maxPeak: "Максимальный пиковый z", count: "Каналов", displayOnly: "Только отображение предрассчитанных значений; не новая детекция.",
  },
  en: {
    title: "Interactive EDF recruitment", lead: "97 channels in the original data-derived order; 13–80 Hz energy, robust median/MAD z-score.",
    notice: "This is the precomputed panel-A matrix. Filters and sorting change only the display; they do not recompute recruitment or select a new top N.",
    role: "Channel role", all: "all", none: "none", earliest: "Earliest", priorEarly: "Prior early", later: "Later recruited",
    hemisphere: "Hemisphere", right: "Right", left: "Left", priorOnly: "Clinical prior only (◆)",
    shafts: "Shafts (none selected = all)", searchShaft: "Search shaft", selectGroup: "all shafts", selectedCount: "Selected",
    search: "Search channel", time: "Time from event, s", timeRange: "Time interval, s", zRange: "z scale (min–max)",
    sort: "Sort", sortData: "Original order", sortOnset: "Recruitment latency", sortPeak: "Peak z", sortName: "Name", sortShaft: "Shaft",
    colormap: "Colour map", reset: "Reset filters", visible: "Channels shown", selected: "Selected channel",
    onset: "Recruitment latency", peak: "Peak z", prior: "In clinical prior", yes: "yes", no: "no",
    channelTable: "Channel table and accessible heatmap alternative", channel: "Channel",
    roleLabel: "Role", zscore: "13–80 Hz z-score", clickHint: "Hover or click a cell for the exact value. A click selects the channel and makes it active in the sEEG / CWT section.",
    annotations: "EDF+ markers", tau: "Global τmin", simultaneity: "Simultaneity window", priorWindow: "Prior window",
    loading: "Loading recruitment…", error: "Recruitment loading error", showInSeeg: "Show in sEEG / CWT ↓",
    rasterTitle: "Recruitment cascade", rasterLead: "Channels ordered by recruitment latency; dot = channel onset, colour = role.",
    histTitle: "Latency distribution by hemisphere", histLead: "Channel counts in 1 s bins.",
    shaftTitle: "Shaft summary", shaftLead: "Earliest onset and maximum peak z among the visible channels of each shaft.",
    earliestOnset: "Earliest onset, s", maxPeak: "Maximum peak z", count: "Channels", displayOnly: "Display of precomputed values only; not a new detection.",
  },
};

const ROLES = ["earliest", "prior_early", "later_recruited"];
const ROLE_COLORS = { earliest: "#dc267f", prior_early: "#f0ad28", later_recruited: "#648fff" };
const SORTS = ["data", "onset", "peak", "name", "shaft"];
const CMAPS = ["inferno", "viridis", "diverging"];
const HEMIS = ["right", "left"];

let data;
let language = "ru";
let controls = {};
const byId = (id) => document.getElementById(id);
const t = (key) => TEXT[language][key] ?? TEXT.en[key] ?? key;
const fmt = (value, digits = 3) => value === null || value === undefined ? "—" : new Intl.NumberFormat(language === "ru" ? "ru-RU" : "en-US", { maximumFractionDigits: digits }).format(value);
const roleText = (role) => t(role === "prior_early" ? "priorEarly" : role === "later_recruited" ? "later" : "earliest");
const shaftOf = (id) => id.replace(/^EEG\s+/, "").replace(/\d+$/, "");

const DEFAULTS = { roles: ROLES, hemis: HEMIS, priorOnly: false, shafts: [], sort: "data", cmap: "inferno", time: [-30, 8.34], z: [0, 50], query: "", selected: "EEG R1" };
const S = readState();

function readState() {
  const search = params();
  return {
    roles: listParam(search, "rro", DEFAULTS.roles).filter((role) => ROLES.includes(role)),
    hemis: listParam(search, "rhe", DEFAULTS.hemis).filter((side) => HEMIS.includes(side)),
    priorOnly: search.get("rpr") === "1",
    shafts: listParam(search, "rsh", DEFAULTS.shafts),
    sort: SORTS.includes(search.get("rso")) ? search.get("rso") : DEFAULTS.sort,
    cmap: CMAPS.includes(search.get("rcm")) ? search.get("rcm") : DEFAULTS.cmap,
    time: numberListParam(search, "rt", DEFAULTS.time),
    z: numberListParam(search, "rz", DEFAULTS.z),
    query: search.get("rq") ?? "",
    selected: search.get("rsel") ?? DEFAULTS.selected,
  };
}

function updateUrl() {
  const same = (a, b) => a.length === b.length && a.every((value, index) => value === b[index]);
  setParams({
    rro: same(S.roles, ROLES) ? null : S.roles.join(",") || "", rhe: same(S.hemis, HEMIS) ? null : S.hemis.join(",") || "",
    rpr: S.priorOnly ? "1" : null, rsh: S.shafts.length ? S.shafts : null, rso: S.sort === "data" ? null : S.sort,
    rcm: S.cmap === "inferno" ? null : S.cmap, rt: S.time, rz: S.z, rq: S.query || null, rsel: S.selected,
  });
  // Empty lists must survive a reload, so write them explicitly.
  const url = new URL(window.location.href);
  if (!S.roles.length) url.searchParams.set("rro", "");
  if (!S.hemis.length) url.searchParams.set("rhe", "");
  window.history.replaceState(null, "", url);
}

registerState("recruitment", () => structuredClone(S));

function visibleChannels() {
  const query = S.query.trim().toLowerCase();
  const channels = data.channels.filter((channel) => S.roles.includes(channel.role)
    && S.hemis.includes(channel.hemisphere)
    && (!S.priorOnly || channel.in_prior)
    && (!S.shafts.length || S.shafts.includes(shaftOf(channel.id)))
    && (!query || channel.id.toLowerCase().includes(query)));
  const order = new Map(data.channels.map((channel, index) => [channel.id, index]));
  const sorters = {
    data: (a, b) => order.get(a.id) - order.get(b.id),
    onset: (a, b) => a.onset_latency_seconds - b.onset_latency_seconds || order.get(a.id) - order.get(b.id),
    peak: (a, b) => b.peak_z - a.peak_z || order.get(a.id) - order.get(b.id),
    name: (a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }),
    shaft: (a, b) => shaftOf(a.id).localeCompare(shaftOf(b.id)) || a.id.localeCompare(b.id, undefined, { numeric: true }),
  };
  return channels.sort(sorters[S.sort]);
}

function timeIndices() {
  const first = Math.max(0, data.times_seconds.findIndex((time) => time >= S.time[0]));
  let last = data.times_seconds.length - 1;
  while (last > first && data.times_seconds[last] > S.time[1]) last -= 1;
  return { first, last };
}

function selectChannel(id, scroll = false) {
  const channel = data.channels.find((item) => item.id === id);
  if (!channel) return;
  S.selected = id;
  render();
  const onset = channel.onset_latency_seconds;
  document.dispatchEvent(new CustomEvent("lab-seeg-focus", { detail: { channel: id, t0: onset - 5, t1: onset + 5, scroll } }));
}

function render() {
  const channels = visibleChannels();
  const { first, last } = timeIndices();
  renderCanvas(channels, first, last);
  renderTable(channels);
  renderDetails();
  renderRaster(channels);
  renderHistogram(channels);
  renderShafts(channels);
  byId("recruitment-visible").textContent = `${channels.length} / ${data.channels.length}`;
  updateUrl();
}

function renderCanvas(channels, first, last) {
  const canvas = byId("recruitment-canvas");
  const context = canvas.getContext("2d");
  context.fillStyle = cssVar("--surface");
  context.fillRect(0, 0, canvas.width, canvas.height);
  const left = 155;
  const top = 36;
  const width = 870;
  const height = 510;
  const lookup = colormap(S.cmap);
  const [zmin, zmax] = S.z;
  const offscreen = document.createElement("canvas");
  offscreen.width = Math.max(1, last - first + 1);
  offscreen.height = Math.max(1, channels.length);
  const offContext = offscreen.getContext("2d");
  const image = offContext.createImageData(offscreen.width, offscreen.height);
  channels.forEach((channel, row) => {
    for (let column = first; column <= last; column += 1) {
      const [red, green, blue] = lookup((channel.z[column] - zmin) / Math.max(zmax - zmin, 1e-9));
      const offset = (row * offscreen.width + column - first) * 4;
      image.data[offset] = red;
      image.data[offset + 1] = green;
      image.data[offset + 2] = blue;
      image.data[offset + 3] = 255;
    }
  });
  offContext.putImageData(image, 0, 0);
  context.imageSmoothingEnabled = false;
  if (channels.length) context.drawImage(offscreen, left, top, width, height);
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
  if (data.earliest_latency_seconds >= start && data.earliest_latency_seconds <= end) {
    context.strokeStyle = "#ffe119";
    context.beginPath();
    context.moveTo(x(data.earliest_latency_seconds), top);
    context.lineTo(x(data.earliest_latency_seconds), top + height);
    context.stroke();
  }
  const selectedIndex = channels.findIndex((channel) => channel.id === S.selected);
  if (selectedIndex >= 0) {
    const rowHeight = height / channels.length;
    context.strokeStyle = "#f0ad28";
    context.lineWidth = 2;
    context.strokeRect(left, top + selectedIndex * rowHeight, width, Math.max(rowHeight, 4));
    context.lineWidth = 1;
  }
  context.fillStyle = cssVar("--text");
  context.font = "10px system-ui";
  const labelEvery = Math.max(1, Math.ceil(channels.length / 24));
  channels.forEach((channel, row) => {
    if (row % labelEvery !== 0 && channel.id !== S.selected) return;
    const y = top + (row + 0.5) * height / channels.length;
    context.textAlign = "right";
    context.fillText(`${channel.in_prior ? "◆ " : ""}${channel.id}`, left - 7, y + 3);
  });
  context.textAlign = "center";
  for (const time of niceTicks(start, end, 8)) context.fillText(`${fmt(time, 2)} s`, x(time), top + height + 25);
  context.fillText(t("time"), left + width / 2, top + height + 48);
  context.textAlign = "left";
  context.fillText(`${t("zscore")}: ${zmin}…${zmax}`, left, 18);
  const barLeft = left + width + 22;
  for (let step = 0; step < height; step += 2) {
    context.fillStyle = `rgb(${lookup(1 - step / height).join(",")})`;
    context.fillRect(barLeft, top + step, 14, 2);
  }
  context.fillStyle = cssVar("--text");
  context.fillText(String(zmax), barLeft, top - 6);
  context.fillText(String(zmin), barLeft, top + height + 14);
  canvas.dataset.ready = "true";
  canvas.dataset.rows = String(channels.length);
  const locate = (event) => {
    const rectangle = canvas.getBoundingClientRect();
    const px = (event.clientX - rectangle.left) * canvas.width / rectangle.width;
    const py = (event.clientY - rectangle.top) * canvas.height / rectangle.height;
    if (!channels.length || px < left || px > left + width || py < top || py > top + height) return null;
    const row = Math.min(channels.length - 1, Math.floor((py - top) / height * channels.length));
    const column = Math.min(last, Math.max(first, first + Math.floor((px - left) / width * (last - first + 1))));
    return { channel: channels[row], column };
  };
  canvas.onmousemove = (event) => {
    const hit = locate(event);
    if (hit) byId("recruitment-hover").textContent = `${hit.channel.id} · ${fmt(data.times_seconds[hit.column], 3)} s · z=${fmt(hit.channel.z[hit.column], 3)}`;
  };
  canvas.onclick = (event) => {
    const hit = locate(event);
    if (hit) selectChannel(hit.channel.id);
  };
}

function renderRaster(channels) {
  const svg = byId("recruitment-raster");
  const ordered = [...channels].sort((a, b) => a.onset_latency_seconds - b.onset_latency_seconds);
  const rowHeight = 6;
  const height = Math.max(120, ordered.length * rowHeight + 50);
  svg.setAttribute("viewBox", `0 0 900 ${height}`);
  const x = linearScale(S.time, [120, 880]);
  const y = (index) => 14 + index * rowHeight + rowHeight / 2;
  const ticks = niceTicks(S.time[0], S.time[1], 8);
  const markers = [...data.annotations.map(([onset]) => [onset - data.event.time_seconds, "marker-annotation"]), [data.earliest_latency_seconds, "marker-tau"]]
    .filter(([time]) => time >= S.time[0] && time <= S.time[1])
    .map(([time, cls]) => `<line class="${cls}" x1="${x(time)}" x2="${x(time)}" y1="10" y2="${height - 32}"/>`).join("");
  const dots = ordered.map((channel, index) => {
    const onset = channel.onset_latency_seconds;
    if (onset < S.time[0] || onset > S.time[1]) return "";
    const tip = `${channel.id} · ${roleText(channel.role)} · ${fmt(onset, 4)} s · z ${fmt(channel.peak_z, 2)}`;
    return `<g class="raster-point ${channel.id === S.selected ? "selected" : ""}" data-channel="${esc(channel.id)}" data-tip="${esc(tip)}" tabindex="0" role="button" aria-label="${esc(tip)}"><line x1="120" x2="${x(onset)}" y1="${y(index)}" y2="${y(index)}" class="raster-stem"/><circle cx="${x(onset)}" cy="${y(index)}" r="${channel.id === S.selected ? 4.5 : 2.6}" fill="${ROLE_COLORS[channel.role]}"/></g>`;
  }).join("");
  const labelEvery = Math.max(1, Math.ceil(ordered.length / 20));
  const labels = ordered.map((channel, index) => (index % labelEvery === 0 || channel.id === S.selected) ? `<text x="112" y="${y(index) + 3}" text-anchor="end" class="small-label">${esc(channel.id)}</text>` : "").join("");
  svg.innerHTML = `${ticks.map((tick) => `<g class="axis-tick"><line class="grid-line" x1="${x(tick)}" x2="${x(tick)}" y1="10" y2="${height - 32}"/><text x="${x(tick)}" y="${height - 16}" text-anchor="middle">${fmt(tick, 1)}</text></g>`).join("")}${markers}${labels}${dots}<text x="500" y="${height - 2}" text-anchor="middle" class="axis-title">${esc(t("time"))}</text>${ROLES.map((role, index) => `<g transform="translate(${130 + index * 150} 4)"><circle r="4" cx="0" cy="0" fill="${ROLE_COLORS[role]}"/><text x="8" y="4" class="small-label">${esc(roleText(role))}</text></g>`).join("")}`;
  svg.setAttribute("aria-label", `${t("rasterTitle")}: ${ordered.length}`);
  bindTooltips(svg);
  svg.querySelectorAll("[data-channel]").forEach((element) => {
    element.addEventListener("click", () => selectChannel(element.dataset.channel));
    element.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); selectChannel(element.dataset.channel); } });
  });
}

function renderHistogram(channels) {
  const svg = byId("recruitment-histogram");
  const start = Math.floor(S.time[0]);
  const end = Math.ceil(S.time[1]);
  const bins = Array.from({ length: Math.max(1, end - start) }, (_, index) => ({ from: start + index, right: 0, left: 0 }));
  for (const channel of channels) {
    const index = Math.floor(channel.onset_latency_seconds - start);
    if (index >= 0 && index < bins.length && channel.onset_latency_seconds <= S.time[1]) bins[index][channel.hemisphere] += 1;
  }
  const maximum = Math.max(1, ...bins.map((bin) => Math.max(bin.right, bin.left)));
  const x = linearScale([start, end], [50, 430]);
  const y = linearScale([0, maximum], [200, 20]);
  const width = (x(start + 1) - x(start)) / 2 - 1;
  const bars = bins.map((bin) => ["right", "left"].map((side, offset) => bin[side] ? `<rect class="bar-${side}" x="${x(bin.from) + offset * (width + 1)}" y="${y(bin[side])}" width="${Math.max(1, width)}" height="${200 - y(bin[side])}" tabindex="0" data-tip="${esc(`${t(side)} · ${bin.from}…${bin.from + 1} s · ${bin[side]}`)}"/>` : "").join("")).join("");
  svg.innerHTML = `${niceTicks(0, maximum, 4).map((tick) => `<g class="axis-tick"><line class="grid-line" x1="50" x2="430" y1="${y(tick)}" y2="${y(tick)}"/><text x="44" y="${y(tick) + 4}" text-anchor="end">${tick}</text></g>`).join("")}${niceTicks(start, end, 7).map((tick) => `<text class="axis-tick-label" x="${x(tick)}" y="216" text-anchor="middle">${fmt(tick, 0)}</text>`).join("")}${bars}<text x="240" y="236" text-anchor="middle" class="axis-title">${esc(t("time"))}</text><g transform="translate(300 12)"><rect class="bar-right" width="10" height="10"/><text x="14" y="9" class="small-label">${esc(t("right"))}</text><rect class="bar-left" x="70" width="10" height="10"/><text x="84" y="9" class="small-label">${esc(t("left"))}</text></g>`;
  bindTooltips(svg);
}

function renderShafts(channels) {
  const svg = byId("recruitment-shaft-chart");
  const groups = new Map();
  for (const channel of channels) {
    const shaft = shaftOf(channel.id);
    const group = groups.get(shaft) ?? { shaft, hemisphere: channel.hemisphere, earliest: Infinity, peak: -Infinity, count: 0 };
    group.earliest = Math.min(group.earliest, channel.onset_latency_seconds);
    group.peak = Math.max(group.peak, channel.peak_z);
    group.count += 1;
    groups.set(shaft, group);
  }
  const rows = [...groups.values()].sort((a, b) => a.earliest - b.earliest);
  const height = Math.max(80, rows.length * 22 + 50);
  svg.setAttribute("viewBox", `0 0 640 ${height}`);
  const onsetX = linearScale([data.times_seconds[0], data.times_seconds[data.times_seconds.length - 1]], [70, 300]);
  const peakX = linearScale([0, 50], [360, 620]);
  svg.innerHTML = `<text x="185" y="14" text-anchor="middle" class="axis-title">${esc(t("earliestOnset"))}</text><text x="490" y="14" text-anchor="middle" class="axis-title">${esc(t("maxPeak"))}</text>${rows.map((row, index) => {
    const y = 26 + index * 22;
    return `<g><text x="62" y="${y + 12}" text-anchor="end" class="small-label">${esc(row.shaft)}</text><rect class="bar-${row.hemisphere}" x="70" y="${y + 3}" width="${Math.max(1, onsetX(row.earliest) - 70)}" height="12" tabindex="0" data-tip="${esc(`${row.shaft} · ${t("earliestOnset")} ${fmt(row.earliest, 3)} · ${t("count")} ${row.count}`)}"/><rect class="bar-${row.hemisphere} alt" x="360" y="${y + 3}" width="${Math.max(1, peakX(Math.min(50, row.peak)) - 360)}" height="12" tabindex="0" data-tip="${esc(`${row.shaft} · ${t("maxPeak")} ${fmt(row.peak, 2)}`)}"/></g>`;
  }).join("")}${[0, 25, 50].map((tick) => `<text class="axis-tick-label" x="${peakX(tick)}" y="${height - 6}" text-anchor="middle">${tick}</text>`).join("")}${niceTicks(data.times_seconds[0], data.times_seconds[data.times_seconds.length - 1], 4).map((tick) => `<text class="axis-tick-label" x="${onsetX(tick)}" y="${height - 6}" text-anchor="middle">${fmt(tick, 0)}</text>`).join("")}`;
  bindTooltips(svg);
  byId("recruitment-shaft-table").querySelector("tbody").innerHTML = rows.map((row) => `<tr><td>${esc(row.shaft)}</td><td>${t(row.hemisphere)}</td><td>${row.count}</td><td>${fmt(row.earliest, 4)}</td><td>${fmt(row.peak, 3)}</td></tr>`).join("");
}

function renderTable(channels) {
  byId("recruitment-table").querySelector("tbody").innerHTML = channels.map((channel) => `<tr data-recruitment-channel="${esc(channel.id)}" tabindex="0" class="${channel.id === S.selected ? "selected" : ""}"><td>${channel.in_prior ? "◆ " : ""}${esc(channel.id)}</td><td>${roleText(channel.role)}</td><td>${fmt(channel.onset_latency_seconds, 5)}</td><td>${fmt(channel.peak_z, 3)}</td></tr>`).join("");
  byId("recruitment-table").querySelectorAll("tr[data-recruitment-channel]").forEach((row) => {
    const select = () => selectChannel(row.dataset.recruitmentChannel);
    row.addEventListener("click", select);
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(); }
    });
  });
}

function renderDetails() {
  const channel = data.channels.find((item) => item.id === S.selected) ?? data.channels[0];
  byId("recruitment-detail").innerHTML = `<h3>${t("selected")}: ${esc(channel.id)}</h3><dl class="definition-list"><dt>${t("roleLabel")}</dt><dd>${roleText(channel.role)}</dd><dt>${t("onset")}</dt><dd>${fmt(channel.onset_latency_seconds, 6)} s</dd><dt>${t("peak")}</dt><dd>${fmt(channel.peak_z, 4)}</dd><dt>${t("prior")}</dt><dd>${t(channel.in_prior ? "yes" : "no")}</dd></dl><button type="button" class="button accent" id="recruitment-open-seeg">${esc(t("showInSeeg"))}</button> <span class="source">${esc(data.source)}</span>`;
  byId("recruitment-open-seeg").addEventListener("click", () => selectChannel(channel.id, true));
  byId("recruitment-annotations").innerHTML = `<strong>${t("annotations")}</strong>: ${data.annotations.map(([onset, label]) => `${esc(label)} = ${fmt(onset - data.event.time_seconds, 3)} s`).join(" · ")}<br><strong>${t("tau")}</strong> = ${fmt(data.earliest_latency_seconds, 5)} s · <strong>${t("simultaneity")}</strong> = ${fmt(data.simultaneity_window_seconds, 2)} s · <strong>${t("priorWindow")}</strong> = ${fmt(data.prior_window_seconds, 2)} s<p class="muted">${esc(t("displayOnly"))}</p>`;
}

function buildControls() {
  const timeLimits = [data.times_seconds[0], data.times_seconds[data.times_seconds.length - 1]];
  DEFAULTS.time = [...timeLimits];
  if (!params().has("rt")) S.time = [...timeLimits];
  controls.roles = checkboxGroup(byId("recruitment-roles"), {
    id: "recruitment-role", options: ROLES, value: S.roles, labelFn: roleText, legendFn: () => t("role"), allLabel: () => t("all"), noneLabel: () => t("none"),
    onChange: (next) => { S.roles = next; render(); },
  });
  controls.hemis = checkboxGroup(byId("recruitment-hemis"), {
    id: "recruitment-hemi", options: HEMIS, value: S.hemis, labelFn: (side) => t(side), legendFn: () => t("hemisphere"), allLabel: () => t("all"), noneLabel: () => t("none"),
    onChange: (next) => { S.hemis = next; render(); },
  });
  const shafts = [...new Set(data.channels.map((channel) => shaftOf(channel.id)))];
  controls.shafts = searchableListbox(byId("recruitment-shafts"), {
    id: "recruitment-shaft", items: shafts.map((shaft) => ({ value: shaft, group: "", label: shaft })), value: S.shafts,
    groupLabelFn: () => t("sortShaft"), placeholderFn: () => t("searchShaft"), selectGroupLabel: () => t("selectGroup"), counterLabel: () => t("selectedCount"),
    onChange: (next) => { S.shafts = next; render(); },
  });
  controls.time = dualRange(byId("recruitment-time"), {
    id: "recruitment-time-range", min: timeLimits[0], max: timeLimits[1], step: 0.05, value: S.time, format: (value) => `${fmt(value, 2)} s`,
    labels: () => [t("timeRange"), t("timeRange")], onInput: (next) => { S.time = next; render(); },
  });
  controls.z = dualRange(byId("recruitment-z"), {
    id: "recruitment-z-range", min: 0, max: 50, step: 1, value: S.z, format: String,
    labels: () => [t("zRange"), t("zRange")], onInput: (next) => { S.z = next; render(); },
  });
}

function syncControls() {
  byId("recruitment-search").value = S.query;
  byId("recruitment-sort").value = S.sort;
  byId("recruitment-cmap").value = S.cmap;
  byId("recruitment-prior-only").checked = S.priorOnly;
}

function reset() {
  Object.assign(S, structuredClone({ ...DEFAULTS, selected: S.selected }));
  controls.roles.set(S.roles);
  controls.hemis.set(S.hemis);
  controls.shafts.set(S.shafts);
  controls.time.set(S.time);
  controls.z.set(S.z);
  syncControls();
  render();
}

function applyLanguage() {
  document.querySelectorAll("[data-recruitment-i18n]").forEach((element) => { element.textContent = t(element.dataset.recruitmentI18n); });
  if (!data) return;
  Object.values(controls).forEach((control) => control.refresh());
  render();
}

function bind() {
  byId("recruitment-search").addEventListener("input", (event) => { S.query = event.target.value; if (data) render(); });
  byId("recruitment-sort").addEventListener("change", (event) => { S.sort = event.target.value; render(); });
  byId("recruitment-cmap").addEventListener("change", (event) => { S.cmap = event.target.value; render(); });
  byId("recruitment-prior-only").addEventListener("change", (event) => { S.priorOnly = event.target.checked; render(); });
  byId("recruitment-reset").addEventListener("click", reset);
  document.addEventListener("lab-language", (event) => { language = event.detail; applyLanguage(); });
}

export function initEdfRecruitment() {
  syncControls();
  bind();
  applyLanguage();
  fetch("data/edf-recruitment.json")
    .then((response) => {
      if (!response.ok) throw new Error(`${response.status}: edf-recruitment.json`);
      return response.json();
    })
    .then((payload) => {
      data = payload;
      if (!data.channels.some((channel) => channel.id === S.selected)) S.selected = data.channels[0].id;
      buildControls();
      render();
    })
    .catch((error) => { byId("recruitment-hover").textContent = `${t("error")}: ${error.message}`; });
}
