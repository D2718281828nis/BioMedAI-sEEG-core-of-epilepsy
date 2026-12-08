import { logarithmicFrequencies } from "./wavelet-core.js";

const TEXT = {
  ru: {
    title: "sEEG и интерактивное wavelet-преобразование", lead: "Сырые трассы, CWT с метками панели D и CWT с метками панели A.",
    runtimeNotice: "CWT вычисляется в вашем браузере в Web Worker. Заранее рассчитанных wavelet-карт нет: offline сохранены только сырые отсчёты и метки.",
    rawTitle: "Временной график стерео-ЭЭГ", rawLead: "Выберите до шести каналов и интервал. Трассы строятся мгновенно по сырым отсчётам 256 Гц.",
    channels: "Каналы (до 6)", windowStart: "Начало от события, с", windowEnd: "Конец от события, с",
    displayMode: "Масштаб трассы", robust: "Robust z по окну", microvolts: "Микровольты",
    freqMin: "Минимум, Гц", freqMax: "Максимум, Гц", freqBins: "Число частот", channel: "Канал",
    cwtDTitle: "CWT с метками рисунка D", cwtDLead: "Метки reservoir onset/peak и washout накладываются после вычисления скалограммы.",
    cwtATitle: "CWT с метками рисунка A", cwtALead: "EDF+ annotations, глобальное τmin и recruitment latency выбранного канала.",
    compute: "Вычислить CWT", recompute: "Пересчитать CWT", statusIdle: "Ожидание запуска",
    loading: "Загрузка сырых sEEG…", computing: "CWT вычисляется в браузере", done: "CWT вычислен в браузере",
    error: "Ошибка вычисления", invalidRange: "Некорректный диапазон: 0 < min < max < 128 Гц; 16–64 частот",
    rawCaption: "Время относительно аннотированного события 10396.445 с. Вертикальная линия = 0 с. Отображение не является новой детекцией.",
    markerEvent: "EDF+ annotation", markerRecruitment: "Recruitment latency канала", markerEarliest: "Глобальное τmin",
    markerOnset: "Reservoir onset", markerPeak: "Reservoir peak time", markerPeakScore: "Reservoir peak score",
    markerWashout: "Конец washout", noOnset: "onset отсутствует", frequency: "Частота, Гц", time: "Время от события, с",
    power: "log10 амплитуды CWT", rawSource: "seeg_agent_output/.../analysis.json + model_result/..._model_result.json",
    cwtMethod: "CWT: комплексный Morlet B=1.5, C=1.0; логарифмическая амплитуда, robust color limits 2–98%. Границы свёртки не интерпретируются как физиология.",
  },
  en: {
    title: "sEEG and interactive wavelet transform", lead: "Raw traces, CWT with panel D markers, and CWT with panel A markers.",
    runtimeNotice: "CWT is computed in your browser inside a Web Worker. No wavelet maps are precomputed: only raw samples and markers are stored offline.",
    rawTitle: "Stereo-EEG time series", rawLead: "Select up to six channels and a time interval. Traces are rendered directly from raw 256 Hz samples.",
    channels: "Channels (up to 6)", windowStart: "Start relative to event, s", windowEnd: "End relative to event, s",
    displayMode: "Trace scale", robust: "Window robust z", microvolts: "Microvolts",
    freqMin: "Minimum, Hz", freqMax: "Maximum, Hz", freqBins: "Frequency bins", channel: "Channel",
    cwtDTitle: "CWT with figure D markers", cwtDLead: "Reservoir onset/peak and washout are overlaid after the scalogram is computed.",
    cwtATitle: "CWT with figure A markers", cwtALead: "EDF+ annotations, global τmin, and selected-channel recruitment latency.",
    compute: "Compute CWT", recompute: "Recompute CWT", statusIdle: "Waiting to start",
    loading: "Loading raw sEEG…", computing: "Computing CWT in the browser", done: "CWT computed in the browser",
    error: "Computation error", invalidRange: "Invalid range: 0 < min < max < 128 Hz; 16–64 frequencies",
    rawCaption: "Time relative to the annotated event at 10396.445 s. Vertical line = 0 s. This display is not a new detection.",
    markerEvent: "EDF+ annotation", markerRecruitment: "Channel recruitment latency", markerEarliest: "Global τmin",
    markerOnset: "Reservoir onset", markerPeak: "Reservoir peak time", markerPeakScore: "Reservoir peak score",
    markerWashout: "Washout end", noOnset: "no onset", frequency: "Frequency, Hz", time: "Time from event, s",
    power: "CWT log10 amplitude", rawSource: "seeg_agent_output/.../analysis.json + model_result/..._model_result.json",
    cwtMethod: "CWT: complex Morlet B=1.5, C=1.0; log amplitude, robust 2–98% colour limits. Convolution boundaries are not physiology.",
  },
};

let data;
let language = "ru";
const workers = { a: null, d: null };
const requestIds = { a: 0, d: 0 };
const lastResults = { a: null, d: null };
const byId = (id) => document.getElementById(id);
const t = (key) => TEXT[language][key] ?? TEXT.en[key] ?? key;
const fmt = (value, digits = 3) => value === null || value === undefined ? "—" : new Intl.NumberFormat(language === "ru" ? "ru-RU" : "en-US", { maximumFractionDigits: digits }).format(value);
const esc = (value) => String(value).replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[character]));

function applyLanguage() {
  document.querySelectorAll("[data-seeg-i18n]").forEach((element) => { element.textContent = t(element.dataset.seegI18n); });
  for (const panel of ["a", "d"]) {
    if (lastResults[panel]) {
      renderMarkers(panel, lastResults[panel].channel);
      byId(`cwt-${panel}-status`).textContent = `${t("done")}: ${lastResults[panel].channel.id}`;
    }
  }
  if (data) renderRawTraces();
}

function channelById(id) {
  return data.channels.find((channel) => channel.id === id);
}

function roleLabel(channel) {
  const roles = [];
  if (channel.a_earliest) roles.push("A earliest");
  if (channel.a_prior) roles.push("A prior");
  if (channel.d_onset_seconds !== null && channel.d_onset_seconds !== undefined) roles.push("D");
  return roles.length ? ` · ${roles.join("/")}` : "";
}

function populateChannels() {
  const multi = byId("seeg-channels");
  multi.innerHTML = data.channels.map((channel) => `<option value="${esc(channel.id)}">${esc(channel.id)}${roleLabel(channel)}</option>`).join("");
  const defaults = ["EEG R1", "EEG FD1", "EEG PA9", "EEG PM3"].filter((name) => data.channels.some((channel) => channel.id === name));
  for (const option of multi.options) option.selected = defaults.includes(option.value);
  for (const panel of ["a", "d"]) {
    const names = panel === "a" ? data.channels.map((channel) => channel.id) : data.d_order;
    byId(`cwt-${panel}-channel`).innerHTML = names.map((name) => `<option value="${esc(name)}">${esc(name)}${roleLabel(channelById(name))}</option>`).join("");
  }
  byId("cwt-a-channel").value = data.channels.some((channel) => channel.id === "EEG R1") ? "EEG R1" : data.channels[0].id;
  byId("cwt-d-channel").value = data.d_order.includes("EEG PA9") ? "EEG PA9" : data.d_order[0];
}

function robustStats(values) {
  const sorted = Float64Array.from(values).sort();
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  const deviations = sorted.map((value) => Math.abs(value - median)).sort();
  const mad = deviations.length % 2 ? deviations[middle] : (deviations[middle - 1] + deviations[middle]) / 2;
  return { median, scale: Math.max(1.4826 * mad, 1e-9) };
}

function renderRawTraces() {
  if (!data) return;
  const selected = [...byId("seeg-channels").selectedOptions].map((option) => option.value).slice(0, 6);
  const start = Math.max(data.window.start_seconds, Number(byId("seeg-start").value));
  const end = Math.min(data.window.end_seconds, Number(byId("seeg-end").value));
  if (!selected.length || !(end > start)) {
    byId("seeg-trace").innerHTML = `<text x="500" y="210" text-anchor="middle" fill="var(--muted)">—</text>`;
    return;
  }
  const sfreq = data.window.sfreq;
  const first = Math.max(0, Math.ceil((start - data.window.start_seconds) * sfreq));
  const last = Math.min(data.channels[0].sample_count - 1, Math.floor((end - data.window.start_seconds) * sfreq));
  const left = 120;
  const right = 970;
  const top = 28;
  const laneHeight = 330 / selected.length;
  const mode = byId("seeg-display").value;
  const lines = [];
  const labels = [];
  selected.forEach((name, lane) => {
    const channel = channelById(name);
    const segment = channel.values_uv.slice(first, last + 1);
    const stats = robustStats(segment);
    const scaled = segment.map((value) => mode === "robust" ? (value - stats.median) / stats.scale : value);
    const maximum = Math.max(...scaled.map((value) => Math.abs(value)), 1e-9);
    const centerY = top + laneHeight * (lane + 0.5);
    const stride = Math.max(1, Math.floor(scaled.length / 1200));
    const points = [];
    for (let index = 0; index < scaled.length; index += stride) {
      const time = data.window.start_seconds + (first + index) / sfreq;
      const x = left + (time - start) / (end - start) * (right - left);
      const y = centerY - scaled[index] / maximum * laneHeight * 0.38;
      points.push(`${points.length ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`);
    }
    const color = ["#dc267f", "#315dce", "#008a5b", "#d96b00", "#7451a6", "#168c96"][lane];
    lines.push(`<path d="${points.join(" ")}" fill="none" stroke="${color}" stroke-width="1.1" vector-effect="non-scaling-stroke"><title>${esc(name)}</title></path>`);
    labels.push(`<text x="8" y="${centerY}" fill="var(--text)" font-size="12">${esc(name)}</text><text x="8" y="${centerY + 16}" fill="var(--muted)" font-size="9">${mode === "robust" ? "robust z" : `µV, |max|=${fmt(maximum, 1)}`}</text>`);
    labels.push(`<line x1="${left}" y1="${centerY}" x2="${right}" y2="${centerY}" stroke="var(--border)" stroke-width="0.5" />`);
  });
  const eventX = left + (0 - start) / (end - start) * (right - left);
  const ticks = [-60, -40, -20, 0, 20].filter((value) => value >= start && value <= end).map((value) => {
    const x = left + (value - start) / (end - start) * (right - left);
    return `<text x="${x}" y="400" text-anchor="middle" fill="var(--muted)" font-size="11">${value} s</text>`;
  }).join("");
  byId("seeg-trace").innerHTML = `${labels.join("")}${lines.join("")}<line x1="${eventX}" y1="15" x2="${eventX}" y2="375" stroke="#008b8b" stroke-width="1.5" stroke-dasharray="5 4"/>${ticks}`;
  byId("seeg-trace-caption").innerHTML = `${t("rawCaption")}<br><span class="source" title="${t("rawSource")}">${t("rawSource")}</span>`;
}

function frequencySettings() {
  const minimum = Number(byId("cwt-freq-min").value);
  const maximum = Number(byId("cwt-freq-max").value);
  const count = Math.round(Number(byId("cwt-freq-bins").value));
  if (!(minimum > 0 && maximum > minimum && maximum < data.window.sfreq / 2 && count >= 16 && count <= 64)) {
    throw new RangeError(t("invalidRange"));
  }
  return logarithmicFrequencies(minimum, maximum, count);
}

function computeCwt(panel) {
  if (!data) return;
  let frequencies;
  try {
    frequencies = frequencySettings();
  } catch (error) {
    byId(`cwt-${panel}-status`).textContent = error.message;
    return;
  }
  const channel = channelById(byId(`cwt-${panel}-channel`).value);
  workers[panel]?.terminate();
  const id = ++requestIds[panel];
  const worker = new Worker("js/wavelet-worker.js", { type: "module" });
  workers[panel] = worker;
  byId(`cwt-${panel}-status`).textContent = `${t("computing")}: ${channel.id}`;
  delete byId(`cwt-${panel}-canvas`).dataset.computed;
  byId(`cwt-${panel}-progress`).value = 0;
  byId(`compute-cwt-${panel}`).disabled = true;
  worker.onmessage = (event) => {
    if (event.data.id !== id) return;
    if (event.data.progress !== undefined) {
      byId(`cwt-${panel}-progress`).value = event.data.progress;
      return;
    }
    byId(`compute-cwt-${panel}`).disabled = false;
    if (event.data.error) {
      byId(`cwt-${panel}-status`).textContent = `${t("error")}: ${event.data.error}`;
      return;
    }
    const result = { ...event.data.result, channel };
    lastResults[panel] = result;
    renderCwt(panel, result);
    byId(`cwt-${panel}-status`).textContent = `${t("done")}: ${channel.id}`;
    byId(`cwt-${panel}-progress`).value = 1;
    byId(`cwt-${panel}-canvas`).dataset.computed = "true";
  };
  worker.onerror = (event) => {
    byId(`compute-cwt-${panel}`).disabled = false;
    byId(`cwt-${panel}-status`).textContent = `${t("error")}: ${event.message}`;
  };
  worker.postMessage({ id, values: Float64Array.from(channel.values_uv), sfreq: data.window.sfreq, frequencies });
}

const COLOR_STOPS = [
  [0, 0, 4], [40, 11, 84], [86, 28, 129], [137, 49, 125], [183, 65, 105], [221, 87, 70], [245, 132, 38], [252, 194, 100], [252, 255, 164],
];

function colorFor(value) {
  const scaled = Math.max(0, Math.min(0.999, value)) * (COLOR_STOPS.length - 1);
  const index = Math.floor(scaled);
  const fraction = scaled - index;
  const left = COLOR_STOPS[index];
  const right = COLOR_STOPS[Math.min(index + 1, COLOR_STOPS.length - 1)];
  return left.map((channel, axis) => Math.round(channel + (right[axis] - channel) * fraction));
}

function drawMarker(context, x, color, dashed = true) {
  context.save();
  context.strokeStyle = color;
  context.lineWidth = 1.5;
  if (dashed) context.setLineDash([5, 4]);
  context.beginPath();
  context.moveTo(x, 24);
  context.lineTo(x, 306);
  context.stroke();
  context.restore();
}

function markerX(time) {
  return 70 + (time - data.window.start_seconds) / (data.window.end_seconds - data.window.start_seconds) * 870;
}

function renderCwt(panel, result) {
  const canvas = byId(`cwt-${panel}-canvas`);
  const context = canvas.getContext("2d");
  const styles = getComputedStyle(document.documentElement);
  context.fillStyle = styles.getPropertyValue("--surface");
  context.fillRect(0, 0, canvas.width, canvas.height);
  const offscreen = document.createElement("canvas");
  offscreen.width = result.width;
  offscreen.height = result.height;
  const offContext = offscreen.getContext("2d");
  const image = offContext.createImageData(result.width, result.height);
  for (let band = 0; band < result.height; band += 1) {
    const outputBand = result.height - 1 - band;
    for (let time = 0; time < result.width; time += 1) {
      const value = (result.power[band * result.width + time] - result.low) / (result.high - result.low);
      const [red, green, blue] = colorFor(value);
      const offset = (outputBand * result.width + time) * 4;
      image.data[offset] = red;
      image.data[offset + 1] = green;
      image.data[offset + 2] = blue;
      image.data[offset + 3] = 255;
    }
  }
  offContext.putImageData(image, 0, 0);
  context.imageSmoothingEnabled = true;
  context.drawImage(offscreen, 70, 24, 870, 282);
  context.fillStyle = styles.getPropertyValue("--text");
  context.font = "11px system-ui";
  context.textAlign = "center";
  for (const time of [-60, -40, -20, 0, 20]) {
    context.fillText(`${time} s`, markerX(time), 330);
  }
  context.fillText(t("time"), 505, 352);
  context.textAlign = "right";
  for (const frequency of [2, 5, 10, 20, 50, 100]) {
    if (frequency < result.frequencies[0] || frequency > result.frequencies[result.frequencies.length - 1]) continue;
    const low = Math.log(result.frequencies[0]);
    const high = Math.log(result.frequencies[result.frequencies.length - 1]);
    const y = 306 - (Math.log(frequency) - low) / (high - low) * 282;
    context.fillText(`${frequency}`, 62, y + 4);
  }
  context.save();
  context.translate(16, 165);
  context.rotate(-Math.PI / 2);
  context.textAlign = "center";
  context.fillText(t("frequency"), 0, 0);
  context.restore();
  context.textAlign = "left";
  context.fillText(`${t("power")}: ${fmt(result.low, 2)}…${fmt(result.high, 2)}`, 70, 16);

  if (panel === "d") {
    const washoutX = markerX(data.window.washout_end_seconds);
    context.save();
    context.fillStyle = "rgba(128,128,128,.25)";
    context.fillRect(70, 24, Math.max(0, washoutX - 70), 282);
    context.restore();
    drawMarker(context, markerX(0), "#00b8b8");
    if (result.channel.d_onset_seconds !== null) drawMarker(context, markerX(result.channel.d_onset_seconds), "#ffffff");
    if (result.channel.d_peak_time_seconds !== null) drawMarker(context, markerX(result.channel.d_peak_time_seconds), "#ffe119");
  } else {
    for (const [onset] of data.annotations) drawMarker(context, markerX(onset - data.event.time_seconds), "#00b8b8");
    drawMarker(context, markerX(data.a_earliest_latency_seconds), "#ffe119");
    if (result.channel.a_onset_seconds !== null) drawMarker(context, markerX(result.channel.a_onset_seconds), "#ffffff");
  }
  renderMarkers(panel, result.channel);
}

function markerCard(label, value, source) {
  return `<div class="marker-card"><span>${label}</span><strong>${value}</strong><small>${esc(source)}</small></div>`;
}

function renderMarkers(panel, channel) {
  if (panel === "d") {
    byId("cwt-d-markers").innerHTML = [
      markerCard(t("markerEvent"), "0 s", data.sources.edf_analysis),
      markerCard(t("markerOnset"), channel.d_onset_seconds === null ? t("noOnset") : `${fmt(channel.d_onset_seconds, 5)} s`, data.sources.reservoir),
      markerCard(t("markerPeak"), channel.d_peak_time_seconds === null ? "—" : `${fmt(channel.d_peak_time_seconds, 5)} s`, data.sources.reservoir),
      markerCard(t("markerPeakScore"), channel.d_peak_score === null ? "—" : fmt(channel.d_peak_score, 4), data.sources.reservoir),
      markerCard(t("markerWashout"), `${fmt(data.window.washout_end_seconds, 6)} s`, data.sources.reservoir),
    ].join("");
  } else {
    const annotations = data.annotations.map(([onset, label]) => markerCard(`${t("markerEvent")}: ${esc(label)}`, `${fmt(onset - data.event.time_seconds, 4)} s`, data.sources.edf_analysis)).join("");
    byId("cwt-a-markers").innerHTML = annotations + [
      markerCard(t("markerEarliest"), `${fmt(data.a_earliest_latency_seconds, 5)} s`, data.sources.edf_analysis),
      markerCard(t("markerRecruitment"), channel.a_onset_seconds === null ? "—" : `${fmt(channel.a_onset_seconds, 5)} s`, data.sources.edf_analysis),
    ].join("");
  }
}

function bind() {
  byId("seeg-channels").addEventListener("change", (event) => {
    const selected = [...event.target.selectedOptions];
    if (selected.length > 6) selected.at(-1).selected = false;
    renderRawTraces();
  });
  for (const id of ["seeg-start", "seeg-end", "seeg-display"]) byId(id).addEventListener("input", renderRawTraces);
  for (const panel of ["a", "d"]) {
    byId(`compute-cwt-${panel}`).addEventListener("click", () => computeCwt(panel));
    byId(`cwt-${panel}-channel`).addEventListener("change", () => computeCwt(panel));
  }
  document.addEventListener("lab-language", (event) => {
    language = event.detail;
    applyLanguage();
  });
}

export function initSeegWavelet() {
  bind();
  applyLanguage();
  fetch("data/seeg-wavelet.json")
    .then((response) => {
      if (!response.ok) throw new Error(`${response.status}: seeg-wavelet.json`);
      return response.json();
    })
    .then((payload) => {
      if (payload.wavelet_precomputed) throw new Error("Expected raw sEEG only");
      data = payload;
      populateChannels();
      renderRawTraces();
      byId("cwt-a-status").textContent = t("statusIdle");
      byId("cwt-d-status").textContent = t("statusIdle");
      window.setTimeout(() => computeCwt("a"), 0);
    })
    .catch((error) => {
      byId("cwt-a-status").textContent = `${t("error")}: ${error.message}`;
      byId("cwt-d-status").textContent = `${t("error")}: ${error.message}`;
    });
}
