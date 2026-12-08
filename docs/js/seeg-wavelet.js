// Section: raw sEEG traces, CWT scalograms and band power as one synchronized subplot stack.
import { logarithmicFrequencies, coneOfInfluenceSeconds, bandPowerSeries, globalSpectrum, percentileLimits, scaleToFrequency, frequencyToScale, logTicks, MOTHER_WAVELETS } from "./wavelet-core.js";
import { createTimeAxis } from "./time-axis.js";
import { createPreprocessor, referenceLabel, robustAmplitude, REFERENCES, DETRENDS } from "./eeg-preprocess.js";
import { searchableListbox, dualRange } from "./controls.js";
import { colormap, cssVar, esc, prepareCanvas, linearScale, bindTooltips, niceTicks } from "./chart-utils.js";
import { params, setParams, listParam, numberListParam, numberParam, registerState } from "./url-state.js";

const TEXT = {
  ru: {
    title: "sEEG и синхронное wavelet-преобразование", lead: "Трассы, CWT-скалограммы и мощность по диапазонам на одной общей оси времени.",
    runtimeNotice: "CWT вычисляется в вашем браузере в Web Worker один раз на всё окно −60…+20 с и кэшируется; масштабирование только перерисовывает. Заранее рассчитанных wavelet-карт нет.",
    channels: "Каналы (до 12)", searchChannels: "Поиск канала", selectGroup: "выбрать ствол", selectedCount: "Выбрано",
    displayMode: "Масштаб трассы", robust: "Robust z по окну", microvolts: "Микровольты", gain: "Усиление", commonScale: "Общая шкала амплитуды",
    bandpass: "Полосовой фильтр", bpLow: "Нижняя, Гц", bpHigh: "Верхняя, Гц",
    preprocessing: "Предобработка", reference: "Референс", rerefNone: "Исходный (referential)", rerefCar: "Общий средний (CAR)", rerefShaft: "Средний по стволу", rerefBipolar: "Биполярный (соседний контакт)",
    detrendLabel: "Тренд", detrendNone: "Без удаления", detrendMean: "Удалить среднее (DC)", detrendLinear: "Удалить линейный тренд",
    notchLabel: "Режекция сети", notchOff: "Выкл.", harmonicsLabel: "Гармоники", outliersLabel: "Устойчивая амплитуда (99,5 %)", presetLabel: "Клинический вид",
    reref_car: "вычтен общий средний (CAR)", reref_shaft: "вычтен средний по стволу", reref_bipolar: "биполярный монтаж: контакт − соседний контакт того же ствола",
    detrend_mean: "удалено среднее", detrend_linear: "удалён линейный тренд", notchCaption: "режекторный фильтр {f} Гц{h} (Q = 30, нулевая фаза)", withHarmonics: " и гармоники",
    rawSignal: "исходный сигнал", preprocessShared: "Та же предобработка используется для CWT, band power, спектра и readout; экспортированные данные не меняются.",
    outlierCaption: "Высота дорожки — по 99,5-му перцентилю |z|, поэтому одиночный артефакт не сжимает трассу; пики обрезаются границей дорожки.",
    db4Caption: "db4 — ортогональный вейвлет Добеши (8 коэффициентов); здесь его ψ(t), полученная каскадным алгоритмом, используется как материнский вейвлет непрерывного преобразования (центральная частота 0,714). Он вещественный и несимметричный: мощность осциллирует, пики немного сдвинуты относительно событий, а частотное разрешение грубое (для синуса 20 Гц максимум размыт примерно на 13–25 Гц). Для оценки частоты предпочтителен Morlet.",
    freqMin: "Минимум, Гц", freqMax: "Максимум, Гц", scaleMin: "Масштаб a, мин", scaleMax: "Масштаб a, макс", scaleAxis: "Масштаб a, отсчёты", invalidScale: "Масштаб: 0 < a_min < a_max", scaleNote: "Строки — частоты; масштаб a = C·fs/f (C = {c}, fs = {fs} Гц), как pywt.scale2frequency. Ось слева — частота, справа — масштаб.", freqBins: "Число частот", motherWavelet: "Материнский вейвлет",
    clip: "Обрезка цветовой шкалы, %", coi: "Конус влияния (COI)", allScalograms: "Скалограмма для каждого выбранного канала",
    reset: "Сброс масштаба", play: "▶ Проигрывать", pause: "❚❚ Пауза", speed: "Скорость", window: "Видимое окно, с от события",
    statusIdle: "Ожидание: секция загрузится при прокрутке", loading: "Загрузка сырых sEEG…", computing: "CWT вычисляется", queued: "в очереди",
    done: "CWT в кэше", error: "Ошибка", invalidRange: "Некорректный диапазон: 0 < min < max < 128 Гц; 16–64 частот",
    invalidBand: "Фильтр: 0 < нижняя < верхняя < 128 Гц",
    stackLabel: "Синхронные графики: колесо — масштаб, перетаскивание — сдвиг, Shift+перетаскивание — выбор интервала, двойной щелчок — сброс, щелчок по трассе — активный канал",
    traces: "Трассы", cwt: "CWT", bands: "Мощность по диапазонам, дБ отн. медианы", overview: "Обзор −60…+20 с: тяните окно; нижняя дорожка — интервалы A и B",
    frequency: "Частота, Гц", time: "Время от события, с", power: "log10 амплитуды CWT",
    caption: "Время относительно аннотированного события 10396.445 с (0 с). Линии: бирюзовые — EDF+ аннотации, жёлтая — глобальное τmin, оранжевая — recruitment latency канала. Штриховка — конус влияния: края окна свёртки не интерпретируются как физиология. Отображение не является новой детекцией.",
    filterCaption: "полосовой Butterworth 2-го порядка HP {lo} Гц + LP {hi} Гц (нулевая фаза)",
    markerEvent: "EDF+ annotation", markerRecruitment: "Recruitment latency канала", markerEarliest: "Глобальное τmin",
    active: "Активный канал", collapse: "Свернуть", expand: "Развернуть",
    spectrumTitle: "Глобальный wavelet-спектр активного канала", spectrumLead: "Средняя мощность по времени для двух интервалов. Интервалы перетаскиваются на нижней дорожке обзора или задаются ползунками.",
    intervalA: "Интервал A (фон), с", intervalB: "Интервал B (иктальный), с", spectrumTable: "Таблица спектра", difference: "B − A, дБ",
    noCwt: "CWT ещё не вычислен",
    rawSource: "seeg_agent_output/.../analysis.json + model_result/..._model_result.json",
    shaft: "Ствол",
  },
  en: {
    title: "sEEG and synchronized wavelet transform", lead: "Traces, CWT scalograms and band power on one shared time axis.",
    runtimeNotice: "CWT is computed in your browser in a Web Worker once for the whole −60…+20 s window and cached; zooming only redraws. No wavelet maps are precomputed.",
    channels: "Channels (up to 12)", searchChannels: "Search channel", selectGroup: "select shaft", selectedCount: "Selected",
    displayMode: "Trace scale", robust: "Window robust z", microvolts: "Microvolts", gain: "Gain", commonScale: "Common amplitude scale",
    bandpass: "Band-pass filter", bpLow: "Low, Hz", bpHigh: "High, Hz",
    preprocessing: "Preprocessing", reference: "Reference", rerefNone: "Native (referential)", rerefCar: "Common average (CAR)", rerefShaft: "Shaft average", rerefBipolar: "Bipolar (neighbour contact)",
    detrendLabel: "Trend", detrendNone: "Keep", detrendMean: "Remove mean (DC)", detrendLinear: "Remove linear trend",
    notchLabel: "Mains notch", notchOff: "Off", harmonicsLabel: "Harmonics", outliersLabel: "Robust amplitude (99.5 %)", presetLabel: "Clinical view",
    reref_car: "common average subtracted (CAR)", reref_shaft: "shaft average subtracted", reref_bipolar: "bipolar montage: contact − neighbouring contact on the same shaft",
    detrend_mean: "mean removed", detrend_linear: "linear trend removed", notchCaption: "{f} Hz notch{h} (Q = 30, zero phase)", withHarmonics: " and harmonics",
    rawSignal: "raw signal", preprocessShared: "The same preprocessing feeds the CWT, band power, spectrum and readout; exported data are unchanged.",
    outlierCaption: "Lane height uses the 99.5th percentile of |z|, so a single artifact does not flatten the trace; peaks are clipped at the lane edge.",
    db4Caption: "db4 is the orthogonal Daubechies wavelet (8 taps); its ψ(t) from the cascade algorithm is used here as the mother wavelet of a continuous transform (centre frequency 0.714). It is real and asymmetric: power oscillates, peaks are slightly offset from events, and frequency resolution is coarse (a 20 Hz sine spreads over roughly 13–25 Hz). Prefer Morlet for frequency estimates.",
    freqMin: "Minimum, Hz", freqMax: "Maximum, Hz", scaleMin: "Scale a, min", scaleMax: "Scale a, max", scaleAxis: "Scale a, samples", invalidScale: "Scale: 0 < a_min < a_max", scaleNote: "Rows are frequencies; scale a = C·fs/f (C = {c}, fs = {fs} Hz), as pywt.scale2frequency. Left axis = frequency, right axis = scale.", freqBins: "Frequency bins", motherWavelet: "Mother wavelet",
    clip: "Colour clip, %", coi: "Cone of influence (COI)", allScalograms: "Scalogram for every selected channel",
    reset: "Reset zoom", play: "▶ Play", pause: "❚❚ Pause", speed: "Speed", window: "Visible window, s from event",
    statusIdle: "Waiting: the section loads when scrolled into view", loading: "Loading raw sEEG…", computing: "Computing CWT", queued: "queued",
    done: "CWT cached", error: "Error", invalidRange: "Invalid range: 0 < min < max < 128 Hz; 16–64 frequencies",
    invalidBand: "Filter: 0 < low < high < 128 Hz",
    stackLabel: "Synchronized plots: wheel zooms, drag pans, Shift+drag selects an interval, double-click resets, click a trace to make it active",
    traces: "Traces", cwt: "CWT", bands: "Band power, dB re median", overview: "Overview −60…+20 s: drag the window; bottom lane holds intervals A and B",
    frequency: "Frequency, Hz", time: "Time from event, s", power: "CWT log10 amplitude",
    caption: "Time relative to the annotated event at 10396.445 s (0 s). Lines: teal = EDF+ annotations, yellow = global τmin, orange = channel recruitment latency. Hatching = cone of influence: convolution edges are not physiology. This display is not a new detection.",
    filterCaption: "2nd-order Butterworth band-pass HP {lo} Hz + LP {hi} Hz (zero phase)",
    markerEvent: "EDF+ annotation", markerRecruitment: "Channel recruitment latency", markerEarliest: "Global τmin",
    active: "Active channel", collapse: "Collapse", expand: "Expand",
    spectrumTitle: "Global wavelet spectrum of the active channel", spectrumLead: "Time-averaged power for two intervals. Drag the intervals on the overview's bottom lane or set them with the sliders.",
    intervalA: "Interval A (baseline), s", intervalB: "Interval B (ictal), s", spectrumTable: "Spectrum table", difference: "B − A, dB",
    noCwt: "CWT not computed yet",
    rawSource: "seeg_agent_output/.../analysis.json + model_result/..._model_result.json",
    shaft: "Shaft",
  },
};

const LANE_COLORS = ["#dc267f", "#315dce", "#008a5b", "#d96b00", "#7451a6", "#168c96", "#a0700b", "#c2185b", "#2e7d32", "#795548", "#1565c0", "#6a1b9a"];
const GUTTER_LEFT = 116;
const GUTTER_RIGHT = 104; // room for the scale axis and the colour bar
const MAX_CHANNELS = 12;
const CACHE_SIZE = 12;
const MOTHERS = ["cmor1.5-1.0", "mexh", "gaus1", "db4"];
const BAND_LABELS = { delta: "δ", theta: "θ", alpha: "α", beta: "β", gamma: "γ", hfo: "HFO" };

let data;
let loadPromise = null;
let language = "ru";
let worker = null;
let running = null;
const queue = [];
let computations = 0;
const cache = new Map();
let preprocessor = null;
const collapsed = new Set();
let channelList;
let windowControl;
let intervalControls = {};
let frame = 0;
let playing = null;
let hover = null;
let drag = null;
const pending = [];

const DEFAULTS = {
  channels: ["EEG R1", "EEG FD1", "EEG PA9", "EEG PM3"], active: "EEG R1", t: [-60, 20], mother: "cmor1.5-1.0",
  fmin: 2, fmax: 100, bins: 40, display: "robust", gain: 1, common: false, bp: false, bpLow: 1, bpHigh: 70,
  reref: "none", detrend: "linear", notch: 50, harmonics: true, outliers: true,
  clip: 2, coi: true, all: false, intervalA: [-60, -30], intervalB: [0, 7], speed: 1,
};
const S = readState();

const byId = (id) => document.getElementById(id);
const t = (key) => TEXT[language][key] ?? TEXT.en[key] ?? key;
const fmt = (value, digits = 3) => value === null || value === undefined || Number.isNaN(value) ? "—" : new Intl.NumberFormat(language === "ru" ? "ru-RU" : "en-US", { maximumFractionDigits: digits }).format(value);
const shaftOf = (id) => id.replace(/^EEG\s+/, "").replace(/\d+$/, "");

function readState() {
  const search = params();
  const state = structuredClone(DEFAULTS);
  state.channels = listParam(search, "sch", state.channels).slice(0, MAX_CHANNELS);
  state.active = search.get("sact") ?? state.active;
  state.t = numberListParam(search, "st", state.t);
  state.mother = MOTHERS.includes(search.get("smo")) ? search.get("smo") : state.mother;
  const [fmin, fmax, bins] = numberListParam(search, "sf", [state.fmin, state.fmax, state.bins]);
  Object.assign(state, { fmin, fmax, bins });
  state.display = search.get("sdi") === "uv" ? "uv" : "robust";
  state.gain = numberParam(search, "sga", state.gain, 0.25, 8);
  state.common = search.get("sco") === "1";
  if (search.has("sbp")) {
    const [low, high] = numberListParam(search, "sbp", [state.bpLow, state.bpHigh]);
    Object.assign(state, { bp: true, bpLow: low, bpHigh: high });
  }
  if (REFERENCES.includes(search.get("srr"))) state.reref = search.get("srr");
  if (DETRENDS.includes(search.get("sdt"))) state.detrend = search.get("sdt");
  if (search.has("snt")) state.notch = [0, 50, 60].includes(Number(search.get("snt"))) ? Number(search.get("snt")) : state.notch;
  state.harmonics = search.get("snh") !== "0";
  state.outliers = search.get("sou") !== "0";
  state.clip = numberParam(search, "scl", state.clip, 0, 20);
  state.coi = search.get("scoi") !== "0";
  state.all = search.get("sall") === "1";
  state.intervalA = numberListParam(search, "sia", state.intervalA);
  state.intervalB = numberListParam(search, "sib", state.intervalB);
  return state;
}

function updateUrl() {
  setParams({
    sch: S.channels, sact: S.active, st: S.t.map((value) => value.toFixed(3)), smo: S.mother,
    sf: [S.fmin, S.fmax, S.bins], sdi: S.display, sga: S.gain, sco: S.common ? "1" : null,
    sbp: S.bp ? [S.bpLow, S.bpHigh] : null, scl: S.clip, scoi: S.coi ? null : "0", sall: S.all ? "1" : null,
    sia: S.intervalA, sib: S.intervalB,
    srr: S.reref === "none" ? null : S.reref, sdt: S.detrend === "linear" ? null : S.detrend,
    snt: S.notch === 50 ? null : String(S.notch), snh: S.harmonics ? null : "0", sou: S.outliers ? null : "0",
  });
}

registerState("seeg", () => ({ ...structuredClone(S), cwt_cache_entries: cache.size, cwt_computations: computations }));

// ---------------------------------------------------------------- data & CWT cache

function channelById(id) {
  return data?.channels.find((channel) => channel.id === id);
}

function frequencySettings() {
  if (!(S.fmin > 0 && S.fmax > S.fmin && S.fmax < data.window.sfreq / 2 && S.bins >= 16 && S.bins <= 64)) throw new RangeError(t("invalidRange"));
  return logarithmicFrequencies(S.fmin, S.fmax, Math.round(S.bins));
}

// The filter is part of the key: the CWT is computed on the same (optionally band-passed) signal as the traces.
const pipelineKey = () => `${S.reref}|${S.detrend}|${S.notch ? `${S.notch}${S.harmonics ? "h" : ""}` : "0"}|${S.bp ? `${S.bpLow}-${S.bpHigh}` : "raw"}`;
const cacheKey = (id) => `${id}|${S.mother}|${S.fmin}|${S.fmax}|${Math.round(S.bins)}|${pipelineKey()}`;

function cacheGet(id) {
  const key = cacheKey(id);
  if (!cache.has(key)) return null;
  const entry = cache.get(key);
  cache.delete(key);
  cache.set(key, entry);
  return entry;
}

function neededChannels() {
  return S.all ? [...S.channels] : [S.active];
}

function ensureWorker() {
  if (worker) return;
  worker = new Worker("js/wavelet-worker.js", { type: "module" });
  worker.onmessage = (event) => {
    if (!running || event.data.id !== running.id) return;
    if (event.data.progress !== undefined) {
      byId("cwt-progress").value = event.data.progress;
      return;
    }
    const job = running;
    running = null;
    if (event.data.error) {
      byId("cwt-status").textContent = `${t("error")}: ${event.data.error}`;
    } else {
      const result = event.data.result;
      cache.set(job.key, { ...result, channel: job.channel });
      while (cache.size > CACHE_SIZE) cache.delete(cache.keys().next().value);
      computations += 1;
      byId("seeg-stack").dataset.cwtComputations = String(computations);
    }
    pump();
    scheduleRender();
  };
  worker.onerror = (event) => {
    running = null;
    byId("cwt-status").textContent = `${t("error")}: ${event.message}`;
  };
}

let jobId = 0;
function pump() {
  updateStatus();
  if (running || !queue.length) return;
  const job = queue.shift();
  if (cache.has(job.key)) { pump(); return; }
  const channel = channelById(job.channel);
  running = { ...job, id: ++jobId };
  byId("cwt-progress").value = 0;
  updateStatus();
  worker.postMessage({ id: running.id, values: Float64Array.from(displaySignal(channel)), sfreq: data.window.sfreq, frequencies: job.frequencies, mother: job.mother });
}

function requestCwt() {
  if (!data) return;
  let frequencies;
  try {
    frequencies = frequencySettings();
  } catch (error) {
    byId("cwt-status").textContent = error.message;
    return;
  }
  ensureWorker();
  queue.length = 0;
  for (const id of neededChannels()) {
    const key = cacheKey(id);
    if (cache.has(key) || running?.key === key) continue;
    queue.push({ key, channel: id, frequencies, mother: S.mother });
  }
  pump();
}

function updateStatus() {
  const status = byId("cwt-status");
  if (!data) return;
  const missing = neededChannels().filter((id) => !cache.has(cacheKey(id)));
  byId("seeg-stack").dataset.cwtPending = String(missing.length);
  if (running) {
    status.textContent = `${t("computing")}: ${running.channel}${queue.length ? ` · ${queue.length} ${t("queued")}` : ""}`;
  } else if (!missing.length) {
    status.textContent = `${t("done")}: ${neededChannels().join(", ")}`;
    byId("cwt-progress").value = 1;
  }
}

// Preprocessed signal shared by traces, overview, readout, CWT and band power.
function displaySignal(channel) {
  preprocessor ??= createPreprocessor(data.channels, data.window.sfreq);
  return preprocessor.process(channel, S);
}

function robustStats(values, first, last) {
  const stride = Math.max(1, Math.floor((last - first + 1) / 4000));
  const sample = [];
  for (let index = first; index <= last; index += stride) sample.push(values[index]);
  sample.sort((a, b) => a - b);
  const median = sample[Math.floor(sample.length / 2)];
  const deviations = sample.map((value) => Math.abs(value - median)).sort((a, b) => a - b);
  return { median, scale: Math.max(1.4826 * deviations[Math.floor(deviations.length / 2)], 1e-9) };
}

function entryExtras(entry) {
  if (!entry.bandSeries) entry.bandSeries = bandPowerSeries(entry.power, entry.width, entry.frequencies);
  const clipKey = String(S.clip);
  entry.limits ??= {};
  entry.limits[clipKey] ??= percentileLimits(entry.power, S.clip, 100 - S.clip);
  return entry;
}

// ---------------------------------------------------------------- geometry

function plotWidth() {
  return Math.max(200, byId("seeg-stack").clientWidth);
}

function axis() {
  const width = plotWidth();
  return createTimeAxis({ domain: S.t, range: [GUTTER_LEFT, width - GUTTER_RIGHT], limits: [data.window.start_seconds, data.window.end_seconds], minSpan: 0.1 });
}

const sampleAt = (time) => Math.round((time - data.window.start_seconds) * data.window.sfreq);

function scheduleRender() {
  if (frame) return;
  frame = requestAnimationFrame(() => { frame = 0; render(); });
}

function drawVerticalMarkers(context, ax, top, bottom, channel) {
  const lines = data.annotations.map(([onset]) => [onset - data.event.time_seconds, "#00b8b8", [5, 4]]);
  lines.push([data.a_earliest_latency_seconds, "#e6c200", []]);
  if (channel?.a_onset_seconds !== null && channel?.a_onset_seconds !== undefined) lines.push([channel.a_onset_seconds, "#f08a00", [2, 3]]);
  for (const [time, color, dash] of lines) {
    if (time < ax.domain[0] || time > ax.domain[1]) continue;
    context.save();
    context.strokeStyle = color;
    context.lineWidth = 1.5;
    context.setLineDash(dash);
    context.beginPath();
    context.moveTo(ax.toX(time), top);
    context.lineTo(ax.toX(time), bottom);
    context.stroke();
    context.restore();
  }
}

function drawTimeGrid(context, ax, top, bottom, labelsY) {
  context.save();
  context.strokeStyle = cssVar("--border");
  context.fillStyle = cssVar("--muted");
  context.font = "11px system-ui";
  context.textAlign = "center";
  context.lineWidth = 0.6;
  for (const tick of ax.ticks(9)) {
    const x = ax.toX(tick);
    context.beginPath();
    context.moveTo(x, top);
    context.lineTo(x, bottom);
    context.stroke();
    if (labelsY !== null) context.fillText(`${fmt(tick, 2)}`, x, labelsY);
  }
  context.restore();
}

// ---------------------------------------------------------------- rows

function traceLayout() {
  const lanes = Math.max(1, S.channels.length);
  const height = Math.max(180, lanes * 44 + 42);
  return { height, top: 10, laneHeight: (height - 42) / lanes, bottom: height - 32 };
}

function renderTraces(ax) {
  const row = byId("seeg-row-traces");
  const canvas = row.querySelector("canvas");
  const width = plotWidth();
  const layout = traceLayout();
  const context = prepareCanvas(canvas, width, layout.height);
  context.fillStyle = cssVar("--surface");
  context.fillRect(0, 0, width, layout.height);
  drawTimeGrid(context, ax, layout.top, layout.bottom, layout.bottom + 16);
  const first = Math.max(0, sampleAt(ax.domain[0]));
  const last = Math.min(data.channels[0].sample_count - 1, sampleAt(ax.domain[1]));
  const lanes = S.channels.map((id) => {
    const channel = channelById(id);
    const values = displaySignal(channel);
    const stats = S.display === "robust" ? robustStats(values, first, last) : { median: 0, scale: 1 };
    let maximum = 1e-9;
    if (S.outliers) {
      maximum = robustAmplitude(values, first, last, stats.median, stats.scale);
    } else {
      const stride = Math.max(1, Math.floor((last - first) / 3000));
      for (let index = first; index <= last; index += stride) maximum = Math.max(maximum, Math.abs((values[index] - stats.median) / stats.scale));
    }
    return { channel, values, stats, maximum };
  });
  const commonMax = Math.max(...lanes.map((lane) => lane.maximum), 1e-9);
  const plotLeft = ax.range[0];
  const plotRight = ax.range[1];
  const samplesPerPixel = (last - first + 1) / (plotRight - plotLeft);
  lanes.forEach((lane, index) => {
    const centerY = layout.top + layout.laneHeight * (index + 0.5);
    const isActive = lane.channel.id === S.active;
    const norm = S.common ? commonMax : lane.maximum;
    const amplitude = layout.laneHeight * 0.45 * S.gain / norm;
    const color = LANE_COLORS[index % LANE_COLORS.length];
    if (isActive) {
      context.fillStyle = cssVar("--accent-soft");
      context.fillRect(plotLeft, centerY - layout.laneHeight / 2, plotRight - plotLeft, layout.laneHeight);
    }
    context.strokeStyle = cssVar("--border");
    context.lineWidth = 0.5;
    context.beginPath();
    context.moveTo(plotLeft, centerY);
    context.lineTo(plotRight, centerY);
    context.stroke();
    context.save();
    context.beginPath();
    context.rect(plotLeft, centerY - layout.laneHeight / 2, plotRight - plotLeft, layout.laneHeight);
    context.clip();
    context.strokeStyle = color;
    context.lineWidth = 1;
    context.beginPath();
    const y = (value) => centerY - (value - lane.stats.median) / lane.stats.scale * amplitude;
    if (samplesPerPixel <= 1.5) {
      for (let index = first; index <= last; index += 1) {
        const x = ax.toX(data.window.start_seconds + index / data.window.sfreq);
        if (index === first) context.moveTo(x, y(lane.values[index])); else context.lineTo(x, y(lane.values[index]));
      }
    } else {
      // Min/max per pixel column keeps spikes visible when zoomed out.
      for (let px = Math.floor(plotLeft); px < plotRight; px += 1) {
        const a = Math.max(first, Math.floor(first + (px - plotLeft) * samplesPerPixel));
        const b = Math.min(last, Math.floor(first + (px + 1 - plotLeft) * samplesPerPixel));
        let low = Infinity;
        let high = -Infinity;
        for (let index = a; index <= b; index += 1) {
          const value = lane.values[index];
          if (value < low) low = value;
          if (value > high) high = value;
        }
        if (!Number.isFinite(low)) continue;
        if (px === Math.floor(plotLeft)) context.moveTo(px + 0.5, y(low));
        context.lineTo(px + 0.5, y(low));
        context.lineTo(px + 0.5, y(high));
      }
    }
    context.stroke();
    context.restore();
    const onset = lane.channel.a_onset_seconds;
    if (onset !== null && onset >= ax.domain[0] && onset <= ax.domain[1]) {
      context.fillStyle = "#f08a00";
      const x = ax.toX(onset);
      context.beginPath();
      context.moveTo(x - 5, centerY - layout.laneHeight / 2 + 1);
      context.lineTo(x + 5, centerY - layout.laneHeight / 2 + 1);
      context.lineTo(x, centerY - layout.laneHeight / 2 + 8);
      context.fill();
    }
    context.fillStyle = isActive ? cssVar("--accent") : cssVar("--text");
    context.font = `${isActive ? "600 " : ""}12px system-ui`;
    context.textAlign = "left";
    context.fillText(`${isActive ? "▶ " : ""}${referenceLabel(lane.channel, data.channels, S.reref)}`, 8, centerY + 2);
    context.fillStyle = cssVar("--muted");
    context.font = "9px system-ui";
    context.fillText(S.display === "robust" ? "robust z" : `µV ±${fmt(norm / S.gain, 0)}`, 8, centerY + 14);
  });
  drawVerticalMarkers(context, ax, layout.top, layout.bottom, null);
  context.fillStyle = cssVar("--muted");
  context.font = "11px system-ui";
  context.textAlign = "right";
  context.fillText(t("time"), plotRight, layout.height - 2);
  row.dataset.t0 = ax.domain[0].toFixed(4);
  row.dataset.t1 = ax.domain[1].toFixed(4);
  row.dataset.lanes = String(lanes.length);
  row.setAttribute("aria-label", `${t("traces")}: ${S.channels.join(", ")}`);
}

let hatchPattern = null;
function hatch(context) {
  if (!hatchPattern) {
    const tile = document.createElement("canvas");
    tile.width = 8;
    tile.height = 8;
    const tileContext = tile.getContext("2d");
    tileContext.strokeStyle = "rgba(255,255,255,.55)";
    tileContext.lineWidth = 1.2;
    tileContext.beginPath();
    tileContext.moveTo(0, 8);
    tileContext.lineTo(8, 0);
    tileContext.stroke();
    hatchPattern = tileContext;
    hatchPattern.tile = tile;
  }
  return context.createPattern(hatchPattern.tile, "repeat");
}

const SCALOGRAM_HEIGHT = 210;

// Rows are log-spaced frequencies; row `band` fills [band, band + 1) of the image height,
// so a frequency maps to the centre of its (fractional) row.
function frequencyY(frequency, frequencies, top, height) {
  const n = frequencies.length;
  const low = Math.log(frequencies[0]);
  const high = Math.log(frequencies[n - 1]);
  const index = n > 1 ? (Math.log(frequency) - low) / (high - low) * (n - 1) : 0;
  return top + (1 - (index + 0.5) / n) * height;
}

function renderScalograms(ax) {
  const container = byId("seeg-scalogram-rows");
  const ids = neededChannels();
  const existing = new Map([...container.querySelectorAll(".sync-row")].map((element) => [element.dataset.channel, element]));
  for (const [id, element] of existing) if (!ids.includes(id)) element.remove();
  ids.forEach((id, index) => {
    let row = existing.get(id);
    if (!row) {
      row = document.createElement("div");
      row.className = "sync-row scalogram-row";
      row.dataset.row = "scalogram";
      row.dataset.channel = id;
      row.innerHTML = `<button type="button" class="row-toggle link-button"></button><canvas role="img"></canvas>`;
      row.querySelector(".row-toggle").addEventListener("click", (event) => {
        event.stopPropagation();
        if (collapsed.has(id)) collapsed.delete(id); else collapsed.add(id);
        scheduleRender();
      });
    }
    container.append(row);
    if (container.children[index] !== row) container.insertBefore(row, container.children[index]);
    const isCollapsed = collapsed.has(id);
    row.classList.toggle("collapsed", isCollapsed);
    row.querySelector(".row-toggle").textContent = `${isCollapsed ? "▸" : "▾"} ${t("cwt")} · ${id}`;
    row.querySelector(".row-toggle").setAttribute("aria-label", `${t(isCollapsed ? "expand" : "collapse")}: ${t("cwt")} ${id}`);
    row.dataset.t0 = ax.domain[0].toFixed(4);
    row.dataset.t1 = ax.domain[1].toFixed(4);
    const canvas = row.querySelector("canvas");
    canvas.setAttribute("aria-label", `${t("cwt")} ${id}, ${S.mother}, ${S.fmin}–${S.fmax} Hz`);
    if (isCollapsed) { canvas.hidden = true; return; }
    canvas.hidden = false;
    drawScalogram(canvas, ax, id);
  });
}

function drawScalogram(canvas, ax, id) {
  const width = plotWidth();
  const height = SCALOGRAM_HEIGHT;
  const top = 8;
  const plotHeight = height - 30;
  const context = prepareCanvas(canvas, width, height);
  context.fillStyle = cssVar("--surface");
  context.fillRect(0, 0, width, height);
  const entry = cacheGet(id);
  const [left, right] = ax.range;
  if (!entry) {
    canvas.dataset.computed = "false";
    context.fillStyle = cssVar("--muted");
    context.font = "13px system-ui";
    context.textAlign = "center";
    context.fillText(`${t("noCwt")} · ${id}`, (left + right) / 2, height / 2);
    return;
  }
  entryExtras(entry);
  const limits = entry.limits[String(S.clip)];
  const columns = Math.max(1, Math.round(right - left));
  const offscreen = document.createElement("canvas");
  offscreen.width = columns;
  offscreen.height = entry.height;
  const offContext = offscreen.getContext("2d");
  const image = offContext.createImageData(columns, entry.height);
  const lookup = colormap("inferno");
  const first = sampleAt(ax.domain[0]);
  const samplesPerColumn = (sampleAt(ax.domain[1]) - first) / columns;
  for (let column = 0; column < columns; column += 1) {
    const sample = Math.min(entry.width - 1, Math.max(0, Math.round(first + (column + 0.5) * samplesPerColumn)));
    for (let band = 0; band < entry.height; band += 1) {
      const value = (entry.power[band * entry.width + sample] - limits.low) / (limits.high - limits.low);
      const [red, green, blue] = lookup(value);
      const offset = ((entry.height - 1 - band) * columns + column) * 4;
      image.data[offset] = red;
      image.data[offset + 1] = green;
      image.data[offset + 2] = blue;
      image.data[offset + 3] = 255;
    }
  }
  offContext.putImageData(image, 0, 0);
  context.imageSmoothingEnabled = true;
  context.drawImage(offscreen, left, top, right - left, plotHeight);
  if (S.coi) {
    context.save();
    context.beginPath();
    context.rect(left, top, right - left, plotHeight);
    context.clip();
    context.fillStyle = hatch(context);
    const rowHeight = plotHeight / entry.height;
    entry.frequencies.forEach((frequency, band) => {
      const coi = coneOfInfluenceSeconds(frequency, S.mother);
      const y = top + (entry.height - 1 - band) * rowHeight;
      const startEdge = ax.toX(data.window.start_seconds + coi);
      const endEdge = ax.toX(data.window.end_seconds - coi);
      if (startEdge > left) context.fillRect(left, y, startEdge - left, rowHeight + 0.5);
      if (endEdge < right) context.fillRect(endEdge, y, right - endEdge, rowHeight + 0.5);
    });
    context.restore();
  }
  drawVerticalMarkers(context, ax, top, top + plotHeight, channelById(id));
  context.fillStyle = cssVar("--text");
  context.font = "11px system-ui";
  context.textAlign = "right";
  const fLow = entry.frequencies[0];
  const fHigh = entry.frequencies[entry.frequencies.length - 1];
  context.strokeStyle = cssVar("--text");
  context.lineWidth = 1;
  for (const frequency of logTicks(fLow, fHigh)) {
    const y = frequencyY(frequency, entry.frequencies, top, plotHeight);
    // Keep the top label below the row title in the left gutter.
    context.fillText(fmt(frequency, frequency < 10 ? 1 : 0), left - 7, Math.max(y + 4, top + 26));
    context.beginPath(); context.moveTo(left - 4, y); context.lineTo(left, y); context.stroke();
  }
  // Second y axis: wavelet scale a = C * fs / f (samples) for the same rows.
  const sfreq = data.window.sfreq;
  context.textAlign = "left";
  for (const scale of logTicks(frequencyToScale(fHigh, entry.mother, sfreq), frequencyToScale(fLow, entry.mother, sfreq))) {
    const y = frequencyY(scaleToFrequency(scale, entry.mother, sfreq), entry.frequencies, top, plotHeight);
    context.fillText(fmt(scale, scale < 10 ? 1 : 0), right + 7, y + 4);
    context.beginPath(); context.moveTo(right, y); context.lineTo(right + 4, y); context.stroke();
  }
  context.save();
  context.translate(right + 46, top + plotHeight / 2);
  context.rotate(Math.PI / 2);
  context.textAlign = "center";
  context.fillText(t("scaleAxis"), 0, 0);
  context.restore();
  context.textAlign = "right";
  context.save();
  context.translate(left - 34, top + plotHeight / 2);
  context.rotate(-Math.PI / 2);
  context.textAlign = "center";
  context.fillText(t("frequency"), 0, 0);
  context.restore();
  const barLeft = right + 58;
  const gradient = context.createLinearGradient(0, top + plotHeight, 0, top);
  for (let step = 0; step <= 8; step += 1) gradient.addColorStop(step / 8, `rgb(${lookup(step / 8).join(",")})`);
  context.fillStyle = gradient;
  context.fillRect(barLeft, top, 12, plotHeight);
  context.fillStyle = cssVar("--muted");
  context.font = "10px system-ui";
  context.textAlign = "left";
  context.fillText(fmt(limits.high, 1), barLeft - 2, top - 2 < 10 ? 10 : top - 2);
  context.fillText(fmt(limits.low, 1), barLeft - 2, top + plotHeight + 12);
  drawTimeGrid(context, ax, top + plotHeight, top + plotHeight + 4, top + plotHeight + 18);
  canvas.dataset.computed = "true";
  canvas.dataset.frequencies = String(entry.height);
}

const BAND_ROW_HEIGHT = 168;

function renderBands(ax) {
  const row = byId("seeg-row-bands");
  const canvas = row.querySelector("canvas");
  const width = plotWidth();
  const context = prepareCanvas(canvas, width, BAND_ROW_HEIGHT);
  context.fillStyle = cssVar("--surface");
  context.fillRect(0, 0, width, BAND_ROW_HEIGHT);
  row.dataset.t0 = ax.domain[0].toFixed(4);
  row.dataset.t1 = ax.domain[1].toFixed(4);
  const entry = cacheGet(S.active);
  const [left, right] = ax.range;
  const top = 8;
  const bottom = BAND_ROW_HEIGHT - 30;
  drawTimeGrid(context, ax, top, bottom, bottom + 16);
  if (!entry) {
    context.fillStyle = cssVar("--muted");
    context.textAlign = "center";
    context.font = "13px system-ui";
    context.fillText(t("noCwt"), (left + right) / 2, BAND_ROW_HEIGHT / 2);
    return;
  }
  entryExtras(entry);
  const bands = entry.bandSeries.filter((band) => band.values);
  const laneHeight = (bottom - top) / Math.max(1, bands.length);
  const first = sampleAt(ax.domain[0]);
  const last = sampleAt(ax.domain[1]);
  const perPixel = (last - first + 1) / (right - left);
  entry.bandLanes = [];
  bands.forEach((band, index) => {
    if (!band.reference) {
      const sorted = Float32Array.from(band.values).sort();
      band.reference = sorted[Math.floor(sorted.length / 2)];
      const deviations = Float32Array.from(band.values, (value) => Math.abs(value - band.reference)).sort();
      band.limit = Math.max(3, deviations[Math.floor(deviations.length * 0.98)]);
    }
    const center = top + laneHeight * (index + 0.5);
    entry.bandLanes.push({ id: band.id, top: center - laneHeight / 2, bottom: center + laneHeight / 2 });
    context.strokeStyle = cssVar("--border");
    context.lineWidth = 0.5;
    context.beginPath();
    context.moveTo(left, center);
    context.lineTo(right, center);
    context.stroke();
    context.save();
    context.beginPath();
    context.rect(left, center - laneHeight / 2, right - left, laneHeight);
    context.clip();
    context.strokeStyle = LANE_COLORS[(index + 6) % LANE_COLORS.length];
    context.lineWidth = 1.2;
    context.beginPath();
    for (let px = Math.floor(left); px < right; px += 1) {
      const a = Math.max(0, Math.floor(first + (px - left) * perPixel));
      const b = Math.min(band.values.length - 1, Math.max(a, Math.floor(first + (px + 1 - left) * perPixel)));
      let sum = 0;
      for (let sample = a; sample <= b; sample += 1) sum += band.values[sample];
      const value = sum / (b - a + 1) - band.reference;
      const y = center - value / band.limit * laneHeight * 0.48;
      if (px === Math.floor(left)) context.moveTo(px, y); else context.lineTo(px, y);
    }
    context.stroke();
    context.restore();
    context.fillStyle = cssVar("--text");
    context.font = "11px system-ui";
    context.textAlign = "left";
    context.fillText(`${BAND_LABELS[band.id]} ${band.low}–${Math.min(band.high, S.fmax)} Hz`, 8, center + 4);
    context.fillStyle = cssVar("--muted");
    context.font = "9px system-ui";
    context.textAlign = "left";
    context.fillText(`±${fmt(band.limit, 0)} dB`, right + 6, center + 3);
  });
  drawVerticalMarkers(context, ax, top, bottom, channelById(S.active));
}

const OVERVIEW_HEIGHT = 86;

function overviewAxis() {
  return createTimeAxis({ domain: [data.window.start_seconds, data.window.end_seconds], range: [GUTTER_LEFT, plotWidth() - GUTTER_RIGHT], limits: [data.window.start_seconds, data.window.end_seconds] });
}

function renderOverview(ax) {
  const row = byId("seeg-row-overview");
  const canvas = row.querySelector("canvas");
  const width = plotWidth();
  const full = overviewAxis();
  const context = prepareCanvas(canvas, width, OVERVIEW_HEIGHT);
  context.fillStyle = cssVar("--surface-alt");
  context.fillRect(0, 0, width, OVERVIEW_HEIGHT);
  const [left, right] = full.range;
  const traceBottom = 44;
  const channel = channelById(S.active) ?? data.channels[0];
  const signal = displaySignal(channel);
  const stats = robustStats(signal, 0, signal.length - 1);
  const perPixel = signal.length / (right - left);
  context.strokeStyle = cssVar("--muted");
  context.lineWidth = 1;
  context.beginPath();
  for (let px = Math.floor(left); px < right; px += 1) {
    const a = Math.floor((px - left) * perPixel);
    const b = Math.min(signal.length - 1, Math.floor((px + 1 - left) * perPixel));
    let low = Infinity;
    let high = -Infinity;
    for (let index = a; index <= b; index += 1) {
      const value = (signal[index] - stats.median) / stats.scale;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
    const scale = (value) => 24 - Math.max(-1, Math.min(1, value / 12)) * 18;
    context.moveTo(px + 0.5, scale(low));
    context.lineTo(px + 0.5, scale(high));
  }
  context.stroke();
  drawVerticalMarkers(context, full, 4, traceBottom, null);
  const brushLeft = full.toX(ax.domain[0]);
  const brushRight = full.toX(ax.domain[1]);
  context.fillStyle = "rgba(7,92,131,.18)";
  context.fillRect(brushLeft, 2, brushRight - brushLeft, traceBottom);
  context.strokeStyle = cssVar("--accent");
  context.lineWidth = 2;
  context.strokeRect(brushLeft, 2, brushRight - brushLeft, traceBottom);
  for (const [key, color, label] of [["intervalA", "rgba(49,93,206,.45)", "A"], ["intervalB", "rgba(217,107,0,.5)", "B"]]) {
    const [a, b] = S[key];
    context.fillStyle = color;
    context.fillRect(full.toX(a), traceBottom + 6, full.toX(b) - full.toX(a), 16);
    context.fillStyle = cssVar("--text");
    context.font = "600 11px system-ui";
    context.textAlign = "center";
    context.fillText(label, (full.toX(a) + full.toX(b)) / 2, traceBottom + 18);
  }
  drawTimeGrid(context, full, traceBottom + 24, traceBottom + 26, OVERVIEW_HEIGHT - 4);
  context.fillStyle = cssVar("--muted");
  context.font = "10px system-ui";
  context.textAlign = "left";
  context.fillText(channel.id, 8, 18);
  context.fillText("A / B", 8, traceBottom + 18);
  row.dataset.brushT0 = ax.domain[0].toFixed(4);
  row.dataset.brushT1 = ax.domain[1].toFixed(4);
}

function renderSpectrum() {
  const svg = byId("seeg-spectrum");
  const entry = cacheGet(S.active);
  const tableBody = byId("seeg-spectrum-table").querySelector("tbody");
  if (!entry) {
    svg.innerHTML = `<text x="320" y="130" text-anchor="middle" class="muted-text">${esc(t("noCwt"))}</text>`;
    tableBody.innerHTML = "";
    return;
  }
  const spectrumA = globalSpectrum(entry.power, entry.width, entry.height, sampleAt(S.intervalA[0]), sampleAt(S.intervalA[1]));
  const spectrumB = globalSpectrum(entry.power, entry.width, entry.height, sampleAt(S.intervalB[0]), sampleAt(S.intervalB[1]));
  const frequencies = [...entry.frequencies];
  const all = [...spectrumA, ...spectrumB];
  const yTicks = niceTicks(Math.min(...all), Math.max(...all), 5);
  const yDomain = [Math.min(yTicks[0], Math.min(...all)), Math.max(yTicks[yTicks.length - 1], Math.max(...all))];
  const x = (frequency) => linearScale([Math.log(frequencies[0]), Math.log(frequencies[frequencies.length - 1])], [60, 620])(Math.log(frequency));
  const y = linearScale(yDomain, [230, 16]);
  const line = (values) => Array.from(values, (value, index) => `${index ? "L" : "M"}${x(frequencies[index]).toFixed(1)},${y(value).toFixed(1)}`).join("");
  const points = (values, cls, label) => Array.from(values, (value, index) => `<circle class="${cls}" cx="${x(frequencies[index])}" cy="${y(value)}" r="3" tabindex="-1" data-tip="${esc(`${label}: ${fmt(frequencies[index], 1)} Hz · ${fmt(value, 2)} dB`)}"></circle>`).join("");
  const xTicks = [2, 5, 10, 20, 50, 100].filter((frequency) => frequency >= frequencies[0] && frequency <= frequencies[frequencies.length - 1]);
  svg.innerHTML = `${yTicks.map((tick) => `<g class="axis-tick"><line class="grid-line" x1="60" x2="620" y1="${y(tick)}" y2="${y(tick)}"/><text x="54" y="${y(tick) + 4}" text-anchor="end">${fmt(tick, 0)}</text></g>`).join("")}${xTicks.map((tick) => `<g class="axis-tick"><line class="grid-line" x1="${x(tick)}" x2="${x(tick)}" y1="16" y2="230"/><text x="${x(tick)}" y="246" text-anchor="middle">${tick}</text></g>`).join("")}<text x="340" y="266" text-anchor="middle" class="axis-title">${esc(t("frequency"))}</text><text x="14" y="124" class="axis-title" transform="rotate(-90 14 124)" text-anchor="middle">dB</text><path d="${line(spectrumA)}" class="spectrum-line a"/><path d="${line(spectrumB)}" class="spectrum-line b"/>${points(spectrumA, "spectrum-dot a", "A")}${points(spectrumB, "spectrum-dot b", "B")}<g class="chart-legend" transform="translate(470 22)"><rect width="12" height="4" y="4" class="legend-a"/><text x="18" y="10">A ${fmt(S.intervalA[0], 1)}…${fmt(S.intervalA[1], 1)} s</text><rect width="12" height="4" y="22" class="legend-b"/><text x="18" y="28">B ${fmt(S.intervalB[0], 1)}…${fmt(S.intervalB[1], 1)} s</text></g>`;
  svg.setAttribute("aria-label", `${t("spectrumTitle")}: ${S.active}`);
  bindTooltips(svg);
  tableBody.innerHTML = frequencies.map((frequency, index) => `<tr><td>${fmt(frequency, 2)}</td><td>${fmt(spectrumA[index], 2)}</td><td>${fmt(spectrumB[index], 2)}</td><td>${fmt(spectrumB[index] - spectrumA[index], 2)}</td></tr>`).join("");
}

function renderMarkers() {
  const channel = channelById(S.active);
  const card = (label, value, source) => `<div class="marker-card"><span>${label}</span><strong>${value}</strong><small>${esc(source)}</small></div>`;
  byId("cwt-markers").innerHTML = data.annotations.map(([onset, label]) => card(`${t("markerEvent")}: ${esc(label)}`, `${fmt(onset - data.event.time_seconds, 4)} s`, data.sources.edf_analysis)).join("")
    + card(t("markerEarliest"), `${fmt(data.a_earliest_latency_seconds, 5)} s`, data.sources.edf_analysis)
    + card(`${t("markerRecruitment")} · ${esc(channel.id)}`, channel.a_onset_seconds === null ? "—" : `${fmt(channel.a_onset_seconds, 5)} s`, data.sources.edf_analysis);
}

function renderCaption() {
  const steps = [
    S.reref !== "none" ? t(`reref_${S.reref}`) : null,
    S.detrend !== "none" ? t(`detrend_${S.detrend}`) : null,
    S.notch ? t("notchCaption").replace("{f}", S.notch).replace("{h}", S.harmonics ? t("withHarmonics") : "") : null,
    S.bp ? t("filterCaption").replace("{lo}", fmt(S.bpLow, 1)).replace("{hi}", fmt(S.bpHigh, 1)) : null,
  ].filter(Boolean);
  const filter = `<br><strong>${esc(t("preprocessing"))}:</strong> ${steps.length ? esc(steps.join(" → ")) : esc(t("rawSignal"))}. ${esc(t("preprocessShared"))}${S.outliers ? ` ${esc(t("outlierCaption"))}` : ""}${S.mother === "db4" ? `<br>${esc(t("db4Caption"))}` : ""}`;
  byId("seeg-caption").innerHTML = `${esc(t("caption"))}${filter}<br><span class="source">${esc(t("rawSource"))}</span>`;
}

function render() {
  if (!data) return;
  if (!S.channels.includes(S.active)) S.active = S.channels[0] ?? data.channels[0].id;
  if (!S.channels.length) S.channels = [S.active];
  const ax = axis();
  S.t = [...ax.domain];
  renderTraces(ax);
  renderScalograms(ax);
  renderBands(ax);
  renderOverview(ax);
  windowControl?.set(S.t);
  intervalControls.a?.set(S.intervalA);
  intervalControls.b?.set(S.intervalB);
  renderSpectrum();
  renderMarkers();
  renderCaption();
  updateCrosshair();
  const stack = byId("seeg-stack");
  stack.dataset.t0 = ax.domain[0].toFixed(4);
  stack.dataset.t1 = ax.domain[1].toFixed(4);
  stack.dataset.active = S.active;
  stack.dataset.ready = "true";
  updateStatus();
  updateUrl();
}

// ---------------------------------------------------------------- interactions

function setDomain(domain) {
  S.t = axis().withDomain(domain).domain;
  scheduleRender();
}

function stackPoint(event) {
  const box = byId("seeg-stack").getBoundingClientRect();
  return { x: event.clientX - box.left, y: event.clientY - box.top };
}

function rowAt(event) {
  return event.target.closest?.(".sync-row");
}

function updateCrosshair() {
  const line = byId("seeg-crosshair");
  const readout = byId("seeg-readout");
  if (!hover || !data) {
    line.hidden = true;
    return;
  }
  const ax = axis();
  const time = ax.toT(hover.x);
  if (time < ax.domain[0] || time > ax.domain[1]) {
    line.hidden = true;
    return;
  }
  const x = ax.toX(time);
  line.hidden = false;
  line.style.left = `${x}px`;
  byId("seeg-stack").querySelectorAll(".sync-row").forEach((row) => { row.dataset.crosshairX = x.toFixed(2); });
  byId("seeg-stack").dataset.crosshairT = time.toFixed(4);
  const sample = Math.min(data.channels[0].sample_count - 1, Math.max(0, sampleAt(time)));
  const parts = [`<strong>t = ${fmt(time, 3)} s</strong>`];
  parts.push(S.channels.map((id) => `${esc(id)}: ${fmt(displaySignal(channelById(id))[sample], 1)} µV`).join(" · "));
  if (hover.row?.dataset.row === "scalogram") {
    const entry = cacheGet(hover.row.dataset.channel);
    if (entry) {
      const top = 8;
      const plotHeight = SCALOGRAM_HEIGHT - 30;
      const fraction = 1 - (hover.rowY - top) / plotHeight;
      if (fraction >= 0 && fraction <= 1) {
        const band = Math.min(entry.height - 1, Math.max(0, Math.floor(fraction * entry.height)));
        const frequency = entry.frequencies[band];
        parts.push(`${t("cwt")} ${esc(hover.row.dataset.channel)}: f = ${fmt(frequency, 1)} Hz, a = ${fmt(frequencyToScale(frequency, entry.mother, data.window.sfreq), 1)}, ${t("power")} = ${fmt(entry.power[band * entry.width + sample], 3)}`);
      }
    }
  }
  if (hover.row?.dataset.row === "bands") {
    const entry = cacheGet(S.active);
    if (entry?.bandSeries) parts.push(entry.bandSeries.filter((band) => band.values).map((band) => `${BAND_LABELS[band.id]} ${fmt(band.values[sample] - (band.reference ?? 0), 1)} dB`).join(" · "));
  }
  readout.innerHTML = parts.join("<br>");
}

function laneAt(rowY) {
  const layout = traceLayout();
  const index = Math.floor((rowY - layout.top) / layout.laneHeight);
  return index >= 0 && index < S.channels.length ? S.channels[index] : null;
}

function setActive(id) {
  if (!id || !channelById(id)) return;
  S.active = id;
  if (!S.channels.includes(id)) {
    S.channels = [...S.channels, id].slice(-MAX_CHANNELS);
    channelList?.set(S.channels);
  }
  requestCwt();
  scheduleRender();
}

function bindStack() {
  const stack = byId("seeg-stack");
  stack.addEventListener("wheel", (event) => {
    if (!data) return;
    event.preventDefault();
    const ax = axis();
    const anchor = ax.toT(stackPoint(event).x);
    S.t = ax.zoom(event.deltaY < 0 ? 1.25 : 0.8, anchor).domain;
    scheduleRender();
  }, { passive: false });
  stack.addEventListener("pointerdown", (event) => {
    if (!data || event.button !== 0 || event.target.closest(".row-toggle")) return;
    const point = stackPoint(event);
    drag = { startX: point.x, lastX: point.x, startDomain: [...S.t], shift: event.shiftKey, moved: false, row: rowAt(event), rowY: event.clientY - (rowAt(event)?.getBoundingClientRect().top ?? 0) };
    stack.setPointerCapture(event.pointerId);
  });
  stack.addEventListener("pointermove", (event) => {
    if (!data) return;
    const point = stackPoint(event);
    const row = rowAt(event);
    hover = { x: point.x, row, rowY: row ? event.clientY - row.getBoundingClientRect().top : 0 };
    if (drag) {
      if (Math.abs(point.x - drag.startX) > 3) drag.moved = true;
      if (drag.shift) {
        const selection = byId("seeg-selection");
        selection.hidden = false;
        selection.style.left = `${Math.min(drag.startX, point.x)}px`;
        selection.style.width = `${Math.abs(point.x - drag.startX)}px`;
      } else if (drag.moved) {
        const start = createTimeAxis({ domain: drag.startDomain, range: axis().range, limits: [data.window.start_seconds, data.window.end_seconds], minSpan: 0.1 });
        S.t = start.pan(start.toT(drag.startX) - start.toT(point.x)).domain;
        scheduleRender();
        return;
      }
    }
    updateCrosshair();
  });
  stack.addEventListener("pointerup", (event) => {
    if (!drag) return;
    const point = stackPoint(event);
    const current = drag;
    drag = null;
    byId("seeg-selection").hidden = true;
    if (current.shift && current.moved) {
      const ax = axis();
      const a = ax.toT(Math.min(current.startX, point.x));
      const b = ax.toT(Math.max(current.startX, point.x));
      setDomain([a, b]);
    } else if (!current.moved && current.row?.dataset.row === "traces") {
      setActive(laneAt(current.rowY));
    }
  });
  stack.addEventListener("pointerleave", () => { hover = null; updateCrosshair(); });
  stack.addEventListener("dblclick", () => setDomain([data.window.start_seconds, data.window.end_seconds]));
  stack.addEventListener("keydown", (event) => {
    if (!data) return;
    const ax = axis();
    const actions = {
      ArrowLeft: () => ax.pan(-ax.span * 0.1), ArrowRight: () => ax.pan(ax.span * 0.1),
      "+": () => ax.zoom(1.25), "=": () => ax.zoom(1.25), "-": () => ax.zoom(0.8), _: () => ax.zoom(0.8), Home: () => ax.reset(),
    };
    if (!actions[event.key]) return;
    event.preventDefault();
    S.t = actions[event.key]().domain;
    scheduleRender();
  });
}

function bindOverview() {
  const row = byId("seeg-row-overview");
  let state = null;
  const timeAt = (event) => {
    const box = row.getBoundingClientRect();
    return overviewAxis().toT(event.clientX - box.left);
  };
  row.addEventListener("pointerdown", (event) => {
    if (!data) return;
    const box = row.getBoundingClientRect();
    const y = event.clientY - box.top;
    const time = timeAt(event);
    const full = overviewAxis();
    const x = event.clientX - box.left;
    row.setPointerCapture(event.pointerId);
    if (y > 46) {
      const key = ["intervalB", "intervalA"].find((name) => time >= S[name][0] && time <= S[name][1]);
      if (key) state = { mode: "interval", key, start: time, original: [...S[key]] };
      return;
    }
    const nearLeft = Math.abs(x - full.toX(S.t[0])) < 7;
    const nearRight = Math.abs(x - full.toX(S.t[1])) < 7;
    if (nearLeft || nearRight) state = { mode: nearLeft ? "left" : "right" };
    else if (time > S.t[0] && time < S.t[1]) state = { mode: "move", start: time, original: [...S.t] };
    else state = { mode: "create", start: time };
  });
  row.addEventListener("pointermove", (event) => {
    if (!state) return;
    const time = timeAt(event);
    const [lo, hi] = [data.window.start_seconds, data.window.end_seconds];
    if (state.mode === "interval") {
      const span = state.original[1] - state.original[0];
      const start = Math.min(hi - span, Math.max(lo, state.original[0] + time - state.start));
      S[state.key] = [Number(start.toFixed(2)), Number((start + span).toFixed(2))];
      scheduleRender();
      return;
    }
    if (state.mode === "left") setDomain([Math.min(time, S.t[1] - 0.1), S.t[1]]);
    else if (state.mode === "right") setDomain([S.t[0], Math.max(time, S.t[0] + 0.1)]);
    else if (state.mode === "move") setDomain([state.original[0] + time - state.start, state.original[1] + time - state.start]);
    else if (Math.abs(time - state.start) > 0.1) setDomain([Math.min(time, state.start), Math.max(time, state.start)]);
  });
  row.addEventListener("pointerup", () => { state = null; });
}

function togglePlay() {
  const button = byId("seeg-play");
  if (playing) {
    cancelAnimationFrame(playing.frame);
    playing = null;
    button.textContent = t("play");
    return;
  }
  if (S.t[1] - S.t[0] > 20) S.t = [S.t[0], S.t[0] + 5];
  if (S.t[1] >= data.window.end_seconds - 0.01) S.t = [data.window.start_seconds, data.window.start_seconds + (S.t[1] - S.t[0])];
  let last = performance.now();
  const step = (now) => {
    const dt = (now - last) / 1000 * Number(byId("seeg-speed").value);
    last = now;
    if (S.t[1] + dt >= data.window.end_seconds) {
      setDomain([data.window.end_seconds - (S.t[1] - S.t[0]), data.window.end_seconds]);
      togglePlay();
      return;
    }
    setDomain([S.t[0] + dt, S.t[1] + dt]);
    playing.frame = requestAnimationFrame(step);
  };
  playing = { frame: requestAnimationFrame(step) };
  button.textContent = t("pause");
}

// Scale range shown next to the frequency range: a_min belongs to f_max, a_max to f_min.
function syncScaleInputs() {
  const sfreq = data?.window.sfreq ?? 256;
  byId("cwt-scale-min").value = String(Number(frequencyToScale(S.fmax, S.mother, sfreq).toFixed(2)));
  byId("cwt-scale-max").value = String(Number(frequencyToScale(S.fmin, S.mother, sfreq).toFixed(2)));
  byId("cwt-scale-note").textContent = t("scaleNote").replace("{c}", fmt(MOTHER_WAVELETS[S.mother].center, 3)).replace("{fs}", fmt(sfreq, 0));
}

function syncControls() {
  byId("seeg-display").value = S.display;
  byId("seeg-gain").value = S.gain;
  byId("seeg-gain-output").value = `${S.gain}×`;
  byId("seeg-common").checked = S.common;
  byId("seeg-bp").checked = S.bp;
  byId("seeg-reref").value = S.reref;
  byId("seeg-detrend").value = S.detrend;
  byId("seeg-notch").value = String(S.notch);
  byId("seeg-harmonics").checked = S.harmonics;
  byId("seeg-outliers").checked = S.outliers;
  byId("seeg-bp-low").value = S.bpLow;
  byId("seeg-bp-high").value = S.bpHigh;
  byId("cwt-freq-min").value = S.fmin;
  byId("cwt-freq-max").value = S.fmax;
  syncScaleInputs();
  byId("cwt-freq-bins").value = S.bins;
  byId("cwt-mother").value = S.mother;
  byId("cwt-clip").value = S.clip;
  byId("cwt-clip-output").value = `${S.clip}–${100 - S.clip}%`;
  byId("cwt-coi").checked = S.coi;
  byId("cwt-all").checked = S.all;
}

function bindControls() {
  byId("seeg-display").addEventListener("change", (event) => { S.display = event.target.value; scheduleRender(); });
  byId("seeg-gain").addEventListener("input", (event) => { S.gain = Number(event.target.value); byId("seeg-gain-output").value = `${S.gain}×`; scheduleRender(); });
  byId("seeg-common").addEventListener("change", (event) => { S.common = event.target.checked; scheduleRender(); });
  const filterInput = () => {
    const low = Number(byId("seeg-bp-low").value);
    const high = Number(byId("seeg-bp-high").value);
    const enabled = byId("seeg-bp").checked;
    if (enabled && !(low > 0 && high > low && high < 128)) {
      byId("cwt-status").textContent = t("invalidBand");
      return;
    }
    Object.assign(S, { bp: enabled, bpLow: low, bpHigh: high });
    requestCwt();
    scheduleRender();
  };
  for (const id of ["seeg-bp", "seeg-bp-low", "seeg-bp-high"]) byId(id).addEventListener("change", filterInput);
  const preprocessInput = () => {
    Object.assign(S, {
      reref: byId("seeg-reref").value, detrend: byId("seeg-detrend").value,
      notch: Number(byId("seeg-notch").value), harmonics: byId("seeg-harmonics").checked,
    });
    requestCwt();
    scheduleRender();
  };
  for (const id of ["seeg-reref", "seeg-detrend", "seeg-notch", "seeg-harmonics"]) byId(id).addEventListener("change", preprocessInput);
  byId("seeg-outliers").addEventListener("change", (event) => { S.outliers = event.target.checked; scheduleRender(); });
  byId("seeg-preset").addEventListener("click", () => {
    Object.assign(S, { reref: "bipolar", detrend: "linear", notch: 50, harmonics: true, bp: true, bpLow: 0.5, bpHigh: 120, outliers: true });
    syncControls();
    requestCwt();
    scheduleRender();
  });
  const cwtInput = () => {
    S.fmin = Number(byId("cwt-freq-min").value);
    S.fmax = Number(byId("cwt-freq-max").value);
    S.bins = Math.round(Number(byId("cwt-freq-bins").value));
    S.mother = byId("cwt-mother").value;
    syncScaleInputs();
    requestCwt();
    scheduleRender();
  };
  // Editing the scale range converts it to frequencies (f = C fs / a) and recomputes.
  const scaleInput = () => {
    const sfreq = data?.window.sfreq ?? 256;
    const aMin = Number(byId("cwt-scale-min").value);
    const aMax = Number(byId("cwt-scale-max").value);
    if (!(aMin > 0 && aMax > aMin)) {
      byId("cwt-status").textContent = t("invalidScale");
      return;
    }
    const round = (value) => Math.round(value * 100) / 100;
    S.fmax = round(scaleToFrequency(aMin, S.mother, sfreq));
    S.fmin = round(scaleToFrequency(aMax, S.mother, sfreq));
    byId("cwt-freq-min").value = S.fmin;
    byId("cwt-freq-max").value = S.fmax;
    requestCwt();
    scheduleRender();
  };
  for (const id of ["cwt-scale-min", "cwt-scale-max"]) byId(id).addEventListener("change", scaleInput);
  for (const id of ["cwt-freq-min", "cwt-freq-max", "cwt-freq-bins", "cwt-mother"]) byId(id).addEventListener("change", cwtInput);
  byId("cwt-clip").addEventListener("input", (event) => { S.clip = Number(event.target.value); byId("cwt-clip-output").value = `${S.clip}–${100 - S.clip}%`; scheduleRender(); });
  byId("cwt-coi").addEventListener("change", (event) => { S.coi = event.target.checked; scheduleRender(); });
  byId("cwt-all").addEventListener("change", (event) => { S.all = event.target.checked; requestCwt(); scheduleRender(); });
  byId("seeg-reset").addEventListener("click", () => setDomain([data.window.start_seconds, data.window.end_seconds]));
  byId("seeg-play").addEventListener("click", togglePlay);
}

function buildDataControls() {
  const items = data.channels.map((channel) => ({ value: channel.id, group: shaftOf(channel.id), label: `${channel.id}${channel.a_earliest ? " · A earliest" : ""}${channel.a_prior ? " · A prior" : ""}` }));
  channelList = searchableListbox(byId("seeg-channel-list"), {
    id: "seeg-channels", items, value: S.channels, max: MAX_CHANNELS,
    groupLabelFn: (group) => `${t("shaft")} ${group}`, placeholderFn: () => t("searchChannels"),
    selectGroupLabel: () => t("selectGroup"), counterLabel: () => t("selectedCount"),
    onChange: (next) => {
      S.channels = next.length ? next : [S.active];
      if (!S.channels.includes(S.active)) S.active = S.channels[0];
      requestCwt();
      scheduleRender();
    },
  });
  const range = [data.window.start_seconds, data.window.end_seconds];
  const format = (value) => `${fmt(value, 1)} s`;
  windowControl = dualRange(byId("seeg-window"), { id: "seeg-window-range", min: range[0], max: range[1], step: 0.1, value: S.t, format, labels: () => [t("window"), t("window")], onInput: (next) => setDomain(next) });
  intervalControls.a = dualRange(byId("seeg-interval-a"), { id: "seeg-interval-a-range", min: range[0], max: range[1], step: 0.5, value: S.intervalA, format, labels: () => [t("intervalA"), t("intervalA")], onInput: (next) => { S.intervalA = next; scheduleRender(); } });
  intervalControls.b = dualRange(byId("seeg-interval-b"), { id: "seeg-interval-b-range", min: range[0], max: range[1], step: 0.5, value: S.intervalB, format, labels: () => [t("intervalB"), t("intervalB")], onInput: (next) => { S.intervalB = next; scheduleRender(); } });
}

function applyLanguage() {
  document.querySelectorAll("[data-seeg-i18n]").forEach((element) => { element.textContent = t(element.dataset.seegI18n); });
  syncScaleInputs();
  byId("seeg-stack").setAttribute("aria-label", t("stackLabel"));
  byId("seeg-play").textContent = t(playing ? "pause" : "play");
  if (!data) {
    byId("cwt-status").textContent = t(loadPromise ? "loading" : "statusIdle");
    return;
  }
  channelList?.refresh();
  windowControl?.refresh();
  intervalControls.a?.refresh();
  intervalControls.b?.refresh();
  scheduleRender();
}

export function ensureSeegLoaded() {
  if (loadPromise) return loadPromise;
  byId("cwt-status").textContent = t("loading");
  loadPromise = fetch("data/seeg-wavelet.json")
    .then((response) => {
      if (!response.ok) throw new Error(`${response.status}: seeg-wavelet.json`);
      return response.json();
    })
    .then((payload) => {
      if (payload.wavelet_precomputed) throw new Error("Expected raw sEEG only");
      data = payload;
      const ids = new Set(data.channels.map((channel) => channel.id));
      S.channels = S.channels.filter((id) => ids.has(id));
      if (!S.channels.length) S.channels = DEFAULTS.channels.filter((id) => ids.has(id));
      if (!ids.has(S.active)) S.active = S.channels[0];
      S.t = axis().withDomain(S.t).domain;
      buildDataControls();
      requestCwt();
      render();
      for (const request of pending.splice(0)) focusChannel(request);
      new ResizeObserver(() => scheduleRender()).observe(byId("seeg-stack"));
    })
    .catch((error) => {
      byId("cwt-status").textContent = `${t("error")}: ${error.message}`;
      throw error;
    });
  return loadPromise;
}

function focusChannel({ channel, t0, t1, scroll }) {
  if (!data) { pending.push({ channel, t0, t1, scroll }); return; }
  if (channel) setActive(channel);
  if (Number.isFinite(t0) && Number.isFinite(t1)) setDomain([t0, t1]);
  if (scroll) byId("seeg-wavelet").scrollIntoView({ behavior: "smooth", block: "start" });
}

export function initSeegWavelet() {
  syncControls();
  bindControls();
  bindStack();
  bindOverview();
  document.addEventListener("lab-language", (event) => { language = event.detail; applyLanguage(); });
  document.addEventListener("lab-seeg-focus", (event) => {
    focusChannel(event.detail);
    ensureSeegLoaded().catch(() => {});
  });
  applyLanguage();
  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      observer.disconnect();
      ensureSeegLoaded().catch(() => {});
    }
  }, { rootMargin: "600px 0px" });
  observer.observe(byId("seeg-wavelet"));
}
