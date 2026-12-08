// Section: browser port of src/dicom_viewer/viewer.py (OrthogonalViewer) on the derived MRI volume,
// plus the electrode-registration panel.
import {
  VIEWS, viewLayout, sliceDims, extractSlice, viewToVoxel, voxelToView, makeAffine, voxelToPatient,
  patientToVoxel, clampVoxel, windowLevelLut, dequantize, projectSegment, pointDepthMm, voxelIndex,
} from "./volume-core.js";
import { colormapLut, colormap, cssVar, esc, prepareCanvas, bindTooltips, linearScale, niceTicks } from "./chart-utils.js";
import { params, setParams, listParam, numberListParam, numberParam, registerState } from "./url-state.js";

const TEXT = {
  ru: {
    title: "MRI / DICOM: ортогональный просмотр", lead: "Три связанные проекции, как в src/dicom_viewer/viewer.py: ◀/▶, ползунок, колесо и клавиши листают срезы, щелчок переносит общий перекрестие.",
    notice: "Производный, обезличенный (лицо удалено) объём в исходном разрешении T1 (≈1,0×0,9×0,9 мм, 16 бит) для исследования и обучения, не для диагностики. Срезы — по осям воксельной сетки T1, а не истинные анатомические плоскости (наклон этой серии — несколько градусов). Исходные DICOM не публикуются.",
    placeholder: "Производный MRI-объём не экспортирован: публикацию производных медицинских изображений нужно подтвердить. Выполните локально: python3 scripts/export_mri_volume.py --confirm-derived-publication. Панель электродов ниже работает без объёма.",
    loading: "Загрузка MRI-объёма…", error: "Ошибка загрузки MRI", modality: "Модальность", t1: "T1 MPRAGE", t2: "T2 SPACE (на сетке T1)", fused: "T1/T2 слияние",
    colormap: "Цветовая карта", invert: "Инверсия", smooth: "Сглаживание", window: "Окно (W)", level: "Уровень (L)", crosshair: "Перекрестие",
    reset: "Сброс вида", jumpCluster: "Перейти к кластеру", jumpShaft: "Перейти к стволу", choose: "— выбрать —",
    overlays: "Наложения", anomaly: "Asymmetry anomaly z", heterogeneity: "Heterogeneity z", artifact: "Маска артефакта (имплант)", brain: "Маска мозга", csf: "Маска CSF",
    opacity: "Непрозрачность", threshold: "Порог |z|", markers: "Метки", clusters: "Пики кластеров", electrodes: "Стволы электродов", labels: "Подписи",
    axial: "Аксиальная", coronal: "Фронтальная", sagittal: "Сагиттальная", prev: "Предыдущий срез", next: "Следующий срез",
    help: "Колесо — срез; Ctrl/⌘+колесо — масштаб; Shift+перетаскивание — сдвиг; правая кнопка — окно/уровень; двойной щелчок — сброс масштаба; ↑/↓/+/- над видом — срез.",
    voxel: "Воксель (k, i, j)", patient: "Пациент xyz, мм", intensity: "Интенсивность (0–255, производная)", masks: "Маски",
    electrodeTitle: "Регистрация стволов электродов", electrodeLead: "Ошибка длины найденного по MRI кандидата относительно длины ствола из монтажной схемы.",
    shaft: "Ствол", hemisphere: "Полушарие", matched: "Сопоставлен", plausible: "Правдоподобен", refLength: "Длина по схеме, мм", candLength: "Длина кандидата, мм",
    lengthError: "Ошибка длины, мм", relError: "Отн. ошибка", yes: "да", no: "нет", right: "Правое", left: "Левое",
    electrodeNote: "Кандидаты стволов получены из артефактов MRI и сопоставлены по длине; это эвристика, а не хирургическая истина.",
    plausibleLegend: "правдоподобно (отн. ошибка ≤ 0,5)", implausibleLegend: "неправдоподобно",
  },
  en: {
    title: "MRI / DICOM: orthogonal viewer", lead: "Three linked views, as in src/dicom_viewer/viewer.py: ◀/▶, the slider, the wheel and keys step slices; a click moves the shared crosshair.",
    notice: "Derived, de-identified (defaced) volume at the native T1 resolution (≈1.0×0.9×0.9 mm, 16-bit) for research and education, not for diagnosis. Slices follow the T1 voxel grid, not true anatomical planes (this acquisition is tilted a few degrees). Source DICOM files are not published.",
    placeholder: "The derived MRI volume is not exported: publishing derived medical images must be confirmed. Run locally: python3 scripts/export_mri_volume.py --confirm-derived-publication. The electrode panel below works without the volume.",
    loading: "Loading MRI volume…", error: "MRI loading error", modality: "Modality", t1: "T1 MPRAGE", t2: "T2 SPACE (on T1 grid)", fused: "T1/T2 fusion",
    colormap: "Colour map", invert: "Invert", smooth: "Smoothing", window: "Window (W)", level: "Level (L)", crosshair: "Crosshair",
    reset: "Reset view", jumpCluster: "Go to cluster", jumpShaft: "Go to shaft", choose: "— choose —",
    overlays: "Overlays", anomaly: "Asymmetry anomaly z", heterogeneity: "Heterogeneity z", artifact: "Artifact (implant) mask", brain: "Brain mask", csf: "CSF mask",
    opacity: "Opacity", threshold: "|z| threshold", markers: "Markers", clusters: "Cluster peaks", electrodes: "Electrode shafts", labels: "Labels",
    axial: "Axial", coronal: "Coronal", sagittal: "Sagittal", prev: "Previous slice", next: "Next slice",
    help: "Wheel = slice; Ctrl/⌘+wheel = zoom; Shift+drag = pan; right drag = window/level; double-click = reset zoom; ↑/↓/+/- over a view = slice.",
    voxel: "Voxel (k, i, j)", patient: "Patient xyz, mm", intensity: "Intensity (0–255, derived)", masks: "Masks",
    electrodeTitle: "Electrode shaft registration", electrodeLead: "Length error of the MRI-derived candidate against the shaft length in the montage reference.",
    shaft: "Shaft", hemisphere: "Hemisphere", matched: "Matched", plausible: "Plausible", refLength: "Reference length, mm", candLength: "Candidate length, mm",
    lengthError: "Length error, mm", relError: "Rel. error", yes: "yes", no: "no", right: "Right", left: "Left",
    electrodeNote: "Shaft candidates come from MRI artifacts and are matched by length; this is a heuristic, not surgical ground truth.",
    plausibleLegend: "plausible (rel. error ≤ 0.5)", implausibleLegend: "implausible",
  },
};

const OVERLAYS = ["anomaly", "heterogeneity", "artifact", "brain", "csf"];
const MASK_COLORS = { artifact: [255, 225, 25], brain: [0, 200, 255], csf: [70, 110, 255] };
const MARKS = ["clusters", "electrodes", "labels"];
const CMAPS = ["gray", "inferno", "bone"];
const AXIS_LETTER = { title: { axial: "z", coronal: "y", sagittal: "x" } };

let language = "ru";
let meta = null;
let volumes = null;
let affine = null;
let flipK = false;
let clusters = [];
let electrodes = null;
let loadPromise = null;
let hoverView = null;
let frame = 0;
const viewState = Object.fromEntries(VIEWS.map((view) => [view, { zoom: 1, panX: 0, panY: 0 }]));
const pendingClusters = [];

const byId = (id) => document.getElementById(id);
const t = (key) => TEXT[language][key] ?? TEXT.en[key] ?? key;
const fmt = (value, digits = 2) => value === null || value === undefined || Number.isNaN(value) ? "—" : new Intl.NumberFormat(language === "ru" ? "ru-RU" : "en-US", { maximumFractionDigits: digits }).format(value);

const DEFAULT_OVERLAYS = { anomaly: [false, 0.65], heterogeneity: [false, 0.65], artifact: [true, 0.6], brain: [false, 0.2], csf: [false, 0.3] };
const S = readState();

function readState() {
  const search = params();
  const overlays = structuredClone(DEFAULT_OVERLAYS);
  if (search.has("mov")) {
    for (const name of OVERLAYS) overlays[name][0] = false;
    for (const entry of listParam(search, "mov", [])) {
      const [name, opacity] = entry.split(":");
      if (overlays[name]) overlays[name] = [true, Math.min(1, Math.max(0, Number(opacity) || overlays[name][1]))];
    }
  }
  return {
    modality: ["t1", "t2", "fused"].includes(search.get("mmod")) ? search.get("mmod") : "t1",
    wl: search.has("mwl") ? numberListParam(search, "mwl", [200, 110]) : null,
    invert: search.get("minv") === "1",
    cmap: CMAPS.includes(search.get("mcm")) ? search.get("mcm") : "gray",
    smooth: search.get("msm") !== "0", // smooth interpolation by default; msm=0 = nearest voxel
    overlays,
    threshold: numberParam(search, "mthr", 2, 0, 8),
    pos: search.has("mpos") ? numberListParam(search, "mpos", [0, 0, 0]) : null,
    marks: listParam(search, "mmk", MARKS).filter((mark) => MARKS.includes(mark)),
    crosshair: search.get("mxh") !== "0",
  };
}

function updateUrl() {
  if (!meta) return;
  setParams({
    mmod: S.modality === "t1" ? null : S.modality,
    mwl: S.wl.map((value) => Math.round(value)),
    minv: S.invert ? "1" : null, mcm: S.cmap === "gray" ? null : S.cmap, msm: S.smooth ? null : "0",
    mov: OVERLAYS.filter((name) => S.overlays[name][0]).map((name) => `${name}:${S.overlays[name][1]}`).join(",") || "",
    mthr: S.threshold, mpos: S.pos, mmk: S.marks.length === MARKS.length ? null : S.marks.join(",") || "", mxh: S.crosshair ? null : "0",
  });
  const url = new URL(window.location.href);
  if (!OVERLAYS.some((name) => S.overlays[name][0])) url.searchParams.set("mov", "");
  if (!S.marks.length) url.searchParams.set("mmk", "");
  window.history.replaceState(null, "", url);
}

registerState("mri", () => ({ ...structuredClone(S), loaded: Boolean(volumes), grid: meta?.grid.shape ?? null }));

// ---------------------------------------------------------------- rendering

function scheduleRender() {
  if (frame) return;
  frame = requestAnimationFrame(() => { frame = 0; renderViews(); });
}

function orientationLetter(vector) {
  const axis = [0, 1, 2].reduce((best, index) => Math.abs(vector[index]) > Math.abs(vector[best]) ? index : best, 0);
  const positive = vector[axis] > 0;
  return [["L", "R"], ["P", "A"], ["S", "I"]][axis][positive ? 0 : 1];
}

function screenAxes(view) {
  const layout = viewLayout(view, flipK);
  const vectors = [affine.dk, affine.di, affine.dj];
  const right = vectors[layout.col];
  const down = vectors[layout.row].map((value) => layout.flipRows ? -value : value);
  return { right: orientationLetter(right), left: orientationLetter(right.map((value) => -value)), down: orientationLetter(down), up: orientationLetter(down.map((value) => -value)) };
}

function viewGeometry(view) {
  const layout = viewLayout(view, flipK);
  const dims = sliceDims(meta.grid.shape, view);
  const spacing = meta.grid.spacing_mm;
  const canvas = byId(`mri-canvas-${view}`);
  const cssWidth = Math.max(160, canvas.parentElement.clientWidth);
  const aspect = (dims.rows * spacing[layout.row]) / (dims.cols * spacing[layout.col]);
  const cssHeight = Math.round(cssWidth * aspect);
  return { layout, dims, cssWidth, cssHeight, sx: cssWidth / dims.cols, sy: cssHeight / dims.rows };
}

function sliceImage(view, sliceIndex, dims) {
  const shape = meta.grid.shape;
  const [window, level] = S.wl;
  const lut = windowLevelLut(window, level, S.invert, intensityMax());
  const colors = colormapLut(S.cmap);
  const t1 = extractSlice(volumes.t1, shape, view, sliceIndex, flipK);
  const t2 = S.modality === "t1" ? null : extractSlice(volumes.t2, shape, view, sliceIndex, flipK);
  const anomaly = S.overlays.anomaly[0] ? extractSlice(volumes.anomaly, shape, view, sliceIndex, flipK) : null;
  const heterogeneity = S.overlays.heterogeneity[0] ? extractSlice(volumes.heterogeneity, shape, view, sliceIndex, flipK) : null;
  const masks = ["artifact", "brain", "csf"].some((name) => S.overlays[name][0]) ? extractSlice(volumes.masks, shape, view, sliceIndex, flipK) : null;
  const diverging = colormap("diverging");
  const inferno = colormap("inferno");
  const image = new ImageData(dims.cols, dims.rows);
  const pixels = image.data;
  const anomalyMeta = meta.volumes.anomaly;
  const heterogeneityMeta = meta.volumes.heterogeneity;
  const bits = meta.volumes.masks.bits;
  for (let index = 0; index < t1.length; index += 1) {
    let r;
    let g;
    let b;
    if (S.modality === "fused") {
      r = lut[t2[index]]; g = lut[t1[index]]; b = lut[t2[index]];
    } else {
      const value = lut[(S.modality === "t2" ? t2 : t1)[index]];
      r = colors[value * 3]; g = colors[value * 3 + 1]; b = colors[value * 3 + 2];
    }
    const blend = (color, alpha) => {
      r += (color[0] - r) * alpha; g += (color[1] - g) * alpha; b += (color[2] - b) * alpha;
    };
    if (masks) {
      for (const name of ["brain", "csf", "artifact"]) {
        if (S.overlays[name][0] && (masks[index] & bits[name])) blend(MASK_COLORS[name], S.overlays[name][1]);
      }
    }
    if (heterogeneity) {
      const z = dequantize(heterogeneity[index], heterogeneityMeta);
      if (Math.abs(z) >= S.threshold && z !== 0) blend(inferno(z / 8), S.overlays.heterogeneity[1]);
    }
    if (anomaly) {
      const z = dequantize(anomaly[index], anomalyMeta);
      if (Math.abs(z) >= S.threshold && Math.abs(z) > 1e-6) blend(diverging((z + 8) / 16), S.overlays.anomaly[1]);
    }
    const offset = index * 4;
    pixels[offset] = r; pixels[offset + 1] = g; pixels[offset + 2] = b; pixels[offset + 3] = 255;
  }
  return image;
}

function renderView(view) {
  const canvas = byId(`mri-canvas-${view}`);
  const geometry = viewGeometry(view);
  const { layout, dims, cssWidth, cssHeight, sx, sy } = geometry;
  const sliceIndex = S.pos[layout.slice];
  const context = prepareCanvas(canvas, cssWidth, cssHeight);
  context.fillStyle = "#000";
  context.fillRect(0, 0, cssWidth, cssHeight);
  const offscreen = document.createElement("canvas");
  offscreen.width = dims.cols;
  offscreen.height = dims.rows;
  offscreen.getContext("2d").putImageData(sliceImage(view, sliceIndex, dims), 0, 0);
  const state = viewState[view];
  context.save();
  context.translate(state.panX, state.panY);
  context.scale(state.zoom, state.zoom);
  context.imageSmoothingEnabled = S.smooth;
  if (S.smooth) context.imageSmoothingQuality = "high";
  context.drawImage(offscreen, 0, 0, cssWidth, cssHeight);
  const toScreen = ({ row, col }) => ({ x: (col + 0.5) * sx, y: (row + 0.5) * sy });
  const lineWidth = 1 / state.zoom;
  if (S.marks.includes("electrodes") && electrodes) {
    for (const shaft of electrodes.shafts) {
      if (!shaft.candidate) continue;
      const projection = projectSegment(affine, meta.grid.shape, view, sliceIndex, shaft.candidate.endpoint_a_patient_xyz_mm, shaft.candidate.endpoint_b_patient_xyz_mm, { flipK });
      const a = toScreen(projection.p0);
      const b = toScreen(projection.p1);
      const color = cssVar(shaft.hemisphere === "right" ? "--right" : "--left");
      context.save();
      context.globalAlpha = projection.alpha * 0.7;
      context.strokeStyle = color;
      context.lineWidth = 1.4 * lineWidth;
      context.setLineDash([4 * lineWidth, 3 * lineWidth]);
      context.beginPath();
      context.moveTo(a.x, a.y);
      context.lineTo(b.x, b.y);
      context.stroke();
      if (projection.inSlab) {
        const [s0, s1] = projection.inSlab;
        context.globalAlpha = 1;
        context.setLineDash([]);
        context.lineWidth = 3 * lineWidth;
        context.beginPath();
        context.moveTo(a.x + (b.x - a.x) * s0, a.y + (b.y - a.y) * s0);
        context.lineTo(a.x + (b.x - a.x) * s1, a.y + (b.y - a.y) * s1);
        context.stroke();
      }
      if (S.marks.includes("labels")) {
        context.globalAlpha = Math.max(projection.alpha, 0.6);
        context.fillStyle = color;
        context.font = `${11 * lineWidth}px system-ui`;
        context.fillText(shaft.name, b.x + 3 * lineWidth, b.y - 3 * lineWidth);
      }
      context.restore();
    }
  }
  if (S.marks.includes("clusters")) {
    for (const cluster of clusters) {
      const voxel = patientToVoxel(affine, cluster.peak_patient_xyz_mm);
      const point = toScreen(voxelToView(view, voxel, meta.grid.shape, flipK));
      const depth = pointDepthMm(affine, view, sliceIndex, cluster.peak_patient_xyz_mm, flipK);
      const onSlice = depth <= 3;
      context.save();
      context.globalAlpha = onSlice ? 1 : Math.min(1, Math.max(0.2, 1 - depth / 40));
      context.fillStyle = cssVar(cluster.channel === "asymmetry" ? "--asym" : "--het");
      context.strokeStyle = cssVar(cluster.hemisphere === "right" ? "--right" : "--left");
      context.lineWidth = (onSlice ? 2 : 1) * lineWidth;
      const radius = 4.5 * lineWidth;
      context.beginPath();
      if (cluster.channel === "asymmetry") context.arc(point.x, point.y, radius, 0, Math.PI * 2);
      else context.rect(point.x - radius, point.y - radius, radius * 2, radius * 2);
      context.fill();
      context.stroke();
      if (S.marks.includes("labels")) {
        context.fillStyle = "#fff";
        context.font = `${10 * lineWidth}px system-ui`;
        context.fillText(onSlice ? cluster.id : `${cluster.id} Δ${Math.round(depth)}mm`, point.x + 6 * lineWidth, point.y - 5 * lineWidth);
      }
      context.restore();
    }
  }
  if (S.crosshair) {
    const cross = toScreen(voxelToView(view, S.pos, meta.grid.shape, flipK));
    context.strokeStyle = "#ffe119";
    context.globalAlpha = 0.85;
    context.lineWidth = lineWidth;
    context.beginPath();
    context.moveTo(cross.x, 0);
    context.lineTo(cross.x, cssHeight);
    context.moveTo(0, cross.y);
    context.lineTo(cssWidth, cross.y);
    context.stroke();
    context.globalAlpha = 1;
  }
  context.restore();
  const letters = screenAxes(view);
  context.fillStyle = "#ffe119";
  context.font = "600 12px system-ui";
  context.textAlign = "center";
  context.fillText(letters.up, cssWidth / 2, 14);
  context.fillText(letters.down, cssWidth / 2, cssHeight - 5);
  context.textAlign = "left";
  context.fillText(letters.left, 5, cssHeight / 2);
  context.textAlign = "right";
  context.fillText(letters.right, cssWidth - 5, cssHeight / 2);
  const letter = AXIS_LETTER.title[view];
  byId(`mri-title-${view}`).textContent = `${t(view)}  ${letter}=${sliceIndex}/${dims.slices - 1}`;
  const slider = byId(`mri-slider-${view}`);
  slider.max = String(dims.slices - 1);
  slider.value = String(sliceIndex);
  slider.setAttribute("aria-valuetext", `${letter}=${sliceIndex}`);
  canvas.dataset.slice = String(sliceIndex);
  canvas.dataset.crosshair = S.pos.join(",");
  canvas.setAttribute("aria-label", `${t(view)} ${letter}=${sliceIndex}/${dims.slices - 1}`);
}

function renderViews() {
  if (!volumes) return;
  for (const view of VIEWS) renderView(view);
  syncToolbar();
  byId("mri-viewer-grid").dataset.ready = "true";
  updateUrl();
}

function readout(view, event) {
  const voxel = eventVoxel(view, event);
  if (!voxel) return;
  const shape = meta.grid.shape;
  const index = voxelIndex(shape, ...voxel);
  const xyz = voxelToPatient(affine, voxel);
  const masks = Object.entries(meta.volumes.masks.bits).filter(([, bit]) => volumes.masks[index] & bit).map(([name]) => t(name));
  byId("mri-readout").innerHTML = `<strong>${t("voxel")}</strong> (${voxel.join(", ")}) · <strong>${t("patient")}</strong> (${xyz.map((value) => fmt(value, 1)).join(", ")}) · <strong>${t("intensity")}</strong> T1 ${volumes.t1[index]}, T2 ${volumes.t2[index]} · <strong>${t("anomaly")}</strong> ${fmt(dequantize(volumes.anomaly[index], meta.volumes.anomaly), 2)} · <strong>${t("heterogeneity")}</strong> ${fmt(dequantize(volumes.heterogeneity[index], meta.volumes.heterogeneity), 2)} · <strong>${t("masks")}</strong> ${masks.join(", ") || "—"}`;
}

// ---------------------------------------------------------------- interaction

function eventVoxel(view, event) {
  const canvas = byId(`mri-canvas-${view}`);
  const box = canvas.getBoundingClientRect();
  const { layout, dims, sx, sy } = viewGeometry(view);
  const state = viewState[view];
  const x = ((event.clientX - box.left) - state.panX) / state.zoom;
  const y = ((event.clientY - box.top) - state.panY) / state.zoom;
  const col = Math.floor(x / sx);
  const row = Math.floor(y / sy);
  if (col < 0 || row < 0 || col >= dims.cols || row >= dims.rows) return null;
  return viewToVoxel(view, S.pos[layout.slice], row, col, meta.grid.shape, flipK);
}

function step(view, delta) {
  const { layout, dims } = viewGeometry(view);
  S.pos[layout.slice] = Math.min(dims.slices - 1, Math.max(0, S.pos[layout.slice] + delta));
  scheduleRender();
}

function bindView(view) {
  const canvas = byId(`mri-canvas-${view}`);
  let drag = null;
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    if (!volumes) return;
    canvas.setPointerCapture(event.pointerId);
    const mode = event.button === 2 ? "wl" : (event.shiftKey || event.button === 1) ? "pan" : "cross";
    drag = { mode, x: event.clientX, y: event.clientY, wl: [...S.wl], pan: [viewState[view].panX, viewState[view].panY] };
    if (mode === "cross") {
      const voxel = eventVoxel(view, event);
      if (voxel) { S.pos = voxel; scheduleRender(); }
    }
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!volumes) return;
    hoverView = view;
    readout(view, event);
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (drag.mode === "cross") {
      const voxel = eventVoxel(view, event);
      if (voxel) { S.pos = voxel; scheduleRender(); }
    } else if (drag.mode === "wl") {
      // Right-drag: one screen pixel = 1/255 of the stored intensity range.
      const unit = intensityMax() / 255;
      S.wl = [Math.min(intensityMax(), Math.max(1, drag.wl[0] + dx * unit)), Math.min(intensityMax(), Math.max(0, drag.wl[1] - dy * unit))];
      scheduleRender();
    } else {
      viewState[view].panX = drag.pan[0] + dx;
      viewState[view].panY = drag.pan[1] + dy;
      scheduleRender();
    }
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("pointerenter", () => { hoverView = view; });
  canvas.addEventListener("pointerleave", () => { if (hoverView === view) hoverView = null; });
  canvas.addEventListener("wheel", (event) => {
    if (!volumes) return;
    event.preventDefault();
    if (event.ctrlKey || event.metaKey) {
      const box = canvas.getBoundingClientRect();
      const state = viewState[view];
      const factor = event.deltaY < 0 ? 1.2 : 1 / 1.2;
      const next = Math.min(8, Math.max(1, state.zoom * factor));
      const px = event.clientX - box.left;
      const py = event.clientY - box.top;
      state.panX = px - (px - state.panX) * next / state.zoom;
      state.panY = py - (py - state.panY) * next / state.zoom;
      state.zoom = next;
      if (next === 1) { state.panX = 0; state.panY = 0; }
      scheduleRender();
    } else {
      step(view, event.deltaY < 0 ? 1 : -1);
    }
  }, { passive: false });
  canvas.addEventListener("dblclick", () => { viewState[view] = { zoom: 1, panX: 0, panY: 0 }; scheduleRender(); });
  canvas.addEventListener("keydown", (event) => handleKey(view, event));
  byId(`mri-prev-${view}`).addEventListener("click", () => step(view, -1));
  byId(`mri-next-${view}`).addEventListener("click", () => step(view, 1));
  byId(`mri-slider-${view}`).addEventListener("input", (event) => {
    S.pos[viewLayout(view).slice] = Number(event.target.value);
    scheduleRender();
  });
}

function handleKey(view, event) {
  if (!volumes) return false;
  const keys = { ArrowUp: 1, ArrowRight: 1, "+": 1, "=": 1, ArrowDown: -1, ArrowLeft: -1, "-": -1 };
  if (!(event.key in keys)) return false;
  event.preventDefault();
  step(view, keys[event.key]);
  return true;
}

function jumpToPatient(xyz) {
  if (!volumes) return;
  S.pos = clampVoxel(patientToVoxel(affine, xyz), meta.grid.shape);
  scheduleRender();
}

export function focusCluster(id) {
  const cluster = clusters.find((item) => item.id === id);
  if (!volumes || !cluster) { pendingClusters.push(id); return; }
  jumpToPatient(cluster.peak_patient_xyz_mm);
  byId("mri-jump-cluster").value = id;
}

function syncToolbar() {
  byId("mri-modality").value = S.modality;
  byId("mri-cmap").value = S.cmap;
  byId("mri-cmap").disabled = S.modality === "fused";
  byId("mri-invert").checked = S.invert;
  byId("mri-smooth").checked = S.smooth;
  byId("mri-crosshair").checked = S.crosshair;
  if (S.wl) {
    byId("mri-window").value = Math.round(S.wl[0]);
    byId("mri-window-output").value = Math.round(S.wl[0]);
    byId("mri-level").value = Math.round(S.wl[1]);
    byId("mri-level-output").value = Math.round(S.wl[1]);
  }
  byId("mri-threshold").value = S.threshold;
  byId("mri-threshold-output").value = S.threshold;
  for (const name of OVERLAYS) {
    byId(`mri-overlay-${name}`).checked = S.overlays[name][0];
    byId(`mri-opacity-${name}`).value = S.overlays[name][1];
    byId(`mri-opacity-${name}-output`).value = `${Math.round(S.overlays[name][1] * 100)}%`;
  }
  for (const mark of MARKS) byId(`mri-mark-${mark}`).checked = S.marks.includes(mark);
}

function bindToolbar() {
  byId("mri-modality").addEventListener("change", (event) => { S.modality = event.target.value; scheduleRender(); });
  byId("mri-cmap").addEventListener("change", (event) => { S.cmap = event.target.value; scheduleRender(); });
  byId("mri-invert").addEventListener("change", (event) => { S.invert = event.target.checked; scheduleRender(); });
  byId("mri-smooth").addEventListener("change", (event) => { S.smooth = event.target.checked; scheduleRender(); });
  byId("mri-crosshair").addEventListener("change", (event) => { S.crosshair = event.target.checked; scheduleRender(); });
  byId("mri-window").addEventListener("input", (event) => { S.wl = [Number(event.target.value), S.wl[1]]; scheduleRender(); });
  byId("mri-level").addEventListener("input", (event) => { S.wl = [S.wl[0], Number(event.target.value)]; scheduleRender(); });
  byId("mri-threshold").addEventListener("input", (event) => { S.threshold = Number(event.target.value); scheduleRender(); });
  for (const name of OVERLAYS) {
    byId(`mri-overlay-${name}`).addEventListener("change", (event) => { S.overlays[name][0] = event.target.checked; scheduleRender(); });
    byId(`mri-opacity-${name}`).addEventListener("input", (event) => { S.overlays[name][1] = Number(event.target.value); scheduleRender(); });
  }
  for (const mark of MARKS) {
    byId(`mri-mark-${mark}`).addEventListener("change", (event) => {
      S.marks = MARKS.filter((name) => (name === mark ? event.target.checked : S.marks.includes(name)));
      scheduleRender();
    });
  }
  byId("mri-reset").addEventListener("click", () => {
    for (const view of VIEWS) viewState[view] = { zoom: 1, panX: 0, panY: 0 };
    S.wl = defaultWindow();
    S.pos = meta.grid.shape.map((size) => Math.floor(size / 2));
    scheduleRender();
  });
  byId("mri-jump-cluster").addEventListener("change", (event) => { if (event.target.value) focusCluster(event.target.value); });
  byId("mri-jump-shaft").addEventListener("change", (event) => {
    const shaft = electrodes?.shafts.find((item) => item.name === event.target.value);
    if (shaft?.candidate) jumpToPatient(shaft.candidate.centroid_patient_xyz_mm);
  });
  document.addEventListener("keydown", (event) => {
    if (!hoverView || event.defaultPrevented || event.target.closest?.("input, select, textarea, button, canvas")) return;
    handleKey(hoverView, event);
  });
}

function defaultWindow() {
  const volume = meta.volumes[S.modality === "t2" ? "t2" : "t1"];
  const [low, high] = volume.default_window ?? volume.default_window_u8;
  return [Math.max(1, high - low), (high + low) / 2];
}

// Largest stored intensity of T1/T2 (255 for 8-bit exports, the real maximum for uint16).
function intensityMax() {
  if (!meta) return 255;
  return Math.max(meta.volumes.t1.max_value ?? 255, meta.volumes.t2.max_value ?? 255);
}

function setWindowSliderRange() {
  for (const id of ["mri-window", "mri-level"]) byId(id).max = String(intensityMax());
  if (S.wl) S.wl = [Math.min(intensityMax(), Math.max(1, S.wl[0])), Math.min(intensityMax(), Math.max(0, S.wl[1]))];
}

// Volumes may be gzip files (served without Content-Encoding, e.g. by GitHub Pages);
// a server that already decoded them returns plain bytes, so check the gzip magic.
async function readVolume(response, volume, size) {
  let buffer = await response.arrayBuffer();
  const head = new Uint8Array(buffer, 0, Math.min(2, buffer.byteLength));
  if (head[0] === 0x1f && head[1] === 0x8b) {
    if (typeof DecompressionStream === "undefined") throw new Error("This browser cannot decompress the MRI volume (DecompressionStream)");
    buffer = await new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }
  const array = volume.dtype === "uint16" ? new Uint16Array(buffer) : new Uint8Array(buffer);
  if (array.length !== size) throw new Error(`${volume.file}: ${array.length} voxels, expected ${size}`);
  return array;
}

function populateJumpLists() {
  byId("mri-jump-cluster").innerHTML = `<option value="">${esc(t("choose"))}</option>${clusters.map((cluster) => `<option value="${esc(cluster.id)}">${esc(cluster.id)} · ${esc(cluster.channel)} · ${esc(t(cluster.hemisphere))}</option>`).join("")}`;
  byId("mri-jump-shaft").innerHTML = `<option value="">${esc(t("choose"))}</option>${(electrodes?.shafts ?? []).filter((shaft) => shaft.candidate).map((shaft) => `<option value="${esc(shaft.name)}">${esc(shaft.name)} · ${esc(t(shaft.hemisphere))}</option>`).join("")}`;
}

// ---------------------------------------------------------------- electrode panel

function renderElectrodes() {
  if (!electrodes) return;
  const svg = byId("electrode-chart");
  const shafts = electrodes.shafts;
  const maximum = Math.max(30, ...shafts.map((shaft) => shaft.length_error_mm ?? 0));
  const x = linearScale([0, maximum], [70, 600]);
  const height = shafts.length * 24 + 50;
  svg.setAttribute("viewBox", `0 0 640 ${height}`);
  svg.innerHTML = `${niceTicks(0, maximum, 6).map((tick) => `<g class="axis-tick"><line class="grid-line" x1="${x(tick)}" x2="${x(tick)}" y1="8" y2="${height - 30}"/><text x="${x(tick)}" y="${height - 14}" text-anchor="middle">${tick}</text></g>`).join("")}${shafts.map((shaft, index) => {
    const y = 10 + index * 24;
    const tip = `${shaft.name} · ${t(shaft.hemisphere)} · ${t("lengthError")} ${fmt(shaft.length_error_mm, 1)} · ${t("relError")} ${fmt(shaft.length_relative_error, 2)} · ${t("plausible")}: ${t(shaft.plausible ? "yes" : "no")}`;
    return `<g><text x="62" y="${y + 13}" text-anchor="end" class="small-label">${esc(shaft.name)}</text><rect class="electrode-bar ${shaft.plausible ? "plausible" : "implausible"} ${shaft.hemisphere}" x="70" y="${y + 3}" width="${Math.max(1, x(shaft.length_error_mm ?? 0) - 70)}" height="15" tabindex="0" data-tip="${esc(tip)}" role="img" aria-label="${esc(tip)}"/><text x="${x(shaft.length_error_mm ?? 0) + 4}" y="${y + 14}" class="small-label">${fmt(shaft.length_error_mm, 1)}</text></g>`;
  }).join("")}<text x="335" y="${height - 1}" text-anchor="middle" class="axis-title">${esc(t("lengthError"))}</text>`;
  bindTooltips(svg);
  byId("electrode-legend").innerHTML = `<span><i class="swatch plausible"></i>${esc(t("plausibleLegend"))}</span> <span><i class="swatch implausible"></i>${esc(t("implausibleLegend"))}</span>`;
  byId("electrode-table").querySelector("tbody").innerHTML = shafts.map((shaft) => `<tr><td>${esc(shaft.name)}</td><td>${t(shaft.hemisphere)}</td><td>${t(shaft.matched ? "yes" : "no")}</td><td>${t(shaft.plausible ? "yes" : "no")}</td><td>${fmt(shaft.reference_length_mm, 1)}</td><td>${fmt(shaft.candidate?.length_mm, 1)}</td><td>${fmt(shaft.length_error_mm, 2)}</td><td>${fmt(shaft.length_relative_error, 3)}</td></tr>`).join("");
  const metrics = electrodes.metrics;
  byId("electrode-metrics").innerHTML = `${metrics.matched_shafts}/${metrics.total_shafts} ${esc(t("matched")).toLowerCase()} · ${metrics.plausible_shafts} ${esc(t("plausible")).toLowerCase()} · ${esc(t("lengthError"))} ${fmt(metrics.mean_length_error_mm, 2)}<br><span class="source">source: ${esc(electrodes.source)}</span>`;
}

// ---------------------------------------------------------------- loading

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw Object.assign(new Error(`${response.status}: ${path}`), { status: response.status });
  return response.json();
}

export function ensureMriLoaded() {
  if (loadPromise) return loadPromise;
  byId("mri-status").textContent = t("loading");
  loadPromise = (async () => {
    const [clusterData, electrodeData] = await Promise.all([fetchJson("data/clusters.json"), fetchJson("data/electrodes.json")]);
    clusters = clusterData.clusters;
    electrodes = electrodeData;
    renderElectrodes();
    try {
      meta = await fetchJson("data/mri/volume.json");
    } catch (error) {
      if (error.status === 404) {
        byId("mri-placeholder").hidden = false;
        byId("mri-status").textContent = "";
        byId("mri-viewer-grid").dataset.ready = "placeholder";
        populateJumpLists();
        return;
      }
      throw error;
    }
    const size = meta.grid.shape.reduce((a, b) => a * b, 1);
    const entries = await Promise.all(["t1", "t2", "anomaly", "heterogeneity", "masks"].map(async (name) => {
      const response = await fetch(`data/mri/${meta.volumes[name].file}`);
      if (!response.ok) throw new Error(`${response.status}: ${meta.volumes[name].file}`);
      return [name, await readVolume(response, meta.volumes[name], size)];
    }));
    volumes = Object.fromEntries(entries);
    affine = makeAffine(meta.grid);
    flipK = meta.grid.d_slice_mm[2] > 0;
    S.wl ??= defaultWindow();
    setWindowSliderRange();
    if (!S.pos || S.pos.some((value, axis) => !(value >= 0 && value < meta.grid.shape[axis]))) S.pos = meta.grid.shape.map((value) => Math.floor(value / 2));
    S.pos = S.pos.map(Math.round);
    populateJumpLists();
    byId("mri-placeholder").hidden = true;
    byId("mri-status").textContent = "";
    renderViews();
    new ResizeObserver(() => scheduleRender()).observe(byId("mri-viewer-grid"));
    for (const id of pendingClusters.splice(0)) focusCluster(id);
  })().catch((error) => {
    byId("mri-status").textContent = `${t("error")}: ${error.message}`;
  });
  return loadPromise;
}

function applyLanguage() {
  document.querySelectorAll("[data-mri-i18n]").forEach((element) => { element.textContent = t(element.dataset.mriI18n); });
  for (const view of VIEWS) {
    byId(`mri-prev-${view}`).setAttribute("aria-label", `${t("prev")} · ${t(view)}`);
    byId(`mri-next-${view}`).setAttribute("aria-label", `${t("next")} · ${t(view)}`);
    byId(`mri-slider-${view}`).setAttribute("aria-label", t(view));
  }
  if (electrodes) { renderElectrodes(); populateJumpLists(); }
  if (volumes) scheduleRender();
}

export function initDicomViewer() {
  for (const view of VIEWS) bindView(view);
  bindToolbar();
  syncToolbar(); // reflect permalink state before the volume is loaded
  document.addEventListener("lab-language", (event) => { language = event.detail; applyLanguage(); });
  document.addEventListener("lab-cluster-select", (event) => {
    if (volumes) focusCluster(event.detail.id);
  });
  applyLanguage();
  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      observer.disconnect();
      ensureMriLoaded();
    }
  }, { rootMargin: "400px 0px" });
  observer.observe(byId("mri-viewer"));
}
