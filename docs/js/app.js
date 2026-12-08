import { buildProximityGraph, jaccard, neighborsOf, edgeKey } from "./graph-core.js";
import { clamp, downloadJson, formatInteger, formatNumber, sourceTag } from "./data-utils.js";
import { initSeegWavelet } from "./seeg-wavelet.js";
import { initEdfRecruitment } from "./edf-recruitment.js";

const I18N = {
  ru: {
    skip: "К содержимому", navHemispheres: "Полушария", navClusters: "Кластеры", navGraph: "Граф",
    navImplant: "Имплант", navTemporal: "Время", navRecruitment: "EDF recruitment", navSeeg: "sEEG / CWT", navMethods: "Методика", themeDark: "Тёмная тема",
    themeLight: "Светлая тема", exportState: "Экспорт состояния", pageTitle: "sEEG + MRI · Мультимодальная лаборатория",
    eyebrow: "Интерактивный исследовательский отчёт · один замороженный эксперимент",
    heroTitle: "sEEG + MRI: интерактивная лаборатория структурной асимметрии",
    heroLead: "Исследуйте реальные предрассчитанные результаты: сравнение полушарий, кластеры MRI, граф пространственной близости и проверку согласованности с sEEG-кандидатами.",
    badgeOffline: "Без backend", badgeFrozen: "Замороженные артефакты", badgeRepro: "Воспроизводимый граф",
    medicalNotice: "Исследовательский и образовательный инструмент. Структурная аномалия не равна поражению, а результат не предназначен для диагностики.",
    flowMasks: "маски и две модальности", flowChannels: "независимые каналы", flowGraph: "близость, не причинность", flowCompare: "сравнение и расхождения",
    maskingLabel: "Метод маскирования", hemisphereTitle: "Лаборатория полушарий",
    hemisphereLead: "Средняя асимметрия выше слева, но групповой индекс не локализует эпилептогенную зону.",
    clusterTitle: "Обозреватель кластеров", clusterLead: "Выбор строки синхронизирует характеристики, MRI-срезы, соседей и узел графа.",
    channel: "Канал", hemisphere: "Полушарие", all: "Все", right: "Правое", left: "Левое",
    minVoxels: "Минимум вокселов", sortBy: "Сортировка", totalMass: "Общая масса", voxelCount: "Число вокселов",
    peakValue: "Пиковое z", searchNode: "Поиск узла", clusterTableCaption: "Найденные кластеры; нажмите строку для выбора",
    meanZ: "Среднее |z|", graphTitle: "Граф пространственной близости",
    graphLead: "Рёбра вычисляются заново по сохранённым patient xyz; MRI-карты и кластеры не изменяются.",
    graphNotice: "Изменение параметров перестраивает только граф по уже найденным кластерам. Кластеры, маски и anomaly maps заново не вычисляются.",
    distanceThreshold: "Порог расстояния, мм", nodeSize: "Размер узла", hideIsolated: "Скрыть изолированные узлы",
    resetGraph: "Сброс: 40 мм, k=3", legend: "Легенда", edgeMeaning: "Линия = 3D-близость, не время и не причинность",
    edgeTable: "Табличная альтернатива рёбрам", sourceNode: "Узел A", targetNode: "Узел B", distanceMm: "Расстояние, мм", weight: "Вес",
    implantTitle: "Гипотеза импланта: два уровня проверки", implantLead: "Похожие межполушарные отношения и воксельная корреляция отвечают на разные вопросы.",
    coarseLevel: "Уровень 1 · отношения", voxelLevel: "Уровень 2 · воксели",
    implantConclusion: "Грубые отношения похожи, но воксельная корреляция близка к нулю. Проверка не поддерживает утверждение, что anomaly map в основном определяется близостью к импланту. Это не доказывает отсутствие влияния импланта.",
    temporalTitle: "Temporal / structural comparison и контроль качества",
    temporalLead: "Сохранённый отчёт специально показывает и проблемный uncropped tail: согласие эвристик не означает правильной детекции.",
    montage: "Монтаж", timelineRange: "Масштаб шкалы", fullRecording: "Вся запись", eventNeighborhood: "Окрестность события",
    pick: "Выбор", interval: "Начало–конец, с", peakSeconds: "Пик, с", channelsCount: "Каналы", alignment: "Structural alignment",
    methodsTitle: "Методика, ограничения и воспроизводимость", methodsLead: "Каждая метрика сопровождается источником; ограничения являются частью результата.",
    limitsTitle: "Что можно и нельзя заключить", manifestTitle: "Манифест экспорта", sourceFigures: "Исходные составные рисунки",
    downloads: "Подготовленные данные", footer: "Исследовательский прототип · не медицинское изделие · исходные DICOM/EDF не публикуются", toTop: "Наверх ↑",
    meanAbs: "Среднее |anomaly z|", maxAbs: "Максимум |anomaly z|", p99Abs: "99-й процентиль |anomaly z|",
    artifactVoxels: "Вокселы артефакта", artifactFraction: "Доля артефакта в мозге", liTitle: "Индекс латерализации",
    liText: "LI = (R − L) / (R + L). Знак указывает влево, но это агрегатная статистика, а не локализация очага.",
    midlineTitle: "Проверка срединной плоскости", midlineX: "Срединная x, мм", mirrorCorr: "Зеркальная корреляция",
    heteroTitle: "Независимый канал heterogeneity", heteroText: "Показатели whole-head не складываются с asymmetry в единый score.",
    voxels: "Вокселы", meanHetero: "Среднее heterogeneity z", maxHetero: "Максимум heterogeneity z", p99Hetero: "99-й процентиль",
    selectedCluster: "Выбранный кластер", peakVoxel: "Пиковый воксель (k, i, j)", patientXyz: "Patient xyz, мм",
    csfWarning: "Для heterogeneity возможен вклад границы CSF и partial volume. Маленький кластер не следует автоматически называть патологией.",
    asymWarning: "Асимметрия — статистический кандидат, а не подтверждённое поражение и не доказательство эпилептогенной зоны.",
    nearestNeighbors: "Ближайшие кластеры по 3D-расстоянию", connectedNow: "связан сейчас", notConnectedNow: "не связан сейчас",
    axial: "Аксиальная проекция", coronal: "Фронтальная проекция", sagittal: "Сагиттальная проекция",
    onSlice: "на срезе", offSlice: "вне среза", depthTitle: "Глубина узлов относительно среза",
    limitedImage: "Доступен только composite PNG; per-cluster depth не экспортирован.",
    overlayLabel: "Фон и наложение", graphEdges: "Рёбра", graphComponents: "Компоненты", graphIsolated: "Изолированные узлы",
    graphJaccard: "Jaccard с GraphML", graphSource: "multimodal_result/structural_anomaly_graph.graphml",
    coarseArtifact: "Отношение долей артефакта R/L", coarseAnomaly: "Отношение mean anomaly R/L",
    coarseText: "Близость этих отношений может выглядеть как поддержка гипотезы импланта, но не проверяет пространственную связь внутри объёма.",
    voxelCorrelation: "Корреляция anomaly и расстояния до артефакта", voxelSample: "Вокселов в проверке",
    voxelText: "Значение близко к нулю: линейная связь между близостью к импланту и величиной аномалии не обнаружена.",
    temporalPick: "Temporal pick", structuralPick: "Structural pick", agreement: "Совпадение picks",
    yes: "да", no: "нет", candidateCount: "Кандидаты", annotation: "Аннотированное событие", cropBoundary: "Граница crop 10550 с",
    temporalLabel: "Temporal", structuralLabel: "Structural", noOverlap: "Нет перекрытий с аннотацией",
    overlapCandidates: "Перекрывающих blind candidates", temporalOverlap: "Temporal pick перекрывает аннотацию",
    structuralOverlap: "Structural pick перекрывает аннотацию", agreementLesson: "Согласие эвристик — не доказательство правильности. Оба native pick не перекрывают аннотированный приступ.",
    disagreementLesson: "Bipolar picks различаются, и ни один не перекрывает аннотированный приступ.",
    heuristicNote: "Score, confidence и structural alignment — эвристические значения, не калиброванные вероятности.",
    commit: "Git commit", exportedAt: "Время экспорта", imageMode: "Режим изображений", sourceHashes: "SHA-256 источников",
    generatedFiles: "Сгенерированные файлы", graphSettings: "Параметры исходного графа",
    loading: "Загрузка данных…", loadError: "Не удалось загрузить данные лаборатории", empty: "Нет кластеров по текущим фильтрам",
    stateExported: "Текущая конфигурация сохранена в JSON",
    limit0: "Post-implant MRI статична: временной оси, как у sEEG, у неё нет.",
    limit1: "Нет CT, pre-implant baseline и независимой lesion mask для проверки клинической точности.",
    limit2: "Asymmetry по построению не обнаруживает bilateral и midline изменения.",
    limit3: "Heterogeneity чувствительна к CSF boundary и partial-volume эффекту.",
    limit4: "Маска импланта эвристическая; brain-shift и bias-field correction не выполнялись.",
    limit5: "Граф близости не причинный и не описывает распространение события во времени.",
    limit6: "Один случай не доказывает клиническую чувствительность или специфичность.",
    limit7: "Изменение threshold/top-k не пересчитывает маски, кластеры или anomaly maps.",
  },
  en: {
    skip: "Skip to content", navHemispheres: "Hemispheres", navClusters: "Clusters", navGraph: "Graph",
    navImplant: "Implant", navTemporal: "Timeline", navRecruitment: "EDF recruitment", navSeeg: "sEEG / CWT", navMethods: "Methods", themeDark: "Dark theme",
    themeLight: "Light theme", exportState: "Export state", pageTitle: "sEEG + MRI · Multimodal laboratory",
    eyebrow: "Interactive research report · one frozen experiment",
    heroTitle: "sEEG + MRI: interactive structural-asymmetry laboratory",
    heroLead: "Explore real precomputed results: hemisphere comparison, MRI clusters, a spatial-proximity graph, and consistency checks against sEEG candidates.",
    badgeOffline: "No backend", badgeFrozen: "Frozen artifacts", badgeRepro: "Reproducible graph",
    medicalNotice: "A research and educational tool. Structural anomaly does not mean a lesion; this is not intended for diagnosis.",
    flowMasks: "masks and two modalities", flowChannels: "independent channels", flowGraph: "proximity, not causality", flowCompare: "comparison and disagreement",
    maskingLabel: "Masking method", hemisphereTitle: "Hemisphere laboratory",
    hemisphereLead: "Mean asymmetry is higher on the left, but a group-level index does not localize an epileptogenic zone.",
    clusterTitle: "Cluster explorer", clusterLead: "Selecting a row synchronizes metrics, MRI slices, neighbours, and the graph node.",
    channel: "Channel", hemisphere: "Hemisphere", all: "All", right: "Right", left: "Left",
    minVoxels: "Minimum voxels", sortBy: "Sort by", totalMass: "Total mass", voxelCount: "Voxel count",
    peakValue: "Peak z", searchNode: "Search node", clusterTableCaption: "Detected clusters; select a row",
    meanZ: "Mean |z|", graphTitle: "Spatial-proximity graph",
    graphLead: "Edges are recomputed from stored patient xyz; MRI maps and clusters remain unchanged.",
    graphNotice: "Parameter changes rebuild only the graph over existing clusters. Clusters, masks, and anomaly maps are not recomputed.",
    distanceThreshold: "Distance threshold, mm", nodeSize: "Node size", hideIsolated: "Hide isolated nodes",
    resetGraph: "Reset: 40 mm, k=3", legend: "Legend", edgeMeaning: "Line = 3-D proximity, not time or causality",
    edgeTable: "Accessible edge table", sourceNode: "Node A", targetNode: "Node B", distanceMm: "Distance, mm", weight: "Weight",
    implantTitle: "Implant hypothesis: two levels of evidence", implantLead: "Similar hemisphere ratios and voxel-wise correlation answer different questions.",
    coarseLevel: "Level 1 · ratios", voxelLevel: "Level 2 · voxels",
    implantConclusion: "The coarse ratios are similar, but voxel-wise correlation is near zero. This check does not support the claim that the anomaly map mainly tracks implant proximity. It does not prove the implant has no effect.",
    temporalTitle: "Temporal / structural comparison and quality control",
    temporalLead: "The saved report deliberately retains the problematic uncropped tail: heuristic agreement does not mean correct detection.",
    montage: "Montage", timelineRange: "Timeline range", fullRecording: "Whole recording", eventNeighborhood: "Event neighbourhood",
    pick: "Pick", interval: "Start–end, s", peakSeconds: "Peak, s", channelsCount: "Channels", alignment: "Structural alignment",
    methodsTitle: "Methods, limitations, and reproducibility", methodsLead: "Every metric carries its source; limitations are part of the result.",
    limitsTitle: "What can and cannot be concluded", manifestTitle: "Export manifest", sourceFigures: "Original composite figures",
    downloads: "Prepared data", footer: "Research prototype · not a medical device · source DICOM/EDF are not published", toTop: "Back to top ↑",
    meanAbs: "Mean |anomaly z|", maxAbs: "Maximum |anomaly z|", p99Abs: "99th percentile |anomaly z|",
    artifactVoxels: "Artifact voxels", artifactFraction: "Artifact fraction of brain", liTitle: "Lateralization index",
    liText: "LI = (R − L) / (R + L). The sign points left, but this is an aggregate statistic, not a focus localization.",
    midlineTitle: "Midline check", midlineX: "Midline x, mm", mirrorCorr: "Mirror correlation",
    heteroTitle: "Independent heterogeneity channel", heteroText: "Whole-head metrics are not merged with asymmetry into one score.",
    voxels: "Voxels", meanHetero: "Mean heterogeneity z", maxHetero: "Maximum heterogeneity z", p99Hetero: "99th percentile",
    selectedCluster: "Selected cluster", peakVoxel: "Peak voxel (k, i, j)", patientXyz: "Patient xyz, mm",
    csfWarning: "Heterogeneity may be affected by CSF boundaries and partial volume. A small cluster must not automatically be called pathology.",
    asymWarning: "Asymmetry is a statistical candidate, not a confirmed lesion or evidence of an epileptogenic zone.",
    nearestNeighbors: "Nearest clusters by 3-D distance", connectedNow: "connected now", notConnectedNow: "not connected now",
    axial: "Axial", coronal: "Coronal", sagittal: "Sagittal", onSlice: "on slice", offSlice: "off slice",
    depthTitle: "Node depth relative to the slice", limitedImage: "Composite PNG only; per-cluster depth was not exported.",
    overlayLabel: "Background and overlay", graphEdges: "Edges", graphComponents: "Components", graphIsolated: "Isolated nodes",
    graphJaccard: "Jaccard with GraphML", graphSource: "multimodal_result/structural_anomaly_graph.graphml",
    coarseArtifact: "Artifact-fraction ratio R/L", coarseAnomaly: "Mean-anomaly ratio R/L",
    coarseText: "Their similarity may look like support for the implant hypothesis, but it does not test spatial dependence within the volume.",
    voxelCorrelation: "Anomaly vs. distance-from-artifact correlation", voxelSample: "Voxels in the check",
    voxelText: "Near zero: no linear relationship between implant proximity and anomaly magnitude was found.",
    temporalPick: "Temporal pick", structuralPick: "Structural pick", agreement: "Picks agree",
    yes: "yes", no: "no", candidateCount: "Candidates", annotation: "Annotated event", cropBoundary: "Crop boundary 10550 s",
    temporalLabel: "Temporal", structuralLabel: "Structural", noOverlap: "No overlap with the annotation",
    overlapCandidates: "Overlapping blind candidates", temporalOverlap: "Temporal pick overlaps annotation",
    structuralOverlap: "Structural pick overlaps annotation", agreementLesson: "Heuristic agreement is not proof of correctness. Both native picks miss the annotated seizure.",
    disagreementLesson: "Bipolar picks differ, and neither overlaps the annotated seizure.",
    heuristicNote: "Score, confidence, and structural alignment are heuristic values, not calibrated probabilities.",
    commit: "Git commit", exportedAt: "Exported at", imageMode: "Image mode", sourceHashes: "Source SHA-256 entries",
    generatedFiles: "Generated files", graphSettings: "Original graph settings",
    loading: "Loading data…", loadError: "Could not load laboratory data", empty: "No clusters match the current filters",
    stateExported: "Current configuration saved as JSON",
    limit0: "Post-implant MRI is static: unlike sEEG, it has no time axis.",
    limit1: "No CT, pre-implant baseline, or independent lesion mask exists for clinical accuracy validation.",
    limit2: "Asymmetry is blind by construction to bilateral and midline changes.",
    limit3: "Heterogeneity is sensitive to CSF boundaries and partial-volume effects.",
    limit4: "The implant mask is heuristic; no brain-shift or bias-field correction was performed.",
    limit5: "The proximity graph is non-causal and does not describe event propagation in time.",
    limit6: "One case does not establish clinical sensitivity or specificity.",
    limit7: "Changing threshold/top-k does not recompute masks, clusters, or anomaly maps.",
  },
};

const DEFAULT_STATE = {
  lang: "ru", theme: "light", cluster: "asym_0", montage: "none", threshold: 40, k: 3,
  size: "voxel_count", hideIsolated: false, range: "full", channel: "all", side: "all",
  minVoxels: 0, sort: "total_mass", query: "", evidence: "coarse",
};
const state = readState();
let summary;
let clusterData;
let graphData;
let candidateData;
let manifest;
let graphResult;
const byId = (id) => document.getElementById(id);
const t = (key) => I18N[state.lang][key] ?? I18N.en[key] ?? key;
const fmt = (value, digits = 3) => formatNumber(value, digits, state.lang);
const esc = (value) => String(value).replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[character]));

function readState() {
  const params = new URLSearchParams(window.location.search);
  const next = { ...DEFAULT_STATE };
  for (const key of ["lang", "theme", "cluster", "montage", "size", "range", "channel", "side", "sort", "evidence"]) {
    if (params.has(key)) next[key] = params.get(key);
  }
  next.lang = next.lang === "en" ? "en" : "ru";
  next.theme = next.theme === "dark" ? "dark" : "light";
  next.montage = next.montage === "bipolar" ? "bipolar" : "none";
  next.size = next.size === "total_mass" ? "total_mass" : "voxel_count";
  next.range = next.range === "event" ? "event" : "full";
  next.channel = ["all", "asymmetry", "heterogeneity"].includes(next.channel) ? next.channel : "all";
  next.side = ["all", "right", "left"].includes(next.side) ? next.side : "all";
  next.sort = ["total_mass", "voxel_count", "peak_value"].includes(next.sort) ? next.sort : "total_mass";
  next.evidence = next.evidence === "voxel" ? "voxel" : "coarse";
  next.threshold = clamp(Number(params.get("threshold") ?? next.threshold) || 0, 0, 80);
  next.k = clamp(Math.round(Number(params.get("k") ?? next.k) || 3), 1, 5);
  next.minVoxels = Math.max(0, Math.round(Number(params.get("min") ?? 0) || 0));
  next.hideIsolated = params.get("hide") === "1";
  next.query = params.get("q") ?? "";
  return next;
}

function updateUrl() {
  const url = new URL(window.location.href);
  const params = {
    lang: state.lang, theme: state.theme, cluster: state.cluster, montage: state.montage,
    threshold: state.threshold, k: state.k, size: state.size, range: state.range,
    channel: state.channel, side: state.side, min: state.minVoxels, sort: state.sort,
    q: state.query, evidence: state.evidence,
  };
  for (const [key, value] of Object.entries(params)) url.searchParams.set(key, String(value));
  if (state.hideIsolated) url.searchParams.set("hide", "1");
  else url.searchParams.delete("hide");
  window.history.replaceState(null, "", url);
}

function applyLanguage() {
  document.documentElement.lang = state.lang;
  document.documentElement.dataset.theme = state.theme;
  document.title = t("pageTitle");
  document.querySelectorAll("[data-i18n]").forEach((element) => {
    element.textContent = t(element.dataset.i18n);
  });
  byId("language-toggle").textContent = state.lang === "ru" ? "EN" : "RU";
  byId("language-toggle").setAttribute("aria-label", state.lang === "ru" ? "Switch to English" : "Переключить на русский");
  byId("theme-toggle").textContent = t(state.theme === "light" ? "themeDark" : "themeLight");
  document.dispatchEvent(new CustomEvent("lab-language", { detail: state.lang }));
}

function renderAll() {
  applyLanguage();
  byId("masking-method").textContent = summary.implant.masking_method;
  renderHemispheres();
  syncControls();
  renderClusters();
  renderGraph();
  renderImplant();
  renderTemporal();
  renderMethods();
  updateUrl();
}

function syncControls() {
  byId("channel-filter").value = state.channel;
  byId("side-filter").value = state.side;
  byId("min-voxels").value = state.minVoxels;
  byId("sort-clusters").value = state.sort;
  byId("node-search").value = state.query;
  byId("distance-threshold").value = state.threshold;
  byId("distance-output").value = state.threshold;
  byId("top-k").value = state.k;
  byId("topk-output").value = state.k;
  byId("node-size").value = state.size;
  byId("hide-isolated").checked = state.hideIsolated;
  byId("montage-select").value = state.montage;
  byId("timeline-range").value = state.range;
}

function renderHemispheres() {
  const data = summary.hemisphere;
  const metrics = [
    ["voxel_count", "voxels", 0],
    ["mean_abs_anomaly", "meanAbs", 5],
    ["max_abs_anomaly", "maxAbs", 4],
    ["p99_abs_anomaly", "p99Abs", 4],
    ["artifact_voxel_count", "artifactVoxels", 0],
    ["artifact_fraction_of_brain", "artifactFraction", 5],
  ];
  byId("hemisphere-metrics").innerHTML = metrics.map(([key, label, digits]) => {
    const right = data.right_hemisphere[key];
    const left = data.left_hemisphere[key];
    const maximum = Math.max(Math.abs(right), Math.abs(left), 1e-12);
    const side = (name, value, className) => `<div class="metric-side ${className}"><div><span class="label">${t(name)}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.abs(value) / maximum * 100}%"></div></div></div><strong>${fmt(value, digits)}</strong></div>`;
    return `<div class="metric-row"><div class="metric-name"><strong>${t(label)}</strong><small>${key}</small></div>${side("right", right, "right")}${side("left", left, "left")}${sourceTag(`${summary.sources.hemisphere}#/{side}_hemisphere/${key}`)}</div>`;
  }).join("");
  const right = data.right_hemisphere.mean_abs_anomaly;
  const left = data.left_hemisphere.mean_abs_anomaly;
  const li = (right - left) / (right + left);
  byId("li-card").innerHTML = `<h3>${t("liTitle")}</h3><span class="big-number" id="li-value">${fmt(li, 6)}</span><strong>${t("left")}</strong><p>${t("liText")}</p>${sourceTag(`${summary.sources.hemisphere}#/mean_abs_anomaly`)}`;
  byId("midline-card").innerHTML = `<h3>${t("midlineTitle")}</h3><dl class="definition-list"><dt>${t("midlineX")}</dt><dd>${fmt(data.midline_x_mm, 6)}</dd><dt>${t("mirrorCorr")}</dt><dd>${fmt(data.midline_mirror_correlation, 6)}</dd></dl>${sourceTag(summary.sources.hemisphere)}`;
  const hetero = summary.heterogeneity;
  byId("heterogeneity-card").innerHTML = `<h3>${t("heteroTitle")}</h3><dl class="definition-list"><dt>${t("voxels")}</dt><dd>${formatInteger(hetero.voxel_count, state.lang)}</dd><dt>${t("meanHetero")}</dt><dd>${fmt(hetero.mean_heterogeneity_z, 5)}</dd><dt>${t("maxHetero")}</dt><dd>${fmt(hetero.max_heterogeneity_z, 5)}</dd><dt>${t("p99Hetero")}</dt><dd>${fmt(hetero.p99_heterogeneity_z, 5)}</dd></dl><p class="muted">${t("heteroText")}</p>${sourceTag(summary.sources.heterogeneity)}`;
}

function filteredClusters() {
  const query = state.query.trim().toLowerCase();
  return clusterData.clusters
    .filter((cluster) => state.channel === "all" || cluster.channel === state.channel)
    .filter((cluster) => state.side === "all" || cluster.hemisphere === state.side)
    .filter((cluster) => cluster.voxel_count >= state.minVoxels)
    .filter((cluster) => !query || cluster.id.toLowerCase().includes(query))
    .sort((left, right) => right[state.sort] - left[state.sort] || left.id.localeCompare(right.id));
}

function selectCluster(nodeId) {
  if (!clusterData.clusters.some((cluster) => cluster.id === nodeId)) return;
  state.cluster = nodeId;
  renderClusters();
  renderGraph();
  updateUrl();
}

function renderClusters() {
  const clusters = filteredClusters();
  const body = byId("cluster-table").querySelector("tbody");
  body.innerHTML = clusters.length ? clusters.map((cluster) => `<tr tabindex="0" role="button" data-cluster="${cluster.id}" class="${cluster.id === state.cluster ? "selected" : ""}" aria-label="${cluster.id}"><td><strong>${cluster.id}</strong></td><td><span class="channel-pill ${cluster.channel}">${cluster.channel}</span></td><td><span class="side-pill ${cluster.hemisphere}">${t(cluster.hemisphere)}</span></td><td>${formatInteger(cluster.voxel_count, state.lang)}</td><td>${fmt(cluster.total_mass, 2)}</td><td>${fmt(cluster.mean_abs_anomaly, 3)}</td><td>${fmt(cluster.peak_value, 3)}</td></tr>`).join("") : `<tr><td colspan="7" class="empty-state">${t("empty")}</td></tr>`;
  body.querySelectorAll("tr[data-cluster]").forEach((row) => {
    row.addEventListener("click", () => selectCluster(row.dataset.cluster));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectCluster(row.dataset.cluster);
      }
    });
  });
  const selected = clusterData.clusters.find((cluster) => cluster.id === state.cluster);
  if (!selected) return;
  byId("cluster-detail").innerHTML = `<div><h3>${t("selectedCluster")}: ${selected.id}</h3><p><span class="channel-pill ${selected.channel}">${selected.channel}</span> <span class="side-pill ${selected.hemisphere}">${t(selected.hemisphere)}</span></p><p>${t(selected.channel === "heterogeneity" ? "csfWarning" : "asymWarning")}</p>${sourceTag(selected.source)}</div><dl class="detail-values"><div><dt>${t("voxelCount")}</dt><dd>${formatInteger(selected.voxel_count, state.lang)}</dd></div><div><dt>${t("totalMass")}</dt><dd>${fmt(selected.total_mass, 5)}</dd></div><div><dt>${t("meanZ")}</dt><dd>${fmt(selected.mean_abs_anomaly, 5)}</dd></div><div><dt>${t("peakValue")}</dt><dd>${fmt(selected.peak_value, 5)}</dd></div><div><dt>${t("peakVoxel")}</dt><dd>(${selected.peak_voxel_kij.join(", ")})</dd></div><div><dt>${t("patientXyz")}</dt><dd>(${selected.peak_patient_xyz_mm.map((value) => fmt(value, 4)).join(", ")})</dd></div></dl>`;
  byId("cluster-views").innerHTML = ["axial", "coronal", "sagittal"].map((viewName) => {
    const view = selected.views[viewName];
    const depth = view.depth_nodes.length ? `<details><summary>${t("depthTitle")}</summary><div class="depth-list">${view.depth_nodes.map((node) => `<span><b>${node.id}</b><i>${fmt(node.depth_mm, 2)} mm · ${t(node.on_slice ? "onSlice" : "offSlice")}</i></span>`).join("")}</div></details>` : `<p>${t("limitedImage")}</p>`;
    return `<figure class="mri-card" id="view-${viewName}"><img src="${view.image}" loading="lazy" alt="${t(viewName)} · ${selected.id}"><figcaption><strong>${t(viewName)} · ${selected.id}</strong><br>${esc(view.background)} · ${esc(view.overlay)}</figcaption>${depth}</figure>`;
  }).join("");
  renderNeighbors();
}

function renderNeighbors() {
  if (!graphResult) return;
  const connected = new Set(graphResult.edges.map((edge) => edgeKey(edge.source, edge.target)));
  const neighbors = neighborsOf(graphData.nodes, state.cluster, graphResult.distances);
  byId("neighbor-list").innerHTML = `<h3>${t("nearestNeighbors")}</h3><div class="neighbor-grid">${neighbors.map((neighbor) => `<button type="button" class="neighbor-item" data-neighbor="${neighbor.id}"><strong>${neighbor.id}</strong><br>${fmt(neighbor.distance, 3)} mm<br><span class="muted">${t(connected.has(edgeKey(state.cluster, neighbor.id)) ? "connectedNow" : "notConnectedNow")}</span></button>`).join("")}</div>`;
  byId("neighbor-list").querySelectorAll("[data-neighbor]").forEach((button) => button.addEventListener("click", () => selectCluster(button.dataset.neighbor)));
}

function graphPositions(nodes) {
  const positions = new Map();
  for (const channel of ["asymmetry", "heterogeneity"]) {
    const group = nodes.filter((node) => node.channel === channel);
    group.forEach((node, index) => {
      positions.set(node.id, { x: 100 + index * 175, y: channel === "asymmetry" ? 150 : 390 });
    });
  }
  return positions;
}

function renderGraph() {
  graphResult = buildProximityGraph(graphData.nodes, state.threshold, state.k);
  const positions = graphPositions(graphData.nodes);
  const visible = new Set(graphData.nodes.filter((node) => !state.hideIsolated || !graphResult.isolated.includes(node.id)).map((node) => node.id));
  const query = state.query.trim().toLowerCase();
  const maximum = Math.max(...graphData.nodes.map((node) => node[state.size]), 1);
  const edgeMarkup = graphResult.edges.filter((edge) => visible.has(edge.source) && visible.has(edge.target)).map((edge) => {
    const left = positions.get(edge.source);
    const right = positions.get(edge.target);
    return `<line class="graph-edge" x1="${left.x}" y1="${left.y}" x2="${right.x}" y2="${right.y}" stroke-width="${0.7 + edge.weight * 4}"><title>${edge.source} — ${edge.target}: ${fmt(edge.distance_mm, 4)} mm</title></line>`;
  }).join("");
  const nodeMarkup = graphData.nodes.filter((node) => visible.has(node.id)).map((node) => {
    const position = positions.get(node.id);
    const radius = 12 + 16 * Math.sqrt(node[state.size] / maximum);
    const fill = node.channel === "asymmetry" ? "var(--asym)" : "var(--het)";
    const ring = node.hemisphere === "right" ? "var(--right)" : "var(--left)";
    const opacity = query && !node.id.toLowerCase().includes(query) ? 0.18 : 1;
    const shape = node.channel === "asymmetry"
      ? `<circle class="graph-node ${node.id === state.cluster ? "selected" : ""}" cx="${position.x}" cy="${position.y}" r="${radius}" fill="${fill}" stroke="${ring}"></circle>`
      : `<rect class="graph-node ${node.id === state.cluster ? "selected" : ""}" x="${position.x - radius}" y="${position.y - radius}" width="${radius * 2}" height="${radius * 2}" rx="3" fill="${fill}" stroke="${ring}"></rect>`;
    return `<g data-node="${node.id}" tabindex="0" role="button" aria-label="${node.id}" opacity="${opacity}">${shape}<text class="graph-label" x="${position.x}" y="${position.y + radius + 21}">${node.id}</text><title>${node.id} · ${node.channel} · ${node.hemisphere} · ${formatInteger(node.voxel_count, state.lang)} voxels</title></g>`;
  }).join("");
  byId("proximity-graph").innerHTML = `${edgeMarkup}${nodeMarkup}`;
  byId("proximity-graph").querySelectorAll("g[data-node]").forEach((group) => {
    group.addEventListener("click", () => selectCluster(group.dataset.node));
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectCluster(group.dataset.node);
      }
    });
  });
  const similarity = jaccard(graphResult.edges, graphData.edges);
  byId("graph-stats").innerHTML = [
    ["graphEdges", graphResult.edges.length, graphData.source],
    ["graphComponents", graphResult.components, graphData.source],
    ["graphIsolated", graphResult.isolated.length, graphResult.isolated.join(", ") || "—"],
    ["graphJaccard", fmt(similarity, 4), graphData.source],
  ].map(([label, value, source]) => `<div class="stat-box"><span>${t(label)}</span><strong>${value}</strong>${sourceTag(source)}</div>`).join("");
  byId("graph-edge-table").querySelector("tbody").innerHTML = graphResult.edges.map((edge) => `<tr><td>${edge.source}</td><td>${edge.target}</td><td>${fmt(edge.distance_mm, 6)}</td><td>${fmt(edge.weight, 6)}</td></tr>`).join("") || `<tr><td colspan="4">—</td></tr>`;
  renderNeighbors();
}

function renderImplant() {
  document.querySelectorAll("[data-evidence]").forEach((button) => button.classList.toggle("active", button.dataset.evidence === state.evidence));
  const implant = summary.implant;
  byId("implant-evidence").innerHTML = state.evidence === "coarse"
    ? `<div class="evidence-grid"><article class="evidence-card"><h3>${t("coarseArtifact")}</h3><span class="evidence-value">${fmt(implant.artifact_fraction_ratio_right_over_left, 6)}</span>${sourceTag(`${summary.sources.implant}#/artifact_fraction_ratio_right_over_left`)}</article><article class="evidence-card"><h3>${t("coarseAnomaly")}</h3><span class="evidence-value">${fmt(implant.mean_anomaly_ratio_right_over_left, 6)}</span>${sourceTag(`${summary.sources.implant}#/mean_anomaly_ratio_right_over_left`)}</article></div><p>${t("coarseText")}</p>`
    : `<div class="evidence-grid"><article class="evidence-card"><h3>${t("voxelCorrelation")}</h3><span class="evidence-value" id="implant-correlation">${fmt(implant.implant_proximity_correlation, 7)}</span>${sourceTag(`${summary.sources.implant}#/implant_proximity_correlation`)}</article><article class="evidence-card"><h3>${t("voxelSample")}</h3><span class="evidence-value">${formatInteger(implant.implant_proximity_correlation_voxel_count, state.lang)}</span>${sourceTag(`${summary.sources.implant}#/implant_proximity_correlation_voxel_count`)}</article></div><p>${t("voxelText")}</p>`;
}

function renderTemporal() {
  const montage = candidateData.find((item) => item.montage_reference === state.montage);
  const temporal = montage.candidates[montage.temporal_pick_index];
  const structural = montage.candidates[montage.structural_pick_index];
  byId("montage-summary").innerHTML = [
    ["candidateCount", montage.candidate_count, "structural_prior_report.json#/candidate_count"],
    ["temporalPick", `#${montage.temporal_pick_index + 1} · ${fmt(temporal.peak_seconds, 3)} s`, "structural_prior_report.json#/temporal_pick_index"],
    ["structuralPick", `#${montage.structural_pick_index + 1} · ${fmt(structural.peak_seconds, 3)} s`, "structural_prior_report.json#/structural_pick_index"],
  ].map(([label, value, source]) => `<article class="card"><h3>${t(label)}</h3><span class="big-number">${value}</span>${sourceTag(source)}</article>`).join("");
  byId("candidate-table").querySelector("tbody").innerHTML = montage.candidates.map((candidate, index) => {
    const picks = [index === montage.temporal_pick_index ? t("temporalPick") : null, index === montage.structural_pick_index ? t("structuralPick") : null].filter(Boolean).join(" + ") || "—";
    return `<tr><td>${picks}</td><td>${fmt(candidate.start_seconds, 2)}–${fmt(candidate.end_seconds, 2)}</td><td>${fmt(candidate.peak_seconds, 2)}</td><td>${fmt(candidate.score, 3)}</td><td>${candidate.involved_channels.length}</td><td>${fmt(candidate.right_fraction * 100, 1)}% / ${fmt(candidate.left_fraction * 100, 1)}%</td><td>${fmt(candidate.structural_alignment_score, 6)}</td></tr>`;
  }).join("");
  const check = montage.annotated_event_check;
  byId("annotation-check").innerHTML = `<div class="notice ${montage.temporal_and_structural_agree ? "warning" : "info"}"><strong>${t(montage.montage_reference === "none" ? "agreementLesson" : "disagreementLesson")}</strong><dl class="definition-list"><dt>${t("agreement")}</dt><dd>${t(montage.temporal_and_structural_agree ? "yes" : "no")}</dd><dt>${t("overlapCandidates")}</dt><dd id="overlap-count">${check.overlapping_blind_candidates}</dd><dt>${t("temporalOverlap")}</dt><dd>${t(check.temporal_pick_overlaps_annotation ? "yes" : "no")}</dd><dt>${t("structuralOverlap")}</dt><dd>${t(check.structural_pick_overlaps_annotation ? "yes" : "no")}</dd></dl><p>${t("heuristicNote")}</p>${sourceTag("multimodal_result/structural_prior_report.json#/annotated_event_check")}</div>`;
  renderTimeline(montage);
}

function renderTimeline(montage) {
  const [start, end] = state.range === "full" ? [0, 14095] : [10350, 10600];
  const percent = (value) => clamp((value - start) / (end - start) * 100, 0, 100);
  const ticks = [0, 25, 50, 75, 100].map((position) => `<span class="timeline-tick" style="left:${5 + position * 0.9}%">${fmt(start + (end - start) * position / 100, 0)} s</span>`).join("");
  const annotation = montage.annotated_event_check.annotated_time_seconds;
  const candidates = montage.candidates.map((candidate, index) => {
    const classes = [index === montage.temporal_pick_index ? "temporal" : "", index === montage.structural_pick_index ? "structural" : ""].filter(Boolean).join(" ");
    if (!classes) return "";
    const left = 5 + percent(candidate.start_seconds) * 0.9;
    const width = Math.max(0.35, (percent(candidate.end_seconds) - percent(candidate.start_seconds)) * 0.9);
    return `<div class="timeline-candidate ${classes}" style="left:${left}%;width:${width}%;transform:none" title="#${index + 1}: ${candidate.start_seconds}–${candidate.end_seconds}s"></div>`;
  }).join("");
  byId("timeline").innerHTML = `<div class="timeline-axis"></div>${ticks}<div class="timeline-event" style="left:${5 + percent(annotation) * 0.9}%"><span class="timeline-marker-label">${t("annotation")}<br>${fmt(annotation, 3)} s · ${esc(montage.annotated_event_check.annotated_label)}</span></div><div class="timeline-crop" style="left:${5 + percent(10550) * 0.9}%"><span class="timeline-marker-label" style="top:1.4rem">${t("cropBoundary")}</span></div>${candidates}<div class="timeline-legend"><span style="color:var(--asym)">■ ${t("temporalLabel")}</span> · <span style="color:var(--het)">■ ${t("structuralLabel")}</span> · <span style="color:#008b8b">│ ${t("annotation")}</span> · <span style="color:#c33">┆ crop</span></div>`;
}

function renderMethods() {
  byId("limitations-list").innerHTML = Array.from({ length: 8 }, (_, index) => `<li>${t(`limit${index}`)}</li>`).join("");
  byId("manifest-details").innerHTML = [
    ["commit", `<code>${esc(manifest.git_commit)}</code>`],
    ["exportedAt", esc(manifest.exported_at)],
    ["imageMode", esc(manifest.image_mode)],
    ["sourceHashes", manifest.source_sha256.length ?? Object.keys(manifest.source_sha256).length],
    ["generatedFiles", manifest.generated_files.length],
    ["graphSettings", `${manifest.graph.distance_threshold_mm} mm · k=${manifest.graph.top_k_per_node}`],
  ].map(([label, value]) => `<dt>${t(label)}</dt><dd>${value}</dd>`).join("");
}

function bindControls() {
  byId("language-toggle").addEventListener("click", () => {
    state.lang = state.lang === "ru" ? "en" : "ru";
    renderAll();
  });
  byId("theme-toggle").addEventListener("click", () => {
    state.theme = state.theme === "light" ? "dark" : "light";
    renderAll();
  });
  byId("export-state").addEventListener("click", () => {
    downloadJson("seeg-mri-lab-state.json", {
      state,
      graph: { edges: graphResult.edges.length, components: graphResult.components, isolated: graphResult.isolated },
      source_commit: manifest.git_commit,
    });
    byId("status").textContent = t("stateExported");
    window.setTimeout(() => { byId("status").textContent = ""; }, 2500);
  });
  byId("channel-filter").addEventListener("change", (event) => { state.channel = event.target.value; renderClusters(); updateUrl(); });
  byId("side-filter").addEventListener("change", (event) => { state.side = event.target.value; renderClusters(); updateUrl(); });
  byId("min-voxels").addEventListener("input", (event) => { state.minVoxels = Math.max(0, Number(event.target.value) || 0); renderClusters(); updateUrl(); });
  byId("sort-clusters").addEventListener("change", (event) => { state.sort = event.target.value; renderClusters(); updateUrl(); });
  byId("node-search").addEventListener("input", (event) => { state.query = event.target.value; renderClusters(); renderGraph(); updateUrl(); });
  byId("distance-threshold").addEventListener("input", (event) => {
    state.threshold = Number(event.target.value);
    byId("distance-output").value = state.threshold;
    renderGraph();
    updateUrl();
  });
  byId("top-k").addEventListener("input", (event) => {
    state.k = Number(event.target.value);
    byId("topk-output").value = state.k;
    renderGraph();
    updateUrl();
  });
  byId("node-size").addEventListener("change", (event) => { state.size = event.target.value; renderGraph(); updateUrl(); });
  byId("hide-isolated").addEventListener("change", (event) => { state.hideIsolated = event.target.checked; renderGraph(); updateUrl(); });
  byId("reset-graph").addEventListener("click", () => {
    state.threshold = 40;
    state.k = 3;
    byId("distance-threshold").value = 40;
    byId("distance-output").value = 40;
    byId("top-k").value = 3;
    byId("topk-output").value = 3;
    renderGraph();
    updateUrl();
  });
  document.querySelectorAll("[data-evidence]").forEach((button) => button.addEventListener("click", () => {
    state.evidence = button.dataset.evidence;
    renderImplant();
    updateUrl();
  }));
  byId("montage-select").addEventListener("change", (event) => { state.montage = event.target.value; renderTemporal(); updateUrl(); });
  byId("timeline-range").addEventListener("change", (event) => { state.range = event.target.value; renderTemporal(); updateUrl(); });
}

async function load() {
  try {
    [summary, clusterData, graphData, candidateData, manifest] = await Promise.all(
      ["summary", "clusters", "graph", "candidates", "manifest"].map(async (name) => {
        const response = await fetch(`data/${name}.json`);
        if (!response.ok) throw new Error(`${response.status} ${response.statusText}: ${name}`);
        return response.json();
      }),
    );
    if (!clusterData.clusters.some((cluster) => cluster.id === state.cluster)) state.cluster = "asym_0";
    bindControls();
    initSeegWavelet();
    initEdfRecruitment();
    renderAll();
    byId("status").textContent = "";
  } catch (error) {
    console.error(error);
    byId("status").textContent = `${t("loadError")}: ${error.message}`;
  }
}

load();
