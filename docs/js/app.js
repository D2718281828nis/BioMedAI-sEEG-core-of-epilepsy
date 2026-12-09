import { buildProximityGraph, jaccard, neighborsOf, edgeKey, componentLabels, degrees, thresholdSweep } from "./graph-core.js";
import { clamp, downloadJson, formatInteger, formatNumber, sourceTag } from "./data-utils.js";
import { initSeegWavelet } from "./seeg-wavelet.js";
import { initEdfRecruitment } from "./edf-recruitment.js";
import { initDicomViewer } from "./dicom-viewer.js";
import { initGnnLab } from "./gnn-lab.js";
import { checkboxGroup, dualRange } from "./controls.js";
import { bindTooltips, colormap, linearScale, niceTicks } from "./chart-utils.js";
import { params, setParams, listParam, numberListParam, numberParam, registerState, collectState } from "./url-state.js";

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
    navMri: "MRI / DICOM", tableAlternative: "Табличная альтернатива графику",
    allShort: "все", noneShort: "нет", hemiMetrics: "Метрики", hemiScale: "Шкала", scaleRelative: "Относительно максимума метрики", scaleLog: "Абсолютная, логарифмическая",
    hemiChartTitle: "Правое и левое полушарие", hemiChartCaption: "Столбцы — значения из hemisphere_summary.json; ось LI ниже: −1 = только слева, +1 = только справа.",
    artifactFractionShort: "Доля артефакта",
    voxelRange: "Диапазон вокселов", peakRange: "Диапазон пикового z", columns: "Столбцы таблицы",
    scatterTitle: "Кластеры: вокселы и пиковое z", scatterCaption: "Протяните прямоугольник для фильтра таблицы и графа; щелчок выбирает кластер. Шкала вокселов логарифмическая.",
    clearBrush: "Снять выделение", brushActive: "Выделено кластеров",
    showLabels: "Подписи узлов", showDistances: "Расстояния на рёбрах", colorComponents: "Цвет по компонентам", highlightNeighborhood: "Подсветить соседей выбранного",
    layout: "Раскладка", layoutGroups: "По каналам", layoutAxial: "Проекция аксиальная (x, y)", layoutCoronal: "Проекция фронтальная (x, z)", layoutSagittal: "Проекция сагиттальная (y, z)",
    edgeOpacity: "Непрозрачность рёбер", labelSize: "Размер подписей", viewNodes: "Узлы и рёбра", viewMatrix: "Матрица смежности",
    matrixCaption: "Ячейка — 3D-расстояние, мм; рамка — ребро при текущих параметрах.",
    sweepTitle: "Перебор порога расстояния", sweepCaption: "Рёбра, компоненты и изолированные узлы для порогов 0–80 мм при текущем top-k; вертикальная линия — текущий порог.",
    degreeTitle: "Распределение степеней", degreeCaption: "Число узлов с данной степенью при текущих параметрах.", degree: "Степень", nodes: "Узлы", threshold: "Порог, мм",
    layers: "Слои шкалы", layerCandidates: "Все blind candidates", layerTemporal: "Temporal pick", layerStructural: "Structural pick", layerAnnotation: "Аннотация", layerCrop: "Граница crop",
    timelineWindow: "Видимый интервал, с от начала EDF", showInSeeg: "Показать в sEEG", seegWindowNote: "sEEG-окно: −60…+20 с от аннотации",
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
    navMri: "MRI / DICOM", tableAlternative: "Table alternative to the chart",
    allShort: "all", noneShort: "none", hemiMetrics: "Metrics", hemiScale: "Scale", scaleRelative: "Relative to the metric maximum", scaleLog: "Absolute, logarithmic",
    hemiChartTitle: "Right and left hemisphere", hemiChartCaption: "Bars are values from hemisphere_summary.json; the LI axis below: −1 = left only, +1 = right only.",
    artifactFractionShort: "Artifact fraction",
    voxelRange: "Voxel range", peakRange: "Peak z range", columns: "Table columns",
    scatterTitle: "Clusters: voxels and peak z", scatterCaption: "Drag a rectangle to filter the table and graph; click selects a cluster. Voxel axis is logarithmic.",
    clearBrush: "Clear selection", brushActive: "Clusters selected",
    showLabels: "Node labels", showDistances: "Distances on edges", colorComponents: "Colour by component", highlightNeighborhood: "Highlight neighbours of selection",
    layout: "Layout", layoutGroups: "By channel", layoutAxial: "Axial projection (x, y)", layoutCoronal: "Coronal projection (x, z)", layoutSagittal: "Sagittal projection (y, z)",
    edgeOpacity: "Edge opacity", labelSize: "Label size", viewNodes: "Node-link", viewMatrix: "Adjacency matrix",
    matrixCaption: "Cell = 3D distance, mm; outlined = edge under the current parameters.",
    sweepTitle: "Distance-threshold sweep", sweepCaption: "Edges, components and isolated nodes for thresholds 0–80 mm at the current top-k; vertical line = current threshold.",
    degreeTitle: "Degree distribution", degreeCaption: "Number of nodes with each degree under the current parameters.", degree: "Degree", nodes: "Nodes", threshold: "Threshold, mm",
    layers: "Timeline layers", layerCandidates: "All blind candidates", layerTemporal: "Temporal pick", layerStructural: "Structural pick", layerAnnotation: "Annotation", layerCrop: "Crop boundary",
    timelineWindow: "Visible interval, s from EDF start", showInSeeg: "Show in sEEG", seegWindowNote: "sEEG window: −60…+20 s around the annotation",
  },
};

const CHANNELS = ["asymmetry", "heterogeneity"];
const SIDES = ["right", "left"];
const COLUMNS = ["channel", "hemisphere", "voxel_count", "total_mass", "mean_abs_anomaly", "peak_value"];
const HEMI_METRICS = ["mean_abs_anomaly", "max_abs_anomaly", "p99_abs_anomaly", "artifact_fraction_of_brain"];
const LAYERS = ["candidates", "temporal", "structural", "annotation", "crop"];
const LAYOUTS = ["groups", "axial", "coronal", "sagittal"];
const RECORDING_END = 14095;
const COMPONENT_COLORS = ["#315dce", "#dc267f", "#008a5b", "#d96b00", "#7451a6", "#168c96", "#a0700b", "#c2185b", "#2e7d32", "#795548"];

const DEFAULT_STATE = {
  lang: "ru", theme: "light", cluster: "asym_0", montage: "none", threshold: 40, k: 3,
  size: "voxel_count", hideIsolated: false, channels: CHANNELS, sides: SIDES,
  voxRange: null, peakRange: null, columns: COLUMNS, sort: "total_mass", query: "", evidence: "coarse",
  brush: [], hemiMetrics: HEMI_METRICS, hemiScale: "relative",
  labels: true, distances: false, components: false, neighborhood: true, layout: "groups", edgeOpacity: 0.8, labelSize: 12, graphView: "nodes",
  layers: LAYERS, tl: [0, RECORDING_END],
};
const state = readState();
let summary;
let clusterData;
let graphData;
let candidateData;
let manifest;
let graphResult;
const controls = {};
const byId = (id) => document.getElementById(id);
const t = (key) => I18N[state.lang][key] ?? I18N.en[key] ?? key;
const fmt = (value, digits = 3) => formatNumber(value, digits, state.lang);
const esc = (value) => String(value).replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[character]));

function readState() {
  const search = params();
  const next = structuredClone(DEFAULT_STATE);
  for (const key of ["lang", "theme", "cluster", "montage", "size", "sort", "evidence", "layout"]) {
    if (search.has(key)) next[key] = search.get(key);
  }
  next.lang = next.lang === "en" ? "en" : "ru";
  next.theme = next.theme === "dark" ? "dark" : "light";
  next.montage = next.montage === "bipolar" ? "bipolar" : "none";
  next.size = next.size === "total_mass" ? "total_mass" : "voxel_count";
  next.sort = ["total_mass", "voxel_count", "peak_value"].includes(next.sort) ? next.sort : "total_mass";
  next.evidence = next.evidence === "voxel" ? "voxel" : "coarse";
  next.layout = LAYOUTS.includes(next.layout) ? next.layout : "groups";
  // Legacy single-value filters (channel=all|asymmetry|heterogeneity, side=…) stay valid.
  const legacyChannel = search.get("channel");
  next.channels = legacyChannel && legacyChannel !== "all" && !legacyChannel.includes(",") && CHANNELS.includes(legacyChannel)
    ? [legacyChannel] : listParam(search, "channel", CHANNELS).filter((value) => CHANNELS.includes(value));
  const legacySide = search.get("side");
  next.sides = legacySide && legacySide !== "all" && !legacySide.includes(",") && SIDES.includes(legacySide)
    ? [legacySide] : listParam(search, "side", SIDES).filter((value) => SIDES.includes(value));
  if (legacyChannel === "all") next.channels = [...CHANNELS];
  if (legacySide === "all") next.sides = [...SIDES];
  next.threshold = clamp(Number(search.get("threshold") ?? next.threshold) || 0, 0, 80);
  next.k = clamp(Math.round(Number(search.get("k") ?? next.k) || 3), 1, 5);
  next.voxRange = search.has("vox") ? numberListParam(search, "vox", [0, 0]) : null;
  if (search.has("min") && !search.has("vox")) next.voxRange = [Math.max(0, Number(search.get("min")) || 0), Infinity];
  next.peakRange = search.has("peak") ? numberListParam(search, "peak", [0, 0]) : null;
  next.columns = listParam(search, "cols", COLUMNS).filter((value) => COLUMNS.includes(value));
  next.hideIsolated = search.get("hide") === "1";
  next.query = search.get("q") ?? "";
  next.brush = listParam(search, "brush", []);
  next.hemiMetrics = listParam(search, "hm", HEMI_METRICS).filter((value) => HEMI_METRICS.includes(value));
  next.hemiScale = search.get("hs") === "log" ? "log" : "relative";
  next.labels = search.get("gl") !== "0";
  next.distances = search.get("gd") === "1";
  next.components = search.get("gc") === "1";
  next.neighborhood = search.get("gn") !== "0";
  next.edgeOpacity = numberParam(search, "geo", next.edgeOpacity, 0.1, 1);
  next.labelSize = numberParam(search, "gls", next.labelSize, 8, 20);
  next.graphView = search.get("gv") === "matrix" ? "matrix" : "nodes";
  next.layers = listParam(search, "layers", LAYERS).filter((value) => LAYERS.includes(value));
  if (search.get("range") === "event") next.tl = [10350, 10600];
  next.tl = numberListParam(search, "tl", next.tl);
  return next;
}

function updateUrl() {
  const same = (a, b) => a.length === b.length && a.every((value, index) => value === b[index]);
  setParams({
    lang: state.lang, theme: state.theme, cluster: state.cluster, montage: state.montage,
    threshold: state.threshold, k: state.k, size: state.size, sort: state.sort, q: state.query || null, evidence: state.evidence,
    channel: same(state.channels, CHANNELS) ? null : state.channels.join(",") || "",
    side: same(state.sides, SIDES) ? null : state.sides.join(",") || "",
    vox: state.voxRange, peak: state.peakRange, cols: same(state.columns, COLUMNS) ? null : state.columns,
    hide: state.hideIsolated ? "1" : null, brush: state.brush.length ? state.brush : null,
    hm: same(state.hemiMetrics, HEMI_METRICS) ? null : state.hemiMetrics, hs: state.hemiScale === "log" ? "log" : null,
    gl: state.labels ? null : "0", gd: state.distances ? "1" : null, gc: state.components ? "1" : null, gn: state.neighborhood ? null : "0",
    layout: state.layout === "groups" ? null : state.layout, geo: state.edgeOpacity, gls: state.labelSize, gv: state.graphView === "matrix" ? "matrix" : null,
    layers: same(state.layers, LAYERS) ? null : state.layers, tl: state.tl.map((value) => Math.round(value)),
    range: null, min: null,
  });
  const url = new URL(window.location.href);
  for (const [key, list] of [["channel", state.channels], ["side", state.sides], ["layers", state.layers], ["hm", state.hemiMetrics], ["cols", state.columns]]) {
    if (!list.length) url.searchParams.set(key, "");
  }
  window.history.replaceState(null, "", url);
}

registerState("lab", () => structuredClone(state));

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
  Object.values(controls).forEach((control) => control.refresh());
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
  byId("sort-clusters").value = state.sort;
  byId("node-search").value = state.query;
  byId("distance-threshold").value = state.threshold;
  byId("distance-output").value = state.threshold;
  byId("top-k").value = state.k;
  byId("topk-output").value = state.k;
  byId("node-size").value = state.size;
  byId("hide-isolated").checked = state.hideIsolated;
  byId("montage-select").value = state.montage;
  byId("hemi-scale").value = state.hemiScale;
  byId("graph-labels").checked = state.labels;
  byId("graph-distances").checked = state.distances;
  byId("graph-components").checked = state.components;
  byId("graph-neighborhood").checked = state.neighborhood;
  byId("graph-layout").value = state.layout;
  byId("graph-edge-opacity").value = state.edgeOpacity;
  byId("graph-edge-opacity-output").value = `${Math.round(state.edgeOpacity * 100)}%`;
  byId("graph-label-size").value = state.labelSize;
  byId("graph-label-size-output").value = `${state.labelSize}px`;
  document.querySelectorAll("[data-graph-view]").forEach((button) => button.classList.toggle("active", button.dataset.graphView === state.graphView));
  document.querySelectorAll("[data-graph-view]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.graphView === state.graphView)));
}

// ---------------------------------------------------------------- 01 hemispheres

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
  renderHemisphereChart(li);
}

function hemiMetricLabel(key) {
  return t({ mean_abs_anomaly: "meanAbs", max_abs_anomaly: "maxAbs", p99_abs_anomaly: "p99Abs", artifact_fraction_of_brain: "artifactFractionShort" }[key]);
}

function renderHemisphereChart(li) {
  const svg = byId("hemisphere-chart");
  const data = summary.hemisphere;
  const metrics = state.hemiMetrics;
  const groupWidth = 680 / Math.max(1, metrics.length);
  const values = metrics.flatMap((key) => [data.right_hemisphere[key], data.left_hemisphere[key]]).filter((value) => value > 0);
  const logDomain = values.length ? [Math.floor(Math.log10(Math.min(...values))), Math.ceil(Math.log10(Math.max(...values)))] : [0, 1];
  const height = (key, value) => {
    if (state.hemiScale === "log") return value > 0 ? (Math.log10(value) - logDomain[0]) / Math.max(1e-9, logDomain[1] - logDomain[0]) * 170 : 0;
    return value / Math.max(data.right_hemisphere[key], data.left_hemisphere[key], 1e-12) * 170;
  };
  const bars = metrics.map((key, index) => {
    const x0 = 70 + index * groupWidth;
    return SIDES.map((side, offset) => {
      const value = data[`${side}_hemisphere`][key];
      const h = height(key, value);
      const tip = `${hemiMetricLabel(key)} · ${t(side)}: ${fmt(value, 6)}`;
      return `<rect class="bar-${side}" x="${x0 + groupWidth * 0.18 + offset * groupWidth * 0.32}" y="${200 - h}" width="${groupWidth * 0.3}" height="${Math.max(0.5, h)}" tabindex="0" role="img" aria-label="${esc(tip)}" data-tip="${esc(tip)}"/><text x="${x0 + groupWidth * 0.33 + offset * groupWidth * 0.32}" y="${194 - h}" text-anchor="middle" class="small-label">${fmt(value, value < 1 ? 4 : 3)}</text>`;
    }).join("") + `<text x="${x0 + groupWidth / 2}" y="218" text-anchor="middle" class="small-label">${esc(hemiMetricLabel(key))}</text>`;
  }).join("");
  const axis = state.hemiScale === "log"
    ? Array.from({ length: logDomain[1] - logDomain[0] + 1 }, (_, index) => logDomain[0] + index).map((power) => { const y = 200 - (power - logDomain[0]) / Math.max(1e-9, logDomain[1] - logDomain[0]) * 170; return `<g class="axis-tick"><line class="grid-line" x1="70" x2="750" y1="${y}" y2="${y}"/><text x="64" y="${y + 4}" text-anchor="end">1e${power}</text></g>`; }).join("")
    : [0, 0.5, 1].map((fraction) => `<g class="axis-tick"><line class="grid-line" x1="70" x2="750" y1="${200 - fraction * 170}" y2="${200 - fraction * 170}"/><text x="64" y="${204 - fraction * 170}" text-anchor="end">${fraction * 100}%</text></g>`).join("");
  const liX = 70 + (li + 1) / 2 * 680;
  svg.innerHTML = `${axis}${bars}<g class="li-axis"><line x1="70" x2="750" y1="262" y2="262"/><line x1="410" x2="410" y1="256" y2="268"/><text x="70" y="282" class="small-label">−1 ${esc(t("left"))}</text><text x="750" y="282" text-anchor="end" class="small-label">+1 ${esc(t("right"))}</text><path d="M${liX},254 l-6,-10 h12 z" class="li-marker"/><text x="${liX}" y="240" text-anchor="middle" class="li-label">LI = ${fmt(li, 4)}</text></g><g transform="translate(330 276)"><rect class="bar-right" width="10" height="10"/><text x="14" y="9" class="small-label">${esc(t("right"))}</text><rect class="bar-left" x="80" width="10" height="10"/><text x="94" y="9" class="small-label">${esc(t("left"))}</text></g>`;
  svg.setAttribute("aria-label", `${t("hemiChartTitle")}: LI ${fmt(li, 4)}`);
  bindTooltips(svg);
  byId("hemisphere-chart-table").querySelector("tbody").innerHTML = metrics.map((key) => `<tr><td>${esc(hemiMetricLabel(key))}</td><td>${fmt(data.right_hemisphere[key], 6)}</td><td>${fmt(data.left_hemisphere[key], 6)}</td></tr>`).join("");
}

// ---------------------------------------------------------------- 02 clusters

function inRange(value, range) {
  return !range || (value >= range[0] && value <= range[1]);
}

function filteredClusters({ ignoreBrush = false } = {}) {
  const query = state.query.trim().toLowerCase();
  return clusterData.clusters
    .filter((cluster) => state.channels.includes(cluster.channel))
    .filter((cluster) => state.sides.includes(cluster.hemisphere))
    .filter((cluster) => inRange(cluster.voxel_count, state.voxRange) && inRange(cluster.peak_value, state.peakRange))
    .filter((cluster) => !query || cluster.id.toLowerCase().includes(query))
    .filter((cluster) => ignoreBrush || !state.brush.length || state.brush.includes(cluster.id))
    .sort((left, right) => right[state.sort] - left[state.sort] || left.id.localeCompare(right.id));
}

function selectCluster(nodeId) {
  if (!clusterData.clusters.some((cluster) => cluster.id === nodeId)) return;
  state.cluster = nodeId;
  renderClusters();
  renderGraph();
  updateUrl();
  document.dispatchEvent(new CustomEvent("lab-cluster-select", { detail: { id: nodeId } }));
}

function renderClusters() {
  const clusters = filteredClusters();
  const show = new Set(state.columns);
  const cell = (key, html) => show.has(key) ? `<td>${html}</td>` : "";
  byId("cluster-table").querySelectorAll("thead th[data-column]").forEach((header) => { header.hidden = !show.has(header.dataset.column); });
  const body = byId("cluster-table").querySelector("tbody");
  body.innerHTML = clusters.length ? clusters.map((cluster) => `<tr tabindex="0" role="button" data-cluster="${cluster.id}" class="${cluster.id === state.cluster ? "selected" : ""}" aria-label="${cluster.id}"><td><strong>${cluster.id}</strong></td>${cell("channel", `<span class="channel-pill ${cluster.channel}">${cluster.channel}</span>`)}${cell("hemisphere", `<span class="side-pill ${cluster.hemisphere}">${t(cluster.hemisphere)}</span>`)}${cell("voxel_count", formatInteger(cluster.voxel_count, state.lang))}${cell("total_mass", fmt(cluster.total_mass, 2))}${cell("mean_abs_anomaly", fmt(cluster.mean_abs_anomaly, 3))}${cell("peak_value", fmt(cluster.peak_value, 3))}</tr>`).join("") : `<tr><td colspan="7" class="empty-state">${t("empty")}</td></tr>`;
  body.querySelectorAll("tr[data-cluster]").forEach((row) => {
    row.addEventListener("click", () => selectCluster(row.dataset.cluster));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectCluster(row.dataset.cluster);
      }
    });
  });
  renderScatter();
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

function scatterScales() {
  const clusters = clusterData.clusters;
  const voxels = clusters.map((cluster) => cluster.voxel_count);
  const peaks = clusters.map((cluster) => cluster.peak_value);
  const logLow = Math.floor(Math.log10(Math.min(...voxels)));
  const logHigh = Math.ceil(Math.log10(Math.max(...voxels)) + 1e-9);
  const peakTicks = niceTicks(Math.min(0, Math.min(...peaks)), Math.max(...peaks), 5);
  return {
    x: (value) => 70 + (Math.log10(value) - logLow) / Math.max(1, logHigh - logLow) * 560,
    y: linearScale([peakTicks[0], Math.max(peakTicks[peakTicks.length - 1], Math.max(...peaks) * 1.06)], [250, 20]),
    logLow, logHigh, peakTicks,
  };
}

function renderScatter() {
  const svg = byId("cluster-scatter");
  const scales = scatterScales();
  const visible = new Set(filteredClusters({ ignoreBrush: true }).map((cluster) => cluster.id));
  // Greedy label placement: the larger cluster keeps its label; colliding labels are hidden (tooltip still has it).
  const placed = [];
  const labelVisible = new Set();
  [...clusterData.clusters].sort((a, b) => b.voxel_count - a.voxel_count || (a.id === state.cluster ? -1 : 1)).forEach((cluster) => {
    const box = { x: scales.x(cluster.voxel_count) + 12, y: scales.y(cluster.peak_value) - 8, w: 7 * cluster.id.length, h: 12 };
    const hit = placed.some((other) => box.x < other.x + other.w && other.x < box.x + box.w && box.y < other.y + other.h && other.y < box.y + box.h);
    if (!hit || cluster.id === state.cluster) { placed.push(box); labelVisible.add(cluster.id); }
  });
  const points = clusterData.clusters.map((cluster) => {
    const x = scales.x(cluster.voxel_count);
    const y = scales.y(cluster.peak_value);
    const fill = cluster.channel === "asymmetry" ? "var(--asym)" : "var(--het)";
    const ring = cluster.hemisphere === "right" ? "var(--right)" : "var(--left)";
    const dim = !visible.has(cluster.id) || (state.brush.length && !state.brush.includes(cluster.id));
    const tip = `${cluster.id} · ${cluster.channel} · ${t(cluster.hemisphere)} · ${formatInteger(cluster.voxel_count, state.lang)} vox · z ${fmt(cluster.peak_value, 3)}`;
    const shape = cluster.channel === "asymmetry" ? `<circle cx="${x}" cy="${y}" r="9" fill="${fill}" stroke="${ring}"/>` : `<rect x="${x - 8}" y="${y - 8}" width="16" height="16" rx="2" fill="${fill}" stroke="${ring}"/>`;
    return `<g class="scatter-point ${cluster.id === state.cluster ? "selected" : ""}" data-cluster="${cluster.id}" opacity="${dim ? 0.2 : 1}" tabindex="0" role="button" aria-label="${esc(tip)}" data-tip="${esc(tip)}">${shape}${labelVisible.has(cluster.id) ? `<text x="${x + 12}" y="${y + 4}" class="small-label">${cluster.id}</text>` : ""}</g>`;
  }).join("");
  const xTicks = Array.from({ length: scales.logHigh - scales.logLow + 1 }, (_, index) => 10 ** (scales.logLow + index));
  svg.innerHTML = `<rect class="brush-surface" x="70" y="20" width="560" height="230"/>${scales.peakTicks.map((tick) => `<g class="axis-tick"><line class="grid-line" x1="70" x2="630" y1="${scales.y(tick)}" y2="${scales.y(tick)}"/><text x="64" y="${scales.y(tick) + 4}" text-anchor="end">${fmt(tick, 1)}</text></g>`).join("")}${xTicks.map((tick) => `<g class="axis-tick"><line class="grid-line" x1="${scales.x(tick)}" x2="${scales.x(tick)}" y1="20" y2="250"/><text x="${scales.x(tick)}" y="266" text-anchor="middle">${formatInteger(tick, state.lang)}</text></g>`).join("")}<text x="350" y="288" text-anchor="middle" class="axis-title">${esc(t("voxelCount"))}</text><text x="18" y="135" transform="rotate(-90 18 135)" text-anchor="middle" class="axis-title">${esc(t("peakValue"))}</text>${points}<rect class="brush-rect" id="cluster-brush-rect" visibility="hidden"/>`;
  bindTooltips(svg);
  svg.querySelectorAll("[data-cluster]").forEach((group) => {
    group.addEventListener("click", (event) => { event.stopPropagation(); selectCluster(group.dataset.cluster); });
    group.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); selectCluster(group.dataset.cluster); } });
  });
  byId("brush-status").textContent = state.brush.length ? `${t("brushActive")}: ${state.brush.join(", ")}` : "";
  byId("clear-brush").hidden = !state.brush.length;
  byId("cluster-scatter-table").querySelector("tbody").innerHTML = clusterData.clusters.map((cluster) => `<tr><td>${cluster.id}</td><td>${formatInteger(cluster.voxel_count, state.lang)}</td><td>${fmt(cluster.peak_value, 4)}</td></tr>`).join("");
}

function bindScatterBrush() {
  const svg = byId("cluster-scatter");
  let start = null;
  const point = (event) => {
    const matrix = svg.getScreenCTM().inverse();
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix);
    return { x: p.x, y: p.y };
  };
  svg.addEventListener("pointerdown", (event) => {
    if (event.target.closest("[data-cluster]")) return;
    start = point(event);
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointermove", (event) => {
    if (!start) return;
    const current = point(event);
    const rect = byId("cluster-brush-rect");
    rect.removeAttribute("visibility");
    rect.setAttribute("x", Math.min(start.x, current.x));
    rect.setAttribute("y", Math.min(start.y, current.y));
    rect.setAttribute("width", Math.abs(current.x - start.x));
    rect.setAttribute("height", Math.abs(current.y - start.y));
  });
  svg.addEventListener("pointerup", (event) => {
    if (!start) return;
    const end = point(event);
    const box = [Math.min(start.x, end.x), Math.max(start.x, end.x), Math.min(start.y, end.y), Math.max(start.y, end.y)];
    start = null;
    if (box[1] - box[0] < 4 && box[3] - box[2] < 4) return;
    const scales = scatterScales();
    state.brush = clusterData.clusters.filter((cluster) => {
      const x = scales.x(cluster.voxel_count);
      const y = scales.y(cluster.peak_value);
      return x >= box[0] && x <= box[1] && y >= box[2] && y <= box[3];
    }).map((cluster) => cluster.id);
    renderClusters();
    renderGraph();
    updateUrl();
  });
}

function renderNeighbors() {
  if (!graphResult) return;
  const connected = new Set(graphResult.edges.map((edge) => edgeKey(edge.source, edge.target)));
  const neighbors = neighborsOf(graphData.nodes, state.cluster, graphResult.distances);
  byId("neighbor-list").innerHTML = `<h3>${t("nearestNeighbors")}</h3><div class="neighbor-grid">${neighbors.map((neighbor) => `<button type="button" class="neighbor-item" data-neighbor="${neighbor.id}"><strong>${neighbor.id}</strong><br>${fmt(neighbor.distance, 3)} mm<br><span class="muted">${t(connected.has(edgeKey(state.cluster, neighbor.id)) ? "connectedNow" : "notConnectedNow")}</span></button>`).join("")}</div>`;
  byId("neighbor-list").querySelectorAll("[data-neighbor]").forEach((button) => button.addEventListener("click", () => selectCluster(button.dataset.neighbor)));
}

// ---------------------------------------------------------------- 03 graph

function graphPositions(nodes) {
  const positions = new Map();
  if (state.layout === "groups") {
    for (const channel of CHANNELS) {
      nodes.filter((node) => node.channel === channel).forEach((node, index) => {
        positions.set(node.id, { x: 100 + index * 175, y: channel === "asymmetry" ? 150 : 390 });
      });
    }
    return positions;
  }
  // Anatomical projections of patient LPS mm; screen x grows toward patient left (radiological view).
  const axes = { axial: [0, 1, false], coronal: [0, 2, true], sagittal: [1, 2, true] }[state.layout];
  const [h, v, invertV] = axes;
  const hs = nodes.map((node) => node.xyz_mm[h]);
  const vs = nodes.map((node) => node.xyz_mm[v]);
  const span = Math.max(Math.max(...hs) - Math.min(...hs), Math.max(...vs) - Math.min(...vs), 1);
  const hMid = (Math.max(...hs) + Math.min(...hs)) / 2;
  const vMid = (Math.max(...vs) + Math.min(...vs)) / 2;
  for (const node of nodes) {
    const dv = (node.xyz_mm[v] - vMid) / span * 440;
    positions.set(node.id, { x: 450 + (node.xyz_mm[h] - hMid) / span * 720, y: 280 + (invertV ? -dv : dv) });
  }
  return positions;
}

function renderGraph() {
  graphResult = buildProximityGraph(graphData.nodes, state.threshold, state.k);
  const positions = graphPositions(graphData.nodes);
  const visible = new Set(graphData.nodes.filter((node) => !state.hideIsolated || !graphResult.isolated.includes(node.id)).map((node) => node.id));
  const query = state.query.trim().toLowerCase();
  const maximum = Math.max(...graphData.nodes.map((node) => node[state.size]), 1);
  const labels = componentLabels(graphData.nodes, graphResult.edges);
  const neighborhood = new Set([state.cluster, ...graphResult.edges.filter((edge) => edge.source === state.cluster || edge.target === state.cluster).flatMap((edge) => [edge.source, edge.target])]);
  const highlight = state.neighborhood && state.cluster;
  const edgeMarkup = graphResult.edges.filter((edge) => visible.has(edge.source) && visible.has(edge.target)).map((edge) => {
    const left = positions.get(edge.source);
    const right = positions.get(edge.target);
    const near = !highlight || edge.source === state.cluster || edge.target === state.cluster;
    const distance = state.distances ? `<text class="edge-label" x="${(left.x + right.x) / 2}" y="${(left.y + right.y) / 2 - 4}" font-size="${state.labelSize - 1}">${fmt(edge.distance_mm, 1)}</text>` : "";
    return `<line class="graph-edge" x1="${left.x}" y1="${left.y}" x2="${right.x}" y2="${right.y}" stroke-width="${0.7 + edge.weight * 4}" stroke-opacity="${state.edgeOpacity * (near ? 1 : 0.3)}"><title>${edge.source} — ${edge.target}: ${fmt(edge.distance_mm, 4)} mm</title></line>${distance}`;
  }).join("");
  const nodeMarkup = graphData.nodes.filter((node) => visible.has(node.id)).map((node) => {
    const position = positions.get(node.id);
    const radius = 12 + 16 * Math.sqrt(node[state.size] / maximum);
    const fill = state.components ? COMPONENT_COLORS[labels.get(node.id) % COMPONENT_COLORS.length] : node.channel === "asymmetry" ? "var(--asym)" : "var(--het)";
    const ring = node.hemisphere === "right" ? "var(--right)" : "var(--left)";
    const queryDim = query && !node.id.toLowerCase().includes(query);
    const brushDim = state.brush.length && !state.brush.includes(node.id);
    const neighborDim = highlight && !neighborhood.has(node.id);
    const opacity = queryDim || brushDim ? 0.18 : neighborDim ? 0.5 : 1;
    const shape = node.channel === "asymmetry"
      ? `<circle class="graph-node ${node.id === state.cluster ? "selected" : ""}" cx="${position.x}" cy="${position.y}" r="${radius}" fill="${fill}" stroke="${ring}"></circle>`
      : `<rect class="graph-node ${node.id === state.cluster ? "selected" : ""}" x="${position.x - radius}" y="${position.y - radius}" width="${radius * 2}" height="${radius * 2}" rx="3" fill="${fill}" stroke="${ring}"></rect>`;
    const label = state.labels ? `<text class="graph-label" x="${position.x}" y="${position.y + radius + 8 + state.labelSize}" font-size="${state.labelSize}">${node.id}</text>` : "";
    return `<g data-node="${node.id}" tabindex="0" role="button" aria-label="${node.id}" opacity="${opacity}">${shape}${label}<title>${node.id} · ${node.channel} · ${node.hemisphere} · ${formatInteger(node.voxel_count, state.lang)} voxels · component ${labels.get(node.id) + 1}</title></g>`;
  }).join("");
  byId("proximity-graph").innerHTML = `${edgeMarkup}${nodeMarkup}`;
  // SVG elements ignore the .hidden property, so toggle display explicitly.
  byId("proximity-graph").style.display = state.graphView === "nodes" ? "" : "none";
  byId("adjacency-matrix").style.display = state.graphView === "matrix" ? "block" : "none";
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
  renderMatrix();
  renderSweep();
  renderDegrees();
  renderNeighbors();
}

function renderMatrix() {
  const svg = byId("adjacency-matrix");
  const nodes = graphData.nodes;
  const size = 44;
  const offset = 80;
  const connected = new Set(graphResult.edges.map((edge) => edgeKey(edge.source, edge.target)));
  const distances = graphResult.distances;
  const values = [...distances.values()];
  const lookup = colormap("viridis");
  const maximum = Math.max(...values);
  const cells = nodes.flatMap((row, i) => nodes.map((column, j) => {
    const x = offset + j * size;
    const y = offset + i * size;
    if (i === j) return `<rect x="${x}" y="${y}" width="${size - 2}" height="${size - 2}" class="matrix-diagonal"/>`;
    const distance = distances.get(edgeKey(row.id, column.id));
    const color = lookup(1 - distance / maximum);
    const edge = connected.has(edgeKey(row.id, column.id));
    const tip = `${row.id} — ${column.id}: ${fmt(distance, 2)} mm${edge ? " · edge" : ""}`;
    return `<g data-tip="${esc(tip)}" tabindex="-1"><rect x="${x}" y="${y}" width="${size - 2}" height="${size - 2}" fill="rgb(${color.join(",")})" class="${edge ? "matrix-edge" : ""}"/><text x="${x + size / 2 - 1}" y="${y + size / 2 + 3}" text-anchor="middle" class="matrix-value">${Math.round(distance)}</text></g>`;
  })).join("");
  const labels = nodes.map((node, index) => `<text x="${offset - 6}" y="${offset + index * size + size / 2 + 3}" text-anchor="end" class="small-label">${node.id}</text><text x="${offset + index * size + size / 2}" y="${offset - 8}" text-anchor="middle" class="small-label" transform="rotate(-40 ${offset + index * size + size / 2} ${offset - 8})">${node.id}</text>`).join("");
  svg.innerHTML = `${labels}${cells}<text x="${offset}" y="${offset + nodes.length * size + 22}" class="small-label">${esc(t("matrixCaption"))}</text>`;
  bindTooltips(svg);
}

function renderSweep() {
  const svg = byId("threshold-sweep");
  const thresholds = Array.from({ length: 81 }, (_, index) => index);
  const sweep = thresholdSweep(graphData.nodes, state.k, thresholds);
  const maximum = Math.max(...sweep.map((point) => Math.max(point.edges, point.components, point.isolated)), 1);
  const x = linearScale([0, 80], [50, 430]);
  const y = linearScale([0, maximum], [190, 20]);
  const series = [["edges", "sweep-edges", t("graphEdges")], ["components", "sweep-components", t("graphComponents")], ["isolated", "sweep-isolated", t("graphIsolated")]];
  const paths = series.map(([key, cls]) => `<path class="${cls}" d="${sweep.map((point, index) => `${index ? "L" : "M"}${x(point.threshold)},${y(point[key])}`).join("")}"/>`).join("");
  const current = sweep[Math.round(state.threshold)];
  svg.innerHTML = `${niceTicks(0, maximum, 5).map((tick) => `<g class="axis-tick"><line class="grid-line" x1="50" x2="430" y1="${y(tick)}" y2="${y(tick)}"/><text x="44" y="${y(tick) + 4}" text-anchor="end">${tick}</text></g>`).join("")}${[0, 20, 40, 60, 80].map((tick) => `<text class="axis-tick-label" x="${x(tick)}" y="206" text-anchor="middle">${tick}</text>`).join("")}${paths}<line class="sweep-cursor" x1="${x(state.threshold)}" x2="${x(state.threshold)}" y1="16" y2="190"/><text x="240" y="224" text-anchor="middle" class="axis-title">${esc(t("threshold"))}</text>${series.map(([, cls, label], index) => `<g transform="translate(${60 + index * 130} 8)"><line class="${cls}" x1="0" x2="16" y1="0" y2="0"/><text x="20" y="4" class="small-label">${esc(label)}</text></g>`).join("")}`;
  svg.setAttribute("aria-label", `${t("sweepTitle")}: ${state.threshold} mm → ${current.edges} / ${current.components} / ${current.isolated}`);
  svg.dataset.current = `${current.edges},${current.components},${current.isolated}`;
}

function renderDegrees() {
  const svg = byId("degree-histogram");
  const degreeMap = degrees(graphData.nodes, graphResult.edges);
  const counts = new Map();
  for (const value of degreeMap.values()) counts.set(value, (counts.get(value) ?? 0) + 1);
  const maxDegree = Math.max(...degreeMap.values(), 1);
  const maxCount = Math.max(...counts.values(), 1);
  const x = linearScale([-0.5, maxDegree + 0.5], [50, 430]);
  const y = linearScale([0, maxCount], [190, 20]);
  const barWidth = (x(1) - x(0)) * 0.7;
  svg.innerHTML = `${niceTicks(0, maxCount, 4).map((tick) => `<g class="axis-tick"><line class="grid-line" x1="50" x2="430" y1="${y(tick)}" y2="${y(tick)}"/><text x="44" y="${y(tick) + 4}" text-anchor="end">${tick}</text></g>`).join("")}${Array.from({ length: maxDegree + 1 }, (_, degree) => {
    const count = counts.get(degree) ?? 0;
    const ids = [...degreeMap].filter(([, value]) => value === degree).map(([id]) => id).join(", ") || "—";
    return `<rect class="degree-bar" x="${x(degree) - barWidth / 2}" y="${y(count)}" width="${barWidth}" height="${190 - y(count)}" tabindex="0" data-tip="${esc(`${t("degree")} ${degree}: ${count} · ${ids}`)}"/><text class="axis-tick-label" x="${x(degree)}" y="206" text-anchor="middle">${degree}</text>`;
  }).join("")}<text x="240" y="224" text-anchor="middle" class="axis-title">${esc(t("degree"))}</text>`;
  bindTooltips(svg);
}

// ---------------------------------------------------------------- 04 implant

function renderImplant() {
  document.querySelectorAll("[data-evidence]").forEach((button) => button.classList.toggle("active", button.dataset.evidence === state.evidence));
  const implant = summary.implant;
  byId("implant-evidence").innerHTML = state.evidence === "coarse"
    ? `<div class="evidence-grid"><article class="evidence-card"><h3>${t("coarseArtifact")}</h3><span class="evidence-value">${fmt(implant.artifact_fraction_ratio_right_over_left, 6)}</span>${sourceTag(`${summary.sources.implant}#/artifact_fraction_ratio_right_over_left`)}</article><article class="evidence-card"><h3>${t("coarseAnomaly")}</h3><span class="evidence-value">${fmt(implant.mean_anomaly_ratio_right_over_left, 6)}</span>${sourceTag(`${summary.sources.implant}#/mean_anomaly_ratio_right_over_left`)}</article></div><p>${t("coarseText")}</p>`
    : `<div class="evidence-grid"><article class="evidence-card"><h3>${t("voxelCorrelation")}</h3><span class="evidence-value" id="implant-correlation">${fmt(implant.implant_proximity_correlation, 7)}</span>${sourceTag(`${summary.sources.implant}#/implant_proximity_correlation`)}</article><article class="evidence-card"><h3>${t("voxelSample")}</h3><span class="evidence-value">${formatInteger(implant.implant_proximity_correlation_voxel_count, state.lang)}</span>${sourceTag(`${summary.sources.implant}#/implant_proximity_correlation_voxel_count`)}</article></div><p>${t("voxelText")}</p>`;
}

// ---------------------------------------------------------------- 05 timeline

function seegOverlap(candidate) {
  const event = 10396.445;
  return candidate.end_seconds >= event - 60 && candidate.start_seconds <= event + 20;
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
    const action = seegOverlap(candidate) ? `<button type="button" class="link-button" data-seeg-candidate="${index}" title="${esc(t("seegWindowNote"))}">${esc(t("showInSeeg"))}</button>` : "";
    return `<tr><td>${picks}</td><td>${fmt(candidate.start_seconds, 2)}–${fmt(candidate.end_seconds, 2)} ${action}</td><td>${fmt(candidate.peak_seconds, 2)}</td><td>${fmt(candidate.score, 3)}</td><td>${candidate.involved_channels.length}</td><td>${fmt(candidate.right_fraction * 100, 1)}% / ${fmt(candidate.left_fraction * 100, 1)}%</td><td>${fmt(candidate.structural_alignment_score, 6)}</td></tr>`;
  }).join("");
  byId("candidate-table").querySelectorAll("[data-seeg-candidate]").forEach((button) => button.addEventListener("click", () => {
    const candidate = montage.candidates[Number(button.dataset.seegCandidate)];
    const event = 10396.445;
    document.dispatchEvent(new CustomEvent("lab-seeg-focus", { detail: { t0: Math.max(-60, candidate.start_seconds - event), t1: Math.min(20, candidate.end_seconds - event), scroll: true } }));
  }));
  const check = montage.annotated_event_check;
  byId("annotation-check").innerHTML = `<div class="notice ${montage.temporal_and_structural_agree ? "warning" : "info"}"><strong>${t(montage.montage_reference === "none" ? "agreementLesson" : "disagreementLesson")}</strong><dl class="definition-list"><dt>${t("agreement")}</dt><dd>${t(montage.temporal_and_structural_agree ? "yes" : "no")}</dd><dt>${t("overlapCandidates")}</dt><dd id="overlap-count">${check.overlapping_blind_candidates}</dd><dt>${t("temporalOverlap")}</dt><dd>${t(check.temporal_pick_overlaps_annotation ? "yes" : "no")}</dd><dt>${t("structuralOverlap")}</dt><dd>${t(check.structural_pick_overlaps_annotation ? "yes" : "no")}</dd></dl><p>${t("heuristicNote")}</p>${sourceTag("multimodal_result/structural_prior_report.json#/annotated_event_check")}</div>`;
  renderTimeline(montage);
}

function renderTimeline(montage) {
  const [start, end] = state.tl;
  const percent = (value) => clamp((value - start) / Math.max(end - start, 1e-9) * 100, 0, 100);
  const inView = (a, b) => b >= start && a <= end;
  const layer = (name) => state.layers.includes(name);
  const ticks = niceTicks(start, end, 6).map((value) => `<span class="timeline-tick" style="left:${5 + percent(value) * 0.9}%">${fmt(value, 0)} s</span>`).join("");
  const annotation = montage.annotated_event_check.annotated_time_seconds;
  const candidates = montage.candidates.map((candidate, index) => {
    const classes = [index === montage.temporal_pick_index && layer("temporal") ? "temporal" : "", index === montage.structural_pick_index && layer("structural") ? "structural" : ""].filter(Boolean);
    if (!classes.length && layer("candidates")) classes.push("blind");
    if (!classes.length || !inView(candidate.start_seconds, candidate.end_seconds)) return "";
    const left = 5 + percent(candidate.start_seconds) * 0.9;
    const width = Math.max(0.35, (percent(candidate.end_seconds) - percent(candidate.start_seconds)) * 0.9);
    return `<div class="timeline-candidate ${classes.join(" ")}" style="left:${left}%;width:${width}%;transform:none" title="#${index + 1}: ${candidate.start_seconds}–${candidate.end_seconds}s"></div>`;
  }).join("");
  const annotationMarkup = layer("annotation") && inView(annotation, annotation) ? `<div class="timeline-event" style="left:${5 + percent(annotation) * 0.9}%"><span class="timeline-marker-label">${t("annotation")}<br>${fmt(annotation, 3)} s · ${esc(montage.annotated_event_check.annotated_label)}</span></div>` : "";
  const cropMarkup = layer("crop") && inView(10550, 10550) ? `<div class="timeline-crop" style="left:${5 + percent(10550) * 0.9}%"><span class="timeline-marker-label crop-label">${t("cropBoundary")}</span></div>` : "";
  byId("timeline").innerHTML = `<div class="timeline-axis"></div>${ticks}${annotationMarkup}${cropMarkup}${candidates}<div class="timeline-legend"><span style="color:var(--muted)">■ ${t("layerCandidates")}</span> · <span style="color:var(--asym)">■ ${t("temporalLabel")}</span> · <span style="color:var(--het)">■ ${t("structuralLabel")}</span> · <span style="color:#008b8b">│ ${t("annotation")}</span> · <span style="color:#c33">┆ crop</span></div>`;
  byId("timeline").dataset.range = `${Math.round(start)},${Math.round(end)}`;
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

// ---------------------------------------------------------------- controls

function buildControls() {
  const voxels = clusterData.clusters.map((cluster) => cluster.voxel_count);
  const peaks = clusterData.clusters.map((cluster) => cluster.peak_value);
  const voxLimits = [0, Math.max(...voxels)];
  const peakLimits = [Math.floor(Math.min(0, ...peaks)), Math.ceil(Math.max(...peaks))];
  if (state.voxRange) state.voxRange = [clamp(state.voxRange[0], ...voxLimits), clamp(state.voxRange[1], ...voxLimits)];
  if (state.peakRange) state.peakRange = [clamp(state.peakRange[0], ...peakLimits), clamp(state.peakRange[1], ...peakLimits)];
  const groupLabels = { allLabel: () => t("allShort"), noneLabel: () => t("noneShort") };
  controls.channels = checkboxGroup(byId("channel-filter"), {
    id: "channel-filter-group", options: CHANNELS, value: state.channels, labelFn: (value) => value, legendFn: () => t("channel"), ...groupLabels,
    onChange: (next) => { state.channels = next; renderClusters(); updateUrl(); },
  });
  controls.sides = checkboxGroup(byId("side-filter"), {
    id: "side-filter-group", options: SIDES, value: state.sides, labelFn: (value) => t(value), legendFn: () => t("hemisphere"), ...groupLabels,
    onChange: (next) => { state.sides = next; renderClusters(); updateUrl(); },
  });
  controls.columns = checkboxGroup(byId("column-filter"), {
    id: "column-filter-group", options: COLUMNS, value: state.columns,
    labelFn: (value) => t({ channel: "channel", hemisphere: "hemisphere", voxel_count: "voxelCount", total_mass: "totalMass", mean_abs_anomaly: "meanZ", peak_value: "peakValue" }[value]),
    legendFn: () => t("columns"), ...groupLabels,
    onChange: (next) => { state.columns = next; renderClusters(); updateUrl(); },
  });
  controls.vox = dualRange(byId("voxel-range"), {
    id: "voxel-range-input", min: voxLimits[0], max: voxLimits[1], step: 1, value: state.voxRange ?? voxLimits, format: (value) => formatInteger(value, state.lang),
    labels: () => [t("voxelRange"), t("voxelRange")],
    onInput: (next) => { state.voxRange = next[0] === voxLimits[0] && next[1] === voxLimits[1] ? null : next; renderClusters(); updateUrl(); },
  });
  controls.peak = dualRange(byId("peak-range"), {
    id: "peak-range-input", min: peakLimits[0], max: peakLimits[1], step: 0.1, value: state.peakRange ?? peakLimits, format: (value) => fmt(value, 1),
    labels: () => [t("peakRange"), t("peakRange")],
    onInput: (next) => { state.peakRange = next[0] === peakLimits[0] && next[1] === peakLimits[1] ? null : next; renderClusters(); updateUrl(); },
  });
  controls.hemi = checkboxGroup(byId("hemi-metrics"), {
    id: "hemi-metric-group", options: HEMI_METRICS, value: state.hemiMetrics, labelFn: hemiMetricLabel, legendFn: () => t("hemiMetrics"), ...groupLabels,
    onChange: (next) => { state.hemiMetrics = next; renderHemispheres(); updateUrl(); },
  });
  controls.layers = checkboxGroup(byId("timeline-layers"), {
    id: "timeline-layer-group", options: LAYERS, value: state.layers,
    labelFn: (value) => t(`layer${value[0].toUpperCase()}${value.slice(1)}`), legendFn: () => t("layers"), ...groupLabels,
    onChange: (next) => { state.layers = next; renderTemporal(); updateUrl(); },
  });
  controls.timeline = dualRange(byId("timeline-window"), {
    id: "timeline-window-input", min: 0, max: RECORDING_END, step: 1, value: state.tl, format: (value) => `${formatInteger(value, state.lang)} s`,
    labels: () => [t("timelineWindow"), t("timelineWindow")],
    onInput: (next) => { state.tl = next; renderTemporal(); updateUrl(); },
  });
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
      modules: collectState(),
      permalink: window.location.href,
      graph: { edges: graphResult.edges.length, components: graphResult.components, isolated: graphResult.isolated },
      source_commit: manifest.git_commit,
    });
    byId("status").textContent = t("stateExported");
    window.setTimeout(() => { byId("status").textContent = ""; }, 2500);
  });
  byId("sort-clusters").addEventListener("change", (event) => { state.sort = event.target.value; renderClusters(); updateUrl(); });
  byId("node-search").addEventListener("input", (event) => { state.query = event.target.value; renderClusters(); renderGraph(); updateUrl(); });
  byId("clear-brush").addEventListener("click", () => { state.brush = []; renderClusters(); renderGraph(); updateUrl(); });
  byId("hemi-scale").addEventListener("change", (event) => { state.hemiScale = event.target.value; renderHemispheres(); updateUrl(); });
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
  for (const [id, key] of [["graph-labels", "labels"], ["graph-distances", "distances"], ["graph-components", "components"], ["graph-neighborhood", "neighborhood"]]) {
    byId(id).addEventListener("change", (event) => { state[key] = event.target.checked; renderGraph(); updateUrl(); });
  }
  byId("graph-layout").addEventListener("change", (event) => { state.layout = event.target.value; renderGraph(); updateUrl(); });
  byId("graph-edge-opacity").addEventListener("input", (event) => {
    state.edgeOpacity = Number(event.target.value);
    byId("graph-edge-opacity-output").value = `${Math.round(state.edgeOpacity * 100)}%`;
    renderGraph();
    updateUrl();
  });
  byId("graph-label-size").addEventListener("input", (event) => {
    state.labelSize = Number(event.target.value);
    byId("graph-label-size-output").value = `${state.labelSize}px`;
    renderGraph();
    updateUrl();
  });
  document.querySelectorAll("[data-graph-view]").forEach((button) => button.addEventListener("click", () => {
    state.graphView = button.dataset.graphView;
    syncControls();
    renderGraph();
    updateUrl();
  }));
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
  document.querySelectorAll("[data-timeline-preset]").forEach((button) => button.addEventListener("click", () => {
    state.tl = button.dataset.timelinePreset === "event" ? [10350, 10600] : [0, RECORDING_END];
    controls.timeline.set(state.tl);
    renderTemporal();
    updateUrl();
  }));
  bindScatterBrush();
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
    state.brush = state.brush.filter((id) => clusterData.clusters.some((cluster) => cluster.id === id));
    buildControls();
    bindControls();
    initSeegWavelet();
    initEdfRecruitment();
    initDicomViewer();
    initGnnLab();
    renderAll();
    byId("status").textContent = "";
    document.dispatchEvent(new CustomEvent("lab-cluster-select", { detail: { id: state.cluster } }));
  } catch (error) {
    console.error(error);
    byId("status").textContent = `${t("loadError")}: ${error.message}`;
  }
}

load();
