// Section 09: how the GNN works — graph, features, message passing, architecture, in-browser
// training and the saved PyTorch runs. Numeric work lives in gnn-core.js; this file is DOM only.
import {
  parameterTable, directedEdges, gcnNormalize, adjacency, hopDistances, smoothFeature, spread,
  stratifiedSplit, groupSplit, createTrainer,
} from "./gnn-core.js";
import { colormap, esc, bindTooltips, linearScale, niceTicks } from "./chart-utils.js";
import { params, setParams, numberParam, registerState } from "./url-state.js";

const TEXT = {
  ru: {
    nav: "GNN", title: "Как работает графовая нейросеть (GNN)",
    lead: "Тот же граф объектной модели, на котором обучался gnn_model: 97 каналов + узел PEAK, 370 рёбер. Меняйте параметры и смотрите, что происходит на каждом шаге.",
    notice: "Задача — классификация ролей узлов: earliest (5 каналов) против later_recruited (92). Роли получены эвристикой recruitment, а не исходом операции, поэтому метрики описывают согласие с этой эвристикой. is_initiator исключён из признаков, чтобы не подсказывать ответ.",
    flowGraph: "1 · Граф", flowGraphText: "узлы-каналы, рёбра recruitment и co-activation",
    flowFeatures: "2 · Признаки", flowFeaturesText: "11–13 чисел на узел, z-score",
    flowPassing: "3 · Передача сообщений", flowPassingText: "каждый слой смешивает соседей",
    flowLoss: "4 · Логиты и потеря", flowLossText: "взвешенная cross-entropy, Adam",
    stepGraph: "Шаг 1–2 · Граф, признаки и рецептивное поле", graphTitle: "Граф объектной модели",
    graphLead: "Каналы по кругу в порядке стволов, PEAK в центре. Щелчок выбирает узел; яркие узлы — рецептивное поле после k слоёв.",
    node: "Узел", colorBy: "Цвет узлов", colorRole: "Роль (цель)", colorFeature: "Признак", colorSmoothed: "Признак после k слоёв", colorPrediction: "Предсказание (шаг 4)",
    feature: "Признак", hops: "Слоёв k (рецептивное поле)", alpha: "Residual-смешивание α", includePeak: "Узел PEAK (хаб)",
    weighted: "Учитывать веса рёбер", showCoactivation: "Рёбра co-activation", showRecruitment: "Рёбра recruitment",
    receptiveTitle: "Рецептивное поле выбранного узла", receptiveLead: "Сколько каналов влияет на выход после k слоёв. С хабом PEAK весь граф достижим за 2 шага.",
    smoothTitle: "Пересглаживание (oversmoothing)", smoothLead: "Разброс признака по каналам после k шагов Â·h без весов: α=0 — чистый GCN, α>0 — residual-путь.",
    coefTable: "Коэффициенты GCN для соседей выбранного узла", neighbour: "Сосед", edgeKind: "Тип ребра", edgeWeight: "|вес|", coefficient: "w/√(dᵢdⱼ)",
    stepArch: "Шаг 3 · Архитектура: GCN или GATv2", layers: "Слоёв", hidden: "Скрытая ширина", heads: "Голов внимания",
    concat: "Конкатенировать головы", residual: "Residual", useDfa: "Признаки DFA (+2)", archTitle: "Слои и ширины",
    layerType: "Слой", shape: "Форма", params: "Параметры",
    archNote: "Счёт параметров совпадает с torch_geometric (проверено на 312 конфигурациях и на всех сохранённых запусках).",
    stepTrain: "Шаг 4 · Обучение прямо в браузере",
    trainNotice: "Браузер обучает GCN той же глубины и ширины (ручное обратное распространение, Adam, взвешенная cross-entropy, DropEdge, early stopping). Это учебная копия: генератор случайных чисел и разбиение отличаются от PyTorch, поэтому числа не совпадут с сохранёнными запусками — сравнивайте тенденции.",
    lr: "Learning rate", weightDecay: "Weight decay", dropout: "Dropout", dropEdge: "DropEdge p", epochs: "Эпох",
    patience: "Early stopping (0 = выкл.)", metric: "Метрика остановки", valFraction: "Доля валидации", seed: "Seed",
    groupShaft: "Разбиение по стволам", classWeights: "Веса классов 1/частота", train: "Обучить", stop: "Стоп",
    lossTitle: "Потеря: train и validation", lossLead: "Растущая val_loss при падающей train loss — переобучение.",
    metricsTitle: "Точность и macro-F1", metricsLead: "При 92 против 5 accuracy обманчива: смотрите macro-F1.",
    stepRuns: "Шаг 5 · Сохранённые запуски PyTorch", run: "Запуск",
    compareTitle: "Сравнение запусков: macro-F1 на отложенных узлах",
    compareLead: "Столбик: один split — val macro-F1, CV — out-of-fold macro-F1. Точка с линией: среднее ± σ по фолдам. Пунктир 0,5 ≈ всегда предсказывать большинство.",
    compareTable: "Таблица запусков", evaluation: "Оценка", earliestFound: "earliest найдено",
    caveat: "Только 5 положительных узлов: один узел меняет recall на 20 п.п. Разбиение по стволам честнее (соседние контакты не попадают по разные стороны), и на нём DFA-модель с seed 7 не находит ни одного earliest. Этот запуск чувствителен к seed и даже к BLAS-библиотеке — это одна выборка из широкого распределения, не измерение.",
    earliest: "earliest", later_recruited: "later_recruited", peak: "PEAK (событие)", coactivation: "co-activation", recruitment: "recruitment", self: "петля (self loop)",
    neighbourCount: "соседей", role: "Роль", hemisphere: "Полушарие", shaft: "Ствол", inPrior: "Clinical prior", yes: "да", no: "нет", degree: "Степень с петлёй",
    standardized: "Вход модели (z)", raw: "Исходное значение", reachable: "достижимо каналов", withPeak: "с PEAK", withoutPeak: "без PEAK",
    steps: "Шагов / слоёв k", spreadLabel: "σ признака", plain: "GCN, α=0", residualLine: "residual, α=", epoch: "эпоха",
    lossTrain: "train loss", lossVal: "val loss", accTrain: "train accuracy", accVal: "val accuracy", f1Val: "val macro-F1",
    total: "Всего параметров", perNode: "Параметров на обучающий узел", matches: "Совпадает с сохранённым запуском", noMatch: "Такой конфигурации нет среди сохранённых запусков",
    input: "вход", output: "логиты", archCaption: "Ширина столбика ∝ размерности; GAT: ширина = скрытая × головы при конкатенации.",
    gatTrainNote: "Выбран GATv2: в браузере обучается GCN той же глубины и ширины; внимание показано только в счёте параметров и сохранённых запусках.",
    ready: "Готово к обучению.", training: "Обучение…", done: "Готово", stoppedEarly: "остановлено early stopping, лучший чекпоинт — эпоха", split: "train/val узлов",
    trainCm: "Матрица ошибок · train", valCm: "Матрица ошибок · validation", trueRow: "истина ↓ / предсказано →",
    singleRun: "один split 67/30", cvRun: "5-fold CV", cvShaft: "5-fold CV по стволам", foldsTitle: "Эпохи по фолдам", foldsLead: "Сколько эпох обучался каждый фолд и где был лучший чекпоинт.",
    curvesTitle: "История обучения", curvesLead: "train loss и val loss по эпохам; вертикаль — выбранный чекпоинт.",
    foldTrained: "обучено эпох", foldBest: "лучшая эпоха", fold: "фолд", architecture: "Архитектура", earlyStopping: "Early stopping", off: "выкл.",
    graphFile: "Граф", bestEpoch: "Лучшая эпоха", oofCm: "Out-of-fold матрица ошибок (каждый узел учтён один раз)", valCmSaved: "Матрица ошибок · validation (30 узлов)",
    loading: "Загрузка GNN…", error: "Ошибка загрузки GNN",
  },
  en: {
    nav: "GNN", title: "How the graph neural network (GNN) works",
    lead: "The same object-model graph gnn_model was trained on: 97 channels + a PEAK node, 370 edges. Change the parameters and watch what each step does.",
    notice: "The task is node-role classification: earliest (5 channels) vs later_recruited (92). Roles come from the recruitment heuristic, not from surgical outcome, so the metrics describe agreement with that heuristic. is_initiator is excluded from the features so it cannot leak the answer.",
    flowGraph: "1 · Graph", flowGraphText: "channel nodes, recruitment and co-activation edges",
    flowFeatures: "2 · Features", flowFeaturesText: "11–13 numbers per node, z-scored",
    flowPassing: "3 · Message passing", flowPassingText: "each layer mixes neighbours",
    flowLoss: "4 · Logits and loss", flowLossText: "weighted cross-entropy, Adam",
    stepGraph: "Steps 1–2 · Graph, features and receptive field", graphTitle: "Object-model graph",
    graphLead: "Channels on a circle in shaft order, PEAK in the centre. Click selects a node; bright nodes are the receptive field after k layers.",
    node: "Node", colorBy: "Node colour", colorRole: "Role (target)", colorFeature: "Feature", colorSmoothed: "Feature after k layers", colorPrediction: "Prediction (step 4)",
    feature: "Feature", hops: "Layers k (receptive field)", alpha: "Residual mix α", includePeak: "PEAK node (hub)",
    weighted: "Use edge weights", showCoactivation: "Co-activation edges", showRecruitment: "Recruitment edges",
    receptiveTitle: "Receptive field of the selected node", receptiveLead: "How many channels can influence the output after k layers. With the PEAK hub the whole graph is reachable in 2 steps.",
    smoothTitle: "Oversmoothing", smoothLead: "Spread of a feature across channels after k weight-free Â·h steps: α=0 is plain GCN, α>0 is a residual path.",
    coefTable: "GCN coefficients for the selected node's neighbours", neighbour: "Neighbour", edgeKind: "Edge kind", edgeWeight: "|weight|", coefficient: "w/√(dᵢdⱼ)",
    stepArch: "Step 3 · Architecture: GCN or GATv2", layers: "Layers", hidden: "Hidden width", heads: "Attention heads",
    concat: "Concatenate heads", residual: "Residual", useDfa: "DFA features (+2)", archTitle: "Layers and widths",
    layerType: "Layer", shape: "Shape", params: "Parameters",
    archNote: "Parameter counts match torch_geometric (checked on 312 configurations and on every saved run).",
    stepTrain: "Step 4 · Train it in the browser",
    trainNotice: "The browser trains a GCN of the same depth and width (hand-written backprop, Adam, weighted cross-entropy, DropEdge, early stopping). It is a teaching copy: the random generator and split differ from PyTorch, so the numbers will not match the saved runs — compare the trends.",
    lr: "Learning rate", weightDecay: "Weight decay", dropout: "Dropout", dropEdge: "DropEdge p", epochs: "Epochs",
    patience: "Early stopping (0 = off)", metric: "Stopping metric", valFraction: "Validation fraction", seed: "Seed",
    groupShaft: "Split by shaft", classWeights: "Class weights 1/frequency", train: "Train", stop: "Stop",
    lossTitle: "Loss: train and validation", lossLead: "Rising val loss while train loss falls means overfitting.",
    metricsTitle: "Accuracy and macro-F1", metricsLead: "With 92 vs 5, accuracy misleads: watch macro-F1.",
    stepRuns: "Step 5 · Saved PyTorch runs", run: "Run",
    compareTitle: "Runs compared: macro-F1 on held-out nodes",
    compareLead: "Bar: val macro-F1 for a single split, out-of-fold macro-F1 for CV. Dot with line: fold mean ± σ. Dashed 0.5 ≈ always predicting the majority.",
    compareTable: "Run table", evaluation: "Evaluation", earliestFound: "earliest found",
    caveat: "Only 5 positive nodes: a single node moves recall by 20 points. Splitting by shaft is more honest (neighbouring contacts cannot land on both sides), and there the seed-7 DFA model finds no earliest node at all. That run is sensitive to the seed and even to the BLAS library — one draw from a wide distribution, not a measurement.",
    earliest: "earliest", later_recruited: "later_recruited", peak: "PEAK (event)", coactivation: "co-activation", recruitment: "recruitment", self: "self loop",
    neighbourCount: "neighbours", role: "Role", hemisphere: "Hemisphere", shaft: "Shaft", inPrior: "Clinical prior", yes: "yes", no: "no", degree: "Degree incl. self loop",
    standardized: "Model input (z)", raw: "Raw value", reachable: "channels reachable", withPeak: "with PEAK", withoutPeak: "without PEAK",
    steps: "Steps / layers k", spreadLabel: "feature σ", plain: "GCN, α=0", residualLine: "residual, α=", epoch: "epoch",
    lossTrain: "train loss", lossVal: "val loss", accTrain: "train accuracy", accVal: "val accuracy", f1Val: "val macro-F1",
    total: "Total parameters", perNode: "Parameters per training node", matches: "Matches saved run", noMatch: "No saved run uses this configuration",
    input: "input", output: "logits", archCaption: "Bar height ∝ dimension; GAT: width = hidden × heads when concatenated.",
    gatTrainNote: "GATv2 is selected: the browser trains a GCN of the same depth and width; attention appears only in the parameter count and the saved runs.",
    ready: "Ready to train.", training: "Training…", done: "Done", stoppedEarly: "stopped early, best checkpoint at epoch", split: "train/val nodes",
    trainCm: "Confusion matrix · train", valCm: "Confusion matrix · validation", trueRow: "true ↓ / predicted →",
    singleRun: "single 67/30 split", cvRun: "5-fold CV", cvShaft: "5-fold CV by shaft", foldsTitle: "Epochs per fold", foldsLead: "How long each fold trained and where its best checkpoint was.",
    curvesTitle: "Training history", curvesLead: "train loss and val loss per epoch; the vertical line is the reported checkpoint.",
    foldTrained: "epochs trained", foldBest: "best epoch", fold: "fold", architecture: "Architecture", earlyStopping: "Early stopping", off: "off",
    graphFile: "Graph", bestEpoch: "Best epoch", oofCm: "Out-of-fold confusion matrix (each node counted once)", valCmSaved: "Confusion matrix · validation (30 nodes)",
    loading: "Loading GNN…", error: "GNN loading error",
  },
};

const ROLE_COLORS = { earliest: "var(--asym)", later_recruited: "var(--right)" };
const LR = [0.001, 0.003, 0.01, 0.03, 0.1];
const WD = [0, 0.0005, 0.001, 0.01, 0.1];
const HIDDEN = [2, 4, 8, 16, 32];
const COLORS = ["role", "feature", "smoothed", "prediction"];
const METRICS = ["val_loss", "val_macro_f1", "val_accuracy"];
const DEFAULTS = {
  node: "EEG R1", color: "role", feature: "onset_latency_seconds", k: 2, alpha: 0, peak: true, weighted: true, coact: true, recr: false,
  arch: "gcn", layers: 2, hidden: 16, heads: 2, concat: true, residual: false, dfa: true,
  lr: 0.01, wd: 0.0005, dropout: 0.5, dropEdge: 0, epochs: 200, patience: 0, metric: "val_loss", valFraction: 0.3, seed: 7, groupShaft: false, classWeights: true,
  run: "attention_deep_dfa_cv",
};

let data;
let language = "ru";
let training = null;
let lastResult = null;
const byId = (id) => document.getElementById(id);
const t = (key) => TEXT[language][key] ?? TEXT.en[key] ?? key;
const fmt = (value, digits = 3) => (value === null || value === undefined || Number.isNaN(value)) ? "—"
  : new Intl.NumberFormat(language === "ru" ? "ru-RU" : "en-US", { maximumFractionDigits: digits }).format(value);
const S = readState();

function readState() {
  const search = params();
  const flag = (key, fallback) => search.has(key) ? search.get(key) === "1" : fallback;
  const pick = (key, options, fallback) => options.includes(search.get(key)) ? search.get(key) : fallback;
  const nearest = (key, options, fallback) => {
    if (!search.has(key)) return fallback;
    const value = Number(search.get(key));
    return Number.isFinite(value) ? options.reduce((best, option) => Math.abs(option - value) < Math.abs(best - value) ? option : best) : fallback;
  };
  return {
    node: search.get("gn") ?? DEFAULTS.node,
    color: pick("gc", COLORS, DEFAULTS.color),
    feature: search.get("gf") ?? DEFAULTS.feature,
    k: numberParam(search, "gk", DEFAULTS.k, 0, 4),
    alpha: numberParam(search, "gal", DEFAULTS.alpha, 0, 0.9),
    peak: flag("gpk", DEFAULTS.peak), weighted: flag("gw", DEFAULTS.weighted), coact: flag("gco", DEFAULTS.coact), recr: flag("grc", DEFAULTS.recr),
    arch: pick("gar", ["gcn", "gat"], DEFAULTS.arch),
    layers: numberParam(search, "gl", DEFAULTS.layers, 1, 4),
    hidden: nearest("gh", HIDDEN, DEFAULTS.hidden),
    heads: numberParam(search, "ghd", DEFAULTS.heads, 1, 4),
    concat: flag("gcc", DEFAULTS.concat), residual: flag("grs", DEFAULTS.residual), dfa: flag("gdf", DEFAULTS.dfa),
    lr: nearest("glr", LR, DEFAULTS.lr), wd: nearest("gwd", WD, DEFAULTS.wd),
    dropout: numberParam(search, "gdo", DEFAULTS.dropout, 0, 0.8), dropEdge: numberParam(search, "gde", DEFAULTS.dropEdge, 0, 0.6),
    epochs: numberParam(search, "gep", DEFAULTS.epochs, 20, 500), patience: numberParam(search, "gpa", DEFAULTS.patience, 0, 100),
    metric: pick("gme", METRICS, DEFAULTS.metric), valFraction: numberParam(search, "gvf", DEFAULTS.valFraction, 0.1, 0.5),
    seed: numberParam(search, "gsd", DEFAULTS.seed, 0, 9999), groupShaft: flag("ggs", DEFAULTS.groupShaft), classWeights: flag("gcw", DEFAULTS.classWeights),
    run: search.get("grun") ?? DEFAULTS.run,
  };
}

function updateUrl() {
  const keys = { node: "gn", color: "gc", feature: "gf", k: "gk", alpha: "gal", peak: "gpk", weighted: "gw", coact: "gco", recr: "grc", arch: "gar", layers: "gl", hidden: "gh", heads: "ghd", concat: "gcc", residual: "grs", dfa: "gdf", lr: "glr", wd: "gwd", dropout: "gdo", dropEdge: "gde", epochs: "gep", patience: "gpa", metric: "gme", valFraction: "gvf", seed: "gsd", groupShaft: "ggs", classWeights: "gcw", run: "grun" };
  const values = {};
  for (const [name, key] of Object.entries(keys)) {
    const value = S[name];
    values[key] = value === DEFAULTS[name] ? null : typeof value === "boolean" ? (value ? "1" : "0") : value;
  }
  setParams(values);
}

registerState("gnn", () => ({
  ...structuredClone(S),
  browserTraining: lastResult ? {
    epochs: lastResult.history.loss.length, bestEpoch: lastResult.bestEpoch, stoppedEarly: lastResult.stoppedEarly,
    finalLoss: lastResult.history.loss.at(-1), finalValLoss: lastResult.history.val_loss.at(-1),
    trainConfusion: lastResult.trainConfusion, valConfusion: lastResult.valConfusion, parameters: lastResult.parameters,
  } : null,
}));

// ---------------------------------------------------------------------------------------------
// Derived graph structures (recomputed when the PEAK / weight toggles change).

let derived;
function derive() {
  const index = new Map(data.nodes.map((node, i) => [node.id, i]));
  const n = data.nodes.length;
  const directed = directedEdges(data.edges, index, { weighted: S.weighted, includeNode: (id) => S.peak || id !== "PEAK" });
  const other = directedEdges(data.edges, index, { weighted: S.weighted, includeNode: (id) => !S.peak || id !== "PEAK" });
  const isChannel = data.nodes.map((node) => node.kind === "channel");
  derived = {
    index, n, directed, isChannel,
    norm: gcnNormalize(n, directed),
    neighbours: adjacency(n, directed),
    otherNeighbours: adjacency(n, other),
    otherNorm: gcnNormalize(n, other),
  };
}

function featureColumns() {
  return data.feature_names.map((name, i) => [name, i]).filter(([name]) => S.dfa || !data.dfa_features.includes(name));
}

function layout() {
  const channels = data.nodes.filter((node) => node.kind === "channel");
  const shaftOrder = [...new Set(channels.map((node) => node.shaft))];
  const contact = (id) => Number(id.match(/(\d+)$/)?.[1] ?? 0);
  const ordered = [...channels].sort((a, b) => shaftOrder.indexOf(a.shaft) - shaftOrder.indexOf(b.shaft) || contact(a.id) - contact(b.id));
  const positions = new Map([["PEAK", [280, 280]]]);
  ordered.forEach((node, i) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * i) / ordered.length;
    positions.set(node.id, [280 + 228 * Math.cos(angle), 280 + 228 * Math.sin(angle)]);
  });
  const labels = shaftOrder.map((shaft) => {
    const members = ordered.map((node, i) => [node, i]).filter(([node]) => node.shaft === shaft).map(([, i]) => i);
    const mid = (members[0] + members.at(-1)) / 2;
    const angle = -Math.PI / 2 + (2 * Math.PI * mid) / ordered.length;
    return { shaft, x: 280 + 256 * Math.cos(angle), y: 280 + 256 * Math.sin(angle) };
  });
  return { positions, labels };
}
let geometry;

// ---------------------------------------------------------------------------------------------
// Steps 1–2: graph, node detail, receptive field, smoothing.

function selectedIndex() {
  return derived.index.get(S.node) ?? derived.index.get("EEG R1");
}

function featureValues(name) {
  const column = data.feature_names.indexOf(name);
  return data.nodes.map((node) => node.x[column]);
}

function renderGraph() {
  const svg = byId("gnn-graph");
  const selected = selectedIndex();
  const distance = hopDistances(derived.neighbours, selected);
  const inField = (i) => distance[i] <= S.k;
  const values = featureValues(S.feature);
  const smoothed = smoothFeature(derived.norm, values, S.k, S.alpha)[S.k];
  const scaleMax = Math.max(1e-9, ...values.filter((_, i) => derived.isChannel[i]).map(Math.abs));
  const diverging = colormap("diverging");
  const rgb = (value) => `rgb(${diverging(0.5 + value / (2 * scaleMax)).join(",")})`;
  const valSet = new Set(lastResult?.val ?? []);
  const fill = (node, i) => {
    if (node.kind !== "channel") return "var(--text)";
    if (S.color === "feature") return rgb(values[i]);
    if (S.color === "smoothed") return rgb(smoothed[i]);
    if (S.color === "prediction" && lastResult) return ROLE_COLORS[data.class_names[lastResult.predicted[i]]];
    return ROLE_COLORS[node.role];
  };
  const { positions } = geometry;
  const edgeLines = data.edges.filter((edge) => (edge.kind === "co-activation" ? S.coact : S.recr) && (S.peak || (edge.source !== "PEAK" && edge.target !== "PEAK")))
    .map((edge) => {
      const [x1, y1] = positions.get(edge.source);
      const [x2, y2] = positions.get(edge.target);
      const a = derived.index.get(edge.source);
      const b = derived.index.get(edge.target);
      const hot = (a === selected || b === selected) && S.k >= 1;
      const active = inField(a) && inField(b) && S.k >= 1;
      const cx = (x1 + x2) / 2 * 0.6 + 280 * 0.4;
      const cy = (y1 + y2) / 2 * 0.6 + 280 * 0.4;
      const path = edge.kind === "recruitment" ? `M${x1.toFixed(1)} ${y1.toFixed(1)}L${x2.toFixed(1)} ${y2.toFixed(1)}` : `M${x1.toFixed(1)} ${y1.toFixed(1)}Q${cx.toFixed(1)} ${cy.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
      return `<path class="gnn-edge ${edge.kind === "recruitment" ? "recruitment" : ""} ${hot ? "hot" : active ? "active" : ""}" d="${path}"/>`;
    }).join("");
  const nodes = data.nodes.map((node, i) => {
    if (node.kind !== "channel" && !S.peak) return "";
    const [x, y] = positions.get(node.id);
    const r = node.kind === "channel" ? (node.role === "earliest" ? 7.5 : 5.5) : 11;
    const wrong = S.color === "prediction" && lastResult && node.kind === "channel" && lastResult.predicted[i] !== lastResult.labels[i];
    const classes = ["gnn-node", inField(i) ? "" : "faded", i === selected ? "selected" : "", wrong ? "wrong" : "", valSet.has(i) && S.color === "prediction" ? "val" : ""].join(" ");
    const shown = S.color === "smoothed" ? smoothed[i] : values[i];
    const tip = `${esc(node.id)}${node.role ? ` · ${esc(t(node.role))}` : ""}<br>${esc(S.feature)}: ${fmt(shown, 3)}<br>hop: ${Number.isFinite(distance[i]) ? distance[i] : "∞"}`;
    return `<circle class="${classes}" data-gnn-node="${esc(node.id)}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill(node, i)}" data-tip="${tip}"><title>${esc(node.id)}</title></circle>`;
  }).join("");
  const labels = geometry.labels.map((label) => `<text class="small-label" x="${label.x.toFixed(1)}" y="${(label.y + 3).toFixed(1)}" text-anchor="middle">${esc(label.shaft)}</text>`).join("");
  svg.innerHTML = `<g>${edgeLines}</g>${labels}<g>${nodes}</g>${S.peak ? `<text x="280" y="300" text-anchor="middle" class="small-label">PEAK</text>` : ""}`;
  svg.dataset.selected = data.nodes[selected].id;
  svg.dataset.field = String(distance.filter((d, i) => d <= S.k && derived.isChannel[i]).length);
  svg.querySelectorAll("[data-gnn-node]").forEach((circle) => circle.addEventListener("click", () => selectNode(circle.dataset.gnnNode)));
  bindTooltips(svg);

  const legend = S.color === "feature" || S.color === "smoothed"
    ? `${esc(S.feature)}: <span class="gnn-swatch" style="background:${rgb(-scaleMax)}"></span>${fmt(-scaleMax, 2)} … <span class="gnn-swatch" style="background:${rgb(scaleMax)}"></span>${fmt(scaleMax, 2)} (z)`
    : `<span class="gnn-swatch" style="background:${ROLE_COLORS.earliest}"></span>${t("earliest")} <span class="gnn-swatch" style="background:${ROLE_COLORS.later_recruited}"></span>${t("later_recruited")}${S.color === "prediction" ? ` · <span class="gnn-swatch ring-wrong"></span>✗ · <span class="gnn-swatch ring-val"></span>val` : ""}`;
  byId("gnn-graph-legend").innerHTML = legend;
}

function renderNodeDetail() {
  const i = selectedIndex();
  const node = data.nodes[i];
  const degree = derived.norm.degree[i];
  const rows = featureColumns().map(([name, column]) => `<tr><td>${esc(name)}</td><td>${fmt(node.raw?.[name], 4)}</td><td>${fmt(node.x[column], 3)}</td></tr>`).join("");
  const facts = node.kind === "channel"
    ? `<dt>${t("role")}</dt><dd>${esc(t(node.role))}</dd><dt>${t("hemisphere")}</dt><dd>${esc(node.hemisphere)}</dd><dt>${t("shaft")}</dt><dd>${esc(node.shaft)}</dd><dt>${t("inPrior")}</dt><dd>${node.in_prior ? t("yes") : t("no")}</dd>`
    : `<dt>${t("role")}</dt><dd>${esc(t("peak"))} · ${esc(node.label ?? "")}</dd>`;
  byId("gnn-node-detail").innerHTML = `<h3>${esc(node.id)}</h3><dl class="definition-list">${facts}<dt>${t("degree")}</dt><dd>${fmt(degree, 3)} · ${t("neighbourCount")}: ${derived.neighbours[i].length}</dd></dl>
    <div class="table-wrap gnn-feature-table"><table><thead><tr><th>${t("feature")}</th><th>${t("raw")}</th><th>${t("standardized")}</th></tr></thead><tbody>${rows}</tbody></table></div>`;

  const norm = derived.norm;
  const kindOf = new Map(data.edges.map((edge) => [[edge.source, edge.target].sort().join("|"), edge]));
  const entries = [];
  for (let e = 0; e < norm.src.length; e += 1) {
    if (norm.dst[e] !== i) continue;
    const source = data.nodes[norm.src[e]].id;
    const edge = source === node.id ? null : kindOf.get([source, node.id].sort().join("|"));
    entries.push({ source, kind: edge ? edge.kind : "self", weight: edge ? (S.weighted ? Math.abs(edge.weight) : 1) : 1, coef: norm.coef[e] });
  }
  entries.sort((a, b) => b.coef - a.coef);
  byId("gnn-coef-table").querySelector("tbody").innerHTML = entries.map((entry) => `<tr><td>${esc(entry.source)}</td><td>${esc(entry.kind === "self" ? t("self") : t(entry.kind === "co-activation" ? "coactivation" : "recruitment"))}</td><td>${fmt(entry.weight, 4)}</td><td>${fmt(entry.coef, 4)}</td></tr>`).join("");
}

function lineChart(svg, { series, xMax, yMin = 0, yMax, xLabel, yLabel, marker = null, width = 460, height = 230, xMin = 0 }) {
  const left = 46;
  const right = width - 12;
  const top = 14;
  const bottom = height - 40;
  const x = linearScale([xMin, xMax], [left, right]);
  const y = linearScale([yMin, yMax], [bottom, top]);
  const yTicks = niceTicks(yMin, yMax, 4);
  const xTicks = niceTicks(xMin, xMax, 6).filter((tick) => tick >= xMin && tick <= xMax);
  const grid = yTicks.map((tick) => `<g class="axis-tick"><line class="grid-line" x1="${left}" x2="${right}" y1="${y(tick)}" y2="${y(tick)}"/><text x="${left - 6}" y="${y(tick) + 4}" text-anchor="end">${fmt(tick, 2)}</text></g>`).join("")
    + xTicks.map((tick) => `<text x="${x(tick)}" y="${bottom + 15}" text-anchor="middle">${fmt(tick, 0)}</text>`).join("");
  const lines = series.map((item) => {
    const points = item.values.map((value, k) => Number.isFinite(value) ? `${x(item.x ? item.x[k] : k + (item.offset ?? 0)).toFixed(1)},${y(Math.min(yMax, Math.max(yMin, value))).toFixed(1)}` : null).filter(Boolean);
    const dots = item.dots ? item.values.map((value, k) => Number.isFinite(value) ? `<circle cx="${x(item.x ? item.x[k] : k + (item.offset ?? 0))}" cy="${y(value)}" r="3" style="fill:${item.color}"/>` : "").join("") : "";
    return `<polyline class="gnn-line ${item.dashed ? "dashed" : ""}" points="${points.join(" ")}" style="stroke:${item.color}"/>${dots}`;
  }).join("");
  const markerLine = marker === null ? "" : `<line class="gnn-marker" x1="${x(marker)}" x2="${x(marker)}" y1="${top}" y2="${bottom}"/>`;
  const legend = series.map((item, k) => `<g transform="translate(${left + 6 + k * Math.min(140, (right - left) / series.length)} ${height - 8})"><line x1="0" x2="14" y1="-4" y2="-4" class="gnn-line ${item.dashed ? "dashed" : ""}" style="stroke:${item.color}"/><text x="18" y="0" class="small-label">${esc(item.label)}</text></g>`).join("");
  svg.innerHTML = `${grid}${markerLine}${lines}<text x="${right}" y="${bottom + 28}" text-anchor="end" class="axis-title">${esc(xLabel)}</text><text x="${left}" y="${top - 4}" class="axis-title">${esc(yLabel)}</text>${legend}`;
}

function renderReceptive() {
  const selected = selectedIndex();
  const count = (neighbours) => {
    const distance = hopDistances(neighbours, selected);
    return [0, 1, 2, 3, 4].map((k) => distance.filter((d, i) => d <= k && derived.isChannel[i]).length);
  };
  const current = count(derived.neighbours);
  const other = count(derived.otherNeighbours);
  const svg = byId("gnn-receptive");
  const x = linearScale([-0.5, 4.5], [46, 448]);
  const y = linearScale([0, 97], [190, 14]);
  const bars = current.map((value, k) => `<rect class="gnn-bar ${k === S.k ? "current" : ""}" x="${x(k) - 26}" y="${y(value)}" width="52" height="${190 - y(value)}" data-tip="k=${k}: ${value} ${esc(t("reachable"))} (${esc(t(S.peak ? "withPeak" : "withoutPeak"))})"/><text x="${x(k)}" y="${y(value) - 4}" text-anchor="middle" class="small-label">${value}</text>`).join("");
  const dots = other.map((value, k) => `<circle class="gnn-other" cx="${x(k)}" cy="${y(value)}" r="4" data-tip="k=${k}: ${value} ${esc(t("reachable"))} (${esc(t(S.peak ? "withoutPeak" : "withPeak"))})"/>`).join("");
  const ticks = niceTicks(0, 97, 4).map((tick) => `<g class="axis-tick"><line class="grid-line" x1="46" x2="448" y1="${y(tick)}" y2="${y(tick)}"/><text x="40" y="${y(tick) + 4}" text-anchor="end">${tick}</text></g>`).join("");
  svg.innerHTML = `${ticks}${bars}${dots}${[0, 1, 2, 3, 4].map((k) => `<text x="${x(k)}" y="205" text-anchor="middle">${k}</text>`).join("")}<text x="448" y="220" text-anchor="end" class="axis-title">${esc(t("steps"))}</text>
    <g transform="translate(52 224)"><rect class="gnn-bar" width="10" height="10" y="-9"/><text x="14" y="0" class="small-label">${esc(t(S.peak ? "withPeak" : "withoutPeak"))}</text><circle class="gnn-other" cx="130" cy="-4" r="4"/><text x="138" y="0" class="small-label">${esc(t(S.peak ? "withoutPeak" : "withPeak"))}</text></g>`;
  svg.dataset.counts = current.join(",");
  bindTooltips(svg);
}

function renderSmoothing() {
  const values = featureValues(S.feature);
  const steps = 8;
  const series = [{ label: t("plain"), color: "var(--asym)", values: smoothFeature(derived.norm, values, steps, 0).map((step) => spread(step, derived.isChannel)) }];
  if (S.alpha > 0) series.push({ label: `${t("residualLine")}${fmt(S.alpha, 1)}`, color: "var(--left)", values: smoothFeature(derived.norm, values, steps, S.alpha).map((step) => spread(step, derived.isChannel)) });
  series.push({ label: `${t("plain")} · ${t(S.peak ? "withoutPeak" : "withPeak")}`, color: "var(--muted)", dashed: true, values: smoothFeature(derived.otherNorm, values, steps, 0).map((step) => spread(step, derived.isChannel)) });
  const yMax = Math.max(...series.flatMap((item) => item.values)) * 1.08 || 1;
  lineChart(byId("gnn-smoothing"), { series, xMax: steps, yMax, xLabel: t("steps"), yLabel: `${t("spreadLabel")} · ${S.feature}`, marker: S.k });
}

// ---------------------------------------------------------------------------------------------
// Step 3: architecture.

function architectureConfig() {
  return { architecture: S.arch, num_layers: S.layers, hidden_channels: S.hidden, heads: S.heads, concat_heads: S.concat, residual: S.residual };
}

function renderArchitecture() {
  const inChannels = featureColumns().length;
  const classes = data.class_names.length;
  const table = parameterTable(architectureConfig(), inChannels, classes);
  const svg = byId("gnn-arch");
  const widths = [inChannels, ...table.layers.map((layer) => layer.width)];
  const maxWidth = Math.max(...widths);
  const step = 520 / widths.length;
  const blocks = widths.map((width, i) => {
    const h = 20 + 140 * width / maxWidth;
    const x = 24 + i * step;
    const layer = table.layers[i - 1];
    const label = i === 0 ? t("input") : i === widths.length - 1 ? t("output") : `${layer.type === "GCNConv" ? "GCN" : "GAT"} ${i}`;
    const sub = layer && layer.type === "GATv2Conv" ? `${layer.out}×${layer.heads}${layer.concat ? " ⧉" : " ⌀"}` : "";
    const arrow = i < widths.length - 1 ? `<path class="gnn-arrow" d="M${x + 46} 100H${x + step - 6}"/><text x="${x + 46 + (step - 52) / 2}" y="92" text-anchor="middle" class="small-label">${fmt(table.layers[i].parameters, 0)}</text>` : "";
    return `<rect class="gnn-block ${i === 0 ? "input" : ""}" x="${x}" y="${100 - h / 2}" width="40" height="${h}" rx="5"/><text x="${x + 20}" y="${100 + h / 2 + 14}" text-anchor="middle" class="small-label">${esc(label)}</text><text x="${x + 20}" y="${100 + h / 2 + 27}" text-anchor="middle">${width}${sub ? ` · ${sub}` : ""}</text>${arrow}`;
  }).join("");
  svg.innerHTML = blocks;
  byId("gnn-arch-caption").textContent = t("archCaption");
  byId("gnn-arch-table").querySelector("tbody").innerHTML = table.layers.map((layer, i) => `<tr><td>${i + 1}</td><td>${layer.type}${S.arch === "gat" && S.residual ? " + res" : ""}</td><td>${layer.in} → ${layer.type === "GATv2Conv" ? `${layer.out}×${layer.heads} → ${layer.width}` : layer.out}</td><td>${fmt(layer.parameters, 0)}</td></tr>`).join("");
  const trainNodes = trainingInputs().train.length;
  const matching = data.runs.filter((run) => run.uses_dfa === S.dfa && run.trainable_parameters === table.total
    && run.model_config.architecture === S.arch && run.model_config.num_layers === S.layers);
  byId("gnn-arch-stats").innerHTML = `<div class="stat-box"><span>${t("total")}</span><strong id="gnn-param-total">${fmt(table.total, 0)}</strong></div>
    <div class="stat-box"><span>${t("perNode")} (${trainNodes})</span><strong>${fmt(table.total / trainNodes, 1)}</strong></div>
    <div class="stat-box"><span>${matching.length ? t("matches") : t("noMatch")}</span>${matching.map((run) => `<button type="button" class="link-button" data-gnn-open-run="${esc(run.id)}">${esc(run.label)}</button>`).join(" · ")}</div>`;
  byId("gnn-arch-stats").querySelectorAll("[data-gnn-open-run]").forEach((button) => button.addEventListener("click", () => {
    S.run = button.dataset.gnnOpenRun;
    byId("gnn-run").value = S.run;
    renderRun();
    updateUrl();
  }));
  document.querySelectorAll("[data-gnn-arch]").forEach((button) => {
    button.classList.toggle("active", button.dataset.gnnArch === S.arch);
    button.setAttribute("aria-pressed", String(button.dataset.gnnArch === S.arch));
  });
  for (const id of ["gnn-heads", "gnn-concat", "gnn-residual"]) byId(id).disabled = S.arch !== "gat";
  byId("gnn-hidden").disabled = S.layers === 1;
}

// ---------------------------------------------------------------------------------------------
// Step 4: training in the browser.

function matrixHtml(matrix, title) {
  const total = matrix.flat().reduce((sum, value) => sum + value, 0) || 1;
  const head = data.class_names.map((name) => `<th>${esc(t(name))}</th>`).join("");
  const rows = matrix.map((row, r) => `<tr><th>${esc(t(data.class_names[r]))}</th>${row.map((value, c) => `<td class="gnn-cell ${r === c ? "diag" : ""}" style="--share:${(value / total).toFixed(3)}">${value}</td>`).join("")}</tr>`).join("");
  return `<div class="gnn-matrix"><strong>${esc(title)}</strong><table><thead><tr><th class="muted">${esc(t("trueRow"))}</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

function trainingInputs() {
  const columns = featureColumns().map(([, column]) => column);
  const X = Float64Array.from(data.nodes.flatMap((node) => columns.map((column) => node.x[column])));
  const labels = data.nodes.map((node) => Math.max(0, data.class_names.indexOf(node.role)));
  const channels = data.nodes.map((node, i) => [node, i]).filter(([node]) => node.kind === "channel").map(([, i]) => i);
  const split = S.groupShaft
    ? groupSplit(channels, data.nodes.map((node) => node.shaft), S.valFraction, S.seed)
    : stratifiedSplit(channels, labels, S.valFraction, S.seed);
  return { X, labels, features: columns.length, ...split };
}

function renderTraining(result) {
  const history = result?.history ?? { loss: [], val_loss: [], train_accuracy: [], val_accuracy: [], val_macro_f1: [] };
  const epochs = Math.max(S.epochs, history.loss.length, 1);
  const lossMax = Math.max(1, ...history.loss.filter(Number.isFinite), ...history.val_loss.filter(Number.isFinite)) * 1.05;
  lineChart(byId("gnn-loss"), {
    series: [{ label: t("lossTrain"), color: "var(--right)", values: history.loss, offset: 1 }, { label: t("lossVal"), color: "var(--asym)", values: history.val_loss, offset: 1 }],
    xMin: 1, xMax: epochs, yMax: Math.min(lossMax, 8), xLabel: t("epoch"), yLabel: "loss", width: 460, height: 240, marker: result?.bestEpoch ?? null,
  });
  lineChart(byId("gnn-metrics"), {
    series: [
      { label: t("accTrain"), color: "var(--right)", values: history.train_accuracy, offset: 1 },
      { label: t("accVal"), color: "var(--left)", values: history.val_accuracy, offset: 1 },
      { label: t("f1Val"), color: "var(--asym)", values: history.val_macro_f1, offset: 1 },
    ],
    xMin: 1, xMax: epochs, yMax: 1, xLabel: t("epoch"), yLabel: "0–1", width: 460, height: 240, marker: result?.bestEpoch ?? null,
  });
  byId("gnn-loss").dataset.epochs = String(history.loss.length);
  byId("gnn-confusion").innerHTML = result?.trainConfusion ? `<div class="card">${matrixHtml(result.trainConfusion, t("trainCm"))}</div><div class="card">${matrixHtml(result.valConfusion, t("valCm"))}</div>` : "";
}

function trainStatus(text) {
  byId("gnn-train-status").textContent = text;
}

function startTraining() {
  stopTraining();
  const inputs = trainingInputs();
  const hidden = Array(Math.max(0, S.layers - 1)).fill(S.hidden);
  const trainer = createTrainer({
    X: inputs.X, n: data.nodes.length, features: inputs.features, labels: inputs.labels, classes: data.class_names.length,
    directed: derived.directed, train: inputs.train, val: inputs.val, hidden, seed: S.seed, lr: S.lr, weightDecay: S.wd,
    dropout: S.dropout, dropEdge: S.dropEdge, patience: S.patience > 0 ? S.patience : null, metric: S.metric, useClassWeights: S.classWeights,
  });
  const splitText = `${t("split")}: ${inputs.train.length}/${inputs.val.length}`;
  training = { trainer, frame: 0, inputs };
  byId("gnn-train").disabled = true;
  byId("gnn-stop").disabled = false;
  byId("gnn-train-status").dataset.state = "running";
  const tick = () => {
    if (!training || training.trainer !== trainer) return;
    let keepGoing = true;
    for (let i = 0; i < 8 && keepGoing && trainer.epoch < S.epochs; i += 1) keepGoing = trainer.step();
    const partial = trainer.result();
    renderTraining({ ...partial, trainConfusion: null });
    const h = partial.history;
    trainStatus(`${t("training")} ${t("epoch")} ${trainer.epoch}/${S.epochs} · loss ${fmt(h.loss.at(-1), 4)} · val ${fmt(h.val_loss.at(-1), 4)} · F1 ${fmt(h.val_macro_f1.at(-1), 3)} · ${splitText}`);
    if (keepGoing && trainer.epoch < S.epochs) training.frame = requestAnimationFrame(tick);
    else finishTraining(partial, inputs, splitText);
  };
  training.frame = requestAnimationFrame(tick);
}

function finishTraining(result, inputs, splitText) {
  lastResult = { ...result, labels: inputs.labels, val: inputs.val, train: inputs.train };
  training = null;
  byId("gnn-train").disabled = false;
  byId("gnn-stop").disabled = true;
  byId("gnn-train-status").dataset.state = "done";
  const h = result.history;
  const early = result.stoppedEarly ? ` · ${t("stoppedEarly")} ${result.bestEpoch}` : result.bestEpoch ? ` · ${t("bestEpoch")} ${result.bestEpoch}` : "";
  trainStatus(`${t("done")}: ${h.loss.length} ${t("epoch")} · loss ${fmt(h.loss.at(-1), 4)} · val ${fmt(h.val_loss.at(-1), 4)}${early} · ${splitText} · ${t("params")} ${result.parameters}${S.arch === "gat" ? ` · ${t("gatTrainNote")}` : ""}`);
  renderTraining(result);
  if (S.color !== "prediction") {
    S.color = "prediction";
    byId("gnn-color").value = "prediction";
    updateUrl();
  }
  renderGraph();
}

function stopTraining() {
  if (!training) return;
  cancelAnimationFrame(training.frame);
  const { trainer, inputs } = training;
  finishTraining(trainer.result(), inputs, `${t("split")}: ${inputs.train.length}/${inputs.val.length}`);
}

// ---------------------------------------------------------------------------------------------
// Step 5: saved runs.

function evaluationText(run) {
  return run.kind === "single" ? t("singleRun") : run.group_by_shaft ? t("cvShaft") : t("cvRun");
}

function renderRun() {
  const run = data.runs.find((item) => item.id === S.run) ?? data.runs[0];
  S.run = run.id;
  const svg = byId("gnn-run-chart");
  if (run.kind === "single") {
    byId("gnn-run-chart-title").textContent = t("curvesTitle");
    byId("gnn-run-chart-lead").textContent = t("curvesLead");
    const all = [...run.history.loss, ...run.history.val_loss];
    lineChart(svg, {
      series: [{ label: t("lossTrain"), color: "var(--right)", values: run.history.loss, offset: 1 }, { label: t("lossVal"), color: "var(--asym)", values: run.history.val_loss, offset: 1 }],
      xMin: 1, xMax: run.epochs, yMax: Math.max(...all) * 1.05, xLabel: t("epoch"), yLabel: "loss", width: 460, height: 240, marker: run.best_epoch ?? run.epochs,
    });
  } else {
    byId("gnn-run-chart-title").textContent = t("foldsTitle");
    byId("gnn-run-chart-lead").textContent = t("foldsLead");
    const folds = run.fold_epochs.length;
    const x = linearScale([-0.5, folds - 0.5], [46, 448]);
    const yMax = Math.max(...run.fold_epochs) * 1.1;
    const y = linearScale([0, yMax], [196, 14]);
    const bars = run.fold_epochs.map((epochs, k) => `<rect class="gnn-bar" x="${x(k) - 24}" y="${y(epochs)}" width="48" height="${196 - y(epochs)}" data-tip="${esc(t("fold"))} ${k + 1}: ${epochs} ${esc(t("foldTrained"))}"/><rect class="gnn-bar best" x="${x(k) - 24}" y="${y(run.fold_best_epochs[k])}" width="48" height="${196 - y(run.fold_best_epochs[k])}" data-tip="${esc(t("fold"))} ${k + 1}: ${esc(t("foldBest"))} ${run.fold_best_epochs[k]}"/><text x="${x(k)}" y="211" text-anchor="middle">${k + 1}</text>`).join("");
    const ticks = niceTicks(0, yMax, 4).map((tick) => `<g class="axis-tick"><line class="grid-line" x1="46" x2="448" y1="${y(tick)}" y2="${y(tick)}"/><text x="40" y="${y(tick) + 4}" text-anchor="end">${tick}</text></g>`).join("");
    svg.innerHTML = `${ticks}${bars}<text x="448" y="226" text-anchor="end" class="axis-title">${esc(t("fold"))}</text><g transform="translate(52 234)"><rect class="gnn-bar" width="10" height="10" y="-9"/><text x="14" y="0" class="small-label">${esc(t("foldTrained"))}</text><rect class="gnn-bar best" x="130" width="10" height="10" y="-9"/><text x="144" y="0" class="small-label">${esc(t("foldBest"))}</text></g>`;
    bindTooltips(svg);
  }
  byId("gnn-run-source").textContent = `source: ${run.source}`;
  const config = run.model_config;
  const arch = config.architecture === "gat"
    ? `GATv2 · ${config.num_layers} × (${config.hidden_channels}×${config.heads})${config.residual ? " · residual" : ""}`
    : `GCN · ${config.num_layers} × ${config.hidden_channels}`;
  const early = run.early_stopping_patience ? `${run.early_stopping_metric}, patience ${run.early_stopping_patience}` : t("off");
  const metrics = run.kind === "single"
    ? `<dt>${t("epochs")}</dt><dd>${run.epochs}${run.best_epoch ? ` · ${t("bestEpoch")} ${run.best_epoch}` : ""}</dd><dt>val accuracy</dt><dd>${fmt(run.val_accuracy, 3)}</dd><dt>val macro-F1</dt><dd>${fmt(run.macro_f1, 3)}</dd>`
    : `<dt>OOF macro-F1</dt><dd>${fmt(run.macro_f1, 3)}</dd><dt>fold macro-F1</dt><dd>${fmt(run.mean_val_macro_f1, 3)} ± ${fmt(run.std_val_macro_f1, 3)}</dd><dt>fold accuracy</dt><dd>${fmt(run.mean_val_accuracy, 3)} ± ${fmt(run.std_val_accuracy, 3)}</dd>`;
  byId("gnn-run-config").innerHTML = `<dt>${t("run")}</dt><dd><strong>${esc(run.label)}</strong> — ${esc(run.purpose)}</dd><dt>${t("architecture")}</dt><dd>${esc(arch)}</dd>
    <dt>${t("params")}</dt><dd>${run.trainable_parameters}</dd><dt>dropout · DropEdge</dt><dd>${config.dropout} · ${run.drop_edge_p ?? 0}</dd><dt>${t("earlyStopping")}</dt><dd>${esc(early)}</dd>
    <dt>${t("evaluation")}</dt><dd>${esc(evaluationText(run))}</dd>${metrics}<dt>${t("graphFile")}</dt><dd>${esc(run.graph_file)}</dd>`;
  byId("gnn-run-confusion").innerHTML = matrixHtml(run.confusion_matrix, run.kind === "single" ? t("valCmSaved") : t("oofCm"));
  byId("gnn-run-chart").dataset.run = run.id;
}

function renderCompare() {
  const svg = byId("gnn-compare");
  const left = 260;
  const right = 700;
  const rowHeight = 34;
  const x = linearScale([0, 1], [left, right]);
  const rows = data.runs.map((run, k) => {
    const y = 30 + k * rowHeight;
    const found = run.confusion_matrix[0][0];
    const whisker = run.kind === "cv" ? `<line class="gnn-whisker" x1="${x(Math.max(0, run.mean_val_macro_f1 - run.std_val_macro_f1))}" x2="${x(Math.min(1, run.mean_val_macro_f1 + run.std_val_macro_f1))}" y1="${y + 8}" y2="${y + 8}"/><circle class="gnn-mean" cx="${x(run.mean_val_macro_f1)}" cy="${y + 8}" r="3"/>` : "";
    const tip = `${esc(run.label)}<br>${esc(evaluationText(run))}<br>macro-F1 ${fmt(run.macro_f1, 3)} · earliest ${found}/${run.confusion_matrix[0].reduce((a, b) => a + b, 0)}`;
    return `<g class="${run.id === S.run ? "gnn-run-row selected" : "gnn-run-row"}" data-gnn-run="${esc(run.id)}" data-tip="${tip}"><text x="${left - 8}" y="${y + 12}" text-anchor="end" class="small-label">${esc(run.label)}</text><rect class="gnn-bar ${run.kind}" x="${left}" y="${y}" width="${x(run.macro_f1) - left}" height="16"/>${whisker}<text x="${x(Math.max(run.macro_f1, run.kind === "cv" ? Math.min(1, run.mean_val_macro_f1 + run.std_val_macro_f1) : 0)) + 6}" y="${y + 12}" class="small-label">${fmt(run.macro_f1, 2)}</text></g>`;
  }).join("");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((tick) => `<g class="axis-tick"><line class="grid-line ${tick === 0.5 ? "gnn-reference" : ""}" x1="${x(tick)}" x2="${x(tick)}" y1="22" y2="${30 + data.runs.length * rowHeight}"/><text x="${x(tick)}" y="${46 + data.runs.length * rowHeight}" text-anchor="middle">${fmt(tick, 2)}</text></g>`).join("");
  svg.innerHTML = `${ticks}${rows}<text x="${right}" y="14" text-anchor="end" class="axis-title">macro-F1</text>`;
  svg.querySelectorAll("[data-gnn-run]").forEach((row) => row.addEventListener("click", () => {
    S.run = row.dataset.gnnRun;
    byId("gnn-run").value = S.run;
    renderRun();
    renderCompare();
    updateUrl();
  }));
  bindTooltips(svg);
  byId("gnn-compare-table").querySelector("tbody").innerHTML = data.runs.map((run) => `<tr><td>${esc(run.label)}</td><td>${run.trainable_parameters}</td><td>${esc(evaluationText(run))}</td><td>${fmt(run.macro_f1, 3)}</td><td>${run.confusion_matrix[0][0]} / ${run.confusion_matrix[0].reduce((a, b) => a + b, 0)}</td></tr>`).join("");
}

// ---------------------------------------------------------------------------------------------
// Wiring.

function renderGraphSteps() {
  renderGraph();
  renderNodeDetail();
  renderReceptive();
  renderSmoothing();
}

function renderAll() {
  renderGraphSteps();
  renderArchitecture();
  renderTraining(lastResult);
  renderRun();
  renderCompare();
  if (!training && !lastResult) trainStatus(t("ready"));
}

function selectNode(id) {
  if (!derived.index.has(id)) return;
  S.node = id;
  byId("gnn-node").value = id;
  renderGraphSteps();
  updateUrl();
}

function syncOutputs() {
  const pairs = { "gnn-hops": [S.k, (v) => String(v)], "gnn-alpha": [S.alpha, (v) => fmt(v, 1)], "gnn-layers": [S.layers, String], "gnn-heads": [S.heads, String],
    "gnn-dropout": [S.dropout, (v) => fmt(v, 1)], "gnn-dropedge": [S.dropEdge, (v) => fmt(v, 1)], "gnn-epochs": [S.epochs, String], "gnn-patience": [S.patience, (v) => v === 0 ? t("off") : String(v)],
    "gnn-valfrac": [S.valFraction, (v) => fmt(v, 2)] };
  for (const [id, [value, format]] of Object.entries(pairs)) {
    byId(id).value = value;
    byId(`${id}-output`).value = format(value);
  }
}

function syncControls() {
  syncOutputs();
  const checks = { "gnn-peak": "peak", "gnn-weighted": "weighted", "gnn-coactivation": "coact", "gnn-recruitment": "recr", "gnn-concat": "concat", "gnn-residual": "residual", "gnn-dfa": "dfa", "gnn-groupshaft": "groupShaft", "gnn-classweights": "classWeights" };
  for (const [id, key] of Object.entries(checks)) byId(id).checked = S[key];
  byId("gnn-color").value = S.color;
  byId("gnn-hidden").value = String(S.hidden);
  byId("gnn-lr").value = String(S.lr);
  byId("gnn-wd").value = String(S.wd);
  byId("gnn-metric").value = S.metric;
  byId("gnn-seed").value = S.seed;
}

function buildSelects() {
  byId("gnn-node").innerHTML = data.nodes.map((node) => `<option value="${esc(node.id)}">${esc(node.id)}${node.role === "earliest" ? " ★" : ""}</option>`).join("");
  if (!data.nodes.some((node) => node.id === S.node)) S.node = DEFAULTS.node;
  byId("gnn-node").value = S.node;
  const continuous = data.feature_names.filter((name) => !name.startsWith("has_") && !name.startsWith("hemisphere_") && name !== "in_prior");
  if (!data.feature_names.includes(S.feature)) S.feature = DEFAULTS.feature;
  byId("gnn-feature").innerHTML = data.feature_names.map((name) => `<option value="${esc(name)}">${esc(name)}${continuous.includes(name) ? "" : " (0/1)"}</option>`).join("");
  byId("gnn-feature").value = S.feature;
  byId("gnn-run").innerHTML = data.runs.map((run) => `<option value="${esc(run.id)}">${esc(run.label)}</option>`).join("");
  if (!data.runs.some((run) => run.id === S.run)) S.run = DEFAULTS.run;
  byId("gnn-run").value = S.run;
}

function bind() {
  const on = (id, event, handler) => byId(id).addEventListener(event, (e) => { handler(e.target); updateUrl(); });
  on("gnn-node", "change", (el) => selectNode(el.value));
  on("gnn-color", "change", (el) => { S.color = el.value; renderGraph(); });
  on("gnn-feature", "change", (el) => { S.feature = el.value; renderGraphSteps(); });
  on("gnn-hops", "input", (el) => { S.k = Number(el.value); syncOutputs(); renderGraphSteps(); });
  on("gnn-alpha", "input", (el) => { S.alpha = Number(el.value); syncOutputs(); renderGraph(); renderSmoothing(); });
  const structural = (key) => (el) => { S[key] = el.checked; derive(); renderGraphSteps(); };
  on("gnn-peak", "change", structural("peak"));
  on("gnn-weighted", "change", structural("weighted"));
  on("gnn-coactivation", "change", (el) => { S.coact = el.checked; renderGraph(); });
  on("gnn-recruitment", "change", (el) => { S.recr = el.checked; renderGraph(); });
  document.querySelectorAll("[data-gnn-arch]").forEach((button) => button.addEventListener("click", () => { S.arch = button.dataset.gnnArch; renderArchitecture(); updateUrl(); }));
  on("gnn-layers", "input", (el) => { S.layers = Number(el.value); syncOutputs(); renderArchitecture(); });
  on("gnn-hidden", "change", (el) => { S.hidden = Number(el.value); renderArchitecture(); });
  on("gnn-heads", "input", (el) => { S.heads = Number(el.value); syncOutputs(); renderArchitecture(); });
  on("gnn-concat", "change", (el) => { S.concat = el.checked; renderArchitecture(); });
  on("gnn-residual", "change", (el) => { S.residual = el.checked; renderArchitecture(); });
  on("gnn-dfa", "change", (el) => { S.dfa = el.checked; renderArchitecture(); renderNodeDetail(); });
  on("gnn-lr", "change", (el) => { S.lr = Number(el.value); });
  on("gnn-wd", "change", (el) => { S.wd = Number(el.value); });
  on("gnn-dropout", "input", (el) => { S.dropout = Number(el.value); syncOutputs(); });
  on("gnn-dropedge", "input", (el) => { S.dropEdge = Number(el.value); syncOutputs(); });
  on("gnn-epochs", "input", (el) => { S.epochs = Number(el.value); syncOutputs(); });
  on("gnn-patience", "input", (el) => { S.patience = Number(el.value); syncOutputs(); });
  on("gnn-metric", "change", (el) => { S.metric = el.value; });
  on("gnn-valfrac", "input", (el) => { S.valFraction = Number(el.value); syncOutputs(); renderArchitecture(); });
  on("gnn-seed", "change", (el) => { S.seed = Math.max(0, Math.min(9999, Math.round(Number(el.value) || 0))); el.value = S.seed; renderArchitecture(); });
  on("gnn-groupshaft", "change", (el) => { S.groupShaft = el.checked; renderArchitecture(); });
  on("gnn-classweights", "change", (el) => { S.classWeights = el.checked; });
  on("gnn-run", "change", (el) => { S.run = el.value; renderRun(); renderCompare(); });
  byId("gnn-train").addEventListener("click", startTraining);
  byId("gnn-stop").addEventListener("click", stopTraining);
}

function applyLanguage() {
  document.querySelectorAll("[data-gnn-i18n]").forEach((element) => { element.textContent = t(element.dataset.gnnI18n); });
  if (!data) return;
  syncOutputs();
  renderAll();
}

let loading = false;
function load() {
  if (loading) return;
  loading = true;
  trainStatus(t("loading"));
  fetch("data/gnn.json")
    .then((response) => {
      if (!response.ok) throw new Error(`${response.status}: gnn.json`);
      return response.json();
    })
    .then((payload) => {
      data = payload;
      geometry = layout();
      buildSelects();
      syncControls();
      derive();
      renderAll();
      byId("gnn").dataset.ready = "true";
    })
    .catch((error) => { trainStatus(`${t("error")}: ${error.message}`); });
}

export function initGnnLab() {
  syncControls();
  bind();
  document.addEventListener("lab-language", (event) => { language = event.detail; applyLanguage(); });
  applyLanguage();
  const section = byId("gnn");
  if (window.location.hash === "#gnn" || !("IntersectionObserver" in window)) { load(); return; }
  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) { observer.disconnect(); load(); }
  }, { rootMargin: "600px 0px" });
  observer.observe(section);
}
