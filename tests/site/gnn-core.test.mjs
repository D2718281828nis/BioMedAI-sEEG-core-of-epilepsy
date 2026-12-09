import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  parameterTable, directedEdges, gcnNormalize, propagate, propagateTranspose, adjacency, hopDistances,
  smoothFeature, spread, stratifiedSplit, groupSplit, confusion, macroF1, classWeights,
  createGcn, forward, crossEntropy, backward, createTrainer, dropEdges, rng,
} from "../../docs/js/gnn-core.js";

const lab = JSON.parse(readFileSync(new URL("../../docs/data/gnn.json", import.meta.url), "utf8"));
const dfaColumns = lab.feature_names.filter((name) => lab.dfa_features.includes(name)).length;

test("parameter counts reproduce every saved PyTorch run", () => {
  assert.equal(lab.runs.length, 8);
  for (const run of lab.runs) {
    const inChannels = lab.feature_names.length - (run.uses_dfa ? 0 : dfaColumns);
    const { total } = parameterTable(run.model_config, inChannels, run.class_names.length);
    assert.equal(total, run.trainable_parameters, `${run.id}: ${total} != ${run.trainable_parameters}`);
  }
});

// Fixture produced by instantiating gnn_model.model.SeizureGCN/SeizureGAT under torch_geometric
// for every combination below and recording model.num_parameters():
//   for arch, layers, hidden, heads, concat, residual, in_ch in product(...):
//       model = (SeizureGAT if arch == "gat" else SeizureGCN)(in_ch, 2, GNNConfig(...))
test("parameter counts match torch_geometric over a 312-configuration grid", () => {
  const grid = JSON.parse(readFileSync(new URL("./fixtures/gnn-parameter-grid.json", import.meta.url), "utf8"));
  assert.equal(grid.rows.length, 312);
  for (const row of grid.rows) {
    const { total } = parameterTable(row, row.in_channels, 2);
    assert.equal(total, row.parameters, JSON.stringify(row));
  }
});

test("GAT layer widths follow concat/average rules", () => {
  const config = { architecture: "gat", num_layers: 3, hidden_channels: 8, heads: 2, concat_heads: true, residual: true };
  const { layers } = parameterTable(config, 11, 2);
  assert.deepEqual(layers.map((layer) => [layer.in, layer.width, layer.parameters]), [[11, 16, 608], [16, 16, 848], [16, 2, 106]]);
  const averaged = parameterTable({ ...config, concat_heads: false }, 11, 2).layers;
  assert.deepEqual(averaged.map((layer) => layer.width), [8, 8, 2]);
});

const index = new Map(lab.nodes.map((node, i) => [node.id, i]));
const n = lab.nodes.length;

test("graph export has the expected structure", () => {
  assert.equal(n, 98);
  assert.equal(lab.edges.length, 370);
  assert.deepEqual(lab.class_counts, { earliest: 5, later_recruited: 92 });
  const peak = lab.nodes.find((node) => node.kind === "peak");
  assert.ok(peak.x.every((value) => value === 0), "PEAK has a neutral zero feature row");
});

test("GCN normalization is symmetric D^-1/2 (A+I) D^-1/2 with weighted degrees", () => {
  const edges = [{ source: "a", target: "b", weight: -2 }, { source: "b", target: "c", weight: 1 }];
  const ids = new Map([["a", 0], ["b", 1], ["c", 2]]);
  const norm = gcnNormalize(3, directedEdges(edges, ids));
  assert.deepEqual([...norm.degree], [3, 4, 2]);
  const coefficient = (s, t) => norm.coef[norm.src.findIndex((value, e) => value === s && norm.dst[e] === t)];
  assert.ok(Math.abs(coefficient(0, 1) - 2 / Math.sqrt(12)) < 1e-12);
  assert.ok(Math.abs(coefficient(1, 1) - 1 / 4) < 1e-12);
  const H = Float64Array.from([1, 2, 3]);
  const G = Float64Array.from([0.5, -1, 2]);
  const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  assert.ok(Math.abs(dot(propagate(norm, H, 1), G) - dot(H, propagateTranspose(norm, G, 1))) < 1e-12, "transpose is the adjoint");
});

test("the PEAK hub makes every channel reachable within two hops", () => {
  const all = adjacency(n, directedEdges(lab.edges, index));
  const start = index.get("EEG R1");
  const withPeak = hopDistances(all, start);
  assert.ok(Math.max(...withPeak) <= 2);
  const noPeak = adjacency(n, directedEdges(lab.edges, index, { includeNode: (id) => id !== "PEAK" }));
  const without = hopDistances(noPeak, start).filter((d, i) => lab.nodes[i].kind === "channel");
  assert.ok(without.filter(Number.isFinite).length < 97 || Math.max(...without) > 2, "without PEAK the graph is sparser");
});

test("repeated propagation shrinks feature spread; a residual mix slows it", () => {
  const norm = gcnNormalize(n, directedEdges(lab.edges, index));
  const column = lab.feature_names.indexOf("onset_latency_seconds");
  const values = lab.nodes.map((node) => node.x[column]);
  const mask = lab.nodes.map((node) => node.kind === "channel");
  const plain = smoothFeature(norm, values, 6, 0).map((step) => spread(step, mask));
  const residual = smoothFeature(norm, values, 6, 0.5).map((step) => spread(step, mask));
  assert.ok(plain[6] < plain[0] * 0.5, `plain smoothing ${plain[0]} -> ${plain[6]}`);
  assert.ok(residual[6] > plain[6], "residual keeps more spread");
});

test("splits are deterministic, disjoint and honour groups", () => {
  const channels = lab.nodes.map((node, i) => [node, i]).filter(([node]) => node.kind === "channel").map(([, i]) => i);
  const classes = lab.class_names;
  const labels = lab.nodes.map((node) => Math.max(0, classes.indexOf(node.role)));
  const a = stratifiedSplit(channels, labels, 0.3, 7);
  assert.deepEqual(a, stratifiedSplit(channels, labels, 0.3, 7));
  assert.equal(a.train.length + a.val.length, 97);
  assert.equal(new Set([...a.train, ...a.val]).size, 97);
  assert.ok(a.val.some((i) => labels[i] === 0) && a.train.some((i) => labels[i] === 0), "both sides get an earliest node");
  const groups = lab.nodes.map((node) => node.shaft);
  const g = groupSplit(channels, groups, 0.3, 7);
  const valShafts = new Set(g.val.map((i) => groups[i]));
  assert.ok(g.train.every((i) => !valShafts.has(groups[i])), "no shaft is split");
});

test("metrics match hand-computed values", () => {
  const labels = [0, 0, 1, 1, 1];
  const predicted = [0, 1, 1, 1, 0];
  const matrix = confusion(labels, predicted, [0, 1, 2, 3, 4], 2);
  assert.deepEqual(matrix, [[1, 1], [1, 2]]);
  assert.ok(Math.abs(macroF1(matrix) - (0.5 + 2 / 3) / 2) < 1e-12);
  assert.deepEqual(classWeights([0, 1, 1, 1], [0, 1, 2, 3], 2), [2, 4 / 6]);
});

test("backpropagation matches finite differences", () => {
  const ids = new Map([...Array(5).keys()].map((i) => [String(i), i]));
  const edges = [[0, 1, 0.5], [1, 2, 1], [2, 3, -0.7], [3, 4, 0.2], [0, 4, 1.5]].map(([s, t, w]) => ({ source: String(s), target: String(t), weight: w }));
  const norm = gcnNormalize(5, directedEdges(edges, ids));
  const random = rng(3);
  const X = Float64Array.from({ length: 15 }, () => random() * 2 - 1);
  const labels = [0, 1, 1, 0, 1];
  const train = [0, 1, 2, 4];
  const weights = [1.5, 0.75];
  const model = createGcn([3, 4, 2], 11);
  const lossOf = () => crossEntropy(forward(model, norm, X).logits, labels, train, 2, weights).loss;
  const { logits, cache } = forward(model, norm, X);
  const grads = backward(model, norm, X, cache, crossEntropy(logits, labels, train, 2, weights).grad);
  for (let l = 0; l < model.layers.length; l += 1) {
    for (const key of ["W", "b"]) {
      const param = model.layers[l][key];
      for (let k = 0; k < param.length; k += 1) {
        const saved = param[k];
        param[k] = saved + 1e-6; const up = lossOf();
        param[k] = saved - 1e-6; const down = lossOf();
        param[k] = saved;
        const numeric = (up - down) / 2e-6;
        assert.ok(Math.abs(numeric - grads[l][key][k]) < 1e-6, `layer ${l} ${key}[${k}]: ${numeric} vs ${grads[l][key][k]}`);
      }
    }
  }
});

test("DropEdge keeps at least one entry and the trainer learns the real graph", () => {
  const directed = directedEdges(lab.edges, index);
  assert.ok(dropEdges(directed, 0.999999, rng(1)).sources.length >= 1);
  const labels = lab.nodes.map((node) => Math.max(0, lab.class_names.indexOf(node.role)));
  const channels = lab.nodes.map((node, i) => [node, i]).filter(([node]) => node.kind === "channel").map(([, i]) => i);
  const { train, val } = stratifiedSplit(channels, labels, 0.3, 7);
  const X = Float64Array.from(lab.nodes.flatMap((node) => node.x));
  const trainer = createTrainer({ X, n, features: lab.feature_names.length, labels, classes: 2, directed, train, val, hidden: [16], dropout: 0, seed: 7 });
  for (let epoch = 0; epoch < 150; epoch += 1) trainer.step();
  const result = trainer.result();
  assert.equal(result.history.loss.length, 150);
  assert.ok(result.history.loss.at(-1) < result.history.loss[0] * 0.6, `loss ${result.history.loss[0]} -> ${result.history.loss.at(-1)}`);
  assert.equal(result.parameters, 13 * 16 + 16 + 16 * 2 + 2);

  const early = createTrainer({ X, n, features: lab.feature_names.length, labels, classes: 2, directed, train, val, patience: 5, metric: "val_macro_f1", seed: 7 });
  let epochs = 0;
  while (early.step() && epochs < 500) epochs += 1;
  assert.ok(early.stopped && early.result().bestEpoch >= 1, "early stopping triggers and keeps a checkpoint");
});
