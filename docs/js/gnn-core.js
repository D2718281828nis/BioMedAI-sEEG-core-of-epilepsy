// Pure GNN helpers for the laboratory: parameter counts, GCN normalization, message passing,
// receptive fields and a small full-batch GCN trainer with hand-written backpropagation.
// No DOM access, so every function is Node-tested (tests/site/gnn-core.test.mjs).

// ---------------------------------------------------------------------------------------------
// Architecture and parameter counts (same layer shapes as gnn_model/model.py, PyG formulas).

// Layer shapes of SeizureGCN / SeizureGAT for a config {architecture, num_layers, hidden_channels,
// heads, concat_heads, residual}.
export function layerShapes(config, inChannels, outChannels) {
  const layers = Math.max(1, config.num_layers | 0);
  if (config.architecture !== "gat") {
    const sizes = layers === 1 ? [inChannels, outChannels]
      : [inChannels, ...Array(layers - 1).fill(config.hidden_channels), outChannels];
    return sizes.slice(0, -1).map((size, index) => ({ type: "GCNConv", in: size, out: sizes[index + 1], heads: 1, concat: false, width: sizes[index + 1] }));
  }
  const heads = Math.max(1, config.heads | 0);
  const hidden = config.hidden_channels;
  const concat = config.concat_heads !== false;
  if (layers === 1) return [{ type: "GATv2Conv", in: inChannels, out: outChannels, heads, concat: false, width: outChannels }];
  const shapes = [];
  let width = inChannels;
  for (let index = 0; index < layers - 1; index += 1) {
    const next = concat ? hidden * heads : hidden;
    shapes.push({ type: "GATv2Conv", in: width, out: hidden, heads, concat, width: next });
    width = next;
  }
  shapes.push({ type: "GATv2Conv", in: width, out: outChannels, heads: 1, concat: false, width: outChannels });
  return shapes;
}

// Trainable parameters of one layer, as torch_geometric counts them.
//   GCNConv(in, out):           in*out weight + out bias
//   GATv2Conv(in, out, H, edge_dim=1, share_weights=False):
//     lin_l and lin_r:          2 * (in*H*out + H*out)
//     att:                      H*out
//     lin_edge (no bias):       1*H*out
//     bias:                     H*out if concat else out
//     residual (no bias):       in * (H*out if concat else out)
export function layerParameters(layer, residual = false) {
  if (layer.type === "GCNConv") return layer.in * layer.out + layer.out;
  const ho = layer.heads * layer.out;
  const total = layer.concat ? ho : layer.out;
  return 2 * (layer.in * ho + ho) + ho + ho + total + (residual ? layer.in * total : 0);
}

export function parameterTable(config, inChannels, outChannels) {
  const layers = layerShapes(config, inChannels, outChannels).map((layer) => ({
    ...layer, parameters: layerParameters(layer, config.architecture === "gat" && Boolean(config.residual)),
  }));
  return { layers, total: layers.reduce((sum, layer) => sum + layer.parameters, 0) };
}

// ---------------------------------------------------------------------------------------------
// Graph structure.

// Undirected edge list -> directed entries in both directions, |weight| (gnn_model.data does the same).
export function directedEdges(edges, index, { weighted = true, kinds = null, includeNode = () => true } = {}) {
  const sources = [];
  const targets = [];
  const weights = [];
  for (const edge of edges) {
    if (kinds && !kinds.includes(edge.kind)) continue;
    if (!includeNode(edge.source) || !includeNode(edge.target)) continue;
    const i = index.get(edge.source);
    const j = index.get(edge.target);
    const weight = weighted ? Math.abs(edge.weight) : 1;
    sources.push(i, j);
    targets.push(j, i);
    weights.push(weight, weight);
  }
  return { sources, targets, weights };
}

// GCNConv normalization: add self loops (weight 1), deg_i = sum of incoming weights,
// coefficient for j -> i is w_ij / sqrt(deg_i * deg_j). Returns parallel arrays.
export function gcnNormalize(n, { sources, targets, weights }, active = null) {
  const src = [];
  const dst = [];
  const raw = [];
  for (let e = 0; e < sources.length; e += 1) {
    src.push(sources[e]);
    dst.push(targets[e]);
    raw.push(weights[e]);
  }
  for (let i = 0; i < n; i += 1) {
    if (active && !active[i]) continue;
    src.push(i);
    dst.push(i);
    raw.push(1);
  }
  const degree = new Float64Array(n);
  for (let e = 0; e < dst.length; e += 1) degree[dst[e]] += raw[e];
  const coef = raw.map((weight, e) => {
    const product = degree[src[e]] * degree[dst[e]];
    return product > 0 ? weight / Math.sqrt(product) : 0;
  });
  return { n, src, dst, coef, degree };
}

// out = Â · H for a dense row-major H (n x d).
export function propagate(norm, H, d) {
  const out = new Float64Array(norm.n * d);
  for (let e = 0; e < norm.src.length; e += 1) {
    const c = norm.coef[e];
    if (c === 0) continue;
    const s = norm.src[e] * d;
    const t = norm.dst[e] * d;
    for (let k = 0; k < d; k += 1) out[t + k] += c * H[s + k];
  }
  return out;
}

// out = Âᵀ · G (the backward pass of propagate).
export function propagateTranspose(norm, G, d) {
  const out = new Float64Array(norm.n * d);
  for (let e = 0; e < norm.src.length; e += 1) {
    const c = norm.coef[e];
    if (c === 0) continue;
    const s = norm.src[e] * d;
    const t = norm.dst[e] * d;
    for (let k = 0; k < d; k += 1) out[s + k] += c * G[t + k];
  }
  return out;
}

export function adjacency(n, { sources, targets }) {
  const neighbours = Array.from({ length: n }, () => new Set());
  for (let e = 0; e < sources.length; e += 1) neighbours[targets[e]].add(sources[e]);
  return neighbours.map((set) => [...set]);
}

// Hop distance from start (Infinity when unreachable). Layer k of a GNN sees exactly distance <= k.
export function hopDistances(neighbours, start) {
  const distance = new Array(neighbours.length).fill(Infinity);
  if (start < 0) return distance;
  distance[start] = 0;
  const queue = [start];
  for (let head = 0; head < queue.length; head += 1) {
    const node = queue[head];
    for (const next of neighbours[node]) {
      if (distance[next] === Infinity) {
        distance[next] = distance[node] + 1;
        queue.push(next);
      }
    }
  }
  return distance;
}

// Repeated parameter-free propagation h_{k+1} = alpha*h_k + (1-alpha)*Â h_k of one feature column.
// alpha = 0 is plain GCN smoothing; alpha > 0 mimics a residual path. Returns every step.
export function smoothFeature(norm, values, steps, alpha = 0) {
  const history = [Float64Array.from(values)];
  let current = history[0];
  for (let step = 0; step < steps; step += 1) {
    const mixed = propagate(norm, current, 1);
    const next = new Float64Array(current.length);
    for (let i = 0; i < next.length; i += 1) next[i] = alpha * current[i] + (1 - alpha) * mixed[i];
    history.push(next);
    current = next;
  }
  return history;
}

export function spread(values, mask = null) {
  let count = 0;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) if (!mask || mask[i]) { sum += values[i]; count += 1; }
  if (count < 2) return 0;
  const mean = sum / count;
  let squares = 0;
  for (let i = 0; i < values.length; i += 1) if (!mask || mask[i]) squares += (values[i] - mean) ** 2;
  return Math.sqrt(squares / count);
}

// ---------------------------------------------------------------------------------------------
// Randomness and splits.

export function rng(seed) {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle(items, random) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

// Stratified split of labelled node indices: each class contributes round(fraction * size) to val
// (at least one when the class has two or more members).
export function stratifiedSplit(indices, labels, fraction, seed) {
  const random = rng(seed);
  const byClass = new Map();
  for (const index of indices) {
    if (!byClass.has(labels[index])) byClass.set(labels[index], []);
    byClass.get(labels[index]).push(index);
  }
  const train = [];
  const val = [];
  for (const key of [...byClass.keys()].sort()) {
    const members = shuffle(byClass.get(key), random);
    let take = Math.round(members.length * fraction);
    if (members.length >= 2) take = Math.min(members.length - 1, Math.max(1, take));
    else take = 0;
    val.push(...members.slice(0, take));
    train.push(...members.slice(take));
  }
  return { train: train.sort((a, b) => a - b), val: val.sort((a, b) => a - b) };
}

// Whole groups (electrode shafts) go to validation until it holds >= fraction of the nodes,
// so no shaft is split between train and val (the honest variant of gnn_model's --group-by-shaft).
export function groupSplit(indices, groups, fraction, seed) {
  const random = rng(seed);
  const members = new Map();
  for (const index of indices) {
    if (!members.has(groups[index])) members.set(groups[index], []);
    members.get(groups[index]).push(index);
  }
  const order = shuffle([...members.keys()].sort(), random);
  const target = Math.max(1, Math.round(indices.length * fraction));
  const val = [];
  const train = [];
  for (const group of order) {
    (val.length < target ? val : train).push(...members.get(group));
  }
  if (!train.length) train.push(val.pop());
  return { train: train.sort((a, b) => a - b), val: val.sort((a, b) => a - b) };
}

// ---------------------------------------------------------------------------------------------
// Metrics.

export function confusion(labels, predictions, indices, classes) {
  const matrix = Array.from({ length: classes }, () => new Array(classes).fill(0));
  for (const index of indices) matrix[labels[index]][predictions[index]] += 1;
  return matrix;
}

export function macroF1(matrix) {
  const classes = matrix.length;
  let total = 0;
  for (let c = 0; c < classes; c += 1) {
    const tp = matrix[c][c];
    let fp = 0;
    let fn = 0;
    for (let k = 0; k < classes; k += 1) {
      if (k !== c) { fp += matrix[k][c]; fn += matrix[c][k]; }
    }
    total += tp === 0 ? 0 : (2 * tp) / (2 * tp + fp + fn);
  }
  return total / classes;
}

// Inverse-frequency class weights over the train split (gnn_model.train._class_weights).
export function classWeights(labels, train, classes) {
  const counts = new Array(classes).fill(0);
  for (const index of train) counts[labels[index]] += 1;
  const total = counts.reduce((sum, value) => sum + value, 0);
  return counts.map((count) => total / (classes * (count || 1)));
}

// ---------------------------------------------------------------------------------------------
// GCN model: Z = Â·relu(Â·X·W1 + b1)·W2 + b2 (generalized to any depth), dropout between layers,
// Adam with coupled L2 weight decay (torch.optim.Adam(weight_decay=...)), weighted cross-entropy.

export function createGcn(dims, seed) {
  const random = rng(seed);
  const layers = [];
  for (let l = 0; l < dims.length - 1; l += 1) {
    const fanIn = dims[l];
    const fanOut = dims[l + 1];
    const bound = Math.sqrt(6 / (fanIn + fanOut)); // Glorot uniform, as GCNConv initializes
    const W = new Float64Array(fanIn * fanOut).map(() => (random() * 2 - 1) * bound);
    layers.push({ fanIn, fanOut, W, b: new Float64Array(fanOut) });
  }
  return { dims, layers };
}

export function parameterCount(model) {
  return model.layers.reduce((sum, layer) => sum + layer.W.length + layer.b.length, 0);
}

function matmul(H, n, fanIn, W, fanOut) {
  const out = new Float64Array(n * fanOut);
  for (let i = 0; i < n; i += 1) {
    for (let k = 0; k < fanIn; k += 1) {
      const h = H[i * fanIn + k];
      if (h === 0) continue;
      const row = k * fanOut;
      const base = i * fanOut;
      for (let j = 0; j < fanOut; j += 1) out[base + j] += h * W[row + j];
    }
  }
  return out;
}

// Forward pass. Pass {dropout, random} to train; caches are returned for backward().
export function forward(model, norm, X, { dropout = 0, random = null } = {}) {
  const n = norm.n;
  let H = X;
  const cache = [];
  model.layers.forEach((layer, l) => {
    const P = propagate(norm, H, layer.fanIn);           // ÂH
    const Z = matmul(P, n, layer.fanIn, layer.W, layer.fanOut);
    for (let i = 0; i < n; i += 1) for (let j = 0; j < layer.fanOut; j += 1) Z[i * layer.fanOut + j] += layer.b[j];
    const entry = { P, Z };
    if (l < model.layers.length - 1) {
      const A = new Float64Array(Z.length);
      const mask = dropout > 0 && random ? new Float64Array(Z.length) : null;
      for (let k = 0; k < Z.length; k += 1) {
        let value = Z[k] > 0 ? Z[k] : 0;
        if (mask) {
          mask[k] = random() >= dropout ? 1 / (1 - dropout) : 0;
          value *= mask[k];
        }
        A[k] = value;
      }
      entry.mask = mask;
      H = A;
    } else {
      H = Z;
    }
    cache.push(entry);
  });
  return { logits: H, cache };
}

export function predictions(logits, n, classes) {
  const out = new Array(n);
  for (let i = 0; i < n; i += 1) {
    let best = 0;
    for (let c = 1; c < classes; c += 1) if (logits[i * classes + c] > logits[i * classes + best]) best = c;
    out[i] = best;
  }
  return out;
}

// Weighted mean cross-entropy over `indices` (PyTorch: sum w_y * nll / sum w_y) and its gradient.
export function crossEntropy(logits, labels, indices, classes, weights) {
  const grad = new Float64Array(logits.length);
  let loss = 0;
  let norm = 0;
  for (const i of indices) norm += weights[labels[i]];
  for (const i of indices) {
    const base = i * classes;
    let max = -Infinity;
    for (let c = 0; c < classes; c += 1) max = Math.max(max, logits[base + c]);
    let sum = 0;
    for (let c = 0; c < classes; c += 1) sum += Math.exp(logits[base + c] - max);
    const w = weights[labels[i]] / norm;
    loss -= w * (logits[base + labels[i]] - max - Math.log(sum));
    for (let c = 0; c < classes; c += 1) {
      const p = Math.exp(logits[base + c] - max) / sum;
      grad[base + c] = w * (p - (c === labels[i] ? 1 : 0));
    }
  }
  return { loss, grad };
}

export function backward(model, norm, X, cache, gradLogits) {
  const n = norm.n;
  const grads = model.layers.map((layer) => ({ W: new Float64Array(layer.W.length), b: new Float64Array(layer.b.length) }));
  let G = gradLogits; // dL/dZ of the current layer
  for (let l = model.layers.length - 1; l >= 0; l -= 1) {
    const layer = model.layers[l];
    const { P } = cache[l];
    const { W: dW, b: db } = grads[l];
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < layer.fanOut; j += 1) {
        const g = G[i * layer.fanOut + j];
        if (g === 0) continue;
        db[j] += g;
        for (let k = 0; k < layer.fanIn; k += 1) dW[k * layer.fanOut + j] += P[i * layer.fanIn + k] * g;
      }
    }
    if (l === 0) break;
    const dP = new Float64Array(n * layer.fanIn); // dL/d(ÂH) = G Wᵀ
    for (let i = 0; i < n; i += 1) {
      for (let k = 0; k < layer.fanIn; k += 1) {
        let sum = 0;
        for (let j = 0; j < layer.fanOut; j += 1) sum += G[i * layer.fanOut + j] * layer.W[k * layer.fanOut + j];
        dP[i * layer.fanIn + k] = sum;
      }
    }
    const dH = propagateTranspose(norm, dP, layer.fanIn);
    const previous = cache[l - 1];
    for (let k = 0; k < dH.length; k += 1) {
      dH[k] = previous.Z[k] > 0 ? dH[k] * (previous.mask ? previous.mask[k] : 1) : 0;
    }
    G = dH;
  }
  return grads;
}

export function createAdam(model, { lr = 0.01, weightDecay = 5e-4, beta1 = 0.9, beta2 = 0.999, eps = 1e-8 } = {}) {
  const moments = model.layers.map((layer) => ({
    mW: new Float64Array(layer.W.length), vW: new Float64Array(layer.W.length),
    mb: new Float64Array(layer.b.length), vb: new Float64Array(layer.b.length),
  }));
  let step = 0;
  const update = (param, grad, m, v) => {
    const c1 = 1 - beta1 ** step;
    const c2 = 1 - beta2 ** step;
    for (let k = 0; k < param.length; k += 1) {
      const g = grad[k] + weightDecay * param[k];
      m[k] = beta1 * m[k] + (1 - beta1) * g;
      v[k] = beta2 * v[k] + (1 - beta2) * g * g;
      param[k] -= lr * (m[k] / c1) / (Math.sqrt(v[k] / c2) + eps);
    }
  };
  return (grads) => {
    step += 1;
    model.layers.forEach((layer, l) => {
      update(layer.W, grads[l].W, moments[l].mW, moments[l].vW);
      update(layer.b, grads[l].b, moments[l].mb, moments[l].vb);
    });
  };
}

export function cloneModel(model) {
  return { dims: [...model.dims], layers: model.layers.map((layer) => ({ ...layer, W: Float64Array.from(layer.W), b: Float64Array.from(layer.b) })) };
}

// DropEdge (Rong et al. 2020): drop each directed entry independently with probability p,
// keeping at least one entry, exactly like gnn_model.train._drop_edges.
export function dropEdges(directed, p, random) {
  if (p <= 0 || !directed.sources.length) return directed;
  const keep = directed.sources.map(() => random() >= p);
  if (!keep.some(Boolean)) keep[Math.floor(random() * keep.length)] = true;
  const pick = (values) => values.filter((_, e) => keep[e]);
  return { sources: pick(directed.sources), targets: pick(directed.targets), weights: pick(directed.weights) };
}

// A resumable trainer: call step() once per epoch; it records the same history keys
// gnn_model.train does and keeps the best checkpoint when early stopping is on.
export function createTrainer({ X, n, features, labels, classes, directed, train, val, hidden = [16], seed = 7,
  lr = 0.01, weightDecay = 5e-4, dropout = 0.5, dropEdge = 0, patience = null, metric = "val_loss", useClassWeights = true }) {
  const model = createGcn([features, ...hidden, classes], seed);
  const adam = createAdam(model, { lr, weightDecay });
  const random = rng(seed * 7919 + 13);
  const weights = useClassWeights ? classWeights(labels, train, classes) : new Array(classes).fill(1);
  const fullNorm = gcnNormalize(n, directed);
  const higher = metric !== "val_loss";
  const history = { loss: [], val_loss: [], train_accuracy: [], val_accuracy: [], val_macro_f1: [] };
  let best = { value: higher ? -Infinity : Infinity, model: null, epoch: null };
  let waited = 0;
  let stopped = false;

  const evaluate = (current) => {
    const { logits } = forward(current, fullNorm, X);
    const predicted = predictions(logits, n, classes);
    return { logits, predicted };
  };

  const step = () => {
    if (stopped) return false;
    const norm = dropEdge > 0 ? gcnNormalize(n, dropEdges(directed, dropEdge, random)) : fullNorm;
    const { logits, cache } = forward(model, norm, X, { dropout, random });
    const { loss, grad } = crossEntropy(logits, labels, train, classes, weights);
    adam(backward(model, norm, X, cache, grad));

    const { logits: evalLogits, predicted } = evaluate(model);
    const valLoss = val.length ? crossEntropy(evalLogits, labels, val, classes, weights).loss : NaN;
    const accuracy = (indices) => indices.length ? indices.filter((i) => predicted[i] === labels[i]).length / indices.length : NaN;
    const f1 = val.length ? macroF1(confusion(labels, predicted, val, classes)) : NaN;
    history.loss.push(loss);
    history.val_loss.push(valLoss);
    history.train_accuracy.push(accuracy(train));
    history.val_accuracy.push(accuracy(val));
    history.val_macro_f1.push(f1);

    if (patience !== null && patience > 0) {
      const value = { val_loss: valLoss, val_accuracy: accuracy(val), val_macro_f1: f1 }[metric];
      if (higher ? value > best.value : value < best.value) {
        best = { value, model: cloneModel(model), epoch: history.loss.length };
        waited = 0;
      } else {
        waited += 1;
        if (waited >= patience) stopped = true;
      }
    }
    return !stopped;
  };

  const result = () => {
    const final = best.model ?? model;
    const { logits, predicted } = evaluate(final);
    return {
      history, logits, predicted, bestEpoch: best.epoch, stoppedEarly: stopped,
      trainConfusion: confusion(labels, predicted, train, classes),
      valConfusion: confusion(labels, predicted, val, classes),
      parameters: parameterCount(model), weights,
    };
  };

  return { step, result, model, get epoch() { return history.loss.length; }, get stopped() { return stopped; } };
}
