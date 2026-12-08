export function edgeKey(left, right) {
  return [left, right].sort().join("|");
}

export function pairwiseDistances(nodes) {
  const distances = new Map();
  for (let i = 0; i < nodes.length; i += 1) {
    for (let j = i + 1; j < nodes.length; j += 1) {
      const left = nodes[i];
      const right = nodes[j];
      const distance = Math.hypot(...left.xyz_mm.map((value, axis) => value - right.xyz_mm[axis]));
      distances.set(edgeKey(left.id, right.id), distance);
    }
  }
  return distances;
}

export function countComponents(nodes, edges) {
  const adjacency = new Map(nodes.map((node) => [node.id, []]));
  for (const edge of edges) {
    adjacency.get(edge.source).push(edge.target);
    adjacency.get(edge.target).push(edge.source);
  }
  const visited = new Set();
  let components = 0;
  for (const node of nodes) {
    if (visited.has(node.id)) continue;
    components += 1;
    const queue = [node.id];
    visited.add(node.id);
    while (queue.length) {
      const current = queue.shift();
      for (const neighbor of adjacency.get(current)) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          queue.push(neighbor);
        }
      }
    }
  }
  return components;
}

export function jaccard(edges, referenceEdges) {
  const actual = new Set(edges.map((edge) => edgeKey(edge.source, edge.target)));
  const reference = new Set(referenceEdges.map((edge) => edgeKey(edge.source, edge.target)));
  const intersection = [...actual].filter((key) => reference.has(key)).length;
  const union = new Set([...actual, ...reference]).size;
  return union === 0 ? 1 : intersection / union;
}

export function buildProximityGraph(nodes, thresholdMm, topK) {
  if (!Array.isArray(nodes)) throw new TypeError("nodes must be an array");
  if (!Number.isFinite(thresholdMm) || thresholdMm < 0) throw new RangeError("invalid threshold");
  if (!Number.isInteger(topK) || topK < 1) throw new RangeError("topK must be a positive integer");
  const distances = pairwiseDistances(nodes);
  const selected = new Set();
  for (const node of nodes) {
    const neighbors = nodes
      .filter((candidate) => candidate.id !== node.id)
      .map((candidate) => ({
        id: candidate.id,
        distance: distances.get(edgeKey(node.id, candidate.id)),
      }))
      .filter((candidate) => candidate.distance <= thresholdMm)
      .sort((left, right) => left.distance - right.distance || left.id.localeCompare(right.id));
    for (const neighbor of neighbors.slice(0, Math.min(topK, neighbors.length))) {
      selected.add(edgeKey(node.id, neighbor.id));
    }
  }
  const edges = [...selected].map((key) => {
    const [source, target] = key.split("|");
    const distance_mm = distances.get(key);
    return { source, target, distance_mm, weight: 1 / (1 + distance_mm), kind: "proximity" };
  }).sort((left, right) => edgeKey(left.source, left.target).localeCompare(edgeKey(right.source, right.target)));
  const connected = new Set(edges.flatMap((edge) => [edge.source, edge.target]));
  return {
    edges,
    distances,
    components: countComponents(nodes, edges),
    isolated: nodes.map((node) => node.id).filter((id) => !connected.has(id)),
  };
}

export function neighborsOf(nodes, nodeId, distances) {
  if (!nodes.some((node) => node.id === nodeId)) throw new RangeError(`Unknown node: ${nodeId}`);
  return nodes
    .filter((node) => node.id !== nodeId)
    .map((node) => ({ id: node.id, distance: distances.get(edgeKey(nodeId, node.id)) }))
    .sort((left, right) => left.distance - right.distance || left.id.localeCompare(right.id));
}
