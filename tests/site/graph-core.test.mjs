import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  buildProximityGraph,
  countComponents,
  edgeKey,
  jaccard,
  neighborsOf,
  pairwiseDistances,
} from "../../docs/js/graph-core.js";

const graph = JSON.parse(readFileSync(new URL("../../docs/data/graph.json", import.meta.url), "utf8"));
const clusters = JSON.parse(readFileSync(new URL("../../docs/data/clusters.json", import.meta.url), "utf8"));
const summary = JSON.parse(readFileSync(new URL("../../docs/data/summary.json", import.meta.url), "utf8"));
const candidates = JSON.parse(readFileSync(new URL("../../docs/data/candidates.json", import.meta.url), "utf8"));

test("frozen graph has the documented size and components", () => {
  assert.equal(graph.nodes.length, 10);
  assert.equal(graph.edges.length, 9);
  assert.equal(countComponents(graph.nodes, graph.edges), 4);
});

test("default reconstruction reproduces every GraphML edge", () => {
  const result = buildProximityGraph(graph.nodes, 40, 3);
  assert.equal(result.edges.length, 9);
  assert.equal(result.components, 4);
  assert.equal(jaccard(result.edges, graph.edges), 1);
  assert.deepEqual(
    new Set(result.edges.map((edge) => edgeKey(edge.source, edge.target))),
    new Set(graph.edges.map((edge) => edgeKey(edge.source, edge.target))),
  );
});

test("source distances and weights are reconstructed from patient xyz", () => {
  const distances = pairwiseDistances(graph.nodes);
  assert.ok(Math.abs(distances.get(edgeKey("asym_0", "asym_3")) - 22.55487692594814) < 1e-9);
  for (const edge of graph.edges) {
    const distance = distances.get(edgeKey(edge.source, edge.target));
    assert.ok(Math.abs(distance - edge.distance_mm) < 1e-9);
    assert.ok(Math.abs(edge.weight - 1 / (1 + distance)) < 1e-12);
  }
});

test("nearest-neighbour ordering is deterministic", () => {
  const distances = pairwiseDistances(graph.nodes);
  const nearest = neighborsOf(graph.nodes, "het_2", distances);
  assert.equal(nearest[0].id, "het_3");
  assert.ok(Math.abs(nearest[0].distance - 3.610533161035333) < 1e-9);
});

test("threshold and top-k edge cases do not divide by zero", () => {
  const empty = buildProximityGraph(graph.nodes, 0, 1);
  assert.equal(empty.edges.length, 0);
  assert.equal(empty.components, 10);
  assert.equal(empty.isolated.length, 10);
  assert.equal(jaccard(empty.edges, []), 1);
  const broad = buildProximityGraph(graph.nodes, 80, 5);
  assert.ok(broad.edges.length > 9);
  for (const edge of broad.edges) assert.ok(edge.weight > 0 && edge.weight <= 1);
});

test("empty graph and invalid inputs are handled explicitly", () => {
  const empty = buildProximityGraph([], 40, 3);
  assert.equal(empty.edges.length, 0);
  assert.equal(empty.components, 0);
  assert.equal(jaccard([], []), 1);
  assert.throws(() => buildProximityGraph(graph.nodes, -1, 3), RangeError);
  assert.throws(() => buildProximityGraph(graph.nodes, 40, 0), RangeError);
});

test("lateralization is computed from frozen hemisphere means", () => {
  const right = summary.hemisphere.right_hemisphere.mean_abs_anomaly;
  const left = summary.hemisphere.left_hemisphere.mean_abs_anomaly;
  const li = (right - left) / (right + left);
  assert.ok(Math.abs(li - -0.10973810853039255) < 1e-12);
});

test("implant and asym_0 values match the frozen report", () => {
  assert.equal(summary.implant.implant_proximity_correlation, 0.017846906658754706);
  const asym0 = clusters.clusters.find((cluster) => cluster.id === "asym_0");
  assert.equal(asym0.voxel_count, 2037);
  assert.equal(asym0.hemisphere, "left");
  assert.equal(asym0.views.axial.on_slice_tolerance_mm, 3);
  assert.equal(asym0.views.axial.depth_nodes.length, 10);
});

test("both montages report zero annotated overlaps", () => {
  assert.equal(candidates.length, 2);
  for (const montage of candidates) {
    assert.equal(montage.annotated_event_check.overlapping_blind_candidates, 0);
    assert.equal(montage.annotated_event_check.temporal_pick_overlaps_annotation, false);
    assert.equal(montage.annotated_event_check.structural_pick_overlaps_annotation, false);
  }
});
