import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createTimeAxis, niceTicks, niceStep } from "../../docs/js/time-axis.js";
import { bandpassZeroPhase, biquadCoefficients } from "../../docs/js/filter-core.js";
import {
  extractSlice, viewToVoxel, voxelToView, makeAffine, voxelToPatient, patientToVoxel, sliceDims,
  windowLevelLut, projectSegment, pointDepthMm, clampVoxel, voxelIndex,
} from "../../docs/js/volume-core.js";
import { buildProximityGraph, thresholdSweep, degrees, componentLabels, countComponents } from "../../docs/js/graph-core.js";
import { coneOfInfluenceSeconds, bandPowerSeries, globalSpectrum, percentileLimits } from "../../docs/js/wavelet-core.js";

const graph = JSON.parse(readFileSync(new URL("../../docs/data/graph.json", import.meta.url), "utf8"));
const close = (actual, expected, tolerance, message) => assert.ok(Math.abs(actual - expected) <= tolerance, `${message}: ${actual} vs ${expected}`);

// ------------------------------------------------------------ time axis

test("time axis maps time to pixels and back", () => {
  const axis = createTimeAxis({ domain: [-60, 20], range: [116, 916] });
  for (const time of [-60, -12.5, 0, 7.25, 20]) close(axis.toT(axis.toX(time)), time, 1e-9, "round trip");
  assert.equal(axis.toX(-60), 116);
  assert.equal(axis.toX(20), 916);
});

test("zoom keeps the anchor at the same pixel", () => {
  const axis = createTimeAxis({ domain: [-60, 20], range: [100, 900] });
  const anchor = -5;
  const zoomed = axis.zoom(4, anchor);
  close(zoomed.toX(anchor), axis.toX(anchor), 1e-9, "anchor pixel");
  close(zoomed.span, 20, 1e-9, "span after 4× zoom");
});

test("pan and zoom clamp to the data limits", () => {
  const axis = createTimeAxis({ domain: [-10, 0], range: [0, 100], limits: [-60, 20] });
  assert.deepEqual(axis.pan(100).domain, [10, 20]);
  assert.deepEqual(axis.pan(-100).domain, [-60, -50]);
  assert.deepEqual(axis.zoom(0.01).domain, [-60, 20]);
  const tiny = axis.withDomain([1, 1.001]);
  close(tiny.span, axis.minSpan, 1e-12, "minimum span enforced");
  assert.deepEqual(axis.reset().domain, [-60, 20]);
});

test("nice ticks use 1/2/5 steps", () => {
  assert.equal(niceStep(80, 8), 10);
  assert.equal(niceStep(7, 8), 1);
  assert.equal(niceStep(0.9, 8), 0.2);
  assert.deepEqual(niceTicks(-60, 20, 8), [-60, -50, -40, -30, -20, -10, 0, 10, 20]);
  assert.deepEqual(niceTicks(-2.3, 2.3, 5), [-2, -1, 0, 1, 2]);
});

// ------------------------------------------------------------ filter

function sineGain(frequency, sfreq, low, high) {
  const length = 4096;
  const input = Float64Array.from({ length }, (_, index) => Math.sin(2 * Math.PI * frequency * index / sfreq));
  const output = bandpassZeroPhase(input, sfreq, low, high);
  let inEnergy = 0;
  let outEnergy = 0;
  for (let index = 1024; index < length - 1024; index += 1) {
    inEnergy += input[index] ** 2;
    outEnergy += output[index] ** 2;
  }
  return Math.sqrt(outEnergy / inEnergy);
}

test("band-pass passes the centre of the band with gain close to 1", () => {
  close(sineGain(16, 256, 4, 64), 1, 0.06, "gain at 16 Hz for 4–64 Hz");
});

test("band-pass attenuates frequencies outside the band", () => {
  assert.ok(sineGain(1, 256, 8, 30) < 0.05, "1 Hz is attenuated");
  assert.ok(sineGain(100, 256, 8, 30) < 0.05, "100 Hz is attenuated");
});

test("filter validates its band", () => {
  assert.throws(() => bandpassZeroPhase([0, 1, 2], 256, 30, 10), RangeError);
  assert.throws(() => biquadCoefficients("lowpass", 200, 256), RangeError);
});

// ------------------------------------------------------------ volume geometry

const shape = [4, 5, 6];
const grid = {
  origin_mm: [-100, -120, -60],
  d_slice_mm: [0.1, 0.2, 2.0],
  d_row_mm: [-0.1, 1.8, -0.4],
  d_col_mm: [1.8, 0.05, -0.15],
};
const affine = makeAffine(grid);
const volume = Uint8Array.from({ length: shape[0] * shape[1] * shape[2] }, (_, index) => index % 251);

test("voxel ↔ patient round trip through the affine", () => {
  for (const kij of [[0, 0, 0], [3, 4, 5], [1.5, 2.25, 0.75]]) {
    const back = patientToVoxel(affine, voxelToPatient(affine, kij));
    kij.forEach((value, axis) => close(back[axis], value, 1e-9, `axis ${axis}`));
  }
});

test("slice dimensions per view follow the (k, i, j) layout", () => {
  assert.deepEqual(sliceDims(shape, "axial"), { rows: 5, cols: 6, slices: 4 });
  assert.deepEqual(sliceDims(shape, "coronal"), { rows: 4, cols: 6, slices: 5 });
  assert.deepEqual(sliceDims(shape, "sagittal"), { rows: 4, cols: 5, slices: 6 });
});

test("extracted slices match direct voxel indexing, with and without the k flip", () => {
  for (const flipK of [false, true]) {
    for (const view of ["axial", "coronal", "sagittal"]) {
      const dims = sliceDims(shape, view);
      const slice = extractSlice(volume, shape, view, 1, flipK);
      assert.equal(slice.length, dims.rows * dims.cols);
      for (let row = 0; row < dims.rows; row += 1) {
        for (let col = 0; col < dims.cols; col += 1) {
          const kij = viewToVoxel(view, 1, row, col, shape, flipK);
          assert.equal(slice[row * dims.cols + col], volume[voxelIndex(shape, ...kij)]);
          const back = voxelToView(view, kij, shape, flipK);
          assert.deepEqual([back.slice, back.row, back.col], [1, row, col]);
        }
      }
    }
  }
});

test("flipping k puts the highest slice on the top row of coronal and sagittal views", () => {
  assert.equal(viewToVoxel("coronal", 0, 0, 0, shape, true)[0], shape[0] - 1);
  assert.equal(viewToVoxel("axial", 2, 0, 0, shape, true)[1], 0);
});

test("window/level LUT and clamping", () => {
  const lut = windowLevelLut(100, 100);
  assert.equal(lut[50], 0);
  assert.equal(lut[150], 255);
  assert.equal(lut[100], 128);
  assert.equal(windowLevelLut(100, 100, true)[50], 255);
  assert.deepEqual(clampVoxel([-2, 2.6, 99], shape), [0, 3, 5]);
});

test("segment projection clips to the ±3 mm slab and fades with depth", () => {
  const a = voxelToPatient(affine, [0, 1, 1]);
  const b = voxelToPatient(affine, [3, 4, 5]);
  const crossing = projectSegment(affine, shape, "axial", 1, a, b, { toleranceMm: 1 });
  assert.ok(crossing.inSlab, "segment crossing the slice has an in-slab part");
  assert.ok(crossing.inSlab[0] > 0 && crossing.inSlab[1] < 1);
  assert.equal(crossing.minDepthMm, 0);
  assert.equal(crossing.alpha, 1);
  const far = projectSegment(affine, shape, "axial", 3, voxelToPatient(affine, [0, 0, 0]), voxelToPatient(affine, [0, 4, 5]));
  assert.equal(far.inSlab, null, "segment parallel to and 6 mm off the slice is outside the slab");
  close(far.minDepthMm, 3 * Math.hypot(...grid.d_slice_mm), 1e-9, "depth");
  assert.ok(far.alpha < 1 && far.alpha >= 0.2);
  close(pointDepthMm(affine, "axial", 2, voxelToPatient(affine, [0, 1, 1])), 2 * Math.hypot(...grid.d_slice_mm), 1e-9, "point depth");
});

// ------------------------------------------------------------ graph additions

test("threshold sweep agrees with buildProximityGraph", () => {
  const thresholds = [0, 10, 25, 40, 55, 80];
  const sweep = thresholdSweep(graph.nodes, 3, thresholds);
  sweep.forEach((point, index) => {
    const result = buildProximityGraph(graph.nodes, thresholds[index], 3);
    assert.equal(point.edges, result.edges.length);
    assert.equal(point.components, result.components);
    assert.equal(point.isolated, result.isolated.length);
  });
  assert.equal(sweep[0].edges, 0);
  assert.equal(sweep[3].edges, 9);
});

test("degrees sum to twice the edge count and component labels match countComponents", () => {
  const result = buildProximityGraph(graph.nodes, 40, 3);
  const degreeMap = degrees(graph.nodes, result.edges);
  assert.equal([...degreeMap.values()].reduce((a, b) => a + b, 0), 2 * result.edges.length);
  const labels = componentLabels(graph.nodes, result.edges);
  assert.equal(new Set(labels.values()).size, countComponents(graph.nodes, result.edges));
  for (const edge of result.edges) assert.equal(labels.get(edge.source), labels.get(edge.target));
});

// ------------------------------------------------------------ wavelet additions

test("cone of influence shrinks with frequency", () => {
  close(coneOfInfluenceSeconds(10), Math.SQRT2 / 10, 1e-12, "Morlet COI at 10 Hz");
  assert.ok(coneOfInfluenceSeconds(2) > coneOfInfluenceSeconds(50));
  assert.throws(() => coneOfInfluenceSeconds(10, "unknown"), RangeError);
});

test("band power and global spectrum average CWT rows correctly", () => {
  const frequencies = [2, 6, 10, 20, 50];
  const width = 4;
  const power = new Float32Array(frequencies.length * width).fill(0); // log10 amplitude 0 → amplitude 1 → 0 dB
  power.fill(1, 3 * width, 4 * width); // beta row amplitude 10 → 20 dB
  const bands = bandPowerSeries(power, width, frequencies);
  const beta = bands.find((band) => band.id === "beta");
  close(beta.values[0], 20, 1e-4, "beta band dB");
  close(bands.find((band) => band.id === "theta").values[2], 0, 1e-4, "theta band dB");
  assert.equal(bands.find((band) => band.id === "hfo").values, null);
  const spectrum = globalSpectrum(power, width, frequencies.length, 0, width - 1);
  close(spectrum[3], 20, 1e-4, "spectrum beta row");
  close(spectrum[0], 0, 1e-4, "spectrum delta row");
  const limits = percentileLimits(Float32Array.from({ length: 101 }, (_, index) => index), 2, 98);
  assert.deepEqual([limits.low, limits.high], [2, 98]);
});
