// Pure geometry for the orthogonal MRI viewer. Voxel order is (k, i, j) = (slice, row, column),
// matching multimodal_approach.dicom_geometry and src/dicom_viewer/viewer.py.

export const VIEWS = ["axial", "coronal", "sagittal"];

// Which voxel axis each view slices through and which axes become screen rows/columns.
const LAYOUT = {
  axial: { slice: 0, row: 1, col: 2 },
  coronal: { slice: 1, row: 0, col: 2 },
  sagittal: { slice: 2, row: 0, col: 1 },
};

export function viewLayout(view, flipK = false) {
  const layout = LAYOUT[view];
  if (!layout) throw new RangeError(`Unknown view: ${view}`);
  // Rows that run along k are flipped when k points superior so that superior is drawn on top.
  return { ...layout, flipRows: flipK && layout.row === 0 };
}

export function sliceDims(shape, view) {
  const layout = viewLayout(view);
  return { rows: shape[layout.row], cols: shape[layout.col], slices: shape[layout.slice] };
}

export function voxelIndex(shape, k, i, j) {
  return (k * shape[1] + i) * shape[2] + j;
}

export function extractSlice(volume, shape, view, sliceIndex, flipK = false) {
  const layout = viewLayout(view, flipK);
  const { rows, cols } = sliceDims(shape, view);
  const out = new volume.constructor(rows * cols);
  const kij = [0, 0, 0];
  kij[layout.slice] = sliceIndex;
  for (let row = 0; row < rows; row += 1) {
    kij[layout.row] = layout.flipRows ? rows - 1 - row : row;
    for (let col = 0; col < cols; col += 1) {
      kij[layout.col] = col;
      out[row * cols + col] = volume[voxelIndex(shape, kij[0], kij[1], kij[2])];
    }
  }
  return out;
}

export function viewToVoxel(view, sliceIndex, row, col, shape, flipK = false) {
  const layout = viewLayout(view, flipK);
  const kij = [0, 0, 0];
  kij[layout.slice] = sliceIndex;
  kij[layout.row] = layout.flipRows ? shape[layout.row] - 1 - row : row;
  kij[layout.col] = col;
  return kij;
}

export function voxelToView(view, kij, shape, flipK = false) {
  const layout = viewLayout(view, flipK);
  const row = layout.flipRows ? shape[layout.row] - 1 - kij[layout.row] : kij[layout.row];
  return { slice: kij[layout.slice], row, col: kij[layout.col] };
}

export function makeAffine(grid) {
  return { origin: grid.origin_mm, dk: grid.d_slice_mm, di: grid.d_row_mm, dj: grid.d_col_mm };
}

export function voxelToPatient(affine, [k, i, j]) {
  return [0, 1, 2].map((axis) => affine.origin[axis] + k * affine.dk[axis] + i * affine.di[axis] + j * affine.dj[axis]);
}

function invert3(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(det) < 1e-12) throw new RangeError("Singular affine");
  return [
    [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
    [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
    [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
  ];
}

export function patientToVoxel(affine, xyz) {
  // Columns of the basis are the displacement per +1 k, i, j.
  const basis = [0, 1, 2].map((axis) => [affine.dk[axis], affine.di[axis], affine.dj[axis]]);
  const inverse = invert3(basis);
  const delta = xyz.map((value, axis) => value - affine.origin[axis]);
  return inverse.map((row) => row[0] * delta[0] + row[1] * delta[1] + row[2] * delta[2]);
}

export function spacingOf(affine) {
  return [affine.dk, affine.di, affine.dj].map((vector) => Math.hypot(...vector));
}

export function clampVoxel(kij, shape) {
  return kij.map((value, axis) => Math.min(shape[axis] - 1, Math.max(0, Math.round(value))));
}

// Lookup table from stored intensity (0..maxValue, e.g. 4095 for 12-bit) to display 0..255.
export function windowLevelLut(window, level, invert = false, maxValue = 255) {
  const lut = new Uint8Array(maxValue + 1);
  const width = Math.max(1, window);
  for (let value = 0; value <= maxValue; value += 1) {
    const scaled = Math.round(Math.min(1, Math.max(0, (value - (level - width / 2)) / width)) * 255);
    lut[value] = invert ? 255 - scaled : scaled;
  }
  return lut;
}

export function dequantize(q, meta) {
  return q * meta.scale + meta.offset;
}

// Project a patient-space segment into one view. Returns screen (row, col) end points, the
// parameter interval [s0, s1] of the part lying within ±toleranceMm of the slice plane (or null),
// the smallest distance of the segment from the plane, and the fade alpha used for the rest
// (same rule as scripts/export_multimodal_lab.py: 1 - depth / fadeMm, clipped to 0.2..1).
export function projectSegment(affine, shape, view, sliceIndex, aXyz, bXyz, { flipK = false, toleranceMm = 3, fadeMm = 40 } = {}) {
  const layout = viewLayout(view, flipK);
  const spacing = spacingOf(affine)[layout.slice];
  const a = patientToVoxel(affine, aXyz);
  const b = patientToVoxel(affine, bXyz);
  const depthA = (a[layout.slice] - sliceIndex) * spacing;
  const depthB = (b[layout.slice] - sliceIndex) * spacing;
  const p0 = voxelToView(view, a, shape, flipK);
  const p1 = voxelToView(view, b, shape, flipK);
  let s0 = 0;
  let s1 = 1;
  if (Math.abs(depthB - depthA) < 1e-9) {
    if (Math.abs(depthA) > toleranceMm) { s0 = null; s1 = null; }
  } else {
    const lo = (-toleranceMm - depthA) / (depthB - depthA);
    const hi = (toleranceMm - depthA) / (depthB - depthA);
    s0 = Math.max(0, Math.min(lo, hi));
    s1 = Math.min(1, Math.max(lo, hi));
    if (s0 > s1) { s0 = null; s1 = null; }
  }
  const crosses = depthA * depthB <= 0;
  const minDepthMm = crosses ? 0 : Math.min(Math.abs(depthA), Math.abs(depthB));
  const alpha = Math.min(1, Math.max(0.2, 1 - minDepthMm / fadeMm));
  return {
    p0: { row: p0.row, col: p0.col },
    p1: { row: p1.row, col: p1.col },
    inSlab: s0 === null ? null : [s0, s1],
    minDepthMm,
    alpha,
  };
}

export function pointDepthMm(affine, view, sliceIndex, xyz, flipK = false) {
  const layout = viewLayout(view, flipK);
  const voxel = patientToVoxel(affine, xyz);
  return Math.abs(voxel[layout.slice] - sliceIndex) * spacingOf(affine)[layout.slice];
}
