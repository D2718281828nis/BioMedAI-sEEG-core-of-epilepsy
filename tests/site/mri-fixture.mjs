// Synthetic stand-in for docs/data/mri/* (no patient data): an ellipsoid "head" on the
// real T1 grid geometry downsampled 2× (for speed), in the v2 format: uint16 T1/T2 and
// gzip files, as written by scripts/export_mri_volume.py. A few overlay blobs. Used by browser tests
// so the viewer can be exercised before (or without) publishing a derived volume.
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";

const T1 = {
  origin: [-115.53731746, -130.34764868, -66.77105476],
  dk: [0.07124217, 0.22481421, 0.97179377],
  di: [-0.05314768, 0.87463496, -0.1984413],
  dj: [0.89457723, 0.03751119, -0.07425924],
};

export function buildMriFixture(factor = 2) {
  const shape = [192 / factor, 256 / factor, 256 / factor];
  const centre = (factor - 1) / 2;
  const origin = [0, 1, 2].map((axis) => T1.origin[axis] + centre * (T1.dk[axis] + T1.di[axis] + T1.dj[axis]));
  const scaled = (vector) => vector.map((value) => value * factor);
  const size = shape[0] * shape[1] * shape[2];
  const t1 = new Uint16Array(size);
  const t2 = new Uint16Array(size);
  const anomaly = new Uint8Array(size);
  const heterogeneity = new Uint8Array(size);
  const masks = new Uint8Array(size);
  const zero = { anomaly: 4 / (16 / 255), heterogeneity: 0 };
  for (let k = 0; k < shape[0]; k += 1) {
    for (let i = 0; i < shape[1]; i += 1) {
      for (let j = 0; j < shape[2]; j += 1) {
        const index = (k * shape[1] + i) * shape[2] + j;
        const r = ((k - 50) / 42) ** 2 + ((i - 64) / 52) ** 2 + ((j - 64) / 46) ** 2;
        anomaly[index] = Math.round(zero.anomaly);
        if (r < 1) {
          t1[index] = Math.round(4 * (90 + 90 * (1 - r) + ((i * 7 + j * 3 + k) % 11)));
          t2[index] = Math.round(4 * (200 - 120 * (1 - r)));
          masks[index] |= r < 0.8 ? 1 : 0;
          if (r < 0.15) masks[index] |= 2;
        }
        if ((j - 40) ** 2 + (i - 60) ** 2 < 4 && k > 40 && k < 70) masks[index] |= 4;
        const blob = (k - 55) ** 2 + (i - 70) ** 2 + (j - 90) ** 2;
        if (blob < 30) anomaly[index] = Math.round((8 + 4) / (16 / 255));
        if ((k - 45) ** 2 + (i - 50) ** 2 + (j - 40) ** 2 < 20) heterogeneity[index] = Math.round(5 / (8 / 255));
      }
    }
  }
  const gz = (array) => gzipSync(Buffer.from(array.buffer, array.byteOffset, array.byteLength));
  const blobs = {
    "t1.u16.bin.gz": gz(t1), "t2.u16.bin.gz": gz(t2), "anomaly.u8.bin.gz": gz(anomaly),
    "heterogeneity.u8.bin.gz": gz(heterogeneity), "masks.u8.bin.gz": gz(masks),
  };
  const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
  const meta = {
    format: "derived-mri-volume-v2",
    grid: {
      shape, downsample_factor: factor, index_order: "(k, i, j)",
      spacing_mm: [T1.dk, T1.di, T1.dj].map((vector) => Math.hypot(...vector) * factor),
      origin_mm: origin, d_slice_mm: scaled(T1.dk), d_row_mm: scaled(T1.di), d_col_mm: scaled(T1.dj),
      patient_frame: "DICOM LPS",
    },
    source_grid: { shape: [192, 256, 256] },
    deface: { method: "synthetic fixture", keep_margin_mm: 0 },
    volumes: {
      t1: { file: "t1.u16.bin.gz", encoding: "gzip", dtype: "uint16", kind: "intensity", max_value: 800, default_window: [80, 800] },
      t2: { file: "t2.u16.bin.gz", encoding: "gzip", dtype: "uint16", kind: "intensity", max_value: 800, default_window: [80, 880] },
      anomaly: { file: "anomaly.u8.bin.gz", encoding: "gzip", dtype: "uint8", kind: "zmap", scale: 16 / 255, offset: -4 },
      heterogeneity: { file: "heterogeneity.u8.bin.gz", encoding: "gzip", dtype: "uint8", kind: "zmap", scale: 8 / 255, offset: 0 },
      masks: { file: "masks.u8.bin.gz", encoding: "gzip", dtype: "uint8", kind: "bitmask", bits: { brain: 1, csf: 2, artifact: 4 } },
    },
    sha256: Object.fromEntries(Object.entries(blobs).map(([name, bytes]) => [name, sha(bytes)])),
    sources: { npz: "synthetic", npz_sha256: "synthetic", dicom_published: false },
    notes: "Synthetic test fixture, not patient data.",
  };
  return { meta, blobs };
}

// Route data/mri/* to the fixture inside a Playwright page.
export async function routeMriFixture(page, base) {
  const { meta, blobs } = buildMriFixture();
  await page.route(`${base}/data/mri/**`, (route) => {
    const name = new URL(route.request().url()).pathname.split("/").pop();
    if (name === "volume.json") return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(meta) });
    if (blobs[name]) return route.fulfill({ status: 200, contentType: "application/octet-stream", body: Buffer.from(blobs[name]) });
    return route.fulfill({ status: 404, body: "" });
  });
  return meta;
}
