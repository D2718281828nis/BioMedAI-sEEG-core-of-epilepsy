#!/usr/bin/env python3
"""Export a derived, defaced MRI volume for the browser DICOM viewer.

Only pixel data and geometry leave this script. No DICOM header value
(names, dates, UIDs, institution, device, ...) is written anywhere: the
output is ``docs/data/mri/volume.json`` (shape, spacing, affine, quantization)
plus gzip-compressed little-endian volumes on the native T1 grid (``--factor 1``,
default; an integer factor > 1 block-averages for a lighter page):

* ``t1.u16.bin.gz`` / ``t2.u16.bin.gz``: intensity as ``uint16``. T1 keeps the
  original integer DICOM values (lossless); T2 is resampled onto the T1 grid with
  the real DICOM affines (Gaussian anti-alias pre-filter + trilinear).
* ``anomaly.u8.bin.gz`` / ``heterogeneity.u8.bin.gz``: ``combined_anomaly`` and
  ``combined_heterogeneity`` z-maps from ``structural_anomaly.npz``,
  quantized as ``z = q * scale + offset``.
* ``masks.u8.bin.gz``: a bit field (1 = brain, 2 = CSF, 4 = artifact/implant).

Voxels farther than ``--keep-margin-mm`` from the brain or implant-artifact
mask are set to zero in the intensity volumes ("defacing"), so the face cannot
be rendered from the published volume.

Publishing derived medical images must be confirmed explicitly:
``--confirm-derived-publication``. ``--check`` validates the existing export
without the (git-ignored) DICOM dataset.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DICOM_DIR = ROOT / "dataset/MRI-with-electrodes/DCM"
NPZ = ROOT / "multimodal_result/structural_anomaly.npz"
OUT = ROOT / "docs/data/mri"
MANIFEST = ROOT / "docs/data/manifest.json"
FORMAT = "derived-mri-volume-v2"
FILES = {"t1.u16.bin.gz": 2, "t2.u16.bin.gz": 2, "anomaly.u8.bin.gz": 1, "heterogeneity.u8.bin.gz": 1, "masks.u8.bin.gz": 1}
ALLOWED_KEYS = {"format", "grid", "source_grid", "deface", "volumes", "sha256", "sources", "notes"}
MASK_BITS = {"brain": 1, "csf": 2, "artifact": 4}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def block_reduce(volume: np.ndarray, factor: int, mode: str = "mean") -> np.ndarray:
    """Reduce each ``factor``^3 block (dims are cropped to a multiple of ``factor``)."""
    if factor == 1:
        return volume.astype(np.float32)
    nk, ni, nj = (dim - dim % factor for dim in volume.shape)
    cropped = volume[:nk, :ni, :nj].astype(np.float32)
    blocks = cropped.reshape(nk // factor, factor, ni // factor, factor, nj // factor, factor)
    if mode == "mean":
        return blocks.mean(axis=(1, 3, 5))
    if mode == "max":
        return blocks.max(axis=(1, 3, 5))
    raise ValueError(mode)


def encode_intensity(volume: np.ndarray, region: np.ndarray):
    """uint16 intensity, lossless for integer DICOM values up to 65535; outside ``region`` = 0."""
    values = np.clip(np.round(volume), 0, None)
    lossless = bool(np.allclose(volume, np.round(volume)) and values.max() <= 65535)
    scale = 1.0 if values.max() <= 65535 else 65535.0 / float(values.max())
    encoded = np.round(values * scale).astype("<u2")
    encoded[~region] = 0
    kept = encoded[region]
    window = [int(v) for v in np.percentile(kept, [1, 99.5])]
    return encoded, {"kind": "intensity", "dtype": "uint16", "max_value": int(encoded.max()),
                     "default_window": window, "scale_from_source": scale, "lossless": lossless,
                     "quantization": "source intensity (rounded) x scale_from_source, defaced region = 0"}


def quantize_zmap(volume: np.ndarray):
    offset = float(min(0.0, np.floor(volume.min())))
    top = float(np.ceil(volume.max()))
    scale = (top - offset) / 255.0
    quantized = np.clip(np.round((volume - offset) / scale), 0, 255).astype(np.uint8)
    return quantized, {"kind": "zmap", "scale": scale, "offset": offset,
                       "decode": "z = q * scale + offset", "range": [offset, top]}


def load_geometries(dicom_dir: Path):
    for import_root in (ROOT / "src", ROOT):
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))
    from multimodal_approach.dicom_geometry import list_series, load_series_geometry
    series_map = list_series(dicom_dir)
    t1_number = next(n for n, s in series_map.items() if "t1" in s.description.lower())
    t2_number = next(n for n, s in series_map.items() if "t2" in s.description.lower())
    return load_series_geometry(series_map[t1_number]), load_series_geometry(series_map[t2_number]), series_map


def resample_t2_on_t1(geom_t1, geom_t2) -> np.ndarray:
    """T2 -> T1 grid through both DICOM affines, slab by slab to bound memory.

    T2 is finer in-plane than T1, so it is Gaussian pre-filtered (sigma = half the
    spacing ratio, in T2 voxels) before trilinear sampling to avoid aliasing.
    """
    from scipy import ndimage
    nk, ni, nj = geom_t1.volume.shape
    spacing_t1 = np.array([np.linalg.norm(v) for v in (geom_t1.d_slice, geom_t1.d_row, geom_t1.d_col)])
    spacing_t2 = np.array([np.linalg.norm(v) for v in (geom_t2.d_slice, geom_t2.d_row, geom_t2.d_col)])
    sigma = np.clip((spacing_t1.min() / spacing_t2 - 1.0) / 2.0, 0.0, None)
    source = ndimage.gaussian_filter(geom_t2.volume.astype(np.float32), sigma) if sigma.any() else geom_t2.volume
    out = np.zeros((nk, ni, nj), dtype=np.float32)
    ii, jj = np.meshgrid(np.arange(ni, dtype=np.float64), np.arange(nj, dtype=np.float64), indexing="ij")
    for k0 in range(0, nk, 16):
        ks = np.arange(k0, min(nk, k0 + 16), dtype=np.float64)
        kk = np.broadcast_to(ks[:, None, None], (len(ks), ni, nj))
        xyz = geom_t1.voxel_to_patient(kk, np.broadcast_to(ii, kk.shape), np.broadcast_to(jj, kk.shape))
        voxels = np.moveaxis(geom_t2.patient_to_voxel(xyz), -1, 0)
        out[k0:k0 + len(ks)] = ndimage.map_coordinates(source, voxels, order=1, mode="constant", cval=0.0)
    return out


def header_strings(series_map) -> set[str]:
    """Identifying header values of the source series; the test asserts none leaks."""
    import pydicom
    tags = ("PatientName", "PatientID", "PatientBirthDate", "StudyDate", "SeriesDate", "AcquisitionDate",
            "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID",
            "InstitutionName", "InstitutionAddress", "StationName", "DeviceSerialNumber",
            "ReferringPhysicianName", "OperatorsName", "AccessionNumber", "StudyID")
    values = set()
    for series in series_map.values():
        ds = pydicom.dcmread(series.files[0], stop_before_pixels=True)
        for tag in tags:
            value = str(ds.get(tag, "") or "").strip()
            if len(value) >= 4:
                values.add(value)
    return values


def build(dicom_dir: Path, factor: int, keep_margin_mm: float):
    from scipy import ndimage
    geom_t1, geom_t2, series_map = load_geometries(dicom_dir)
    npz = np.load(NPZ)
    if npz["brain_mask"].shape != geom_t1.volume.shape:
        raise ValueError("structural_anomaly.npz is not on the T1 grid")

    t2_on_t1 = resample_t2_on_t1(geom_t1, geom_t2)
    spacing_full = np.array([np.linalg.norm(v) for v in (geom_t1.d_slice, geom_t1.d_row, geom_t1.d_col)])
    keep_seed = npz["brain_mask"] | npz["artifact_mask"]
    distance = ndimage.distance_transform_edt(~keep_seed, sampling=spacing_full)
    keep_full = distance <= keep_margin_mm

    keep = block_reduce(keep_full, factor, "max") > 0
    t1 = block_reduce(geom_t1.volume, factor)
    t2 = block_reduce(t2_on_t1, factor)
    anomaly = block_reduce(npz["combined_anomaly"], factor)
    heterogeneity = block_reduce(npz["combined_heterogeneity"], factor)
    masks = np.zeros(t1.shape, dtype=np.uint8)
    for name, bit in MASK_BITS.items():
        masks |= np.where(block_reduce(npz[f"{name}_mask"], factor) >= 0.5, bit, 0).astype(np.uint8)

    t1_q, t1_meta = encode_intensity(t1, keep)
    t2_q, t2_meta = encode_intensity(t2, keep)
    anomaly_q, anomaly_meta = quantize_zmap(anomaly)
    heterogeneity_q, heterogeneity_meta = quantize_zmap(heterogeneity)

    # Block-mean centre of indices 0..f-1 is (f-1)/2 on the source grid.
    centre = (factor - 1) / 2.0
    origin = geom_t1.voxel_to_patient(centre, centre, centre)
    arrays = {
        "t1.u16.bin.gz": t1_q, "t2.u16.bin.gz": t2_q, "anomaly.u8.bin.gz": anomaly_q,
        "heterogeneity.u8.bin.gz": heterogeneity_q, "masks.u8.bin.gz": masks,
    }
    # mtime=0 keeps the gzip bytes (and their hashes) deterministic.
    blobs = {name: gzip.compress(np.ascontiguousarray(array).tobytes(order="C"), compresslevel=9, mtime=0)
             for name, array in arrays.items()}
    meta = {
        "format": FORMAT,
        "grid": {
            "shape": [int(v) for v in t1_q.shape],
            "index_order": "(k, i, j) = (slice, row, column), C order, little-endian; files are gzip",
            "downsample_factor": factor,
            "spacing_mm": [float(v * factor) for v in spacing_full],
            "origin_mm": [float(v) for v in origin],
            "d_slice_mm": [float(v * factor) for v in geom_t1.d_slice],
            "d_row_mm": [float(v * factor) for v in geom_t1.d_row],
            "d_col_mm": [float(v * factor) for v in geom_t1.d_col],
            "patient_frame": "DICOM LPS: +x Left, +y Posterior, +z Superior",
        },
        "source_grid": {"shape": [int(v) for v in geom_t1.volume.shape], "series": "T1 MPRAGE (series grid)",
                        "note": "T2 resampled onto this grid with the DICOM affines (trilinear)"},
        "deface": {"method": "intensity set to 0 farther than keep_margin_mm from brain_mask | artifact_mask",
                   "keep_margin_mm": keep_margin_mm},
        "volumes": {
            "t1": {"file": "t1.u16.bin.gz", "encoding": "gzip", **t1_meta},
            "t2": {"file": "t2.u16.bin.gz", "encoding": "gzip", **t2_meta},
            "anomaly": {"file": "anomaly.u8.bin.gz", "encoding": "gzip", "dtype": "uint8", "source": "combined_anomaly", **anomaly_meta},
            "heterogeneity": {"file": "heterogeneity.u8.bin.gz", "encoding": "gzip", "dtype": "uint8", "source": "combined_heterogeneity", **heterogeneity_meta},
            "masks": {"file": "masks.u8.bin.gz", "encoding": "gzip", "dtype": "uint8", "kind": "bitmask", "bits": MASK_BITS},
        },
        "sha256": {name: sha256_bytes(blob) for name, blob in blobs.items()},
        "sources": {"npz": "multimodal_result/structural_anomaly.npz", "npz_sha256": sha256_file(NPZ),
                    "dicom_published": False},
        "notes": "Derived, defaced research/education view on the T1 voxel grid. Not for diagnosis. "
                 "Axis-aligned voxel-grid reslices, not true anatomical planes.",
    }
    return meta, blobs, header_strings(series_map)


def update_manifest(meta: dict) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["dicom_source_published"] = False
    manifest["derived_mri_volume_published"] = True
    manifest["derived_mri_spacing_mm"] = meta["grid"]["spacing_mm"]
    manifest.setdefault("additional_exports", {})["mri_volume"] = {
        "script": "scripts/export_mri_volume.py",
        "files": {f"data/mri/{name}": digest for name, digest in meta["sha256"].items()},
        "volume_json_sha256": sha256_file(OUT / "volume.json"),
        "npz_sha256": meta["sources"]["npz_sha256"],
        "keep_margin_mm": meta["deface"]["keep_margin_mm"],
    }
    write_json(MANIFEST, manifest)


def check(dicom_dir: Path) -> None:
    meta_path = OUT / "volume.json"
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not meta_path.is_file():
        if manifest.get("derived_mri_volume_published"):
            raise FileNotFoundError(f"manifest.json records a published MRI volume but {meta_path} is missing")
        if OUT.is_dir() and any(OUT.iterdir()):
            raise ValueError(f"{OUT} holds files without volume.json")
        print("MRI volume not exported (publication not confirmed); the viewer shows its placeholder.")
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if set(meta) - ALLOWED_KEYS:
        raise ValueError(f"Unexpected keys in volume.json: {sorted(set(meta) - ALLOWED_KEYS)}")
    if meta["format"] != FORMAT:
        raise ValueError("Unexpected volume.json format")
    voxels = int(np.prod(meta["grid"]["shape"]))
    stale = sorted(path.name for path in OUT.iterdir() if path.name != "volume.json" and path.name not in FILES)
    if stale:
        raise ValueError(f"Stale files in {OUT}: {stale}")
    for name, item_size in FILES.items():
        path = OUT / name
        size = len(gzip.decompress(path.read_bytes()))
        if size != voxels * item_size:
            raise ValueError(f"{name}: {size} decompressed bytes, expected {voxels * item_size}")
        if sha256_file(path) != meta["sha256"][name]:
            raise ValueError(f"{name}: hash differs from volume.json")
    if sha256_file(NPZ) != meta["sources"]["npz_sha256"]:
        raise ValueError("structural_anomaly.npz changed since the MRI export; re-export")
    recorded = manifest.get("additional_exports", {}).get("mri_volume", {})
    if manifest.get("dicom_source_published") is not False:
        raise ValueError("manifest must keep dicom_source_published = false")
    if recorded.get("files") != {f"data/mri/{n}": d for n, d in meta["sha256"].items()}:
        raise ValueError("manifest.json does not record the current MRI volume hashes")
    if recorded.get("volume_json_sha256") != sha256_file(meta_path):
        raise ValueError("manifest.json does not record the current volume.json hash")
    if dicom_dir.is_dir():
        fresh, blobs, identifiers = build(dicom_dir, meta["grid"]["downsample_factor"], meta["deface"]["keep_margin_mm"])
        if fresh["sha256"] != meta["sha256"]:
            raise ValueError("Exported MRI volumes differ from a fresh export of the local DICOM series")
        published = meta_path.read_text(encoding="utf-8")
        leaked = [value for value in identifiers if value in published]
        if leaked:
            raise ValueError(f"DICOM header values leaked into volume.json: {len(leaked)}")
        print("MRI volume check: fresh export from local DICOM matches.")
    print("MRI volume export validation passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dicom-dir", type=Path, default=DICOM_DIR)
    parser.add_argument("--factor", type=int, default=1, help="Integer block-mean downsampling of the T1 grid (default 1 = native resolution)")
    parser.add_argument("--keep-margin-mm", type=float, default=6.0, help="Defacing margin around brain/implant masks")
    parser.add_argument("--confirm-derived-publication", action="store_true",
                        help="Confirm that publishing derived, defaced MRI slices is permitted")
    parser.add_argument("--check", action="store_true", help="Validate the existing export (no DICOM needed)")
    args = parser.parse_args()
    if args.check:
        check(args.dicom_dir)
        return 0
    if not args.confirm_derived_publication:
        print("Refusing to write: publishing derived medical images must be confirmed with "
              "--confirm-derived-publication (see docs/README.md).", file=sys.stderr)
        return 2
    if args.factor < 1:
        parser.error("--factor must be >= 1")
    meta, blobs, identifiers = build(args.dicom_dir, args.factor, args.keep_margin_mm)
    OUT.mkdir(parents=True, exist_ok=True)
    for path in OUT.iterdir():
        if path.is_file() and path.name not in blobs and path.name != "volume.json":
            path.unlink()  # outputs of an earlier format
    for name, blob in blobs.items():
        (OUT / name).write_bytes(blob)
    write_json(OUT / "volume.json", meta)
    text = (OUT / "volume.json").read_text(encoding="utf-8")
    leaked = [value for value in identifiers if value in text]
    if leaked:
        raise RuntimeError("DICOM header values found in volume.json; aborting")
    update_manifest(meta)
    print(f"Exported derived MRI volume {meta['grid']['shape']} at {meta['grid']['spacing_mm']} mm to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
