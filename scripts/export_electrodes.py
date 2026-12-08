#!/usr/bin/env python3
"""Export electrode-shaft registration results for the static laboratory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "electrode_registration_result/electrode_registration_result.json"
OUTPUT = ROOT / "docs/data/electrodes.json"
MANIFEST = ROOT / "docs/data/manifest.json"
SOURCE_NAME = "electrode_registration_result/electrode_registration_result.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_payload() -> dict:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    candidates = {item["candidate_id"]: item for item in source["candidates"]}
    per_shaft = {item["shaft_name"]: item for item in source["metrics"]["per_shaft"]}
    shafts = []
    for registration in source["registrations"]:
        name = registration["shaft_name"]
        candidate = candidates.get(registration.get("candidate_id"))
        metric = per_shaft.get(name, {})
        shafts.append({
            "name": name,
            "hemisphere": registration["hemisphere"],
            "matched": bool(registration["matched"]),
            "plausible": bool(metric.get("plausible", False)),
            "length_error_mm": registration.get("length_error_mm"),
            "length_relative_error": registration.get("length_relative_error"),
            "reference_length_mm": registration["reference"]["length_mm"],
            "contact_count": registration["reference"]["contact_count"],
            "candidate_id": registration.get("candidate_id"),
            "candidate": None if candidate is None else {
                "voxel_count": candidate["voxel_count"],
                "length_mm": candidate["length_mm"],
                "centroid_patient_xyz_mm": candidate["centroid_patient_xyz_mm"],
                "endpoint_a_patient_xyz_mm": candidate["endpoint_a_patient_xyz_mm"],
                "endpoint_b_patient_xyz_mm": candidate["endpoint_b_patient_xyz_mm"],
            },
        })
    metrics = {key: value for key, value in source["metrics"].items() if key != "per_shaft"}
    return {
        "format": "electrode-registration-v1",
        "source": SOURCE_NAME,
        "source_sha256": sha256(SOURCE),
        "candidate_count": source["candidate_count"],
        "metrics": metrics,
        "shafts": shafts,
        "note": "Image-derived shaft candidates matched to the montage by length; a heuristic, not surgical ground truth.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = build_payload()
    if args.check:
        actual = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if actual != payload:
            raise SystemExit("docs/data/electrodes.json differs from the registration result; re-export")
        recorded = json.loads(MANIFEST.read_text(encoding="utf-8")).get("additional_exports", {}).get("electrodes", {})
        if recorded.get("source_sha256") != payload["source_sha256"] or recorded.get("output_sha256") != sha256(OUTPUT):
            raise SystemExit("manifest.json does not record the current electrodes export")
        print("Electrode export validation passed.")
        return 0
    write_json(OUTPUT, payload)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest.setdefault("additional_exports", {})["electrodes"] = {
        "script": "scripts/export_electrodes.py",
        "source": SOURCE_NAME,
        "source_sha256": payload["source_sha256"],
        "output_sha256": sha256(OUTPUT),
    }
    write_json(MANIFEST, manifest)
    print(f"Exported {len(payload['shafts'])} shafts to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
