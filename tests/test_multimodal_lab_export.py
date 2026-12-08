import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = ROOT / "multimodal_result"


def test_offline_export_matches_frozen_sources():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_multimodal_lab.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_manifest_contains_actual_source_hashes():
    manifest = json.loads((DOCS / "data/manifest.json").read_text(encoding="utf-8"))
    assert manifest["dicom_source_published"] is False
    assert manifest["npz_source_published"] is False
    for name, expected in manifest["source_sha256"].items():
        actual = hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()
        assert actual == expected


def test_seeg_export_contains_raw_samples_but_no_wavelet_maps():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_seeg_wavelet_data.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads((DOCS / "data/seeg-wavelet.json").read_text(encoding="utf-8"))
    assert payload["wavelet_precomputed"] is False
    assert payload["format"] == "raw-seeg-samples-for-browser-cwt-v1"
    assert len(payload["channels"]) == 100
    assert payload["window"]["sfreq"] == 256.0
    assert all(channel["values_uv"] for channel in payload["channels"])


def test_recruitment_export_uses_original_matrix_and_channels():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_edf_recruitment.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads((DOCS / "data/edf-recruitment.json").read_text(encoding="utf-8"))
    assert len(payload["channels"]) == 97
    assert len(payload["times_seconds"]) == 756
    assert payload["source_math"] == "extreme_event_agent.edf_workflow._beta_gamma_z_scores"
    assert sum(channel["role"] == "earliest" for channel in payload["channels"]) == 5


def test_public_site_contains_no_raw_medical_recordings():
    forbidden_suffixes = {".edf", ".bdf", ".dcm", ".npz"}
    forbidden = [path for path in DOCS.rglob("*") if path.is_file() and path.suffix.lower() in forbidden_suffixes]
    assert forbidden == []
