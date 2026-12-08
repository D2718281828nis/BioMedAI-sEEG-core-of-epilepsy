"""Privacy and consistency checks for the derived MRI volume and electrode exports."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MRI = DOCS / "data/mri"
# Must stay in sync with ALLOWED_KEYS in scripts/export_mri_volume.py.
ALLOWED_VOLUME_KEYS = {"format", "grid", "source_grid", "deface", "volumes", "sha256", "sources", "notes"}
FORBIDDEN_TEXT = ("PatientName", "PatientID", "PatientBirthDate", "StudyDate", "InstitutionName", "AccessionNumber")


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=False)


def test_export_refuses_without_publication_flag():
    result = run(str(ROOT / "scripts/export_mri_volume.py"))
    assert result.returncode == 2, result.stdout + result.stderr
    assert "--confirm-derived-publication" in result.stdout + result.stderr


def test_mri_check_passes_with_or_without_published_volume():
    result = run(str(ROOT / "scripts/export_mri_volume.py"), "--check")
    assert result.returncode == 0, result.stdout + result.stderr


def test_published_volume_has_only_allowed_metadata():
    manifest = json.loads((DOCS / "data/manifest.json").read_text())
    assert manifest["dicom_source_published"] is False
    volume_json = MRI / "volume.json"
    if not volume_json.exists():
        assert not manifest.get("derived_mri_volume_published", False)
        return
    meta = json.loads(volume_json.read_text())
    assert set(meta) <= ALLOWED_VOLUME_KEYS, set(meta) - ALLOWED_VOLUME_KEYS
    text = volume_json.read_text()
    assert not any(tag in text for tag in FORBIDDEN_TEXT)
    assert manifest["derived_mri_volume_published"] is True
    record = manifest["additional_exports"]["mri_volume"]
    assert record["volume_json_sha256"] == hashlib.sha256(volume_json.read_bytes()).hexdigest()
    assert meta["sources"]["dicom_published"] is False
    assert meta["deface"]["keep_margin_mm"] > 0
    assert not list(MRI.glob("*.dcm"))


def test_electrode_export_matches_source():
    result = run(str(ROOT / "scripts/export_electrodes.py"), "--check")
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads((DOCS / "data/electrodes.json").read_text())
    assert data["format"] == "electrode-registration-v1"
    assert len(data["shafts"]) == 12
    for shaft in data["shafts"]:
        assert shaft["hemisphere"] in {"left", "right"}
