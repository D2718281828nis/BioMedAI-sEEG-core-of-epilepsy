#!/usr/bin/env python3
"""Export raw sEEG samples and panel A/D markers; wavelets run in the browser."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/data/seeg-wavelet.json"
MODEL_RESULT = ROOT / "model_result/sEEG-HFOs-8_model_result.json"
EDF_ANALYSIS = ROOT / "seeg_agent_output/sEEG-HFOs-8/none/analysis.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata():
    model = read_json(MODEL_RESULT)
    analysis = read_json(EDF_ANALYSIS)
    process = analysis["brain_process"]
    d_evaluation = model["per_channel_evaluation"]
    names = list(analysis["detection"]["channel_names"])
    required = set(process["earliest_contacts"]) | set(process["prior_matched"]) | set(d_evaluation["onset_seconds"])
    if not required.issubset(names):
        raise ValueError("EDF channel list does not contain every panel A/D channel")
    baseline = float(model["window"]["baseline_seconds"])
    washout = int(model["reservoir_config"]["washout"])
    sfreq = float(model["window"]["sfreq"])
    return model, analysis, names, {
        "start_seconds": -baseline,
        "end_seconds": float(model["window"]["analysis_seconds"]),
        "sfreq": sfreq,
        "washout_end_seconds": -baseline + washout / sfreq,
    }


def export(check_only: bool = False) -> None:
    model, analysis, names, window = metadata()
    process = analysis["brain_process"]
    d_evaluation = model["per_channel_evaluation"]
    if check_only:
        payload = read_json(OUTPUT)
        assert [channel["id"] for channel in payload["channels"]] == names
        assert payload["window"] == window
        assert payload["annotations"] == analysis["annotated_event"]["annotations"]
        for channel in payload["channels"]:
            assert len(channel["values_uv"]) == channel["sample_count"]
        print("sEEG raw-data export validation passed; no wavelet maps are precomputed.")
        return

    for import_root in (ROOT / "src", ROOT):
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))
    from model.plant import _read_edf_window
    edf_path = ROOT / model["input_edf"]
    event = analysis["annotated_event"]
    data, index, sfreq, _, _ = _read_edf_window(
        edf_path,
        event["time_seconds"] + window["start_seconds"],
        event["time_seconds"] + window["end_seconds"],
    )
    if sfreq != window["sfreq"]:
        raise ValueError(f"Sampling frequency changed: {sfreq} != {window['sfreq']}")
    channels = []
    for name in names:
        values = data[index[name]] * 1e6
        channels.append({
            "id": name,
            "sample_count": int(len(values)),
            "values_uv": np.round(values, 3).tolist(),
            "a_earliest": name in process["earliest_contacts"],
            "a_prior": name in process["prior_matched"],
            "a_onset_seconds": process["onset_latency_seconds"].get(name),
            "d_onset_seconds": d_evaluation["onset_seconds"].get(name),
            "d_peak_score": d_evaluation["peak_score"].get(name),
            "d_peak_time_seconds": d_evaluation["peak_time_seconds"].get(name),
        })
    payload = {
        "format": "raw-seeg-samples-for-browser-cwt-v1",
        "wavelet_precomputed": False,
        "window": window,
        "event": event,
        "annotations": event["annotations"],
        "a_earliest_latency_seconds": process["earliest_latency_seconds"],
        "a_order": sorted(process["onset_latency_seconds"], key=process["onset_latency_seconds"].get),
        "d_order": sorted(d_evaluation["onset_seconds"], key=lambda name: (
            d_evaluation["onset_seconds"][name] is None,
            d_evaluation["onset_seconds"][name] if d_evaluation["onset_seconds"][name] is not None else float("inf"),
        )),
        "channels": channels,
        "sources": {
            "edf_analysis": "seeg_agent_output/sEEG-HFOs-8/none/analysis.json",
            "reservoir": "model_result/sEEG-HFOs-8_model_result.json",
        },
        "source_sha256": {
            "edf_analysis": sha256(EDF_ANALYSIS),
            "reservoir": sha256(MODEL_RESULT),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported {len(channels)} raw sEEG channels to {OUTPUT}; CWT is not precomputed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    export(check_only=args.check)


if __name__ == "__main__":
    main()
