#!/usr/bin/env python3
"""Export the figure-A beta/gamma recruitment matrix for interactive display."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "seeg_agent_output/sEEG-HFOs-8/none/analysis.json"
MODEL_RESULT = ROOT / "model_result/sEEG-HFOs-8_model_result.json"
OUTPUT = ROOT / "docs/data/edf-recruitment.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def payload_metadata():
    analysis = read_json(ANALYSIS)
    model = read_json(MODEL_RESULT)
    process = analysis["brain_process"]
    ordered = sorted(process["onset_latency_seconds"], key=process["onset_latency_seconds"].get)
    return analysis, model, process, ordered


def check() -> None:
    """Validate the committed export; compare with seeg_agent_output/ only where it exists.

    ``seeg_agent_output/`` is git-ignored (regenerated from the EDF), so a clean checkout such as CI
    checks the payload's own consistency: onset order, matrix shape, roles and the band/method record.
    """
    payload = read_json(OUTPUT)
    channels = payload["channels"]
    ids = [channel["id"] for channel in channels]
    assert payload["format"] == "edf-recruitment-z-v1"
    assert payload["source_math"] == "extreme_event_agent.edf_workflow._beta_gamma_z_scores"
    assert payload["window"] == {"baseline_seconds": 30.0, "analysis_seconds": 8.0}
    assert len(channels) == 97 and len(set(ids)) == 97
    assert payload["annotations"] == payload["event"]["annotations"]
    assert ids == sorted(ids, key=lambda name: channels[ids.index(name)]["onset_latency_seconds"]), "channels not in onset order"
    assert {channel["role"] for channel in channels} <= {"earliest", "prior_early", "later_recruited"}
    assert all(len(channel["z"]) == len(payload["times_seconds"]) for channel in channels)
    assert all(channel["hemisphere"] == ("left" if "'" in channel["id"] else "right") for channel in channels)
    if ANALYSIS.exists():
        _, _, process, ordered = payload_metadata()
        assert ids == ordered
        assert payload["earliest_latency_seconds"] == process["earliest_latency_seconds"]
        assert all(channel["onset_latency_seconds"] == process["onset_latency_seconds"][channel["id"]] for channel in channels)
        print("EDF recruitment export validation passed.")
    else:
        print("EDF recruitment export validation passed (seeg_agent_output/ absent: internal consistency checks only).")


def export(check_only: bool = False) -> None:
    if check_only:
        check()
        return
    analysis, model, process, ordered = payload_metadata()

    for import_root in (ROOT / "src", ROOT):
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))
    from extreme_event_agent.edf_workflow import (
        PRIOR_WINDOW_SECONDS,
        RECRUITMENT_THRESHOLD_MAD,
        SIMULTANEITY_WINDOW_SECONDS,
        _beta_gamma_z_scores,
    )
    from extreme_event_agent.models import ClinicalEvent
    from model.plant import _read_edf_window

    baseline_seconds = 30.0
    analysis_seconds = 8.0
    event = analysis["annotated_event"]
    data, index, sfreq, _, _ = _read_edf_window(
        ROOT / model["input_edf"],
        event["time_seconds"] - baseline_seconds - 5.0,
        event["time_seconds"] + analysis_seconds + 0.5,
    )
    selected = data[[index[name] for name in ordered]]
    synthetic_event = ClinicalEvent(baseline_seconds + 5.0)
    times, z = _beta_gamma_z_scores(selected, sfreq, synthetic_event, baseline_seconds, analysis_seconds)
    relative_times = times - synthetic_event.time_seconds
    earliest = set(process["earliest_contacts"])
    prior_early = set(process["likely_initiators"]) - earliest
    channels = []
    for column, name in enumerate(ordered):
        role = "earliest" if name in earliest else "prior_early" if name in prior_early else "later_recruited"
        channels.append({
            "id": name,
            "role": role,
            "hemisphere": "left" if "'" in name else "right",
            "in_prior": name in process["prior_matched"],
            "onset_latency_seconds": process["onset_latency_seconds"][name],
            "peak_z": process["channel_band_scores"][name],
            "z": np.round(z[:, column], 3).tolist(),
        })
    payload = {
        "format": "edf-recruitment-z-v1",
        "source_math": "extreme_event_agent.edf_workflow._beta_gamma_z_scores",
        "frequency_band_hz": [13.0, min(80.0, sfreq / 2 * 0.95)],
        "window_seconds": {"energy": 0.25, "step": 0.05},
        "window": {"baseline_seconds": baseline_seconds, "analysis_seconds": analysis_seconds},
        "event": event,
        "annotations": event["annotations"],
        "times_seconds": np.round(relative_times, 6).tolist(),
        "threshold_mad": RECRUITMENT_THRESHOLD_MAD,
        "simultaneity_window_seconds": SIMULTANEITY_WINDOW_SECONDS,
        "prior_window_seconds": PRIOR_WINDOW_SECONDS,
        "earliest_latency_seconds": process["earliest_latency_seconds"],
        "prior_source": process["prior_source"],
        "channels": channels,
        "source": "seeg_agent_output/sEEG-HFOs-8/none/analysis.json",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported {len(channels)} recruitment channels × {len(relative_times)} windows to {OUTPUT}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    export(check_only=args.check)


if __name__ == "__main__":
    main()
