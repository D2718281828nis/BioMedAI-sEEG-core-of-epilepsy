#!/usr/bin/env python3
"""Export the GNN graph, node features and saved training runs for the static laboratory.

Reads only artifacts already in the repository:

- ``object_model_result/sEEG-HFOs-8/object_model_graph_dfa.graphml`` (the DFA-augmented
  object-model graph; the plain graph is the same graph without the two DFA columns, which
  ``--check`` verifies rather than assumes);
- ``gnn_model_result/<run>/sEEG-HFOs-8/gnn_*result.json`` for every saved run.

The feature matrix is rebuilt with numpy + networkx only, mirroring
``gnn_model.data._build_graph_arrays`` (z-scored continuous columns over channel nodes,
binary presence flags, hemisphere one-hot, an all-zero row for the synthetic PEAK node),
so the CI can run ``--check`` without torch. ``tests/test_gnn_lab_export.py`` compares it
against ``gnn_model.data`` itself whenever torch is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRAPH_DFA = "object_model_result/sEEG-HFOs-8/object_model_graph_dfa.graphml"
GRAPH_PLAIN = "object_model_result/sEEG-HFOs-8/object_model_graph.graphml"
OUTPUT = ROOT / "docs/data/gnn.json"
MANIFEST = ROOT / "docs/data/manifest.json"

# Same order as gnn_model.data.CONTINUOUS_FEATURES / BINARY_FEATURES / OPTIONAL_*.
CONTINUOUS = ["onset_latency_seconds", "peak_z", "hemisphere_anomaly_mean", "hemisphere_anomaly_max",
              "residual_onset_seconds", "residual_peak_score"]
BINARY = ["in_prior", "has_structural_layer", "has_reservoir_layer"]
DFA_CONTINUOUS = "dfa_alpha"
DFA_BINARY = "has_dfa_layer"
RAW_ATTRIBUTES = CONTINUOUS + [DFA_CONTINUOUS]
SHAFT = re.compile(r"^(?:EEG\s+)?([A-Za-zА-Яа-я]+'?)\d+$")

RUNS = [
    # (directory, short label, what the run demonstrates)
    ("baseline_overfit", "GCN baseline", "unregularized GCN, overfits on purpose"),
    ("regularized", "GCN regularized", "DropEdge + early stopping on val_loss"),
    ("attention", "GATv2 · 1 layer", "single-head attention, early stopping on val_macro_f1"),
    ("attention_deep", "GATv2 · 3 layers", "residual 3-layer attention"),
    ("attention_deep_cv", "GATv2 · 3 layers · 5-fold CV", "stratified 5-fold cross-validation"),
    ("attention_deep_cv_shaft", "GATv2 · 3 layers · CV by shaft", "folds never split an electrode shaft"),
    ("attention_deep_dfa_cv", "GATv2 · 3 layers + DFA · CV", "adds dfa_alpha, stratified 5-fold"),
    ("attention_deep_dfa_cv_shaft", "GATv2 · 3 layers + DFA · CV by shaft", "adds dfa_alpha, shaft-grouped folds"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def shaft_of(name: str) -> str:
    match = SHAFT.match(name)
    return match.group(1) if match else name


def feature_matrix(graph: nx.Graph) -> tuple[list[str], list[str], np.ndarray]:
    """Return (node order, feature names, x) exactly as gnn_model.data builds them."""
    nodes = list(graph.nodes())
    channels = [name for name in nodes if graph.nodes[name].get("kind") == "channel"]
    include_dfa = any(DFA_CONTINUOUS in graph.nodes[name] for name in channels)
    continuous_names = CONTINUOUS + ([DFA_CONTINUOUS] if include_dfa else [])
    binary_names = BINARY + ([DFA_BINARY] if include_dfa else [])
    hemispheres = sorted({graph.nodes[name].get("hemisphere", "unknown") for name in channels}) or ["unknown"]

    continuous, extra = [], []
    for name in channels:
        data = graph.nodes[name]
        continuous.append([float(data.get(key, 0.0)) for key in continuous_names])
        flags = [float(bool(data.get("in_prior", False))), float("hemisphere_anomaly_mean" in data),
                 float("residual_onset_seconds" in data)]
        if include_dfa:
            flags.append(float(DFA_CONTINUOUS in data))
        hemisphere = data.get("hemisphere", "unknown")
        extra.append(flags + [1.0 if hemisphere == category else 0.0 for category in hemispheres])
    matrix = np.array(continuous, dtype=np.float64)
    std = matrix.std(axis=0)
    std[std < 1e-8] = 1.0
    matrix = (matrix - matrix.mean(axis=0)) / std
    channel_x = np.concatenate([matrix, np.array(extra, dtype=np.float64)], axis=1).astype(np.float32)

    names = continuous_names + binary_names + [f"hemisphere_{category}" for category in hemispheres]
    x = np.zeros((len(nodes), len(names)), dtype=np.float32)
    index = {name: i for i, name in enumerate(nodes)}
    for name, row in zip(channels, channel_x):
        x[index[name]] = row
    return nodes, names, x


def round_list(values, digits: int = 6) -> list:
    return [None if value is None else round(float(value), digits) for value in values]


def build_graph_payload() -> dict:
    graph = nx.read_graphml(ROOT / GRAPH_DFA)
    nodes, feature_names, x = feature_matrix(graph)
    payload_nodes = []
    for name, row in zip(nodes, x):
        data = graph.nodes[name]
        item = {"id": name, "kind": data.get("kind"), "x": round_list(row)}
        if data.get("kind") == "channel":
            item.update({
                "role": data.get("role"),
                "hemisphere": data.get("hemisphere", "unknown"),
                "shaft": shaft_of(name),
                "in_prior": bool(data.get("in_prior", False)),
                "raw": {key: round(float(data[key]), 6) for key in RAW_ATTRIBUTES if key in data},
            })
        else:
            item["label"] = data.get("label")
        payload_nodes.append(item)
    edges = [{"source": u, "target": v, "kind": data.get("kind"), "weight": round(float(data.get("weight", 1.0)), 6)}
             for u, v, data in graph.edges(data=True)]
    channels = [item for item in payload_nodes if item["kind"] == "channel"]
    classes = sorted({item["role"] for item in channels})
    return {
        "nodes": payload_nodes,
        "edges": edges,
        "feature_names": feature_names,
        "dfa_features": [DFA_CONTINUOUS, DFA_BINARY],
        "class_names": classes,
        "class_counts": {name: sum(item["role"] == name for item in channels) for name in classes},
    }


def build_run(directory: str, label: str, purpose: str) -> dict:
    folder = ROOT / "gnn_model_result" / directory / "sEEG-HFOs-8"
    files = sorted(folder.glob("gnn*result.json"))
    if len(files) != 1:
        raise SystemExit(f"Expected exactly one result JSON in {folder}, found {len(files)}")
    source = json.loads(files[0].read_text(encoding="utf-8"))
    cv = "n_splits" in source
    run = {
        "id": directory,
        "label": label,
        "purpose": purpose,
        "source": str(files[0].relative_to(ROOT)),
        "graph_file": source["graph_file"],
        "uses_dfa": source["graph_file"].endswith("_dfa.graphml"),
        "kind": "cv" if cv else "single",
        "class_names": source["class_names"],
        "model_config": source["model_config"],
        "trainable_parameters": source["trainable_parameters"],
        "drop_edge_p": source.get("drop_edge_p"),
        "label_smoothing": source.get("label_smoothing"),
        "early_stopping_patience": source.get("early_stopping_patience"),
        "early_stopping_metric": source.get("early_stopping_metric"),
    }
    if cv:
        run.update({
            "n_splits": source["n_splits"],
            "group_by_shaft": bool(source.get("group_by_shaft", False)),
            "fold_epochs": source["fold_epochs"],
            "fold_best_epochs": source["fold_best_epochs"],
            "mean_val_accuracy": source["mean_val_accuracy"],
            "std_val_accuracy": source["std_val_accuracy"],
            "mean_val_macro_f1": source["mean_val_macro_f1"],
            "std_val_macro_f1": source["std_val_macro_f1"],
            "mean_val_loss": source["mean_val_loss"],
            "std_val_loss": source["std_val_loss"],
            "confusion_matrix": source["out_of_fold_confusion_matrix"],
            "macro_f1": source["out_of_fold_report"]["macro avg"]["f1-score"],
        })
    else:
        run.update({
            "num_nodes": source["num_nodes"],
            "train_nodes": source["train_nodes"],
            "val_nodes": source["val_nodes"],
            "epochs": source["epochs"],
            "best_epoch": source.get("best_epoch"),
            "stopped_early": bool(source.get("stopped_early", False)),
            "history": {key: round_list(values) for key, values in source["history"].items()},
            "train_confusion_matrix": source["train_confusion_matrix"],
            "confusion_matrix": source["val_confusion_matrix"],
            "macro_f1": source["val_classification_report"]["macro avg"]["f1-score"],
            "val_accuracy": source["val_classification_report"]["accuracy"],
        })
    return run


def build_payload() -> dict:
    graph_payload = build_graph_payload()
    runs = [build_run(*spec) for spec in RUNS]
    sources = {GRAPH_DFA: sha256(ROOT / GRAPH_DFA), GRAPH_PLAIN: sha256(ROOT / GRAPH_PLAIN)}
    sources.update({run["source"]: sha256(ROOT / run["source"]) for run in runs})
    return {
        "format": "gnn-lab-v1",
        "graph_source": GRAPH_DFA,
        "sources_sha256": sources,
        **graph_payload,
        "runs": runs,
        "note": ("Node-role classification on one 97-channel graph with 5 'earliest' nodes. Roles come from the "
                 "recruitment heuristic, not from surgical outcome; metrics describe agreement with that heuristic."),
    }


def verify_plain_graph(payload: dict) -> None:
    """The plain graph's features must equal the DFA graph's features minus the two DFA columns."""
    nodes, names, x = feature_matrix(nx.read_graphml(ROOT / GRAPH_PLAIN))
    keep = [i for i, name in enumerate(payload["feature_names"]) if name not in payload["dfa_features"]]
    if names != [payload["feature_names"][i] for i in keep]:
        raise SystemExit(f"Plain-graph feature schema {names} differs from the DFA schema minus DFA columns")
    exported = {node["id"]: [node["x"][i] for i in keep] for node in payload["nodes"]}
    for name, row in zip(nodes, x):
        if name not in exported or not np.allclose(row, exported[name], atol=1e-5):
            raise SystemExit(f"Plain-graph features for {name!r} differ from the DFA graph's")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="validate docs/data/gnn.json against its sources")
    args = parser.parse_args()
    payload = build_payload()
    verify_plain_graph(payload)
    if args.check:
        if not OUTPUT.exists() or json.loads(OUTPUT.read_text(encoding="utf-8")) != payload:
            raise SystemExit("docs/data/gnn.json differs from the GNN sources; re-run scripts/export_gnn_lab.py")
        recorded = json.loads(MANIFEST.read_text(encoding="utf-8")).get("additional_exports", {}).get("gnn", {})
        if recorded.get("output_sha256") != sha256(OUTPUT) or recorded.get("sources_sha256") != payload["sources_sha256"]:
            raise SystemExit("manifest.json does not record the current GNN export")
        print("GNN export validation passed.")
        return 0
    write_json(OUTPUT, payload)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest.setdefault("additional_exports", {})["gnn"] = {
        "script": "scripts/export_gnn_lab.py",
        "sources_sha256": payload["sources_sha256"],
        "output_sha256": sha256(OUTPUT),
    }
    write_json(MANIFEST, manifest)
    print(f"Exported {len(payload['nodes'])} nodes, {len(payload['edges'])} edges and {len(payload['runs'])} runs to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
