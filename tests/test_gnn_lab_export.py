"""The site's GNN export (scripts/export_gnn_lab.py) must reproduce gnn_model.data exactly."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_gnn_lab", ROOT / "scripts/export_gnn_lab.py")
export_gnn_lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_gnn_lab)


def test_export_is_current_and_recorded_in_manifest():
    payload = export_gnn_lab.build_payload()
    exported = json.loads((ROOT / "docs/data/gnn.json").read_text(encoding="utf-8"))
    assert exported == payload
    manifest = json.loads((ROOT / "docs/data/manifest.json").read_text(encoding="utf-8"))
    assert manifest["additional_exports"]["gnn"]["output_sha256"] == export_gnn_lab.sha256(ROOT / "docs/data/gnn.json")


def test_export_contains_no_raw_signal_or_identifiers():
    exported = json.loads((ROOT / "docs/data/gnn.json").read_text(encoding="utf-8"))
    text = json.dumps(exported, ensure_ascii=False).lower()
    for forbidden in ("patient_name", "patientname", "birth", "meas_date", ".edf\"", "dicom"):
        assert forbidden not in text
    assert {node["kind"] for node in exported["nodes"]} == {"channel", "peak"}


@pytest.mark.parametrize("graph_file", [export_gnn_lab.GRAPH_DFA, export_gnn_lab.GRAPH_PLAIN])
def test_features_match_gnn_model_data(graph_file):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from gnn_model.data import load_graph_dataset

    graph = nx.read_graphml(ROOT / graph_file)
    dataset = load_graph_dataset(graph)
    nodes, names, x = export_gnn_lab.feature_matrix(graph)
    assert nodes == dataset.node_names
    assert names == dataset.feature_names
    np.testing.assert_allclose(x, dataset.data.x.numpy(), atol=1e-6)
