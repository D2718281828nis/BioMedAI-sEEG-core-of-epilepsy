#!/usr/bin/env python3
"""Export frozen multimodal results for the static sEEG + MRI laboratory."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "multimodal_result"
DOCS = ROOT / "docs"
DATA = DOCS / "data"
ASSETS = DOCS / "assets"
SOURCE_NAMES = (
    "hemisphere_summary.json",
    "heterogeneity_summary.json",
    "implant_hypothesis_check.json",
    "structural_prior_report.json",
    "top_anomaly_clusters.json",
    "top_heterogeneity_clusters.json",
    "structural_anomaly_graph.graphml",
    "structural_anomaly.npz",
    "structural_anomaly_overview.png",
    "structural_anomaly_t1t2_fusion.png",
    "structural_anomaly_graph.png",
    "structural_anomaly_graph_anatomical.png",
)
NPZ_ARRAYS = (
    "combined_anomaly", "t1_anomaly_z", "t2_anomaly_z",
    "combined_heterogeneity", "t1_heterogeneity_z", "t2_heterogeneity_z",
    "brain_mask", "csf_mask", "artifact_mask",
)
COMPOSITES = {
    "structural_anomaly_overview.png": "overview.png",
    "structural_anomaly_t1t2_fusion.png": "t1t2-fusion.png",
    "structural_anomaly_graph.png": "source-graph.png",
    "structural_anomaly_graph_anatomical.png": "source-anatomical-graph.png",
}
VIEWS = ("axial", "coronal", "sagittal")
GRAPH_CONFIG = {"distance_threshold_mm": 40.0, "top_k_per_node": 3}


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sources() -> None:
    missing = [name for name in SOURCE_NAMES if not (RESULTS / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing multimodal artifacts: " + ", ".join(missing))


def load_sources():
    require_sources()
    hemisphere = read_json(RESULTS / "hemisphere_summary.json")
    heterogeneity = read_json(RESULTS / "heterogeneity_summary.json")
    implant = read_json(RESULTS / "implant_hypothesis_check.json")
    candidates = read_json(RESULTS / "structural_prior_report.json")
    asymmetry = read_json(RESULTS / "top_anomaly_clusters.json")
    heterogeneity_clusters = read_json(RESULTS / "top_heterogeneity_clusters.json")
    graph = nx.read_graphml(RESULTS / "structural_anomaly_graph.graphml")
    npz = np.load(RESULTS / "structural_anomaly.npz")
    for name in NPZ_ARRAYS:
        if name not in npz:
            raise ValueError(f"structural_anomaly.npz is missing {name}")
        if npz[name].shape != (192, 256, 256):
            raise ValueError(f"Unexpected shape for {name}: {npz[name].shape}")
    for side in ("right_hemisphere", "left_hemisphere"):
        for key in ("voxel_count", "mean_abs_anomaly", "max_abs_anomaly", "p99_abs_anomaly",
                    "artifact_voxel_count", "artifact_fraction_of_brain"):
            if key not in hemisphere[side]:
                raise ValueError(f"hemisphere_summary.json is missing {side}.{key}")
    return hemisphere, heterogeneity, implant, candidates, asymmetry, heterogeneity_clusters, graph, npz


def make_clusters(asymmetry, heterogeneity, graph):
    clusters = []
    for channel, prefix, items, source in (
        ("asymmetry", "asym", asymmetry, "multimodal_result/top_anomaly_clusters.json"),
        ("heterogeneity", "het", heterogeneity, "multimodal_result/top_heterogeneity_clusters.json"),
    ):
        if len(items) != 5:
            raise ValueError(f"Expected five {channel} clusters, got {len(items)}")
        for index, item in enumerate(items):
            node_id = f"{prefix}_{index}"
            if node_id not in graph:
                raise ValueError(f"GraphML is missing cluster {node_id}")
            node = graph.nodes[node_id]
            if node.get("channel") != channel:
                raise ValueError(f"Cluster/GraphML mismatch for {node_id}.channel")
            for key in ("hemisphere", "voxel_count"):
                if node.get(key) != item.get(key):
                    raise ValueError(f"Cluster/GraphML mismatch for {node_id}.{key}")
            xyz = [float(node[key]) for key in ("x_mm", "y_mm", "z_mm")]
            if not np.allclose(xyz, item["peak_patient_xyz_mm"], atol=1e-6):
                raise ValueError(f"Cluster/GraphML coordinates differ for {node_id}")
            clusters.append({
                "id": node_id,
                "channel": channel,
                "hemisphere": item["hemisphere"],
                "voxel_count": int(item["voxel_count"]),
                "total_mass": float(item["total_mass"]),
                "mean_abs_anomaly": float(item["mean_abs_anomaly"]),
                "peak_value": float(item["peak_value"]),
                "peak_voxel_kij": [int(v) for v in item["peak_voxel_kij"]],
                "centroid_voxel_kij": [float(v) for v in item["centroid_voxel_kij"]],
                "peak_patient_xyz_mm": xyz,
                "source": source,
                "views": {},
            })
    if set(graph.nodes) != {item["id"] for item in clusters}:
        raise ValueError("Cluster JSON and GraphML node sets differ")
    return clusters


def make_graph(graph):
    nodes = []
    for node_id, data in graph.nodes(data=True):
        nodes.append({
            "id": node_id,
            "channel": data["channel"],
            "hemisphere": data["hemisphere"],
            "voxel_count": int(data["voxel_count"]),
            "total_mass": float(data["total_mass"]),
            "strength": float(data["strength"]),
            "peak_value": float(data["peak_value"]),
            "xyz_mm": [float(data[key]) for key in ("x_mm", "y_mm", "z_mm")],
        })
    edges = []
    for left, right, data in graph.edges(data=True):
        edges.append({
            "source": left,
            "target": right,
            "kind": data.get("kind", "proximity"),
            "distance_mm": float(data["distance_mm"]),
            "weight": float(data["weight"]),
        })
    return {
        "config": GRAPH_CONFIG,
        "nodes": nodes,
        "edges": edges,
        "source": "multimodal_result/structural_anomaly_graph.graphml",
    }


def load_t1_geometry(dicom_dir: Path):
    for import_root in (ROOT / "src", ROOT):
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))
    from multimodal_approach.dicom_geometry import list_series, load_series_geometry
    series_map = list_series(dicom_dir)
    series_number = next(number for number, series in series_map.items() if "t1" in series.description.lower())
    return load_series_geometry(series_map[series_number])


def export_cluster_views(clusters, graph, npz, geometry):
    volume = geometry.volume
    vmin, vmax = np.percentile(volume, [1, 99])
    voxel_kij = {
        node: geometry.patient_to_voxel(np.array([
            graph.nodes[node]["x_mm"], graph.nodes[node]["y_mm"], graph.nodes[node]["z_mm"],
        ]))
        for node in graph.nodes
    }
    spacing = [float(np.linalg.norm(value)) for value in (geometry.d_slice, geometry.d_row, geometry.d_col)]
    panels = {
        "axial": {"h": 2, "v": 1, "depth": 0},
        "coronal": {"h": 2, "v": 0, "depth": 1},
        "sagittal": {"h": 1, "v": 0, "depth": 2},
    }
    for cluster in clusters:
        reference = np.asarray(cluster["peak_voxel_kij"], dtype=float)
        mapped = geometry.voxel_to_patient(*reference)
        if not np.allclose(mapped, cluster["peak_patient_xyz_mm"], atol=1e-4):
            raise ValueError(f"DICOM geometry does not reproduce {cluster['id']} coordinates")
        overlay_volume = npz["combined_anomaly" if cluster["channel"] == "asymmetry" else "combined_heterogeneity"]
        k0, i0, j0 = (int(round(value)) for value in reference)
        backgrounds = {
            "axial": volume[k0, :, :],
            "coronal": volume[:, i0, :],
            "sagittal": volume[:, :, j0],
        }
        overlays = {
            "axial": overlay_volume[k0, :, :],
            "coronal": overlay_volume[:, i0, :],
            "sagittal": overlay_volume[:, :, j0],
        }
        crosshairs = {"axial": (j0, i0), "coronal": (j0, k0), "sagittal": (i0, k0)}
        for view in VIEWS:
            panel = panels[view]
            depth_axis = panel["depth"]
            background = backgrounds[view]
            overlay = overlays[view]
            fig = plt.figure(figsize=(6, 6), dpi=120, facecolor="black")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(background, cmap="gray", vmin=vmin, vmax=vmax)
            masked = np.ma.masked_where(np.abs(overlay) < 2.0, overlay)
            cmap = "coolwarm" if cluster["channel"] == "asymmetry" else "inferno"
            limits = (-8, 8) if cluster["channel"] == "asymmetry" else (0, 8)
            ax.imshow(masked, cmap=cmap, vmin=limits[0], vmax=limits[1], alpha=0.66)

            def depth(node):
                return float(abs(voxel_kij[node][depth_axis] - reference[depth_axis]) * spacing[depth_axis])

            for left, right, edge in graph.edges(data=True):
                points = []
                for node in (left, right):
                    kij = voxel_kij[node]
                    points.append((kij[panel["h"]], kij[panel["v"]]))
                alpha = float(np.clip(1.0 - max(depth(left), depth(right)) / 40.0, 0.2, 1.0))
                ax.plot([points[0][0], points[1][0]], [points[0][1], points[1][1]],
                        color="white", linewidth=0.45 + 2.0 * edge["weight"], alpha=alpha, zorder=2)

            depth_records = []
            for node, data in graph.nodes(data=True):
                kij = voxel_kij[node]
                node_depth = depth(node)
                on_slice = node_depth <= 3.0
                alpha = 1.0 if on_slice else float(np.clip(1.0 - node_depth / 40.0, 0.2, 1.0))
                x, y = kij[panel["h"]], kij[panel["v"]]
                face = "#dc267f" if data["channel"] == "asymmetry" else "#fe6100"
                ring = "#648fff" if data["hemisphere"] == "right" else "#00c853"
                size = 18 + 50 * min(float(data["strength"]) / 8.0, 1.0)
                ax.scatter(x, y, s=size, c=face, edgecolors=ring, linewidths=1.8 if on_slice else 1.0,
                           linestyle="solid" if on_slice else (0, (2, 1)), alpha=alpha, zorder=3)
                label = node if on_slice else f"{node} Δ{node_depth:.0f}mm"
                ax.annotate(label, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=4.5,
                            color="white", alpha=max(alpha, 0.65), zorder=4,
                            bbox={"boxstyle": "round,pad=0.08", "facecolor": "black", "edgecolor": "none", "alpha": 0.55})
                height, width = background.shape
                depth_records.append({
                    "id": node,
                    "depth_mm": node_depth,
                    "on_slice": on_slice,
                    "x_normalized": float(x / max(width - 1, 1)),
                    "y_normalized": float(y / max(height - 1, 1)),
                })
            cross_x, cross_y = crosshairs[view]
            ax.axvline(cross_x, color="#ffe119", linewidth=0.55, alpha=0.85)
            ax.axhline(cross_y, color="#ffe119", linewidth=0.55, alpha=0.85)
            ax.plot(cross_x, cross_y, marker="+", markersize=15, markeredgecolor="#ffe119", markeredgewidth=1.8)
            ax.set_xlim(-0.5, background.shape[1] - 0.5)
            ax.set_ylim(background.shape[0] - 0.5, -0.5)
            ax.axis("off")
            relative = f"assets/clusters/{cluster['id']}-{view}.png"
            output = DOCS / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output, dpi=120, facecolor="black")
            plt.close(fig)
            cluster["views"][view] = {
                "image": relative,
                "depth_nodes": depth_records,
                "on_slice_tolerance_mm": 3.0,
                "fade_range_mm": 40.0,
                "background": "T1 DICOM",
                "overlay": "combined_anomaly" if cluster["channel"] == "asymmetry" else "combined_heterogeneity",
            }


def use_composite_fallback(clusters):
    for cluster in clusters:
        composite = "assets/overview.png" if cluster["channel"] == "asymmetry" else "assets/t1t2-fusion.png"
        for view in VIEWS:
            cluster["views"][view] = {
                "image": composite,
                "depth_nodes": [],
                "on_slice_tolerance_mm": None,
                "fade_range_mm": None,
                "background": "existing composite PNG; per-cluster DICOM export unavailable",
                "overlay": cluster["channel"],
                "limited": True,
            }


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def build_payloads():
    hemisphere, heterogeneity, implant, candidates, asymmetry, heterogeneity_clusters, graph, npz = load_sources()
    clusters = make_clusters(asymmetry, heterogeneity_clusters, graph)
    summary = {
        "hemisphere": hemisphere,
        "heterogeneity": heterogeneity,
        "implant": implant,
        "sources": {
            "hemisphere": "multimodal_result/hemisphere_summary.json",
            "heterogeneity": "multimodal_result/heterogeneity_summary.json",
            "implant": "multimodal_result/implant_hypothesis_check.json",
        },
    }
    return summary, clusters, make_graph(graph), candidates, graph, npz


def export(dicom_dir: Path | None, check_only: bool = False) -> None:
    summary, clusters, graph_data, candidates, graph, npz = build_payloads()
    payloads = {
        "summary.json": summary,
        "clusters.json": {"clusters": clusters, "image_mode": "pending"},
        "graph.json": graph_data,
        "candidates.json": candidates,
    }
    if check_only:
        for name, expected in payloads.items():
            path = DATA / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing exported file: {path}")
            actual = read_json(path)
            if name == "clusters.json":
                metadata = lambda items: [{key: value for key, value in item.items() if key != "views"}
                                          for item in items]
                if metadata(actual["clusters"]) != metadata(expected["clusters"]):
                    raise ValueError(f"Exported cluster data differ from sources: {path}")
            elif actual != expected:
                raise ValueError(f"Exported data differ from sources: {path}")
        for cluster in read_json(DATA / "clusters.json")["clusters"]:
            for view in VIEWS:
                image = cluster["views"][view]["image"]
                if not (DOCS / image).is_file():
                    raise FileNotFoundError(f"Missing cluster image: {DOCS / image}")
        print("Offline export validation passed: JSON and cluster images match the frozen sources.")
        return

    DATA.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    for source, target in COMPOSITES.items():
        shutil.copyfile(RESULTS / source, ASSETS / target)

    image_mode = "dicom"
    geometry = None
    if dicom_dir is not None and dicom_dir.is_dir():
        geometry = load_t1_geometry(dicom_dir)
    if geometry is not None:
        export_cluster_views(clusters, graph, npz, geometry)
    else:
        image_mode = "composite"
        use_composite_fallback(clusters)
        print("DICOM unavailable: using existing composite images; per-cluster depth export is limited.")
    payloads["clusters.json"] = {"clusters": clusters, "image_mode": image_mode}
    for name, payload in payloads.items():
        write_json(DATA / name, payload)

    generated = []
    for path in sorted(DOCS.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            generated.append(str(path.relative_to(DOCS)))
    manifest = {
        "project": "sEEG + MRI multimodal laboratory",
        "git_commit": git_commit(),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {name: sha256(RESULTS / name) for name in SOURCE_NAMES},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "networkx": nx.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "units": {
            "patient_coordinates": "mm (DICOM LPS: +x Left, +y Posterior, +z Superior)",
            "voxel_indices": "(k, i, j) = (slice, row, column)",
            "anomaly_maps": "robust z-score",
            "time": "seconds from EDF start",
        },
        "graph": GRAPH_CONFIG,
        "masking_method": summary["implant"]["masking_method"],
        "image_mode": image_mode,
        "dicom_source_published": False,
        "npz_source_published": False,
        "generated_files": generated,
    }
    previous_path = DATA / "manifest.json"
    if previous_path.is_file():
        # Keep records written by the other exporters (electrodes, derived MRI volume).
        previous = read_json(previous_path)
        for key in ("additional_exports", "derived_mri_volume_published", "derived_mri_spacing_mm"):
            if key in previous:
                manifest[key] = previous[key]
    write_json(DATA / "manifest.json", manifest)
    print(f"Exported laboratory data to {DATA} ({image_mode} image mode).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicom-dir", type=Path, default=ROOT / "dataset/MRI-with-electrodes/DCM")
    parser.add_argument("--skip-dicom", action="store_true", help="Use existing composite images instead of DICOM slices")
    parser.add_argument("--check", action="store_true", help="Validate existing docs/data against frozen sources")
    args = parser.parse_args()
    export(None if args.skip_dicom else args.dicom_dir, check_only=args.check)


if __name__ == "__main__":
    main()
