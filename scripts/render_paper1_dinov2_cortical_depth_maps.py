#!/usr/bin/env python3
"""Render the in-place DINOv2 cortical depth panels for Paper 1."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Mapping, Sequence

import matplotlib as mpl
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.import_paper1_neural_surface_targets_v1 import (  # noqa: E402
    expected_member_paths,
    frozen_row,
    load_controlling_freeze,
    load_surface_mapping,
    roi_target_vertex_map,
    sha256_bytes,
    validate_and_select_member,
    validate_member_name,
    verify_frozen_component_file,
)
from scripts.generate_paper1_preliminary_subfigures_local_v1 import (  # noqa: E402
    current_pack_readme_text,
)
from scripts.paper1_cortical_rendering import (  # noqa: E402
    render_combined_accuracy_panel,
    render_inflated_panel,
    render_preferred_depth_panel,
)


ANALYSIS_BUNDLE_ID = "c6ff4565906b3d15eb454daead97efeac54c2aa548b06817ad2dd031360abb75"
ARCHIVE_NAME = "dinov2_canonical_subj01_target_scores.tgz"
ARCHIVE_SHA256 = "c5ab0444a8513a21118b3cfc4e815cefad50dda80c606045e8739a2743a069a8"
MODEL_ID = "vit_small_patch14_dinov2"
SUBJECT_ID = "subj01"
PROFILE = "canonical_letterbox_14x14"
DEPTHS = (
    {
        "panel_id": "3D1",
        "anchor": "a1",
        "layer": "blocks.2",
        "representation_id": "p1.vit_small_patch14_dinov2.canonical.a1",
        "label": "Early | blocks.2",
        "title": "Early DINOv2 depth",
        "stem": "figure3_d1_dinov2_early_cortical_accuracy",
    },
    {
        "panel_id": "3D2",
        "anchor": "a2",
        "layer": "blocks.5",
        "representation_id": "p1.vit_small_patch14_dinov2.canonical.a2",
        "label": "Depth 2 | blocks.5",
        "title": "Second sampled DINOv2 depth",
        "stem": "figure3_d2_dinov2_depth2_cortical_accuracy",
    },
    {
        "panel_id": "3D3",
        "anchor": "a3",
        "layer": "blocks.8",
        "representation_id": "p1.vit_small_patch14_dinov2.canonical.a3",
        "label": "Depth 3 | blocks.8",
        "title": "Third sampled DINOv2 depth",
        "stem": "figure3_d3_dinov2_depth3_cortical_accuracy",
    },
    {
        "panel_id": "3D4",
        "anchor": "a4",
        "layer": "blocks.11",
        "representation_id": "p1.vit_small_patch14_dinov2.canonical.a4",
        "label": "Late | blocks.11",
        "title": "Late DINOv2 depth",
        "stem": "figure3_d4_dinov2_late_cortical_accuracy",
    },
)
FIGURE2F_STEM = "figure2_f_dinov2_preferred_cortical_depth"
FIGURE3A_STEM = "figure3_a_heldout_neural_prediction_surface"
SCORE_MIN = -0.05
SCORE_MAX = 0.85
SCORE_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8)


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def project_relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def file_record(path: Path, *, recorded_path: str | None = None) -> dict[str, Any]:
    return {
        "path": recorded_path if recorded_path is not None else project_relative(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def verify_recorded_file(root: Path, record: Mapping[str, Any]) -> None:
    path = root / str(record["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    if int(path.stat().st_size) != int(record["bytes"]):
        raise RuntimeError(f"Recorded output byte count changed: {path}")
    if sha256_file(path) != str(record["sha256"]):
        raise RuntimeError(f"Recorded output SHA-256 changed: {path}")


def add_or_replace_input(manifest: dict[str, Any], record: Mapping[str, Any]) -> None:
    records = {str(item["path"]): dict(item) for item in manifest["inputs"]}
    records[str(record["path"])] = dict(record)
    manifest["inputs"] = [records[path] for path in sorted(records)]


def archive_checksum(path: Path) -> str:
    fields = path.read_text(encoding="utf-8").strip().split()
    if not fields or len(fields[0]) != 64:
        raise RuntimeError(f"Invalid archive checksum file: {path}")
    return fields[0].lower()


def selection_for_depth(base: Mapping[str, Any], depth: Mapping[str, Any]) -> dict[str, Any]:
    selection = dict(base)
    selection.update(
        {
            "model_id": MODEL_ID,
            "subject_id": SUBJECT_ID,
            "preprocessing_profile": PROFILE,
            "representation_id": str(depth["representation_id"]),
            "canonical_representation_id": str(depth["representation_id"]),
            "anchor": str(depth["anchor"]),
            "layer": str(depth["layer"]),
        }
    )
    return selection


def load_layer_surfaces(
    *,
    archive: Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    freeze = load_controlling_freeze(config)
    bundle_id = str(config["controlling_analysis_bundle"]["analysis_bundle_id"])
    if bundle_id != ANALYSIS_BUNDLE_ID or str(freeze["analysis_bundle_id"]) != ANALYSIS_BUNDLE_ID:
        raise RuntimeError("Controlling Paper 1 analysis bundle identity changed")
    component = str(config["controlling_analysis_bundle"]["neural_component"])
    frozen_paths: dict[str, Path] = {}
    for key in (
        "neural_subject_roi_table",
        "neural_target_calibration_table",
        "neural_target_file_audit",
    ):
        path, _ = verify_frozen_component_file(
            freeze, component, str(config["controlling_analysis_bundle"][key])
        )
        frozen_paths[key] = path
    audit = pd.read_csv(frozen_paths["neural_target_file_audit"], low_memory=False)
    roi_table = pd.read_csv(frozen_paths["neural_subject_roi_table"], low_memory=False)
    calibration = pd.read_csv(frozen_paths["neural_target_calibration_table"], low_memory=False)
    mapping = load_surface_mapping(config)
    expected_paths = expected_member_paths(config)
    selected_rois = list(mapping["selected_rois"])
    expected_representations = set(config["selection"]["expected_representations_per_file"])
    tolerance = float(config["validation"]["aggregate_absolute_tolerance"])
    depth_frames: dict[str, list[pd.DataFrame]] = {str(item["anchor"]): [] for item in DEPTHS}
    depth_roi_summaries: dict[str, list[dict[str, Any]]] = {
        str(item["anchor"]): [] for item in DEPTHS
    }
    member_records: list[dict[str, Any]] = []

    with tarfile.open(archive, mode="r:gz") as handle:
        members = handle.getmembers()
        for member in members:
            validate_member_name(member.name)
            if not member.isfile():
                raise RuntimeError(f"Archive contains a non-file member: {member.name}")
        if {item.name for item in members} != set(expected_paths.values()):
            raise RuntimeError("Neural target archive member set changed")
        path_to_roi = {path: roi for roi, path in expected_paths.items()}
        for member in sorted(members, key=lambda item: item.name):
            extracted = handle.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Could not read archive member: {member.name}")
            payload = extracted.read()
            audit_rows = audit.loc[audit["relative_path"].astype(str).eq(member.name)]
            if len(audit_rows) != 1:
                raise RuntimeError(f"Frozen audit row is not unique: {member.name}")
            audit_row = audit_rows.iloc[0]
            if len(payload) != int(audit_row["source_bytes"]):
                raise RuntimeError(f"Archive member byte count changed: {member.name}")
            if sha256_bytes(payload) != str(audit_row["source_sha256"]):
                raise RuntimeError(f"Archive member identity changed: {member.name}")
            member_records.append(
                {
                    "path": member.name,
                    "bytes": int(len(payload)),
                    "sha256": sha256_bytes(payload),
                }
            )
            roi = path_to_roi[member.name]
            if roi not in selected_rois:
                continue
            frame = pd.read_csv(io.BytesIO(payload), low_memory=False)
            if len(frame) != int(audit_row["target_rows"]):
                raise RuntimeError(f"Target row count changed for {roi}")
            vertex_map = roi_target_vertex_map(mapping, roi)
            for depth in DEPTHS:
                selection = selection_for_depth(config["selection"], depth)
                compact, summary = validate_and_select_member(
                    frame,
                    roi=roi,
                    selection=selection,
                    expected_representations=expected_representations,
                    vertex_map=vertex_map,
                    frozen_roi_row=frozen_row(roi_table, selection, roi),
                    frozen_calibration_row=frozen_row(calibration, selection, roi),
                    tolerance=tolerance,
                    require_all_valid=bool(config["validation"]["require_all_valid_target_rows"]),
                )
                anchor = str(depth["anchor"])
                depth_frames[anchor].append(compact)
                depth_roi_summaries[anchor].append(summary)

    expected_vertices = int(mapping["expected_vertices"])
    surfaces: dict[str, dict[str, np.ndarray]] = {}
    layer_audit: dict[str, Any] = {}
    for depth in DEPTHS:
        anchor = str(depth["anchor"])
        compact = pd.concat(depth_frames[anchor], ignore_index=True)
        layer_surface: dict[str, np.ndarray] = {}
        for hemisphere in ("lh", "rh"):
            values = np.full(expected_vertices, np.nan, dtype=np.float32)
            rows = compact.loc[compact["hemisphere"].eq(hemisphere)]
            vertices = rows["fsaverage_vertex_index"].to_numpy(dtype=np.int64)
            if np.unique(vertices).size != vertices.size:
                raise RuntimeError(f"Overlapping cortical target assignment in {anchor} {hemisphere}")
            values[vertices] = rows["raw_pearson_r"].to_numpy(dtype=np.float32)
            layer_surface[hemisphere] = values
        pooled = np.concatenate(
            [layer_surface[hemi][np.isfinite(layer_surface[hemi])] for hemi in ("lh", "rh")]
        )
        if float(pooled.min()) < SCORE_MIN or float(pooled.max()) > SCORE_MAX:
            raise RuntimeError(f"Shared cortical accuracy scale no longer contains {anchor}")
        surfaces[anchor] = layer_surface
        layer_audit[anchor] = {
            "layer": str(depth["layer"]),
            "representation_id": str(depth["representation_id"]),
            "scored_vertices": int(len(pooled)),
            "minimum_raw_pearson_r": float(pooled.min()),
            "maximum_raw_pearson_r": float(pooled.max()),
            "mean_raw_pearson_r": float(pooled.mean()),
            "roi_validation": depth_roi_summaries[anchor],
        }

    audit_payload = {
        "archive_members": member_records,
        "selected_rois": selected_rois,
        "layers": layer_audit,
        "frozen_files": {key: file_record(path) for key, path in frozen_paths.items()},
    }
    return surfaces, audit_payload


def update_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    inventory = inventory.copy()
    inventory = inventory.loc[
        ~inventory["panel_id"].astype(str).isin(["2F", "3D", "3D1", "3D2", "3D3", "3D4"])
    ].copy()
    additions = [
        {
            "panel_id": "2F",
            "status": "local_ready",
            "output_stem": FIGURE2F_STEM,
            "content": "Preferred DINOv2 depth at each analyzed cortical location",
            "next_action": "none",
        }
    ]
    additions.extend(
        {
            "panel_id": str(depth["panel_id"]),
            "status": "local_ready",
            "output_stem": str(depth["stem"]),
            "content": (
                f"Held-out cortical prediction accuracy for {depth['layer']}; "
                "matched inflated and flattened views"
            ),
            "next_action": "none",
        }
        for depth in DEPTHS
    )
    return pd.concat([inventory, pd.DataFrame(additions)], ignore_index=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/paper1_preliminary_subfigures_local_v1"),
    )
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path("data/raw/nsd_algonauts/fsaverage_display_geometry.npz"),
    )
    parser.add_argument(
        "--geometry-manifest",
        type=Path,
        default=Path("data/raw/nsd_algonauts/fsaverage_display_geometry_manifest.json"),
    )
    args = parser.parse_args(argv)

    output_root = resolve(args.output_root)
    if not output_root.is_dir():
        raise FileNotFoundError("The existing standalone-panel directory is required")
    manifest_path = output_root / "manifest.json"
    inventory_path = output_root / "subfigure_inventory.csv"
    archive = output_root / ARCHIVE_NAME
    checksum = output_root / f"{ARCHIVE_NAME}.sha256"
    if not archive.is_file() or not checksum.is_file():
        raise FileNotFoundError(
            "The verified neural target archive is absent from the existing figure directory; "
            "run scripts\\paper1_figure_assets.cmd download-neural-targets"
        )
    if archive_checksum(checksum) != ARCHIVE_SHA256 or sha256_file(archive) != ARCHIVE_SHA256:
        raise RuntimeError("Downloaded neural target archive failed its fixed SHA-256 identity")

    pack_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        pack_manifest.get("status") != "complete"
        or str(pack_manifest.get("controlling_analysis_bundle_id")) != ANALYSIS_BUNDLE_ID
    ):
        raise RuntimeError("Existing figure pack is not bound to the controlling analysis bundle")
    for record in pack_manifest["outputs"]:
        verify_recorded_file(output_root, record)

    geometry_path = resolve(args.geometry)
    geometry_manifest_path = resolve(args.geometry_manifest)
    geometry_manifest = json.loads(geometry_manifest_path.read_text(encoding="utf-8"))
    normalized = geometry_manifest["normalized_geometry"]
    if sha256_file(geometry_path) != str(normalized["sha256"]):
        raise RuntimeError("fsaverage display geometry identity changed")
    with np.load(geometry_path) as loaded:
        geometry = {key: np.asarray(loaded[key]).copy() for key in loaded.files}
    required_flat = {
        f"{hemisphere}_{suffix}"
        for hemisphere in ("lh", "rh")
        for suffix in ("flat_coordinates", "flat_inclusion", "flat_face")
    }
    if not required_flat.issubset(geometry):
        raise RuntimeError(
            "The existing fsaverage geometry has not yet been extended with the official flat patch"
        )

    config_path = resolve("configs/paper1_neural_surface_targets_v1.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    surfaces, target_audit = load_layer_surfaces(archive=archive, config=config)

    cmap = mpl.colormaps["inferno"]
    norm = mpl.colors.Normalize(vmin=SCORE_MIN, vmax=SCORE_MAX)
    token = hashlib.sha256(os.urandom(32)).hexdigest()[:16]
    staged: dict[str, Path] = {}
    preference_audit: dict[str, Any]
    with tempfile.TemporaryDirectory(prefix=".paper1_cortical_maps_", dir=output_root) as temp_name:
        temporary = Path(temp_name)
        middle = surfaces["a3"]
        render_inflated_panel(
            geometry=geometry,
            scores=middle,
            cmap=cmap,
            norm=norm,
            title="Held-out neural prediction across visual cortex",
            subtitle="",
            colorbar_label="Prediction accuracy across held-out images (Pearson r)",
            colorbar_ticks=SCORE_TICKS,
            output_root=temporary,
            stem=FIGURE3A_STEM,
        )
        for depth in DEPTHS:
            render_combined_accuracy_panel(
                geometry=geometry,
                scores=surfaces[str(depth["anchor"])],
                cmap=cmap,
                norm=norm,
                title=str(depth["title"]),
                subtitle="",
                colorbar_label="Prediction accuracy across held-out images (Pearson r)",
                colorbar_ticks=SCORE_TICKS,
                output_root=temporary,
                stem=str(depth["stem"]),
            )
        _, preference_audit = render_preferred_depth_panel(
            geometry=geometry,
            layer_scores={
                hemisphere: [surfaces[str(depth["anchor"])][hemisphere] for depth in DEPTHS]
                for hemisphere in ("lh", "rh")
            },
            depth_labels=[str(depth["label"]) for depth in DEPTHS],
            minimum_accuracy=0.0,
            maximum_accuracy=SCORE_MAX,
            title="Cortical preference across DINOv2 depth",
            subtitle="",
            output_root=temporary,
            stem=FIGURE2F_STEM,
        )

        expected_stems = [FIGURE3A_STEM, FIGURE2F_STEM] + [str(item["stem"]) for item in DEPTHS]
        for stem in expected_stems:
            for suffix in ("png", "pdf"):
                source = temporary / f"{stem}.{suffix}"
                if not source.is_file():
                    raise FileNotFoundError(source)
                destination_name = source.name
                destination = output_root / destination_name
                stage_path = output_root / f".{destination_name}.{token}.staged"
                with source.open("rb") as input_handle, stage_path.open("xb") as output_handle:
                    shutil.copyfileobj(input_handle, output_handle)
                staged[destination_name] = stage_path

    inventory = update_inventory(pd.read_csv(inventory_path, keep_default_na=False))
    inventory_stage = output_root / f".subfigure_inventory.csv.{token}.staged"
    inventory.to_csv(inventory_stage, index=False, lineterminator="\n")
    staged["subfigure_inventory.csv"] = inventory_stage

    readme_stage = output_root / f".README.md.{token}.staged"
    readme_stage.write_text(
        current_pack_readme_text(output_root, cortical_depth_ready=True),
        encoding="utf-8",
    )
    staged["README.md"] = readme_stage

    output_records = {str(item["path"]): dict(item) for item in pack_manifest["outputs"]}
    for name, path in staged.items():
        output_records[name] = file_record(path, recorded_path=name)
    pack_manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    pack_manifest["frozen_bundle_mutated"] = False
    pack_manifest["cluster_access_performed"] = False
    pack_manifest["cluster_asset_retrieval_performed_by_user"] = True
    pack_manifest["panel_inventory"] = inventory.to_dict(orient="records")
    pack_manifest["outputs"] = [output_records[key] for key in sorted(output_records)]
    pack_manifest["decisions"]["neural_surface_displays"] = (
        "compact_titled_inflated_and_flat_views_with_shared_scales_no_subtitles"
    )
    pack_manifest["decisions"]["figure2f_display"] = "large_flat_preferred_depth_map"
    pack_manifest["decisions"]["figure3d_display"] = (
        "four_layerwise_accuracy_panels_with_four_inflated_views_above_flattened_pair"
    )
    pack_manifest["figure3a_neural_surface"] = {
        **dict(pack_manifest.get("figure3a_neural_surface", {})),
        "status": "local_ready",
        "output_stem": FIGURE3A_STEM,
        "rendering": "PyVista smooth-shaded inflated fsaverage surface",
        "colormap": "inferno",
        "display_scale_min": SCORE_MIN,
        "display_scale_max": SCORE_MAX,
        "scientific_result_changed": False,
        "surface_geometry_manifest": project_relative(geometry_manifest_path),
        "surface_geometry_manifest_sha256": sha256_file(geometry_manifest_path),
    }
    pack_manifest["figure2f_dinov2_preferred_cortical_depth"] = {
        "status": "local_ready",
        "output_stem": FIGURE2F_STEM,
        "quantity": "argmax depth of raw Pearson r across four sampled DINOv2 representations",
        "preference_requires_finite_scores_at_all_four_depths": True,
        "brightness_quantity": "winning raw Pearson r",
        "depths": [dict(item) for item in DEPTHS],
        "audit": preference_audit,
        "scientific_result_changed": False,
    }
    pack_manifest["figure3d_dinov2_layerwise_cortical_accuracy"] = {
        "status": "local_ready",
        "panel_stems": [str(item["stem"]) for item in DEPTHS],
        "quantity": "target-wise Pearson r across 1,968 held-out images",
        "views_per_depth": ["inflated_lateral", "inflated_medial", "flattened"],
        "shared_display_scale": [SCORE_MIN, SCORE_MAX],
        "colormap": "inferno",
        "depths": [dict(item) for item in DEPTHS],
        "target_validation": target_audit,
        "scientific_result_changed": False,
        "neural_model_rerun": False,
    }
    for input_path in (archive, checksum, geometry_path, geometry_manifest_path, config_path):
        add_or_replace_input(pack_manifest, file_record(input_path))
    for record in target_audit["frozen_files"].values():
        add_or_replace_input(pack_manifest, record)
    add_or_replace_input(pack_manifest, file_record(Path(__file__).resolve()))
    add_or_replace_input(
        pack_manifest, file_record(resolve("scripts/paper1_cortical_rendering.py"))
    )
    add_or_replace_input(
        pack_manifest,
        file_record(resolve("scripts/generate_paper1_preliminary_subfigures_local_v1.py")),
    )

    manifest_stage = output_root / f".manifest.json.{token}.staged"
    manifest_stage.write_text(
        json.dumps(pack_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    staged["manifest.json"] = manifest_stage
    try:
        for name, stage_path in staged.items():
            os.replace(stage_path, output_root / name)
    finally:
        for stage_path in staged.values():
            stage_path.unlink(missing_ok=True)

    completed = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in completed["outputs"]:
        verify_recorded_file(output_root, record)
    print(f"PAPER1_DINOV2_CORTICAL_DEPTH_MAPS_PASS {output_root}")
    print("new_output_directory_created=false")
    print("scientific_result_changed=false")
    print("figure2f_panels=1")
    print("figure3d_layer_panels=4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
