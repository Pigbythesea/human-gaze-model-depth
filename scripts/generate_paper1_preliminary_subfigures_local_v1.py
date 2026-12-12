#!/usr/bin/env python3
"""Export Paper 1 panels as independently editable local subfigures.

The composite figures remain an internal layout reference.  This generator
creates one PNG and one vector PDF per locally supported panel, embeds no panel
letters, and emits no placeholder image for material that still requires
retrieval or a display-only replay.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Callable, Mapping, Sequence
import uuid

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import generate_paper1_preliminary_figures_local_v1 as base  # noqa: E402
from scripts.paper1_cortical_rendering import draw_flat_surface  # noqa: E402
from hma.preprocessing import compute_letterbox_geometry  # noqa: E402


SCHEMA_VERSION = "hma.paper1.preliminary_subfigures_local.v1"
DESIGN_REPLACEMENT_STEMS = [
    "figure2_d_task_redistribution_cortical_systems",
    "figure2_e_task_redistribution_individual_rois",
    "figure3_c_subject_system_depth_correspondence",
    "figure3_e_descriptive_model_landscape",
    "figure4_d1_centered_early_retinotopic",
    "figure4_d2_centered_dorsal_lateral_parietal",
    "figure4_d3_centered_ventral_semantic",
    "figure4_d4_centered_category_selective",
]
LOCAL_RENDER_STEMS = [
    "figure1_a_example_freeview_fixations",
    "figure1_b_example_search_fixations",
    "figure2_a_example_image",
    "figure2_b1_human_freeview_density",
    "figure2_b2_human_search_density",
    "figure2_d_task_redistribution_cortical_systems",
    "figure2_e_task_redistribution_individual_rois",
    "figure3_b_neural_prediction_roi_distributions",
    "figure3_c_subject_system_depth_correspondence",
    "figure3_e_descriptive_model_landscape",
    "figure4_a_dinov2_depth_profile",
    "figure4_b_all_model_gaze_trajectories",
    "figure4_c_all_model_neural_trajectories",
    "figure4_d1_centered_early_retinotopic",
    "figure4_d2_centered_dorsal_lateral_parietal",
    "figure4_d3_centered_ventral_semantic",
    "figure4_d4_centered_category_selective",
    "optional_deepgaze_a_example_image",
    "optional_deepgaze_b_complete_system_density",
]
REMOVED_DESIGN_STEMS = ["figure3_d_model_vs_depth_association"]
PROTECTED_NEURAL_SURFACE_STEMS = [
    "figure1_c_predicted_cortical_response",
    "figure1_d_measured_cortical_response",
    "figure3_a_heldout_neural_prediction_surface",
]
ROI_GROUPS = [
    ("Early visual", ["V1", "V2", "V3", "hV4", "early"]),
    ("Dorsal / lateral / parietal", ["lateral", "midlateral", "midparietal", "parietal"]),
    ("Ventral", ["midventral", "ventral"]),
    ("Category-selective", ["face", "place", "body", "word"]),
]
STREAM_ROIS = [
    "early",
    "midventral",
    "midlateral",
    "midparietal",
    "ventral",
    "lateral",
    "parietal",
]
SYSTEM_COLORS = {
    "early_retinotopic": "#3B6FB6",
    "dorsal_lateral_parietal": "#D9791F",
    "ventral_semantic": "#2A9D8F",
    "category_selective": "#8B5AA6",
}
ANCHOR_PALETTE = plt.get_cmap("viridis")(np.linspace(0.16, 0.88, 4))
BEHAVIORAL_REPLAY_SCHEMA = "hma.paper1.behavioral_display_replay.v1"
BEHAVIORAL_REPLAY_ARCHIVE = "paper1_behavioral_display_replay.tgz"
BEHAVIORAL_REPLAY_ARCHIVE_SHA256 = f"{BEHAVIORAL_REPLAY_ARCHIVE}.sha256"
BEHAVIORAL_REPLAY_NPZ = "paper1_behavioral_display_replay.npz"
BEHAVIORAL_REPLAY_JSON = "paper1_behavioral_display_replay.json"
BEHAVIORAL_REPLAY_INTERNAL_SHA256 = "paper1_behavioral_display_replay.SHA256SUMS"
BEHAVIORAL_REPLAY_MODEL_ID = "vit_small_patch14_dinov2"
BEHAVIORAL_REPLAY_PROFILE = "canonical_letterbox_14x14"
BEHAVIORAL_REPLAY_IMAGE_ID = "000000104326"
BEHAVIORAL_REPLAY_PRIMARY_RANK = 128
BEHAVIORAL_REPLAY_LAYERS = ("blocks.2", "blocks.8", "blocks.11")
BEHAVIORAL_CLAIM_LAYERS = ("blocks.2", "blocks.5", "blocks.8", "blocks.11")
BEHAVIORAL_REPLAY_CONDITIONS = ("coco_freeview__full", "coco_search__full")
BEHAVIORAL_REPLAY_PANEL_SPECS = (
    ("2C1", "figure2_c1_dinov2_early_fixation_density", "blocks.2", "early"),
    ("2C2", "figure2_c2_dinov2_middle_fixation_density", "blocks.8", "middle"),
    ("2C3", "figure2_c3_dinov2_late_fixation_density", "blocks.11", "late"),
)
BEHAVIORAL_CLAIM_STEM = "paper1_behavioral_claim_examples"
BEHAVIORAL_CLAIM_ARCHIVE = f"{BEHAVIORAL_CLAIM_STEM}.tgz"
BEHAVIORAL_CLAIM_ARCHIVE_SHA256 = f"{BEHAVIORAL_CLAIM_ARCHIVE}.sha256"
BEHAVIORAL_CLAIM_NPZ = f"{BEHAVIORAL_CLAIM_STEM}.npz"
BEHAVIORAL_CLAIM_JSON = f"{BEHAVIORAL_CLAIM_STEM}.json"
BEHAVIORAL_CLAIM_INTERNAL_SHA256 = f"{BEHAVIORAL_CLAIM_STEM}.SHA256SUMS"
BEHAVIORAL_CLAIM_IMAGES = (
    (1, "000000246928", "chair"),
    (2, "000000022158", "microwave"),
    (3, "000000473849", "sink"),
    (4, "000000079634", "bottle"),
    (5, "000000096183", "oven"),
    (6, "000000158222", "laptop"),
    (7, "000000374782", "keyboard"),
    (8, "000000394180", "mouse"),
    (9, "000000511430", "tv"),
    (10, "000000491856", "chair"),
)
BEHAVIORAL_CLAIM_PANEL_SPECS = (
    ("figure1_a", "Human free-viewing fixations"),
    ("figure1_b", "Human target-search fixations"),
    ("figure2_a", "Source image"),
    ("figure2_b1", "Human free-viewing density"),
    ("figure2_b2", "Human target-search density"),
    ("figure2_c1", "DINOv2 early prediction"),
    ("figure2_c2", "DINOv2 depth-2 prediction"),
    ("figure2_c3", "DINOv2 depth-3 prediction"),
    ("figure2_c4", "DINOv2 late prediction"),
)


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def project_relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def file_record(path: Path, *, recorded_path: str | None = None) -> dict[str, Any]:
    return {
        "path": recorded_path if recorded_path is not None else project_relative(path),
        "bytes": int(path.stat().st_size),
        "sha256": base.sha256_file(path),
    }


def input_file_record(path: Path) -> dict[str, Any]:
    """Record a local or external retained input without changing its location."""

    resolved = path.resolve()
    try:
        recorded_path = resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        recorded_path = resolved.as_posix()
    return file_record(resolved, recorded_path=recorded_path)


def verify_outputs_except(
    root: Path,
    records: Sequence[Mapping[str, Any]],
    replaceable_names: set[str],
) -> None:
    """Verify every retained output that is not intentionally being redrawn."""

    for record in records:
        name = str(record["path"])
        if name in replaceable_names:
            continue
        path = root / name
        if not base.io_path(path).is_file():
            raise FileNotFoundError(path)
        if int(base.io_path(path).stat().st_size) != int(record["bytes"]):
            raise RuntimeError(f"Untouched output changed size: {path}")
        if base.sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(f"Untouched output changed content: {path}")


def add_or_replace_input(manifest: dict[str, Any], record: Mapping[str, Any]) -> None:
    records = {str(item["path"]): dict(item) for item in manifest["inputs"]}
    records[str(record["path"])] = dict(record)
    manifest["inputs"] = [records[path] for path in sorted(records)]


def output_record_from_staged(path: Path, final_name: str) -> dict[str, Any]:
    return {
        "path": final_name,
        "bytes": int(path.stat().st_size),
        "sha256": base.sha256_file(path),
    }


def sorted_output_records(
    records: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    def order(path: str) -> tuple[int, str]:
        if path == "README.md":
            return (0, path)
        if path.endswith((".png", ".pdf")):
            return (1, path)
        if path == "representative_image_selection.json":
            return (2, path)
        if path == "subfigure_inventory.csv":
            return (3, path)
        return (4, path)

    return [dict(records[path]) for path in sorted(records, key=order)]


def parse_sha256_manifest(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        fields = stripped.split(maxsplit=1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise RuntimeError(f"Invalid SHA-256 record in {path}: {line!r}")
        name = fields[1].lstrip("*").removeprefix("./")
        records[name] = fields[0].lower()
    if not records:
        raise RuntimeError(f"No SHA-256 records found in {path}")
    return records


def frozen_file_record(
    freeze: Mapping[str, Any], component: str, filename: str
) -> tuple[Path, Mapping[str, Any]]:
    frozen_component = freeze["canonical_components"][component]
    records = {str(item["path"]): item for item in frozen_component["files"]}
    if filename not in records:
        raise RuntimeError(f"Controlling freeze does not record {component}/{filename}")
    path = resolve(frozen_component["root"]) / filename
    record = records[filename]
    if not path.is_file() or int(path.stat().st_size) != int(record["bytes"]):
        raise RuntimeError(f"Frozen file is absent or has changed size: {path}")
    if base.sha256_file(path) != str(record["sha256"]):
        raise RuntimeError(f"Frozen file content changed: {path}")
    return path, record


def behavioral_replay_array_key(layer: str, condition: str) -> str:
    suffix = "freeview" if condition == "coco_freeview__full" else "search"
    return f"{layer.replace('.', '_')}__{suffix}_density"


def behavioral_claim_array_key(panel_index: int, layer: str, condition: str) -> str:
    return f"p{int(panel_index)}__{behavioral_replay_array_key(layer, condition)}"


def validate_behavioral_display_replay(
    output_root: Path,
    *,
    freeze_path: Path,
    freeze: Mapping[str, Any],
    bundle_id: str,
    selection: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Validate downloaded display maps against the frozen per-image results."""

    paths = {
        "archive": output_root / BEHAVIORAL_REPLAY_ARCHIVE,
        "archive_sha256": output_root / BEHAVIORAL_REPLAY_ARCHIVE_SHA256,
        "npz": output_root / BEHAVIORAL_REPLAY_NPZ,
        "json": output_root / BEHAVIORAL_REPLAY_JSON,
        "internal_sha256": output_root / BEHAVIORAL_REPLAY_INTERNAL_SHA256,
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Behavioral replay material is incomplete: {missing}")

    archive_records = parse_sha256_manifest(paths["archive_sha256"])
    if set(archive_records) != {BEHAVIORAL_REPLAY_ARCHIVE}:
        raise RuntimeError("Behavioral replay archive checksum names changed")
    archive_sha256 = base.sha256_file(paths["archive"])
    if archive_sha256 != archive_records[BEHAVIORAL_REPLAY_ARCHIVE]:
        raise RuntimeError("Behavioral replay archive failed SHA-256 verification")

    expected_members = {
        BEHAVIORAL_REPLAY_NPZ,
        BEHAVIORAL_REPLAY_JSON,
        BEHAVIORAL_REPLAY_INTERNAL_SHA256,
    }
    with tarfile.open(paths["archive"], mode="r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        member_names = {member.name.removeprefix("./") for member in members}
        if member_names != expected_members:
            raise RuntimeError(
                "Behavioral replay archive membership changed: "
                f"{sorted(member_names)}"
            )
        archived_payloads: dict[str, bytes] = {}
        for member in members:
            name = member.name.removeprefix("./")
            handle = archive.extractfile(member)
            if handle is None:
                raise RuntimeError(f"Could not read archive member {name}")
            archived_payloads[name] = handle.read()
    for name in expected_members:
        local = (output_root / name).read_bytes()
        if local != archived_payloads[name]:
            raise RuntimeError(f"Extracted replay file differs from downloaded archive: {name}")

    internal_records = parse_sha256_manifest(paths["internal_sha256"])
    if set(internal_records) != {BEHAVIORAL_REPLAY_NPZ, BEHAVIORAL_REPLAY_JSON}:
        raise RuntimeError("Behavioral replay internal checksum names changed")
    for name, expected in internal_records.items():
        if base.sha256_file(output_root / name) != expected:
            raise RuntimeError(f"Behavioral replay internal SHA-256 failed: {name}")

    metadata = base.load_json(paths["json"])
    required_metadata = {
        "schema_version": BEHAVIORAL_REPLAY_SCHEMA,
        "status": "complete",
        "analysis_bundle_id": bundle_id,
        "display_only": True,
        "scientific_result_changed": False,
        "test_images_used_for_selection_or_fitting": False,
        "model_id": BEHAVIORAL_REPLAY_MODEL_ID,
        "preprocessing_profile": BEHAVIORAL_REPLAY_PROFILE,
        "primary_rank": BEHAVIORAL_REPLAY_PRIMARY_RANK,
    }
    for field, expected in required_metadata.items():
        if metadata.get(field) != expected:
            raise RuntimeError(
                f"Behavioral replay metadata changed for {field}: "
                f"{metadata.get(field)!r} != {expected!r}"
            )
    if str(selection.get("image_id")) != BEHAVIORAL_REPLAY_IMAGE_ID:
        raise RuntimeError("Standalone-pack representative image changed")
    if str(metadata["selected_image"]["image_id"]) != BEHAVIORAL_REPLAY_IMAGE_ID:
        raise RuntimeError("Behavioral replay selected image changed")
    if str(metadata["selected_image"]["outer_role"]) != "test":
        raise RuntimeError("Behavioral replay image is no longer held out")
    if bool(metadata["replay_scope"]["hyperparameter_selection_repeated"]):
        raise RuntimeError("Behavioral replay unexpectedly repeated model selection")
    if not bool(metadata["replay_scope"]["frozen_hyperparameters_used"]):
        raise RuntimeError("Behavioral replay did not use frozen hyperparameters")

    recorded_inputs = metadata["inputs"]
    if str(recorded_inputs["controlling_freeze"]["sha256"]) != base.sha256_file(
        freeze_path
    ):
        raise RuntimeError("Behavioral replay used a different controlling freeze")
    for component, filename, key in (
        ("behavioral", "behavioral_aggregate_v2.csv", "behavioral_aggregate"),
        ("behavioral", "primary_rank_image_scores.csv.gz", "frozen_image_scores"),
    ):
        _, record = frozen_file_record(freeze, component, filename)
        replay_record = recorded_inputs[key]
        if (
            int(replay_record["bytes"]) != int(record["bytes"])
            or str(replay_record["sha256"]) != str(record["sha256"])
        ):
            raise RuntimeError(f"Behavioral replay used a different frozen {filename}")
    behavior_config_path = resolve("configs/paper1_behavioral_linear_fixation_v1.yaml")
    if (
        int(recorded_inputs["behavior_config"]["bytes"])
        != int(behavior_config_path.stat().st_size)
        or str(recorded_inputs["behavior_config"]["sha256"])
        != base.sha256_file(behavior_config_path)
    ):
        raise RuntimeError("Behavioral replay used a different behavioral assay definition")

    expected_array_keys = {"image_id", "layers", "conditions"}
    expected_array_keys.update(
        behavioral_replay_array_key(layer, condition)
        for layer in BEHAVIORAL_REPLAY_LAYERS
        for condition in BEHAVIORAL_REPLAY_CONDITIONS
    )
    with np.load(paths["npz"], allow_pickle=False) as loaded:
        if set(loaded.files) != expected_array_keys:
            raise RuntimeError(
                "Behavioral replay array membership changed: "
                f"{sorted(loaded.files)}"
            )
        arrays = {key: np.asarray(loaded[key]).copy() for key in loaded.files}
    if str(arrays["image_id"].item()) != BEHAVIORAL_REPLAY_IMAGE_ID:
        raise RuntimeError("Behavioral replay array image changed")
    if tuple(arrays["layers"].astype(str).tolist()) != BEHAVIORAL_REPLAY_LAYERS:
        raise RuntimeError("Behavioral replay layer order changed")
    if tuple(arrays["conditions"].astype(str).tolist()) != BEHAVIORAL_REPLAY_CONDITIONS:
        raise RuntimeError("Behavioral replay condition order changed")

    density_summaries: list[dict[str, Any]] = []
    global_peak = 0.0
    for layer in BEHAVIORAL_REPLAY_LAYERS:
        for condition in BEHAVIORAL_REPLAY_CONDITIONS:
            key = behavioral_replay_array_key(layer, condition)
            density = np.asarray(arrays[key], dtype=np.float64)
            if density.shape != (64, 64) or not np.isfinite(density).all():
                raise RuntimeError(f"Invalid replay density array: {key}")
            if np.any(density <= 0.0) or abs(float(density.sum()) - 1.0) > 5e-8:
                raise RuntimeError(f"Replay density is not a positive probability map: {key}")
            peak = float(density.max())
            global_peak = max(global_peak, peak)
            density_summaries.append(
                {
                    "array": key,
                    "shape": [64, 64],
                    "sum": float(density.sum()),
                    "minimum": float(density.min()),
                    "maximum": peak,
                }
            )

    layer_records = {str(item["layer"]): item for item in metadata["layers"]}
    if set(layer_records) != set(BEHAVIORAL_REPLAY_LAYERS):
        raise RuntimeError("Behavioral replay metadata layer membership changed")
    tolerance = float(
        metadata["validation_rule"][
            "maximum_allowed_absolute_error_bits_per_fixation"
        ]
    )
    if tolerance != 5e-5 or not bool(
        metadata["validation_rule"]["failure_prevents_map_export"]
    ):
        raise RuntimeError("Behavioral replay validation rule changed")
    validation_rows: list[dict[str, Any]] = []
    maximum_error = 0.0
    for layer in BEHAVIORAL_REPLAY_LAYERS:
        record = layer_records[layer]
        conditions = {
            str(item["condition"]): item for item in record["conditions"]
        }
        if set(conditions) != set(BEHAVIORAL_REPLAY_CONDITIONS):
            raise RuntimeError(f"Behavioral replay conditions changed for {layer}")
        for condition in BEHAVIORAL_REPLAY_CONDITIONS:
            condition_record = conditions[condition]
            if not bool(condition_record["readout_converged"]):
                raise RuntimeError(f"Behavioral display readout did not converge: {layer} {condition}")
            if str(condition_record["display_array"]) != behavioral_replay_array_key(
                layer, condition
            ):
                raise RuntimeError(f"Behavioral replay array mapping changed: {layer} {condition}")
            validation = condition_record["validation"]
            expected_rows = 623 if condition == "coco_freeview__full" else 668
            if int(validation["rows"]) != expected_rows:
                raise RuntimeError(f"Behavioral replay validation coverage changed: {layer} {condition}")
            error = float(validation["maximum_absolute_image_ig_error"])
            if error > tolerance:
                raise RuntimeError(f"Behavioral replay failed frozen image-score validation: {layer} {condition}")
            selected = validation["selected_image"]
            if str(selected["image_id"]) != BEHAVIORAL_REPLAY_IMAGE_ID:
                raise RuntimeError(f"Behavioral replay selected-image validation changed: {layer} {condition}")
            selected_error = abs(
                float(selected["replayed_information_gain_bits_per_fixation"])
                - float(selected["frozen_information_gain_bits_per_fixation"])
            )
            if selected_error > tolerance:
                raise RuntimeError(f"Selected-image replay failed validation: {layer} {condition}")
            maximum_error = max(maximum_error, error)
            validation_rows.append(
                {
                    "layer": layer,
                    "condition": condition,
                    "heldout_images": expected_rows,
                    "maximum_absolute_image_ig_error": error,
                    "mean_absolute_image_ig_error": float(
                        validation["mean_absolute_image_ig_error"]
                    ),
                    "selected_image_frozen_ig_bits_per_fixation": float(
                        selected["frozen_information_gain_bits_per_fixation"]
                    ),
                    "selected_image_replayed_ig_bits_per_fixation": float(
                        selected["replayed_information_gain_bits_per_fixation"]
                    ),
                    "selected_image_absolute_error": selected_error,
                }
            )

    audit = {
        "archive_sha256": archive_sha256,
        "internal_files_sha256": dict(internal_records),
        "all_density_arrays_positive_finite_and_normalized": True,
        "density_arrays": density_summaries,
        "shared_display_peak_probability_per_bin": global_peak,
        "validation": {
            "maximum_allowed_absolute_image_ig_error": tolerance,
            "maximum_observed_absolute_image_ig_error": maximum_error,
            "all_six_layer_condition_replays_pass": True,
            "rows": validation_rows,
        },
        "scientific_result_changed": False,
    }
    return metadata, arrays, audit


def validate_behavioral_claim_replay(
    output_root: Path,
    *,
    freeze_path: Path,
    freeze: Mapping[str, Any],
    bundle_id: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Validate the downloaded ten-example maps and their frozen-score replay."""

    paths = {
        "archive": output_root / BEHAVIORAL_CLAIM_ARCHIVE,
        "archive_sha256": output_root / BEHAVIORAL_CLAIM_ARCHIVE_SHA256,
        "npz": output_root / BEHAVIORAL_CLAIM_NPZ,
        "json": output_root / BEHAVIORAL_CLAIM_JSON,
        "internal_sha256": output_root / BEHAVIORAL_CLAIM_INTERNAL_SHA256,
    }
    missing = [str(path) for path in paths.values() if not base.io_path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Ten-example replay material is incomplete: {missing}")

    archive_records = parse_sha256_manifest(paths["archive_sha256"])
    if set(archive_records) != {BEHAVIORAL_CLAIM_ARCHIVE}:
        raise RuntimeError("Ten-example replay archive checksum names changed")
    archive_sha256 = base.sha256_file(paths["archive"])
    if archive_sha256 != archive_records[BEHAVIORAL_CLAIM_ARCHIVE]:
        raise RuntimeError("Ten-example replay archive failed SHA-256 verification")

    expected_members = {
        BEHAVIORAL_CLAIM_NPZ,
        BEHAVIORAL_CLAIM_JSON,
        BEHAVIORAL_CLAIM_INTERNAL_SHA256,
    }
    with tarfile.open(base.io_path(paths["archive"]), mode="r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        member_names = {member.name.removeprefix("./") for member in members}
        if member_names != expected_members:
            raise RuntimeError(
                "Ten-example replay archive membership changed: "
                f"{sorted(member_names)}"
            )
        archived_payloads: dict[str, bytes] = {}
        for member in members:
            name = member.name.removeprefix("./")
            handle = archive.extractfile(member)
            if handle is None:
                raise RuntimeError(f"Could not read archive member {name}")
            archived_payloads[name] = handle.read()
    for name in expected_members:
        if base.io_path(output_root / name).read_bytes() != archived_payloads[name]:
            raise RuntimeError(f"Extracted ten-example file differs from archive: {name}")

    internal_records = parse_sha256_manifest(paths["internal_sha256"])
    if set(internal_records) != {BEHAVIORAL_CLAIM_NPZ, BEHAVIORAL_CLAIM_JSON}:
        raise RuntimeError("Ten-example internal checksum names changed")
    for name, expected in internal_records.items():
        if base.sha256_file(output_root / name) != expected:
            raise RuntimeError(f"Ten-example internal SHA-256 failed: {name}")

    metadata = base.load_json(paths["json"])
    required = {
        "schema_version": BEHAVIORAL_REPLAY_SCHEMA,
        "status": "complete",
        "analysis_bundle_id": bundle_id,
        "display_only": True,
        "scientific_result_changed": False,
        "image_set": "claim_top10",
        "test_images_used_for_selection_or_fitting": True,
        "test_image_scores_used_for_display_selection": True,
        "test_images_used_for_model_fitting": False,
        "model_id": BEHAVIORAL_REPLAY_MODEL_ID,
        "preprocessing_profile": BEHAVIORAL_REPLAY_PROFILE,
        "primary_rank": BEHAVIORAL_REPLAY_PRIMARY_RANK,
    }
    for field, expected in required.items():
        if metadata.get(field) != expected:
            raise RuntimeError(
                f"Ten-example metadata changed for {field}: {metadata.get(field)!r}"
            )
    selected = metadata.get("selected_images")
    if not isinstance(selected, list) or len(selected) != len(BEHAVIORAL_CLAIM_IMAGES):
        raise RuntimeError("Ten-example selected-image metadata is incomplete")
    observed_selection = [
        (
            int(item["panel_index"]),
            str(item["image_id"]),
            str(item["target_category"]),
        )
        for item in selected
    ]
    if observed_selection != list(BEHAVIORAL_CLAIM_IMAGES):
        raise RuntimeError(f"Ten-example image order changed: {observed_selection}")
    selection = metadata["selection"]
    if (
        int(selection["matched_target_present_pairs"]) != 332
        or int(selection["eligible_pairs_after_coverage_profile_and_fixation_rules"]) != 14
        or int(selection["selected_pairs"]) != 10
        or not bool(selection["test_image_scores_used_for_display_selection"])
        or bool(selection["test_images_used_for_model_fitting"])
    ):
        raise RuntimeError("Ten-example selection audit changed")
    if bool(metadata["replay_scope"]["hyperparameter_selection_repeated"]):
        raise RuntimeError("Ten-example replay unexpectedly repeated model selection")
    if not bool(metadata["replay_scope"]["frozen_hyperparameters_used"]):
        raise RuntimeError("Ten-example replay did not use frozen hyperparameters")

    recorded_inputs = metadata["inputs"]
    if str(recorded_inputs["controlling_freeze"]["sha256"]) != base.sha256_file(
        freeze_path
    ):
        raise RuntimeError("Ten-example replay used a different controlling freeze")
    for component, filename, key in (
        ("behavioral", "behavioral_aggregate_v2.csv", "behavioral_aggregate"),
        ("behavioral", "primary_rank_image_scores.csv.gz", "frozen_image_scores"),
    ):
        _, record = frozen_file_record(freeze, component, filename)
        replay_record = recorded_inputs[key]
        if (
            int(replay_record["bytes"]) != int(record["bytes"])
            or str(replay_record["sha256"]) != str(record["sha256"])
        ):
            raise RuntimeError(f"Ten-example replay used a different frozen {filename}")

    expected_array_keys = {
        "image_ids",
        "panel_indices",
        "target_categories",
        "layers",
        "conditions",
    }
    expected_array_keys.update(
        behavioral_claim_array_key(panel_index, layer, condition)
        for panel_index, _, _ in BEHAVIORAL_CLAIM_IMAGES
        for layer in BEHAVIORAL_CLAIM_LAYERS
        for condition in BEHAVIORAL_REPLAY_CONDITIONS
    )
    with np.load(base.io_path(paths["npz"]), allow_pickle=False) as loaded:
        if set(loaded.files) != expected_array_keys:
            raise RuntimeError(
                "Ten-example replay array membership changed: "
                f"missing={sorted(expected_array_keys - set(loaded.files))}, "
                f"unexpected={sorted(set(loaded.files) - expected_array_keys)}"
            )
        arrays = {key: np.asarray(loaded[key]).copy() for key in loaded.files}
    if tuple(arrays["image_ids"].astype(str)) != tuple(
        item[1] for item in BEHAVIORAL_CLAIM_IMAGES
    ):
        raise RuntimeError("Ten-example replay array image order changed")
    if tuple(arrays["panel_indices"].astype(int)) != tuple(range(1, 11)):
        raise RuntimeError("Ten-example replay panel-index order changed")
    if tuple(arrays["target_categories"].astype(str)) != tuple(
        item[2] for item in BEHAVIORAL_CLAIM_IMAGES
    ):
        raise RuntimeError("Ten-example target-category order changed")
    if tuple(arrays["layers"].astype(str)) != BEHAVIORAL_CLAIM_LAYERS:
        raise RuntimeError("Ten-example replay layer order changed")
    if tuple(arrays["conditions"].astype(str)) != BEHAVIORAL_REPLAY_CONDITIONS:
        raise RuntimeError("Ten-example replay condition order changed")

    density_summaries: list[dict[str, Any]] = []
    peaks_by_panel: dict[int, float] = {index: 0.0 for index in range(1, 11)}
    for panel_index, _, _ in BEHAVIORAL_CLAIM_IMAGES:
        for layer in BEHAVIORAL_CLAIM_LAYERS:
            for condition in BEHAVIORAL_REPLAY_CONDITIONS:
                key = behavioral_claim_array_key(panel_index, layer, condition)
                density = np.asarray(arrays[key], dtype=np.float64)
                if density.shape != (64, 64) or not np.isfinite(density).all():
                    raise RuntimeError(f"Invalid ten-example density array: {key}")
                if np.any(density <= 0.0) or abs(float(density.sum()) - 1.0) > 5e-8:
                    raise RuntimeError(f"Ten-example density is not normalized: {key}")
                peak = float(density.max())
                peaks_by_panel[panel_index] = max(peaks_by_panel[panel_index], peak)
                density_summaries.append(
                    {
                        "array": key,
                        "shape": [64, 64],
                        "sum": float(density.sum()),
                        "minimum": float(density.min()),
                        "maximum": peak,
                    }
                )

    layer_records = {str(item["layer"]): item for item in metadata["layers"]}
    if set(layer_records) != set(BEHAVIORAL_CLAIM_LAYERS):
        raise RuntimeError("Ten-example replay metadata layer membership changed")
    tolerance = float(
        metadata["validation_rule"]["maximum_allowed_absolute_error_bits_per_fixation"]
    )
    validation_rows: list[dict[str, Any]] = []
    maximum_error = 0.0
    for layer in BEHAVIORAL_CLAIM_LAYERS:
        conditions = {
            str(item["condition"]): item for item in layer_records[layer]["conditions"]
        }
        if set(conditions) != set(BEHAVIORAL_REPLAY_CONDITIONS):
            raise RuntimeError(f"Ten-example conditions changed for {layer}")
        for condition in BEHAVIORAL_REPLAY_CONDITIONS:
            record = conditions[condition]
            if not bool(record["readout_converged"]):
                raise RuntimeError(f"Ten-example readout did not converge: {layer} {condition}")
            display_arrays = record["display_arrays"]
            if len(display_arrays) != 10:
                raise RuntimeError(f"Ten-example display-array mapping changed: {layer} {condition}")
            expected_names = [
                behavioral_claim_array_key(index, layer, condition)
                for index in range(1, 11)
            ]
            if [str(item["array"]) for item in display_arrays] != expected_names:
                raise RuntimeError(f"Ten-example array order changed: {layer} {condition}")
            validation = record["validation"]
            expected_rows = 623 if condition == "coco_freeview__full" else 668
            error = float(validation["maximum_absolute_image_ig_error"])
            if int(validation["rows"]) != expected_rows or error > tolerance:
                raise RuntimeError(f"Ten-example frozen-score validation failed: {layer} {condition}")
            selected_validation = validation["selected_images"]
            if [int(item["panel_index"]) for item in selected_validation] != list(range(1, 11)):
                raise RuntimeError(f"Ten-example selected validation changed: {layer} {condition}")
            if any(float(item["absolute_error"]) > tolerance for item in selected_validation):
                raise RuntimeError(f"Ten-example selected score failed: {layer} {condition}")
            maximum_error = max(maximum_error, error)
            validation_rows.append(
                {
                    "layer": layer,
                    "condition": condition,
                    "heldout_images": expected_rows,
                    "maximum_absolute_image_ig_error": error,
                }
            )

    audit = {
        "archive_sha256": archive_sha256,
        "internal_files_sha256": dict(internal_records),
        "all_density_arrays_positive_finite_and_normalized": True,
        "density_arrays": density_summaries,
        "shared_display_peak_by_panel": {
            f"p{index}": float(peaks_by_panel[index]) for index in range(1, 11)
        },
        "validation": {
            "maximum_allowed_absolute_image_ig_error": tolerance,
            "maximum_observed_absolute_image_ig_error": maximum_error,
            "all_eight_layer_condition_replays_pass": True,
            "rows": validation_rows,
        },
        "scientific_result_changed": False,
    }
    return metadata, arrays, audit


def save_panel(
    fig: plt.Figure,
    root: Path,
    stem: str,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    """Save a standalone panel without a figure-letter or draft watermark."""

    for axis in fig.axes:
        title = axis.get_title()
        if title:
            axis.set_title(title, pad=3)
    layout_engine = fig.get_layout_engine()
    if layout_engine is not None and hasattr(layout_engine, "set"):
        layout_engine.set(w_pad=0.015, h_pad=0.015, wspace=0.02, hspace=0.02)
    for suffix in formats:
        path = root / f"{stem}.{suffix}"
        fig.savefig(
            path,
            dpi=dpi if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.02,
            metadata={"Title": stem, "Author": "Paper 1 standalone-panel generator"},
        )
        outputs.append(base.output_record(root, path))
    plt.close(fig)


def render_axis_panel(
    root: Path,
    stem: str,
    size: tuple[float, float],
    draw: Callable[[plt.Axes], None],
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    draw(ax)
    save_panel(fig, root, stem, dpi, formats, outputs)


def inverse_letterbox_density_extent(
    image: np.ndarray,
    canvas_shape: tuple[int, int] = (224, 224),
) -> tuple[float, float, float, float]:
    """Map a square assay density back onto the displayed source photograph."""

    height, width = image.shape[:2]
    geometry = compute_letterbox_geometry((height, width), canvas_shape)
    x_min = -float(geometry.offset_x) / float(geometry.scale_x)
    x_max = float(geometry.canvas_width - geometry.offset_x) / float(
        geometry.scale_x
    )
    y_min = -float(geometry.offset_y) / float(geometry.scale_y)
    y_max = float(geometry.canvas_height - geometry.offset_y) / float(
        geometry.scale_y
    )
    return (x_min, x_max, y_max, y_min)


def draw_behavioral_replay_density(
    ax: plt.Axes,
    *,
    image: np.ndarray,
    density: np.ndarray,
    shared_peak: float,
    extent: tuple[float, float, float, float],
    title: str,
    bbox: Sequence[float] | None,
) -> None:
    gray = np.dot(
        np.asarray(image, dtype=np.float64)[..., :3],
        np.asarray([0.2126, 0.7152, 0.0722]),
    )
    low, high = np.percentile(gray, [2.0, 98.0])
    if high > low:
        gray = np.clip((gray - low) / (high - low), 0.0, 1.0)
    else:
        gray = np.zeros_like(gray)
    gray = 0.13 + 0.62 * gray
    ax.imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    normalized = np.clip(np.asarray(density, dtype=np.float64) / shared_peak, 0.0, 1.0)
    alpha = np.clip(np.power(normalized, 0.34) * 0.96, 0.0, 0.96)
    ax.imshow(
        normalized,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        alpha=alpha,
        extent=extent,
        interpolation="bilinear",
    )
    if bbox is not None:
        base.draw_bbox(ax, bbox)
    ax.set_title(title)


def render_behavioral_replay_panels(
    root: Path,
    *,
    image: np.ndarray,
    bbox: Sequence[float],
    arrays: Mapping[str, np.ndarray],
    shared_peak: float,
    dpi: int,
    formats: Sequence[str],
) -> list[dict[str, Any]]:
    """Render one paired free-view/search panel for each selected DINOv2 depth."""

    if shared_peak <= 0.0:
        raise RuntimeError("Behavioral replay has no positive display scale")
    extent = inverse_letterbox_density_extent(image)
    outputs: list[dict[str, Any]] = []
    for _, stem, layer, depth in BEHAVIORAL_REPLAY_PANEL_SPECS:
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.75), layout="constrained")
        draw_behavioral_replay_density(
            axes[0],
            image=image,
            density=arrays[behavioral_replay_array_key(layer, "coco_freeview__full")],
            shared_peak=shared_peak,
            extent=extent,
            title="Free viewing",
            bbox=None,
        )
        draw_behavioral_replay_density(
            axes[1],
            image=image,
            density=arrays[behavioral_replay_array_key(layer, "coco_search__full")],
            shared_peak=shared_peak,
            extent=extent,
            title="Target search",
            bbox=bbox,
        )
        fig.suptitle(f"DINOv2: {depth} representation", fontsize=11, y=0.995)
        save_panel(fig, root, stem, dpi, formats, outputs)
    return outputs


def draw_human_claim_density(
    ax: plt.Axes,
    *,
    image: np.ndarray,
    density: np.ndarray,
    title: str,
    bbox: Sequence[float] | None,
) -> None:
    peak = float(np.max(density))
    if peak <= 0.0:
        raise RuntimeError("Human density has no positive display values")
    draw_behavioral_replay_density(
        ax,
        image=image,
        density=np.asarray(density, dtype=np.float64) / peak,
        shared_peak=1.0,
        extent=(0.0, float(image.shape[1]), float(image.shape[0]), 0.0),
        title=title,
        bbox=bbox,
    )


def load_claim_example_materials(
    parent: Mapping[str, Any],
    selected_images: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    behavior = parent["behavioral_inputs"]
    free = base.read_csv(
        resolve(behavior["freeview_observations"]),
        dtype={"image_id": str, "subject_id": str},
        low_memory=False,
    )
    search = base.read_csv(
        resolve(behavior["search_observations"]),
        dtype={"image_id": str, "subject_id": str, "target_category": str},
        low_memory=False,
    )
    image_root = resolve(behavior["image_root"])
    exclude_initial = bool(behavior["exclude_initial_center_fixation"])
    display = parent["display"]
    materials: list[dict[str, Any]] = []
    for spec in selected_images:
        panel_index = int(spec["panel_index"])
        image_id = str(spec["image_id"])
        category = str(spec["target_category"])
        free_rows = free.loc[
            free["image_id"].astype(str).eq(image_id)
            & free["outer_role"].astype(str).eq("test")
        ].copy()
        search_rows = search.loc[
            search["image_id"].astype(str).eq(image_id)
            & search["outer_role"].astype(str).eq("test")
            & search["target_status"].astype(str).eq("target_present")
            & search["target_category"].astype(str).eq(category)
        ].copy()
        if bool(behavior["search_correct_only"]):
            search_rows = search_rows.loc[
                pd.to_numeric(search_rows["correct"], errors="coerce").eq(1)
            ].copy()
        if (
            int(free_rows["subject_id"].nunique()) != int(spec["freeview_observers"])
            or int(search_rows["subject_id"].nunique()) != int(spec["search_observers"])
        ):
            raise RuntimeError(f"Observer coverage changed for claim example p{panel_index}")
        free_points, _ = base.collect_points(free_rows, exclude_initial)
        search_points, _ = base.collect_points(search_rows, exclude_initial)
        if (
            len(free_points) != int(spec["freeview_fixations"])
            or len(search_points) != int(spec["search_fixations"])
        ):
            raise RuntimeError(f"Fixation coverage changed for claim example p{panel_index}")
        image_paths = search_rows["image_path"].dropna().astype(str).drop_duplicates().tolist()
        if len(image_paths) != 1:
            raise RuntimeError(f"Source image path is not unique for claim example p{panel_index}")
        image_path = image_root / image_paths[0]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image = np.asarray(Image.open(image_path).convert("RGB"))
        boxes = search_rows["bbox"].dropna().astype(str).drop_duplicates().tolist()
        parsed_boxes = [json.loads(value) for value in boxes]
        parsed_boxes = [box for box in parsed_boxes if isinstance(box, list) and len(box) == 4]
        if len(parsed_boxes) != 1:
            raise RuntimeError(f"Target box is not unique for claim example p{panel_index}")
        bbox = [float(value) for value in parsed_boxes[0]]
        free_density = base.density_from_points(
            free_points,
            image.shape[1],
            image.shape[0],
            int(display["density_grid_short_axis"]),
            float(display["density_gaussian_sigma_fraction_short_axis"]),
        )
        search_density = base.density_from_points(
            search_points,
            image.shape[1],
            image.shape[0],
            int(display["density_grid_short_axis"]),
            float(display["density_gaussian_sigma_fraction_short_axis"]),
        )
        materials.append(
            {
                "panel_index": panel_index,
                "image_id": image_id,
                "target_category": category,
                "image_path": image_path,
                "image_sha256": base.sha256_file(image_path),
                "image": image,
                "bbox": bbox,
                "free_points": free_points,
                "search_points": search_points,
                "free_density": free_density,
                "search_density": search_density,
            }
        )
    return materials


def render_behavioral_claim_example_panels(
    root: Path,
    *,
    materials: Sequence[Mapping[str, Any]],
    arrays: Mapping[str, np.ndarray],
    shared_peaks: Mapping[str, float],
    dpi: int,
    formats: Sequence[str],
) -> list[dict[str, Any]]:
    """Render the nine requested panels for each of ten matched photographs."""

    outputs: list[dict[str, Any]] = []
    layer_specs = (
        (1, "blocks.2", "early"),
        (2, "blocks.5", "depth 2"),
        (3, "blocks.8", "depth 3"),
        (4, "blocks.11", "late"),
    )
    for material in materials:
        panel_index = int(material["panel_index"])
        suffix = f"p{panel_index}"
        image = np.asarray(material["image"])
        bbox = [float(value) for value in material["bbox"]]

        render_axis_panel(
            root,
            f"figure1_a_{suffix}",
            (6.0, 4.0),
            lambda ax, image=image, points=np.asarray(material["free_points"]): (
                base.draw_fixations(ax, image, points, base.FREEVIEW),
                ax.set_title("Example image"),
            ),
            dpi,
            formats,
            outputs,
        )
        render_axis_panel(
            root,
            f"figure1_b_{suffix}",
            (6.0, 4.0),
            lambda ax, image=image, points=np.asarray(material["search_points"]), bbox=bbox: (
                base.draw_fixations(ax, image, points, base.SEARCH, bbox),
                ax.set_title("Target search on the same image"),
            ),
            dpi,
            formats,
            outputs,
        )

        def source_image(ax: plt.Axes, image: np.ndarray = image, bbox: Sequence[float] = bbox) -> None:
            base.image_axis(ax, image)
            base.draw_bbox(ax, bbox)
            ax.set_title("Example image")

        render_axis_panel(
            root,
            f"figure2_a_{suffix}",
            (6.0, 4.0),
            source_image,
            dpi,
            formats,
            outputs,
        )
        render_axis_panel(
            root,
            f"figure2_b1_{suffix}",
            (6.0, 4.0),
            lambda ax, image=image, density=np.asarray(material["free_density"]): draw_human_claim_density(
                ax,
                image=image,
                density=density,
                title="Human free-viewing density",
                bbox=None,
            ),
            dpi,
            formats,
            outputs,
        )
        render_axis_panel(
            root,
            f"figure2_b2_{suffix}",
            (6.0, 4.0),
            lambda ax, image=image, density=np.asarray(material["search_density"]), bbox=bbox: draw_human_claim_density(
                ax,
                image=image,
                density=density,
                title="Human target-search density",
                bbox=bbox,
            ),
            dpi,
            formats,
            outputs,
        )

        extent = inverse_letterbox_density_extent(image)
        shared_peak = float(shared_peaks[suffix])
        for depth_index, layer, depth in layer_specs:
            fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.75), layout="constrained")
            draw_behavioral_replay_density(
                axes[0],
                image=image,
                density=arrays[
                    behavioral_claim_array_key(
                        panel_index, layer, "coco_freeview__full"
                    )
                ],
                shared_peak=shared_peak,
                extent=extent,
                title="Free viewing",
                bbox=None,
            )
            draw_behavioral_replay_density(
                axes[1],
                image=image,
                density=arrays[
                    behavioral_claim_array_key(
                        panel_index, layer, "coco_search__full"
                    )
                ],
                shared_peak=shared_peak,
                extent=extent,
                title="Target search",
                bbox=bbox,
            )
            fig.suptitle(f"DINOv2: {depth} representation", fontsize=11, y=0.995)
            save_panel(
                fig,
                root,
                f"figure2_c{depth_index}_{suffix}",
                dpi,
                formats,
                outputs,
            )
    return outputs


def plot_task_transition(ax: plt.Axes, task: pd.DataFrame) -> None:
    """Show the task transition directly rather than encoding only a difference."""

    order = list(base.SYSTEM_LABELS)
    frame = task.set_index("region").loc[order].reset_index()
    left_offsets = {
        "early_retinotopic": 0.010,
        "dorsal_lateral_parietal": -0.010,
        "ventral_semantic": -0.010,
        "category_selective": 0.009,
    }
    right_offsets = {
        "early_retinotopic": 0.000,
        "dorsal_lateral_parietal": 0.012,
        "ventral_semantic": 0.000,
        "category_selective": -0.012,
    }
    for _, row in frame.iterrows():
        region = str(row["region"])
        free = float(row["freeview_rho"])
        search = float(row["search_rho"])
        color = SYSTEM_COLORS[region]
        ax.plot([0, 1], [free, search], color=color, linewidth=2.3, zorder=2)
        ax.scatter(
            [0, 1],
            [free, search],
            s=48,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        ax.text(
            -0.055,
            free + left_offsets[region],
            f"{base.SYSTEM_LABELS[region]}  {free:.3f}",
            color=color,
            ha="right",
            va="center",
            fontsize=7.8,
        )
        ax.text(
            1.055,
            search + right_offsets[region],
            f"{search:.3f}",
            color=color,
            ha="left",
            va="center",
            fontsize=7.8,
        )
    ax.set_xticks([0, 1], ["Free viewing", "Target search"])
    ax.set_xlim(-0.42, 1.18)
    ax.set_ylim(0.34, 0.80)
    ax.set_ylabel(
        "How similarly model stages predict gaze and cortex\n(Spearman $\\rho$)"
    )
    ax.grid(axis="y", color=base.GRID, linewidth=0.6)
    ax.set_title("Search shifts layer-wise gaze-brain alignment toward higher visual systems")


def load_task_stream_surfaces(
    roi: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Place the seven non-overlapping Streams-ROI values on fsaverage."""

    geometry_path = resolve("data/raw/nsd_algonauts/fsaverage_display_geometry.npz")
    geometry_manifest_path = resolve(
        "data/raw/nsd_algonauts/fsaverage_display_geometry_manifest.json"
    )
    geometry_manifest = base.load_json(geometry_manifest_path)
    normalized = geometry_manifest["normalized_geometry"]
    if base.sha256_file(geometry_path) != str(normalized["sha256"]):
        raise RuntimeError("fsaverage display geometry identity changed")
    with np.load(geometry_path) as loaded:
        geometry = {key: np.asarray(loaded[key]).copy() for key in loaded.files}

    mask_root = resolve("data/raw/nsd_algonauts/subj01/roi_masks")
    mapping = np.load(mask_root / "mapping_streams.npy", allow_pickle=True).item()
    label_to_value = {
        str(label): int(value)
        for value, label in mapping.items()
        if int(value) != 0
    }
    if set(STREAM_ROIS) - set(label_to_value):
        raise RuntimeError("The Streams surface mapping is incomplete")

    frame = roi.set_index("roi")
    task_columns = {
        "freeview": "freeview_spearman_rho",
        "search": "search_spearman_rho",
    }
    surfaces: dict[str, dict[str, np.ndarray]] = {}
    counts: dict[str, dict[str, int]] = {}
    for task_name, column in task_columns.items():
        surfaces[task_name] = {}
        counts[task_name] = {}
        for hemisphere in ("lh", "rh"):
            labels = np.asarray(
                np.load(mask_root / f"{hemisphere}.streams_fsaverage_space.npy"),
                dtype=np.int16,
            )
            if labels.shape != (163842,):
                raise RuntimeError(f"Unexpected Streams surface shape for {hemisphere}")
            values = np.full(labels.shape, np.nan, dtype=np.float32)
            for region in STREAM_ROIS:
                selected = labels == label_to_value[region]
                if not selected.any():
                    raise RuntimeError(f"Streams ROI {region} is empty for {hemisphere}")
                values[selected] = float(frame.loc[region, column])
                counts[task_name][f"{hemisphere}_{region}"] = int(selected.sum())
            surfaces[task_name][hemisphere] = values
    audit = {
        "surface_geometry": project_relative(geometry_path),
        "surface_geometry_sha256": base.sha256_file(geometry_path),
        "display_atlas": "subj01 Streams labels mapped to fsaverage",
        "mapped_rois": list(STREAM_ROIS),
        "roi_vertex_counts": counts,
        "score_range": [0.0, 0.9],
        "scientific_result_changed": False,
    }
    return geometry, surfaces, audit


def render_task_stream_surface_panel(
    root: Path,
    roi: pd.DataFrame,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Render the direct free-view/search comparison on one shared surface scale."""

    geometry, surfaces, audit = load_task_stream_surfaces(roi)
    cmap = mpl.colormaps["inferno"]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=0.9)
    fig = plt.figure(figsize=(6.8, 4.4))
    axes = {
        ("freeview", "lh"): fig.add_axes([0.20, 0.50, 0.301, 0.38]),
        ("freeview", "rh"): fig.add_axes([0.501, 0.50, 0.279, 0.38]),
        ("search", "lh"): fig.add_axes([0.20, 0.13, 0.301, 0.38]),
        ("search", "rh"): fig.add_axes([0.501, 0.13, 0.279, 0.38]),
    }
    for (task_name, hemisphere), axis in axes.items():
        draw_flat_surface(
            axis,
            geometry=geometry,
            hemisphere=hemisphere,
            scores=surfaces[task_name][hemisphere],
            cmap=cmap,
            norm=norm,
        )
    fig.suptitle(
        "Task-dependent gaze–brain alignment across visual cortex",
        fontsize=11.5,
        fontweight="bold",
        y=0.992,
    )
    fig.text(0.350, 0.895, "Left hemisphere", ha="center", va="center", fontsize=8.2)
    fig.text(0.640, 0.895, "Right hemisphere", ha="center", va="center", fontsize=8.2)
    fig.text(0.175, 0.69, "Free viewing", rotation=90, ha="center", va="center", fontsize=8.5)
    fig.text(0.175, 0.32, "Target search", rotation=90, ha="center", va="center", fontsize=8.5)
    colorbar_axis = fig.add_axes([0.25, 0.035, 0.50, 0.025])
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_ticks([0.0, 0.3, 0.6, 0.9])
    colorbar.set_label("Layer-wise alignment (Spearman $\\rho$)", labelpad=3)
    colorbar.outline.set_linewidth(0.6)
    save_panel(
        fig,
        root,
        "figure2_d_task_redistribution_cortical_systems",
        dpi,
        formats,
        outputs,
    )
    return audit


def plot_roi_task_pairs(ax: plt.Axes, roi: pd.DataFrame) -> None:
    """Show the two task-condition values directly on one common axis."""

    frame = roi.set_index("roi").loc[base.ROI_ORDER].reset_index()
    y = np.arange(len(frame))[::-1]
    for index, row in frame.iterrows():
        yy = y[index]
        free = float(row["freeview_spearman_rho"])
        search = float(row["search_spearman_rho"])
        ax.plot([free, search], [yy, yy], color="#A7ADB4", linewidth=1.5, zorder=1)
        ax.scatter(
            free,
            yy,
            s=35,
            color=base.FREEVIEW,
            marker="o",
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        ax.scatter(
            search,
            yy,
            s=38,
            color=base.SEARCH,
            marker="s",
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
    for boundary in (9.5, 5.5, 3.5):
        ax.axhline(boundary, color="#C8CDD3", linewidth=0.8)
    ax.set_yticks(y, frame["roi"])
    ax.set_xlim(-0.13, 0.98)
    ax.set_xlabel("Layer-wise gaze–brain alignment (Spearman $\\rho$)")
    ax.grid(axis="x", color=base.GRID, linewidth=0.6)
    ax.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", linestyle="", color=base.FREEVIEW, label="Free viewing"
            ),
            Line2D(
                [0], [0], marker="s", linestyle="", color=base.SEARCH, label="Target search"
            ),
        ],
        frameon=False,
        fontsize=7.5,
        loc="upper left",
        ncol=2,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    ax.set_title("Task-dependent gaze–brain alignment by ROI")


def plot_roi_change_intervals(ax: plt.Axes, roi: pd.DataFrame) -> None:
    """Keep paired uncertainty visible as a narrow secondary view."""

    frame = roi.set_index("roi").loc[base.ROI_ORDER].reset_index()
    y = np.arange(len(frame))[::-1]
    for index, row in frame.iterrows():
        value = float(row["change_spearman_rho"])
        low = float(row["change_bootstrap_ci_low"])
        high = float(row["change_bootstrap_ci_high"])
        excludes = bool(row["change_bootstrap_interval_excludes_zero"])
        color = base.NEGATIVE if high < 0 else base.POSITIVE if low > 0 else base.STABLE
        ax.plot([low, high], [y[index], y[index]], color=color, linewidth=1.8, alpha=0.92)
        ax.scatter(
            [value],
            [y[index]],
            s=26,
            color=color if excludes else "white",
            edgecolor=color,
            linewidth=0.9,
            zorder=3,
        )
    for boundary in (9.5, 5.5, 3.5):
        ax.axhline(boundary, color="#C8CDD3", linewidth=0.8)
    ax.axvline(0, color="#747B84", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_xlim(-0.43, 0.39)
    ax.set_xlabel("Search - free viewing\n$\\Delta\\rho$ (paired 95% interval)")
    ax.grid(axis="x", color=base.GRID, linewidth=0.6)
    ax.set_title("Paired task shift", fontsize=9)


def plot_subject_roi_task_matrix(
    ax: plt.Axes,
    subjects: pd.DataFrame,
    task_name: str,
    *,
    show_xlabels: bool,
    show_group_headers: bool,
) -> mpl.image.AxesImage:
    """Render one participant-by-ROI task facet on the common display scale."""

    subject_order = ["subj01", "subj02", "subj03", "subj04"]
    frame = subjects[subjects["task"].eq(task_name)]
    pivot = frame.pivot(index="subject_id", columns="roi", values="spearman_rho").loc[
        subject_order, base.ROI_ORDER
    ]
    if pivot.shape != (4, 15) or pivot.isna().any().any():
        raise RuntimeError(f"Incomplete {task_name} participant-by-ROI matrix: {pivot.shape}")
    heatmap = ax.imshow(
        pivot.to_numpy(),
        cmap="viridis",
        vmin=-0.10,
        vmax=0.95,
        aspect="auto",
    )
    if show_xlabels:
        ax.set_xticks(
            np.arange(len(base.ROI_ORDER)),
            base.ROI_ORDER,
            rotation=40,
            ha="right",
        )
    else:
        ax.set_xticks(np.arange(len(base.ROI_ORDER)), [])
    ax.set_yticks(np.arange(4), ["P1", "P2", "P3", "P4"])
    ax.set_ylabel("Free viewing" if task_name == "freeview" else "Target search", labelpad=7)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = float(pivot.iloc[row, column])
            color = "white" if heatmap.norm(value) > 0.49 else base.TEXT
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=5.8,
            )
    for boundary in (4.5, 8.5, 10.5):
        ax.axvline(boundary, color="white", linewidth=1.7)
    if show_group_headers:
        top = ax.secondary_xaxis("top")
        top.set_xticks([2.0, 6.5, 9.5, 12.5], [label for label, _ in ROI_GROUPS])
        top.tick_params(axis="x", length=0, pad=2, labelsize=7.0)
        top.spines["top"].set_visible(False)
    return heatmap


def render_subject_roi_task_panel(
    root: Path,
    subjects: pd.DataFrame,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.2), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.93, bottom=0.18, top=0.84, hspace=0.08)
    heatmap = plot_subject_roi_task_matrix(
        axes[0], subjects, "freeview", show_xlabels=False, show_group_headers=True
    )
    plot_subject_roi_task_matrix(
        axes[1], subjects, "search", show_xlabels=True, show_group_headers=False
    )
    fig.suptitle("Task-specific layer-wise gaze–brain alignment", fontsize=12, y=0.985)
    colorbar_axis = fig.add_axes([0.945, 0.22, 0.015, 0.55])
    colorbar = fig.colorbar(heatmap, cax=colorbar_axis, orientation="vertical")
    colorbar.set_ticks([-0.1, 0.2, 0.5, 0.8])
    colorbar.set_label("Spearman $\\rho$", labelpad=4)
    save_panel(
        fig,
        root,
        "figure3_c_subject_system_depth_correspondence",
        dpi,
        formats,
        outputs,
    )


def plot_model_landscape(ax: plt.Axes, model_scores: pd.DataFrame) -> None:
    x = model_scores["behavior_score"].to_numpy(dtype=float)
    y = model_scores["neural_mean_four_composites"].to_numpy(dtype=float)
    rho = float(spearmanr(x, y).statistic)
    ax.scatter(x, y, s=38, color="#8D97A2", edgecolor="white", linewidth=0.55, zorder=3)
    adaptive = model_scores[model_scores["model_id"].eq("adaptivenn_deit_small")].iloc[0]
    ax.scatter(
        adaptive["behavior_score"],
        adaptive["neural_mean_four_composites"],
        s=62,
        marker="D",
        facecolor="white",
        edgecolor="#59626C",
        linewidth=1.2,
        zorder=4,
    )
    short_labels = {
        "vit_small_patch14_dinov2": "DINOv2",
        "vit_base_patch16_clip_224": "OpenCLIP",
        "siglip_base_patch16": "SigLIP",
        "dinov3_small_patch16": "DINOv3",
        "deit_small_static": "DeiT-S",
        "vit_base_patch16_224": "ViT-B/16",
        "tome_deit_small_r13": "ToMe",
        "dynamicvit_deit_small_keep_0_7": "DynamicViT",
        "convnext_tiny": "ConvNeXt-T",
        "swinv2_tiny_window8_256": "SwinV2-T",
        "resnet50": "ResNet-50",
        "mambavision_t": "MambaVision-T",
        "swin_tiny_patch4_window7_224": "Swin-T",
        "hiera_tiny": "Hiera-T",
        "adaptivenn_deit_small": "AdaptiveNN",
    }

    # The values are frozen, so use a deterministic, point-local label layout.
    # This keeps every model identifiable without turning the panel into two
    # remote label columns crossed by long leader lines.
    label_layout = {
        "adaptivenn_deit_small": (0.278, 0.4105, "left"),
        "hiera_tiny": (0.337, 0.3570, "right"),
        "convnext_tiny": (0.390, 0.3515, "left"),
        "swin_tiny_patch4_window7_224": (0.359, 0.3695, "right"),
        "swinv2_tiny_window8_256": (0.387, 0.3745, "left"),
        "mambavision_t": (0.370, 0.3795, "right"),
        "resnet50": (0.387, 0.3870, "left"),
        "dynamicvit_deit_small_keep_0_7": (0.483, 0.3860, "right"),
        "vit_base_patch16_224": (0.497, 0.3902, "right"),
        "dinov3_small_patch16": (0.513, 0.3920, "left"),
        "deit_small_static": (0.497, 0.3972, "right"),
        "vit_base_patch16_clip_224": (0.519, 0.3995, "left"),
        "tome_deit_small_r13": (0.485, 0.4045, "right"),
        "vit_small_patch14_dinov2": (0.526, 0.4065, "left"),
        "siglip_base_patch16": (0.513, 0.4210, "left"),
    }
    for _, row in model_scores.iterrows():
        model_id = str(row["model_id"])
        label_x, label_y, horizontal_alignment = label_layout[model_id]
        point = (
            float(row["behavior_score"]),
            float(row["neural_mean_four_composites"]),
        )
        ax.annotate(
            short_labels[model_id],
            xy=point,
            xytext=(label_x, label_y),
            textcoords="data",
            ha=horizontal_alignment,
            va="center",
            fontsize=6.7,
            color=base.TEXT,
            arrowprops={
                "arrowstyle": "-",
                "color": "#AAB1B9",
                "linewidth": 0.48,
                "shrinkA": 1.2,
                "shrinkB": 2.2,
            },
            zorder=4,
        )
    ax.text(
        0.04,
        0.025,
        f"Spearman $\\rho$ = {rho:.2f}",
        transform=ax.transAxes,
        va="bottom",
        fontsize=7.6,
    )
    ax.set_xlabel("Fixation information gain (bits/fixation)")
    ax.set_ylabel("Mean held-out cortical prediction (Pearson $r$)")
    ax.set_xlim(0.245, 0.548)
    ax.set_ylim(0.348, 0.424)
    ax.grid(color=base.GRID, linewidth=0.6)
    ax.set_title("Behavioral and neural prediction across all models")


def plot_centered_stage_relation(
    ax: plt.Axes,
    layers: pd.DataFrame,
    region: str,
) -> None:
    neural_column = base.SYSTEM_COLUMNS[region]
    x = layers["behavior_centered_within_model"].to_numpy(dtype=float)
    centered_neural = layers[neural_column] - layers.groupby("model_id")[
        neural_column
    ].transform("mean")
    y = centered_neural.to_numpy(dtype=float)
    anchors = layers["anchor_number"].to_numpy(dtype=int)
    for _, frame in layers.groupby("model_id"):
        frame = frame.sort_values("anchor_number")
        local_x = frame["behavior_centered_within_model"].to_numpy(dtype=float)
        local_y = (
            frame[neural_column]
            - frame.groupby("model_id")[neural_column].transform("mean")
        ).to_numpy(dtype=float)
        ax.plot(local_x, local_y, color="#BBC1C8", linewidth=0.65, alpha=0.55, zorder=1)
    for anchor in range(1, 5):
        mask = anchors == anchor
        ax.scatter(
            x[mask],
            y[mask],
            s=27,
            color=ANCHOR_PALETTE[anchor - 1],
            alpha=0.84,
            edgecolors="white",
            linewidths=0.35,
            zorder=2,
        )
    rho = float(spearmanr(x, y).statistic)
    ax.axhline(0, color="#A7ADB4", linewidth=0.7)
    ax.axvline(0, color="#A7ADB4", linewidth=0.7)
    ax.text(0.04, 0.94, f"$\\rho$ = {rho:.3f}", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_title(base.SYSTEM_LABELS[region])
    ax.set_xlabel("Stage's fixation score relative to its model average")
    ax.set_ylabel("Stage's neural score relative to its model average")
    ax.set_xlim(-0.28, 0.25)
    ax.set_ylim(-0.11, 0.08)
    ax.grid(color=base.GRID, linewidth=0.5)


def render_roi_task_panel(
    root: Path,
    roi: pd.DataFrame,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    fig, values_ax = plt.subplots(figsize=(6.6, 5.3), layout="constrained")
    plot_roi_task_pairs(values_ax, roi)
    save_panel(
        fig,
        root,
        "figure2_e_task_redistribution_individual_rois",
        dpi,
        formats,
        outputs,
    )


def render_centered_stage_panel(
    root: Path,
    layers: pd.DataFrame,
    region: str,
    index: int,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.45), layout="constrained")
    plot_centered_stage_relation(ax, layers, region)
    cmap = ListedColormap(ANCHOR_PALETTE)
    norm = BoundaryNorm(np.arange(0.5, 5.5, 1.0), cmap.N)
    scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    colorbar = fig.colorbar(
        scalar,
        ax=ax,
        orientation="horizontal",
        ticks=[1, 2, 3, 4],
        fraction=0.065,
        pad=0.11,
        aspect=32,
    )
    colorbar.ax.set_xticklabels(["Earliest", "2", "3", "Latest"])
    colorbar.set_label("Representation stage")
    save_panel(
        fig,
        root,
        f"figure4_d{index}_centered_{region}",
        dpi,
        formats,
        outputs,
    )


def derive_subject_roi_correspondence(
    layers: pd.DataFrame,
    neural_roi: pd.DataFrame,
    subject_composites: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Derive the descriptive full-ROI display from frozen representation rows."""

    behavior = layers[["model_id", "representation_id", "behavior_score"]].drop_duplicates()
    if len(behavior) != 60:
        raise RuntimeError(f"Expected 60 primary model-stage behavior rows, found {len(behavior)}")
    neural = neural_roi[
        [
            "model_id",
            "representation_id",
            "subject_id",
            "roi",
            "roi_composite",
            "raw_pearson_r",
        ]
    ].copy()
    joined = behavior.merge(
        neural,
        on=["model_id", "representation_id"],
        how="inner",
        validate="one_to_many",
    )
    expected_rows = 15 * 4 * 4 * len(base.ROI_ORDER)
    if len(joined) != expected_rows:
        raise RuntimeError(f"Full-ROI subject join changed: {len(joined)} != {expected_rows}")
    joined["behavior_centered"] = joined["behavior_score"] - joined.groupby("model_id")[
        "behavior_score"
    ].transform("mean")
    joined["neural_centered"] = joined["raw_pearson_r"] - joined.groupby(
        ["model_id", "subject_id", "roi"]
    )["raw_pearson_r"].transform("mean")

    rows: list[dict[str, Any]] = []
    for (subject_id, roi), frame in joined.groupby(["subject_id", "roi"], sort=True):
        rows.append(
            {
                "subject_id": str(subject_id),
                "roi": str(roi),
                "spearman_rho": float(
                    spearmanr(frame["behavior_centered"], frame["neural_centered"]).statistic
                ),
                "n_models": int(frame["model_id"].nunique()),
                "n_anchor_rows": int(len(frame)),
                "inference_status": "descriptive_subject_diagnostic_only",
            }
        )
    result = pd.DataFrame(rows)
    if len(result) != 4 * len(base.ROI_ORDER):
        raise RuntimeError(f"Expected 60 participant-ROI cells, found {len(result)}")
    if set(result["n_models"]) != {15} or set(result["n_anchor_rows"]) != {60}:
        raise RuntimeError("Participant-ROI display cells no longer contain 15 models x 4 stages")

    composite_rows: list[dict[str, Any]] = []
    collapsed = (
        joined.groupby(
            ["model_id", "representation_id", "subject_id", "roi_composite"],
            as_index=False,
        )
        .agg(behavior_score=("behavior_score", "first"), raw_pearson_r=("raw_pearson_r", "mean"))
    )
    collapsed["behavior_centered"] = collapsed["behavior_score"] - collapsed.groupby(
        "model_id"
    )["behavior_score"].transform("mean")
    collapsed["neural_centered"] = collapsed["raw_pearson_r"] - collapsed.groupby(
        ["model_id", "subject_id", "roi_composite"]
    )["raw_pearson_r"].transform("mean")
    for (subject_id, region), frame in collapsed.groupby(["subject_id", "roi_composite"]):
        composite_rows.append(
            {
                "subject_id": str(subject_id),
                "region": str(region),
                "spearman_rho": float(
                    spearmanr(frame["behavior_centered"], frame["neural_centered"]).statistic
                ),
            }
        )
    reconstructed = pd.DataFrame(composite_rows)
    reference = subject_composites[["subject_id", "region", "spearman_rho"]].copy()
    check = reconstructed.merge(
        reference,
        on=["subject_id", "region"],
        suffixes=("_reconstructed", "_reference"),
        validate="one_to_one",
    )
    maximum_error = float(
        np.max(
            np.abs(
                check["spearman_rho_reconstructed"].to_numpy(dtype=float)
                - check["spearman_rho_reference"].to_numpy(dtype=float)
            )
        )
    )
    if len(check) != 16 or maximum_error > 1e-12:
        raise RuntimeError(
            f"Full-ROI derivation failed the frozen four-system check: n={len(check)}, "
            f"max_error={maximum_error}"
        )
    audit = {
        "participant_roi_cells": int(len(result)),
        "participants": int(result["subject_id"].nunique()),
        "rois": int(result["roi"].nunique()),
        "models_per_cell": 15,
        "stages_per_model": 4,
        "rows_per_cell": 60,
        "frozen_composite_cells_reconstructed": int(len(check)),
        "maximum_absolute_composite_reconstruction_error": maximum_error,
        "scientific_result_changed": False,
        "inference_status": "descriptive_subject_diagnostic_only",
    }
    return result, audit


def derive_task_subject_roi_correspondence(
    task_representation: pd.DataFrame,
    neural_roi: pd.DataFrame,
    roi_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Derive matched free-view/search participant matrices from retained scores."""

    behavior = task_representation[
        task_representation["preprocessing_profile"].eq("canonical_letterbox_14x14")
        & task_representation["horizon"].eq("full")
        & task_representation["target_status"].eq("target_present")
    ][
        [
            "model_id",
            "representation_id",
            "freeview_raw_information_gain",
            "search_raw_information_gain",
        ]
    ].copy()
    if len(behavior) != 60 or behavior[["model_id", "representation_id"]].duplicated().any():
        raise RuntimeError(
            f"Expected 60 unique matched-task representation rows, found {len(behavior)}"
        )
    behavior = behavior.rename(
        columns={
            "freeview_raw_information_gain": "freeview_score",
            "search_raw_information_gain": "search_score",
        }
    )
    neural = neural_roi[
        ["model_id", "representation_id", "subject_id", "roi", "mean_raw_pearson_r"]
    ].copy()
    joined = behavior.merge(
        neural,
        on=["model_id", "representation_id"],
        how="inner",
        validate="one_to_many",
    )
    expected_rows = 15 * 4 * 4 * len(base.ROI_ORDER)
    if len(joined) != expected_rows:
        raise RuntimeError(f"Matched-task subject join changed: {len(joined)} != {expected_rows}")
    for task_name in ("freeview", "search"):
        score = f"{task_name}_score"
        joined[f"{task_name}_centered"] = joined[score] - joined.groupby("model_id")[
            score
        ].transform("mean")
    joined["neural_centered"] = joined["mean_raw_pearson_r"] - joined.groupby(
        ["model_id", "subject_id", "roi"]
    )["mean_raw_pearson_r"].transform("mean")

    rows: list[dict[str, Any]] = []
    for (subject_id, roi), frame in joined.groupby(["subject_id", "roi"], sort=True):
        for task_name in ("freeview", "search"):
            rows.append(
                {
                    "task": task_name,
                    "subject_id": str(subject_id),
                    "roi": str(roi),
                    "spearman_rho": float(
                        spearmanr(
                            frame[f"{task_name}_centered"], frame["neural_centered"]
                        ).statistic
                    ),
                    "n_models": int(frame["model_id"].nunique()),
                    "n_anchor_rows": int(len(frame)),
                    "inference_status": "descriptive_subject_localization",
                }
            )
    result = pd.DataFrame(rows)
    if len(result) != 2 * 4 * len(base.ROI_ORDER):
        raise RuntimeError(f"Expected 120 task-participant-ROI cells, found {len(result)}")
    if set(result["n_models"]) != {15} or set(result["n_anchor_rows"]) != {60}:
        raise RuntimeError("Task participant cells no longer contain 15 models x 4 stages")

    group = (
        joined.groupby(["model_id", "representation_id", "roi"], as_index=False)
        .agg(
            freeview_score=("freeview_score", "first"),
            search_score=("search_score", "first"),
            mean_raw_pearson_r=("mean_raw_pearson_r", "mean"),
        )
    )
    for task_name in ("freeview", "search"):
        score = f"{task_name}_score"
        group[f"{task_name}_centered"] = group[score] - group.groupby("model_id")[
            score
        ].transform("mean")
    group["neural_centered"] = group["mean_raw_pearson_r"] - group.groupby(
        ["model_id", "roi"]
    )["mean_raw_pearson_r"].transform("mean")
    checks: list[dict[str, Any]] = []
    reference = roi_reference.set_index("roi")
    for roi, frame in group.groupby("roi"):
        checks.append(
            {
                "roi": str(roi),
                "freeview": float(
                    spearmanr(frame["freeview_centered"], frame["neural_centered"]).statistic
                ),
                "search": float(
                    spearmanr(frame["search_centered"], frame["neural_centered"]).statistic
                ),
                "freeview_reference": float(reference.loc[roi, "freeview_spearman_rho"]),
                "search_reference": float(reference.loc[roi, "search_spearman_rho"]),
            }
        )
    check = pd.DataFrame(checks)
    maximum_error = float(
        max(
            np.max(np.abs(check["freeview"] - check["freeview_reference"])),
            np.max(np.abs(check["search"] - check["search_reference"])),
        )
    )
    if len(check) != len(base.ROI_ORDER) or maximum_error > 1e-12:
        raise RuntimeError(
            "Task participant derivation failed the published group-level check: "
            f"n={len(check)}, max_error={maximum_error}"
        )
    audit = {
        "task_participant_roi_cells": int(len(result)),
        "tasks": 2,
        "participants": 4,
        "rois": len(base.ROI_ORDER),
        "models_per_cell": 15,
        "stages_per_model": 4,
        "rows_per_cell": 60,
        "matched_task_axis": "canonical full target-present raw information gain",
        "published_group_roi_cells_reconstructed": int(len(check) * 2),
        "maximum_absolute_group_reconstruction_error": maximum_error,
        "scientific_result_changed": False,
        "inference_status": "descriptive_subject_localization",
    }
    return result, audit


def render_local_panels(
    root: Path,
    *,
    image: np.ndarray,
    bbox: Sequence[float],
    free_points: np.ndarray,
    search_points: np.ndarray,
    free_density: np.ndarray,
    search_density: np.ndarray,
    deepgaze_density: np.ndarray,
    tables: Mapping[str, pd.DataFrame],
    associations: pd.DataFrame,
    task: pd.DataFrame,
    task_subject_rois: pd.DataFrame,
    neural_roi: pd.DataFrame,
    display: Mapping[str, Any],
    decisions: Mapping[str, Any],
    outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    dpi = int(display["png_dpi"])
    formats = tuple(str(item).lower() for item in display["output_formats"])
    example_label = str(decisions["example_image_display_label"])

    def free_fixations(ax: plt.Axes) -> None:
        base.draw_fixations(ax, image, free_points, base.FREEVIEW)
        ax.set_title(example_label)

    render_axis_panel(
        root,
        "figure1_a_example_freeview_fixations",
        (6.0, 4.0),
        free_fixations,
        dpi,
        formats,
        outputs,
    )

    def search_fixations(ax: plt.Axes) -> None:
        base.draw_fixations(ax, image, search_points, base.SEARCH, bbox)
        ax.set_title("Target search on the same image")

    render_axis_panel(
        root,
        "figure1_b_example_search_fixations",
        (6.0, 4.0),
        search_fixations,
        dpi,
        formats,
        outputs,
    )

    def source_image(ax: plt.Axes) -> None:
        base.image_axis(ax, image)
        base.draw_bbox(ax, bbox)
        ax.set_title(example_label)

    render_axis_panel(
        root,
        "figure2_a_example_image",
        (6.0, 4.0),
        source_image,
        dpi,
        formats,
        outputs,
    )

    def free_density_panel(ax: plt.Axes) -> None:
        base.draw_density(ax, image, free_density)
        ax.set_title("Human free-viewing density")

    render_axis_panel(
        root,
        "figure2_b1_human_freeview_density",
        (6.0, 4.0),
        free_density_panel,
        dpi,
        formats,
        outputs,
    )

    def search_density_panel(ax: plt.Axes) -> None:
        base.draw_density(ax, image, search_density, bbox)
        ax.set_title("Human target-search density")

    render_axis_panel(
        root,
        "figure2_b2_human_search_density",
        (6.0, 4.0),
        search_density_panel,
        dpi,
        formats,
        outputs,
    )

    task_surface_audit = render_task_stream_surface_panel(
        root,
        tables["roi_task"],
        dpi,
        formats,
        outputs,
    )
    render_roi_task_panel(
        root,
        tables["roi_task"],
        dpi,
        formats,
        outputs,
    )

    render_axis_panel(
        root,
        "figure3_b_neural_prediction_roi_distributions",
        (7.2, 5.5),
        lambda ax: base.plot_roi_distributions(ax, neural_roi),
        dpi,
        formats,
        outputs,
    )

    render_subject_roi_task_panel(
        root,
        task_subject_rois,
        dpi,
        formats,
        outputs,
    )
    render_axis_panel(
        root,
        "figure3_e_descriptive_model_landscape",
        (5.8, 4.6),
        lambda ax: plot_model_landscape(ax, tables["model"]),
        dpi,
        formats,
        outputs,
    )

    def dinov2_profile_panel(ax: plt.Axes) -> None:
        base.plot_dinov2_profile(ax, tables["layers"])
        twin = ax.figure.axes[-1]
        if len(ax.texts) == 4 and len(twin.texts) == 4:
            ax.texts[0].set_position((14, 10))
            twin.texts[0].set_position((-14, -14))
            ax.texts[-1].set_position((-14, 10))
            twin.texts[-1].set_position((14, -14))

    render_axis_panel(
        root,
        "figure4_a_dinov2_depth_profile",
        (6.3, 4.6),
        dinov2_profile_panel,
        dpi,
        formats,
        outputs,
    )
    render_axis_panel(
        root,
        "figure4_b_all_model_gaze_trajectories",
        (6.3, 4.5),
        lambda ax: base.plot_all_trajectories(
            ax,
            tables["layers"],
            "behavior_score",
            "Fixation IG (bits/fixation)",
            "All-model gaze trajectories",
            label_adaptivenn=True,
        ),
        dpi,
        formats,
        outputs,
    )
    render_axis_panel(
        root,
        "figure4_c_all_model_neural_trajectories",
        (6.3, 4.5),
        lambda ax: base.plot_all_trajectories(
            ax,
            tables["layers"],
            "neural_mean_four_composites",
            "Mean neural Pearson $r$",
            "All-model neural trajectories",
        ),
        dpi,
        formats,
        outputs,
    )

    for index, region in enumerate(base.SYSTEM_LABELS, start=1):
        render_centered_stage_panel(
            root,
            tables["layers"],
            region,
            index,
            dpi,
            formats,
            outputs,
        )

    canvas = base.letterbox_image(image)

    def deepgaze_source(ax: plt.Axes) -> None:
        base.image_axis(ax, canvas)
        ax.set_title(example_label)

    render_axis_panel(
        root,
        "optional_deepgaze_a_example_image",
        (4.6, 4.6),
        deepgaze_source,
        dpi,
        formats,
        outputs,
    )

    normalized_deepgaze = (
        deepgaze_density / deepgaze_density.max()
        if deepgaze_density.max() > 0
        else deepgaze_density
    )

    def deepgaze_prediction(ax: plt.Axes) -> None:
        base.image_axis(ax, canvas)
        alpha = np.clip(np.power(normalized_deepgaze, 0.60) * 0.84, 0.0, 0.84)
        ax.imshow(
            normalized_deepgaze,
            cmap="magma",
            alpha=alpha,
            extent=(0, 512, 512, 0),
            interpolation="bilinear",
        )
        ax.set_title("Complete DeepGaze IIE density")

    render_axis_panel(
        root,
        "optional_deepgaze_b_complete_system_density",
        (4.9, 4.8),
        deepgaze_prediction,
        dpi,
        formats,
        outputs,
    )
    return {"figure2d_task_surface": task_surface_audit}


def inventory_rows() -> list[dict[str, str]]:
    ready = [
        ("1A", "figure1_a_example_freeview_fixations", "Human free-viewing fixations"),
        ("1B", "figure1_b_example_search_fixations", "Human target-search fixations"),
        ("2A", "figure2_a_example_image", "Shared source image"),
        ("2B1", "figure2_b1_human_freeview_density", "Human free-viewing density"),
        ("2B2", "figure2_b2_human_search_density", "Human target-search density"),
        ("2D", "figure2_d_task_redistribution_cortical_systems", "Paired cortical task-alignment maps"),
        ("2E", "figure2_e_task_redistribution_individual_rois", "Individual-ROI task redistribution"),
        ("3B", "figure3_b_neural_prediction_roi_distributions", "Held-out neural prediction by ROI"),
        ("3C", "figure3_c_subject_system_depth_correspondence", "Task-specific participant by full-ROI alignment"),
        ("3E", "figure3_e_descriptive_model_landscape", "Descriptive model landscape"),
        ("4A", "figure4_a_dinov2_depth_profile", "DINOv2 depth profile"),
        ("4B", "figure4_b_all_model_gaze_trajectories", "All-model gaze trajectories"),
        ("4C", "figure4_c_all_model_neural_trajectories", "All-model neural trajectories"),
        ("4D1", "figure4_d1_centered_early_retinotopic", "Centered early-retinotopic relation"),
        ("4D2", "figure4_d2_centered_dorsal_lateral_parietal", "Centered dorsal/lateral/parietal relation"),
        ("4D3", "figure4_d3_centered_ventral_semantic", "Centered ventral relation"),
        ("4D4", "figure4_d4_centered_category_selective", "Centered category-selective relation"),
        ("DG-A", "optional_deepgaze_a_example_image", "Full-field benchmark input"),
        ("DG-B", "optional_deepgaze_b_complete_system_density", "Complete-system DeepGaze density"),
    ]
    rows = [
        {
            "panel_id": panel_id,
            "status": "local_ready",
            "output_stem": stem,
            "content": content,
            "next_action": "none",
        }
        for panel_id, stem, content in ready
    ]
    rows.extend(
        [
            {
                "panel_id": "1C",
                "status": "pending_display_rerun",
                "output_stem": "",
                "content": "Predicted cortical response for one held-out image",
                "next_action": "approved; replay one preselected neural cell and retain prediction array",
            },
            {
                "panel_id": "1D",
                "status": "pending_display_rerun",
                "output_stem": "",
                "content": "Measured cortical response paired to 1C",
                "next_action": "render with identical subject, surface, mask, and scale as 1C",
            },
            {
                "panel_id": "2C1",
                "status": "pending_display_rerun",
                "output_stem": "",
                "content": "DINOv2 blocks.2 fixation density",
                "next_action": "approved selected-image behavioral display replay",
            },
            {
                "panel_id": "2C2",
                "status": "pending_display_rerun",
                "output_stem": "",
                "content": "DINOv2 blocks.5 fixation density",
                "next_action": "approved selected-image behavioral display replay",
            },
            {
                "panel_id": "2C3",
                "status": "pending_display_rerun",
                "output_stem": "",
                "content": "DINOv2 blocks.8 fixation density",
                "next_action": "approved selected-image behavioral display replay",
            },
            {
                "panel_id": "2C4",
                "status": "pending_display_rerun",
                "output_stem": "",
                "content": "DINOv2 blocks.11 fixation density",
                "next_action": "approved selected-image behavioral display replay",
            },
            {
                "panel_id": "3A",
                "status": "pending_retrieval",
                "output_stem": "",
                "content": "Anatomical surface of held-out neural prediction accuracy",
                "next_action": "retrieve existing target-level score files; no fitting required",
            },
            {
                "panel_id": "3D",
                "status": "removed_by_design_decision",
                "output_stem": "",
                "content": "Compressed model-level versus within-model comparison",
                "next_action": "none; the two scientific questions remain in Figures 3E and 4D",
            },
            {
                "panel_id": "3F",
                "status": "removed_by_user_decision",
                "output_stem": "",
                "content": "Model-by-system numeric table",
                "next_action": "retain as manuscript table material, not a figure panel",
            },
        ]
    )
    return rows


def write_readme(
    root: Path,
    parent: Mapping[str, Any],
    decisions: Mapping[str, Any],
    outputs: list[dict[str, Any]],
) -> None:
    example = parent["representative_behavior_example"]
    text = f"""# Paper 1 standalone subfigure pack

Each locally supported panel is exported independently as a high-resolution PNG
and a vector PDF. Panel letters are present in filenames and the inventory only;
they are not drawn inside the images. The earlier composites remain internal
layout references and should not be used as publication artwork.

The displayed source is labeled **{decisions['example_image_display_label']}**.
Its COCO identifier ({example['image_id']}) is retained here for provenance but
does not appear inside the panels.

## Approved panels still awaiting material

- 1C/1D: predicted and measured cortical responses for the same held-out image;
  the literal pair is approved and requires one display-only neural replay.
- 2C1/2C2/2C3/2C4: DINOv2 `blocks.2`, `blocks.5`, `blocks.8`, and `blocks.11`
  densities for the selected image; these require the minimal behavioral display replay.
- 3A: anatomical held-out-correlation surface; retrieve existing target-score
  files, with no refitting.

No placeholder images are exported for these panels. They will be added only
when the correct underlying arrays are present.

## Removed panel

Figure 3's model-by-system table is excluded from this image pack. The exact
numbers remain available for a manuscript table.

No cluster was contacted, and the frozen scientific results were not changed.
"""
    path = root / "README.md"
    path.write_text(text, encoding="utf-8")
    outputs.append(base.output_record(root, path))


def current_pack_readme_text(
    root: Path,
    *,
    cortical_depth_ready: bool | None = None,
    behavioral_ready: bool | None = None,
) -> str:
    if cortical_depth_ready is None:
        cortical_depth_ready = all(
            (root / f"{stem}.{suffix}").is_file()
            for stem in (
                "figure2_f_dinov2_preferred_cortical_depth",
                "figure3_d1_dinov2_early_cortical_accuracy",
                "figure3_d2_dinov2_depth2_cortical_accuracy",
                "figure3_d3_dinov2_depth3_cortical_accuracy",
                "figure3_d4_dinov2_late_cortical_accuracy",
            )
            for suffix in ("png", "pdf")
        )
    if behavioral_ready is None:
        behavioral_ready = all(
            (root / f"figure2_c{depth}_p1.{suffix}").is_file()
            for depth in range(1, 5)
            for suffix in ("png", "pdf")
        )
    cortical_depth_text = (
        "Figure 2F is the large flattened preferred-depth map. Figures 3D1--3D4 "
        "show the four sampled DINOv2 depths with four compact inflated views in "
        "one row directly above the matched flattened pair. All four accuracy "
        "panels use the same Pearson-r color scale."
        if cortical_depth_ready
        else "Figure 2F and Figures 3D1--3D4 are approved and await local rendering "
        "from the already retained target-level score archive; no neural model rerun "
        "is required."
    )
    behavioral_text = (
        "Figures 2C1 through 2C4 contain the four sampled DINOv2 depths for the "
        "same ten representative images."
        if behavioral_ready
        else "Figures 2C1 through 2C4 await the bounded four-depth behavioral "
        "display replay. No placeholder is exported."
    )
    text = f"""# Paper 1 standalone subfigure pack

Each supported panel is stored independently as a high-resolution PNG and a
vector PDF. Panel identifiers remain in filenames and the inventory only; they
are not drawn into the artwork. All files remain bound to the frozen Paper 1
analysis bundle.

## Current design decisions

- Every panel retains one title but omits subtitles, panel letters, explanatory
  prose, and composition-level whitespace. The files are tightly cropped for
  manual assembly.
- Figure 2D places free-viewing and target-search alignment on paired flattened
  cortical maps using the seven non-overlapping Streams ROIs and one color scale.
- Figure 2E is one paired-dot plot showing both task-condition values for all 15
  ROIs on their natural correlation scale.
- Figure 3C presents matched free-viewing and target-search participant-by-ROI
  matrices. Each cell contains 15 models x 4 representation stages.
- The former compressed statistical Figure 3D is discarded. The 3D label is
  reassigned to four direct, layer-wise cortical accuracy displays.
- Every model is directly labeled in Figure 3E. AdaptiveNN remains neutrally
  marked and is also identified on its unusual Figure 4B depth trajectory.
- Figure 4D uses a discrete ordered representation-stage scale, common axes,
  and no DINOv2-specific rings.

## Neural surface panels

Figures 1C and 1D are the matched predicted and measured responses for the same
held-out NSD image, DINOv2 middle representation, subject, cortical vertices,
and fixed response scale. Figure 3A is the target-level held-out prediction-
accuracy surface. These panels use smooth-shaded inflated fsaverage views and
replace the former schematic projections in place.

{cortical_depth_text}

## Behavioral demonstration panels

{behavioral_text}

## Removed figure content

The former compressed Figure 3D and the Figure 3 model-by-system artwork are
excluded. Their underlying numerical values remain in the publication tables.

No frozen score was changed by these display replacements.
"""
    return text


def write_current_pack_readme(root: Path) -> None:
    (root / "README.md").write_text(current_pack_readme_text(root), encoding="utf-8")


def integrate_behavioral_display_replay(
    output_root: Path,
    *,
    config: Mapping[str, Any],
    config_path: Path,
    freeze_path: Path,
    freeze: Mapping[str, Any],
    bundle_id: str,
    replace: bool,
) -> dict[str, Any]:
    if not output_root.is_dir() or not (output_root / "manifest.json").is_file():
        raise FileNotFoundError(
            "The existing standalone-panel directory is required; no new output "
            "directory is created"
        )
    manifest_path = output_root / "manifest.json"
    inventory_path = output_root / "subfigure_inventory.csv"
    readme_path = output_root / "README.md"
    selection_path = output_root / "representative_image_selection.json"
    manifest = base.load_json(manifest_path)
    if (
        manifest.get("status") != "complete"
        or str(manifest.get("controlling_analysis_bundle_id")) != bundle_id
    ):
        raise RuntimeError("Existing standalone pack is not bound to the controlling bundle")
    base.verify_records(output_root, manifest["outputs"])

    protected_before: dict[str, str] = {}
    for stem in PROTECTED_NEURAL_SURFACE_STEMS:
        for suffix in ("png", "pdf"):
            path = output_root / f"{stem}.{suffix}"
            if not path.is_file():
                raise FileNotFoundError(path)
            protected_before[path.name] = base.sha256_file(path)

    final_panel_paths = {
        f"{stem}.{suffix}": output_root / f"{stem}.{suffix}"
        for _, stem, _, _ in BEHAVIORAL_REPLAY_PANEL_SPECS
        for suffix in config["display"]["output_formats"]
    }
    if not replace and any(path.exists() for path in final_panel_paths.values()):
        raise FileExistsError(
            "Figure 2C replay panels already exist; use --replace only for an "
            "intentional redraw"
        )

    selection = base.load_json(selection_path)
    image_path = Path(str(selection["image_path"]))
    if not image_path.is_file() or base.sha256_file(image_path) != str(
        selection["image_sha256"]
    ):
        raise RuntimeError("Representative source photograph changed")
    image = np.asarray(Image.open(image_path).convert("RGB"))
    bbox = [float(value) for value in selection["bbox_xywh"]]
    replay_metadata, replay_arrays, replay_audit = validate_behavioral_display_replay(
        output_root,
        freeze_path=freeze_path,
        freeze=freeze,
        bundle_id=bundle_id,
        selection=selection,
    )

    base.configure_matplotlib()
    formats = tuple(str(value).lower() for value in config["display"]["output_formats"])
    token = uuid.uuid4().hex
    staged_paths: list[Path] = []
    replacements: list[tuple[Path, Path]] = []
    with tempfile.TemporaryDirectory(
        prefix=".paper1_behavioral_replay_panels_", dir=PROJECT_ROOT
    ) as temporary_name:
        temporary = Path(temporary_name)
        rendered = render_behavioral_replay_panels(
            temporary,
            image=image,
            bbox=bbox,
            arrays=replay_arrays,
            shared_peak=float(replay_audit["shared_display_peak_probability_per_bin"]),
            dpi=int(config["display"]["png_dpi"]),
            formats=formats,
        )
        expected_rendered = set(final_panel_paths)
        observed_rendered = {str(record["path"]) for record in rendered}
        if observed_rendered != expected_rendered:
            raise RuntimeError(
                "Figure 2C output membership changed: "
                f"missing={sorted(expected_rendered - observed_rendered)}, "
                f"unexpected={sorted(observed_rendered - expected_rendered)}"
            )
        for name, destination in final_panel_paths.items():
            source = temporary / name
            staged = output_root / f".{name}.{token}.staged"
            with source.open("rb") as input_handle, staged.open("xb") as output_handle:
                shutil.copyfileobj(input_handle, output_handle)
            staged_paths.append(staged)
            replacements.append((staged, destination))

    inventory = pd.read_csv(inventory_path, keep_default_na=False)
    claim_examples_ready = (
        manifest.get("behavioral_claim_example_candidates", {}).get("status")
        == "local_ready"
    )
    if not claim_examples_ready:
        for panel_id, stem, layer, depth in BEHAVIORAL_REPLAY_PANEL_SPECS:
            rows = inventory["panel_id"].astype(str).eq(panel_id)
            if int(rows.sum()) != 1:
                raise RuntimeError(f"Expected one inventory row for {panel_id}")
            inventory.loc[
                rows, ["status", "output_stem", "content", "next_action"]
            ] = [
                "local_ready",
                stem,
                (
                    f"DINOv2 {depth} representation paired free-viewing and "
                    f"target-search fixation densities ({layer})"
                ),
                "none",
            ]
    inventory_staged = output_root / f".subfigure_inventory.csv.{token}.staged"
    inventory.to_csv(inventory_staged, index=False, lineterminator="\n")
    staged_paths.append(inventory_staged)
    replacements.append((inventory_staged, inventory_path))

    readme_text = current_pack_readme_text(output_root, behavioral_ready=True)
    readme_staged = output_root / f".README.md.{token}.staged"
    readme_staged.write_text(readme_text, encoding="utf-8")
    staged_paths.append(readme_staged)
    replacements.append((readme_staged, readme_path))

    output_records = {
        str(record["path"]): dict(record) for record in manifest["outputs"]
    }
    for name in final_panel_paths:
        staged = next(path for path, final in replacements if final.name == name)
        output_records[name] = output_record_from_staged(staged, name)
    output_records["subfigure_inventory.csv"] = output_record_from_staged(
        inventory_staged, "subfigure_inventory.csv"
    )
    output_records["README.md"] = output_record_from_staged(readme_staged, "README.md")

    panel_inventory = inventory.to_dict(orient="records")
    panel_stems = {
        panel_id: {
            "stem": stem,
            "layer": layer,
            "depth": depth,
            "conditions": ["free viewing", "target search"],
        }
        for panel_id, stem, layer, depth in BEHAVIORAL_REPLAY_PANEL_SPECS
    }
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["frozen_bundle_mutated"] = False
    manifest["cluster_access_performed"] = False
    manifest["cluster_asset_retrieval_performed_by_user"] = True
    manifest["cluster_job_submitted_for_figure2c"] = True
    manifest["decisions"] = dict(config["decisions"])
    manifest["panel_inventory"] = panel_inventory
    manifest["generator"] = file_record(Path(__file__).resolve())
    manifest["config"] = file_record(config_path)
    manifest["outputs"] = sorted_output_records(output_records)
    manifest["figure2_behavioral_display_replay"] = {
        "status": "local_ready",
        "display_only": True,
        "scientific_result_changed": False,
        "new_output_directory_created": False,
        "model": "DINOv2 ViT-S/14",
        "model_id": BEHAVIORAL_REPLAY_MODEL_ID,
        "preprocessing_profile": BEHAVIORAL_REPLAY_PROFILE,
        "primary_rank": BEHAVIORAL_REPLAY_PRIMARY_RANK,
        "selected_image": dict(replay_metadata["selected_image"]),
        "panel_stems": panel_stems,
        "display": {
            "paired_conditions_within_each_depth": True,
            "shared_absolute_density_scale_across_all_six_maps": True,
            "shared_peak_probability_per_64_by_64_bin": float(
                replay_audit["shared_display_peak_probability_per_bin"]
            ),
            "inverse_letterbox_projection_to_visible_photograph": True,
            "density_renormalized_after_projection": False,
            "embedded_panel_letters": False,
        },
        "validation": replay_audit["validation"],
        "density_validation": {
            "all_positive_finite_and_normalized": replay_audit[
                "all_density_arrays_positive_finite_and_normalized"
            ],
            "arrays": replay_audit["density_arrays"],
        },
        "replay_scope": dict(replay_metadata["replay_scope"]),
        "archive_sha256": replay_audit["archive_sha256"],
        "internal_files_sha256": replay_audit["internal_files_sha256"],
        "renderer": file_record(Path(__file__).resolve()),
    }
    for name in (
        BEHAVIORAL_REPLAY_ARCHIVE,
        BEHAVIORAL_REPLAY_ARCHIVE_SHA256,
        BEHAVIORAL_REPLAY_NPZ,
        BEHAVIORAL_REPLAY_JSON,
        BEHAVIORAL_REPLAY_INTERNAL_SHA256,
    ):
        add_or_replace_input(manifest, file_record(output_root / name))

    manifest_staged = output_root / f".manifest.json.{token}.staged"
    manifest_staged.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    staged_paths.append(manifest_staged)
    replacements.append((manifest_staged, manifest_path))

    try:
        for staged, destination in replacements:
            os.replace(base.io_path(staged), base.io_path(destination))
            if staged in staged_paths:
                staged_paths.remove(staged)
    finally:
        for staged in staged_paths:
            base.io_path(staged).unlink(missing_ok=True)

    protected_after = {
        name: base.sha256_file(output_root / name) for name in protected_before
    }
    if protected_after != protected_before:
        raise RuntimeError("A protected neural surface display changed during Figure 2C rendering")
    completed = base.load_json(manifest_path)
    base.verify_records(output_root, completed["outputs"])
    return completed["figure2_behavioral_display_replay"]


def integrate_behavioral_claim_examples(
    output_root: Path,
    *,
    config: Mapping[str, Any],
    config_path: Path,
    parent: Mapping[str, Any],
    freeze_path: Path,
    freeze: Mapping[str, Any],
    bundle_id: str,
    replace: bool,
) -> dict[str, Any]:
    """Add ten complete matched panel sets to the existing standalone directory."""

    if not output_root.is_dir() or not (output_root / "manifest.json").is_file():
        raise FileNotFoundError(
            "The existing standalone-panel directory is required; no new output "
            "directory is created"
        )
    manifest_path = output_root / "manifest.json"
    readme_path = output_root / "README.md"
    inventory_path = output_root / "subfigure_inventory.csv"
    manifest = base.load_json(manifest_path)
    if (
        manifest.get("status") != "complete"
        or str(manifest.get("controlling_analysis_bundle_id")) != bundle_id
    ):
        raise RuntimeError("Existing standalone pack is not bound to the controlling bundle")
    base.verify_records(output_root, manifest["outputs"])

    protected_before: dict[str, str] = {}
    for stem in PROTECTED_NEURAL_SURFACE_STEMS:
        for suffix in ("png", "pdf"):
            path = output_root / f"{stem}.{suffix}"
            if not path.is_file():
                raise FileNotFoundError(path)
            protected_before[path.name] = base.sha256_file(path)

    formats = tuple(str(value).lower() for value in config["display"]["output_formats"])
    final_panel_paths = {
        f"{stem}_p{panel_index}.{suffix}": output_root
        / f"{stem}_p{panel_index}.{suffix}"
        for panel_index, _, _ in BEHAVIORAL_CLAIM_IMAGES
        for stem, _ in BEHAVIORAL_CLAIM_PANEL_SPECS
        for suffix in formats
    }
    if not replace and any(path.exists() for path in final_panel_paths.values()):
        raise FileExistsError(
            "Ten-example candidate panels already exist; use --replace only for "
            "an intentional redraw"
        )

    replay_metadata, replay_arrays, replay_audit = validate_behavioral_claim_replay(
        output_root,
        freeze_path=freeze_path,
        freeze=freeze,
        bundle_id=bundle_id,
    )
    materials = load_claim_example_materials(parent, replay_metadata["selected_images"])
    if [int(item["panel_index"]) for item in materials] != list(range(1, 11)):
        raise RuntimeError("Local claim-example material order changed")

    base.configure_matplotlib()
    token = uuid.uuid4().hex
    staged_paths: list[Path] = []
    replacements: list[tuple[Path, Path]] = []
    with tempfile.TemporaryDirectory(
        prefix=".paper1_behavioral_claim_panels_", dir=PROJECT_ROOT
    ) as temporary_name:
        temporary = Path(temporary_name)
        rendered = render_behavioral_claim_example_panels(
            temporary,
            materials=materials,
            arrays=replay_arrays,
            shared_peaks=replay_audit["shared_display_peak_by_panel"],
            dpi=int(config["display"]["png_dpi"]),
            formats=formats,
        )
        expected_rendered = set(final_panel_paths)
        observed_rendered = {str(record["path"]) for record in rendered}
        if observed_rendered != expected_rendered:
            raise RuntimeError(
                "Ten-example output membership changed: "
                f"missing={sorted(expected_rendered - observed_rendered)}, "
                f"unexpected={sorted(observed_rendered - expected_rendered)}"
            )
        for name, destination in final_panel_paths.items():
            source = temporary / name
            staged = output_root / f".{name}.{token}.staged"
            with source.open("rb") as input_handle, base.io_path(staged).open(
                "xb"
            ) as output_handle:
                shutil.copyfileobj(input_handle, output_handle)
            staged_paths.append(staged)
            replacements.append((staged, destination))

    readme_staged = output_root / f".README.md.{token}.staged"
    readme_staged.write_text(
        current_pack_readme_text(output_root, behavioral_ready=True),
        encoding="utf-8",
    )
    staged_paths.append(readme_staged)
    replacements.append((readme_staged, readme_path))

    inventory = pd.read_csv(inventory_path, keep_default_na=False)
    inventory = inventory.loc[
        ~inventory["panel_id"].astype(str).isin(
            [panel_id for panel_id, _, _, _ in BEHAVIORAL_REPLAY_PANEL_SPECS]
        )
    ].copy()
    behavioral_rows = []
    for panel_id, _, layer, depth in BEHAVIORAL_REPLAY_PANEL_SPECS:
        panel_number = panel_id.removeprefix("2C")
        behavioral_rows.append(
            {
                "panel_id": panel_id,
                "status": "local_ready",
                "output_stem": f"figure2_c{panel_number}_p1",
                "content": (
                    f"DINOv2 {depth} prediction ({layer}); p1 is the inventory "
                    "example and p1--p10 are recorded in the candidate manifest"
                ),
                "next_action": "select one candidate during manuscript assembly",
            }
        )
    inventory = pd.concat([inventory, pd.DataFrame(behavioral_rows)], ignore_index=True)
    inventory_staged = output_root / f".subfigure_inventory.csv.{token}.staged"
    inventory.to_csv(inventory_staged, index=False, lineterminator="\n")
    staged_paths.append(inventory_staged)
    replacements.append((inventory_staged, inventory_path))

    output_records = {
        str(record["path"]): dict(record) for record in manifest["outputs"]
    }
    for name in final_panel_paths:
        staged = next(path for path, final in replacements if final.name == name)
        output_records[name] = output_record_from_staged(staged, name)
    output_records["README.md"] = output_record_from_staged(readme_staged, "README.md")
    output_records["subfigure_inventory.csv"] = output_record_from_staged(
        inventory_staged, "subfigure_inventory.csv"
    )

    selected_materials: list[dict[str, Any]] = []
    for spec, material in zip(
        replay_metadata["selected_images"], materials, strict=True
    ):
        panel_index = int(spec["panel_index"])
        selected_materials.append(
            {
                **dict(spec),
                "image_path": project_relative(Path(material["image_path"])),
                "image_sha256": str(material["image_sha256"]),
                "panel_stems": [
                    f"{stem}_p{panel_index}"
                    for stem, _ in BEHAVIORAL_CLAIM_PANEL_SPECS
                ],
            }
        )

    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["frozen_bundle_mutated"] = False
    manifest["cluster_access_performed"] = False
    manifest["cluster_asset_retrieval_performed_by_user"] = True
    manifest["cluster_job_submitted_for_behavioral_claim_examples"] = True
    manifest["generator"] = file_record(Path(__file__).resolve())
    manifest["config"] = file_record(config_path)
    manifest["panel_inventory"] = inventory.to_dict(orient="records")
    manifest["outputs"] = sorted_output_records(output_records)
    manifest["behavioral_claim_example_candidates"] = {
        "status": "local_ready",
        "display_only": True,
        "scientific_result_changed": False,
        "new_output_directory_created": False,
        "candidate_sets": 10,
        "panels_per_candidate": 9,
        "panel_files": int(len(final_panel_paths)),
        "selected_images": selected_materials,
        "selection": dict(replay_metadata["selection"]),
        "display": {
            "same_source_image_within_each_candidate_set": True,
            "embedded_panel_letters": False,
            "embedded_image_identifiers": False,
            "human_and_model_density_background": "contrast-adjusted_grayscale",
            "density_colormap": "magma",
            "density_alpha_gamma": 0.34,
            "maximum_density_alpha": 0.96,
            "model_density_scale": "shared_across_eight_maps_within_each_candidate",
            "model_density_scale_shared_across_different_candidates": False,
        },
        "validation": replay_audit["validation"],
        "density_validation": {
            "all_positive_finite_and_normalized": replay_audit[
                "all_density_arrays_positive_finite_and_normalized"
            ],
            "arrays": replay_audit["density_arrays"],
        },
        "archive_sha256": replay_audit["archive_sha256"],
        "internal_files_sha256": replay_audit["internal_files_sha256"],
        "renderer": file_record(Path(__file__).resolve()),
    }
    for name in (
        BEHAVIORAL_CLAIM_ARCHIVE,
        BEHAVIORAL_CLAIM_ARCHIVE_SHA256,
        BEHAVIORAL_CLAIM_NPZ,
        BEHAVIORAL_CLAIM_JSON,
        BEHAVIORAL_CLAIM_INTERNAL_SHA256,
    ):
        add_or_replace_input(manifest, file_record(output_root / name))
    for material in materials:
        add_or_replace_input(manifest, file_record(Path(material["image_path"])))
    add_or_replace_input(manifest, file_record(Path(__file__).resolve()))

    manifest_staged = output_root / f".manifest.json.{token}.staged"
    base.io_path(manifest_staged).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    staged_paths.append(manifest_staged)
    replacements.append((manifest_staged, manifest_path))
    try:
        for staged, destination in replacements:
            os.replace(base.io_path(staged), base.io_path(destination))
            if staged in staged_paths:
                staged_paths.remove(staged)
    finally:
        for staged in staged_paths:
            base.io_path(staged).unlink(missing_ok=True)

    protected_after = {
        name: base.sha256_file(output_root / name) for name in protected_before
    }
    if protected_after != protected_before:
        raise RuntimeError(
            "A protected neural surface display changed during ten-example rendering"
        )
    completed = base.load_json(manifest_path)
    base.verify_records(output_root, completed["outputs"])
    return completed["behavioral_claim_example_candidates"]


def load_primary_display_materials(
    parent: Mapping[str, Any],
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    """Load the existing representative behavioral and DeepGaze display inputs."""

    audit = parent["figure_asset_audit"]
    candidates = base.read_csv(resolve(audit["matched_images"]))
    example = parent["representative_behavior_example"]
    image_number = int(str(example["image_id"]))
    selected = candidates[
        pd.to_numeric(candidates["image_key"], errors="coerce").eq(image_number)
        & candidates["target_status"].eq(example["target_status"])
        & candidates["target_category"].eq(example["target_category"])
    ]
    if len(selected) != 1:
        raise RuntimeError("Representative behavior example is not unique")
    selected_row = selected.iloc[0]
    image_path = Path(str(selected_row["local_image_path"]))
    if not image_path.is_absolute():
        image_path = resolve(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    image = np.asarray(Image.open(image_path).convert("RGB"))
    bbox = [float(value) for value in json.loads(str(selected_row["bbox"]))]

    behavior = parent["behavioral_inputs"]
    freeview = base.read_csv(resolve(behavior["freeview_observations"]), low_memory=False)
    search = base.read_csv(resolve(behavior["search_observations"]), low_memory=False)
    freeview = freeview[
        pd.to_numeric(freeview["image_id"], errors="coerce").eq(image_number)
        & freeview["outer_role"].eq("test")
    ].copy()
    search = search[
        pd.to_numeric(search["image_id"], errors="coerce").eq(image_number)
        & search["outer_role"].eq("test")
        & search["target_status"].eq(example["target_status"])
        & search["target_category"].eq(example["target_category"])
    ].copy()
    if bool(behavior["search_correct_only"]):
        search = search[pd.to_numeric(search["correct"], errors="coerce").eq(1)].copy()
    exclude_initial = bool(behavior["exclude_initial_center_fixation"])
    free_points, _ = base.collect_points(freeview, exclude_initial)
    search_points, _ = base.collect_points(search, exclude_initial)
    coverage = {
        "freeview_observers": int(freeview["subject_id"].nunique()),
        "search_observers": int(search["subject_id"].nunique()),
        "freeview_fixations": int(len(free_points)),
        "search_fixations": int(len(search_points)),
    }
    expected_coverage = {
        "freeview_observers": int(example["expected_freeview_observers"]),
        "search_observers": int(example["expected_search_observers"]),
        "freeview_fixations": int(example["expected_freeview_post_initial_fixations"]),
        "search_fixations": int(example["expected_search_post_initial_fixations"]),
    }
    if coverage != expected_coverage:
        raise RuntimeError(
            f"Representative-image coverage changed: {coverage} != {expected_coverage}"
        )
    display = parent["display"]
    free_density = base.density_from_points(
        free_points,
        image.shape[1],
        image.shape[0],
        int(display["density_grid_short_axis"]),
        float(display["density_gaussian_sigma_fraction_short_axis"]),
    )
    search_density = base.density_from_points(
        search_points,
        image.shape[1],
        image.shape[0],
        int(display["density_grid_short_axis"]),
        float(display["density_gaussian_sigma_fraction_short_axis"]),
    )
    deepgaze_root = Path(str(freeze["deepgaze_import"]["inference_root"]))
    if not deepgaze_root.is_absolute():
        deepgaze_root = resolve(deepgaze_root)
    deepgaze_path = deepgaze_root / str(selected_row["deepgaze_map_path"])
    with np.load(deepgaze_path) as payload:
        deepgaze_density = np.asarray(
            payload["official_native_density_transfer"], dtype=np.float64
        )
    return {
        "image": image,
        "bbox": bbox,
        "free_points": free_points,
        "search_points": search_points,
        "free_density": free_density,
        "search_density": search_density,
        "deepgaze_density": deepgaze_density,
        "coverage": coverage,
        "image_path": image_path,
        "deepgaze_path": deepgaze_path,
    }


def render_design_replacements(
    root: Path,
    *,
    model_scores: pd.DataFrame,
    layers: pd.DataFrame,
    task: pd.DataFrame,
    roi_task: pd.DataFrame,
    task_subject_rois: pd.DataFrame,
    dpi: int,
    formats: Sequence[str],
) -> None:
    outputs: list[dict[str, Any]] = []
    render_task_stream_surface_panel(
        root,
        roi_task,
        dpi,
        formats,
        outputs,
    )
    render_roi_task_panel(root, roi_task, dpi, formats, outputs)
    render_subject_roi_task_panel(
        root,
        task_subject_rois,
        dpi,
        formats,
        outputs,
    )
    render_axis_panel(
        root,
        "figure3_e_descriptive_model_landscape",
        (6.4, 4.8),
        lambda ax: plot_model_landscape(ax, model_scores),
        dpi,
        formats,
        outputs,
    )
    for index, region in enumerate(base.SYSTEM_LABELS, start=1):
        render_centered_stage_panel(root, layers, region, index, dpi, formats, outputs)
    expected = {
        f"{stem}.{suffix}"
        for stem in DESIGN_REPLACEMENT_STEMS
        for suffix in formats
    }
    observed = {record["path"] for record in outputs}
    if observed != expected:
        raise RuntimeError(
            f"Design replacement output mismatch: missing={sorted(expected - observed)}, "
            f"unexpected={sorted(observed - expected)}"
        )


def refresh_existing_design_panels(
    output_root: Path,
    *,
    config: Mapping[str, Any],
    config_path: Path,
    parent: Mapping[str, Any],
    freeze: Mapping[str, Any],
    publication_root: Path,
    neural_path: Path,
    task_representation_path: Path,
) -> dict[str, Any]:
    if not output_root.is_dir() or not (output_root / "manifest.json").is_file():
        raise FileNotFoundError(f"Existing standalone pack is required: {output_root}")
    manifest_path = output_root / "manifest.json"
    manifest = base.load_json(manifest_path)
    formats = tuple(str(item).lower() for item in config["display"]["output_formats"])
    replaceable_names = {
        f"{stem}.{suffix}" for stem in LOCAL_RENDER_STEMS for suffix in formats
    } | {"README.md", "subfigure_inventory.csv"}
    verify_outputs_except(output_root, manifest["outputs"], replaceable_names)

    protected_before: dict[str, str] = {}
    for stem in PROTECTED_NEURAL_SURFACE_STEMS:
        for suffix in ("png", "pdf"):
            path = output_root / f"{stem}.{suffix}"
            if not path.is_file():
                raise FileNotFoundError(path)
            protected_before[path.name] = base.sha256_file(path)

    model_scores = base.read_csv(publication_root / "table_01_primary_model_scores.csv")
    layers = base.read_csv(publication_root / "table_06_primary_layer_profiles.csv")
    associations = base.read_csv(publication_root / "table_04_cross_axis_associations.csv")
    associations = associations[
        associations["analysis_id"].eq(
            "coco__canonical__rank_128__fixation_weighted__rawr"
        )
    ].copy()
    task = base.read_csv(publication_root / "table_10_task_layer_influence.csv")
    task = task[
        task["analysis_id"].eq("canonical__full__target_present__raw_ig")
        & task["deletion_type"].eq("none")
        & task["region"].isin(base.SYSTEM_LABELS)
    ].copy()
    roi_task = base.read_csv(
        publication_root / "table_12_task_individual_roi_layer_localization.csv"
    )
    neural_roi = base.read_csv(neural_path, low_memory=False)
    neural_roi = neural_roi[
        neural_roi["preprocessing_profile"].eq("canonical_letterbox_14x14")
        & neural_roi["stratum"].eq("confirmatory")
        & neural_roi["roi"].isin(base.ROI_ORDER)
    ].copy()
    task_representation = base.read_csv(task_representation_path, low_memory=False)
    task_subject_rois, task_subject_roi_audit = derive_task_subject_roi_correspondence(
        task_representation, neural_roi, roi_task
    )
    materials = load_primary_display_materials(parent, freeze)
    tables = {
        "model": model_scores,
        "layers": layers,
        "roi_task": roi_task,
    }

    base.configure_matplotlib()
    token = uuid.uuid4().hex
    staged_files: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(
        prefix=".paper1_figure_replacement_",
        dir=PROJECT_ROOT,
    ) as temporary_name:
        temporary = Path(temporary_name)
        render_audit = render_local_panels(
            temporary,
            image=np.asarray(materials["image"]),
            bbox=materials["bbox"],
            free_points=np.asarray(materials["free_points"]),
            search_points=np.asarray(materials["search_points"]),
            free_density=np.asarray(materials["free_density"]),
            search_density=np.asarray(materials["search_density"]),
            deepgaze_density=np.asarray(materials["deepgaze_density"]),
            tables=tables,
            associations=associations,
            task=task,
            task_subject_rois=task_subject_rois,
            neural_roi=neural_roi,
            display=config["display"],
            decisions=config["decisions"],
            outputs=[],
        )
        rendered = {
            path.name for path in temporary.iterdir() if path.suffix in {".png", ".pdf"}
        }
        expected = {
            f"{stem}.{suffix}" for stem in LOCAL_RENDER_STEMS for suffix in formats
        }
        if rendered != expected:
            raise RuntimeError(
                f"Complete local redraw mismatch: missing={sorted(expected - rendered)}, "
                f"unexpected={sorted(rendered - expected)}"
            )
        for stem in LOCAL_RENDER_STEMS:
            for suffix in formats:
                source = temporary / f"{stem}.{suffix}"
                staged = output_root / f".{source.name}.{token}.staged"
                staged_io = base.io_path(staged)
                if staged_io.exists():
                    raise FileExistsError(f"Unexpected stale replacement file: {staged}")
                with source.open("rb") as input_handle, staged_io.open("xb") as output_handle:
                    shutil.copyfileobj(input_handle, output_handle)
                staged_files[source.name] = staged

    inventory_path = output_root / "subfigure_inventory.csv"
    inventory = pd.read_csv(inventory_path, keep_default_na=False)
    inventory_updates = {
        "2D": (
            "local_ready",
            "figure2_d_task_redistribution_cortical_systems",
            "Paired free-viewing and target-search cortical maps across seven Streams ROIs",
            "none",
        ),
        "2E": (
            "local_ready",
            "figure2_e_task_redistribution_individual_rois",
            "Direct paired task-condition values across all 15 ROIs",
            "none",
        ),
        "3C": (
            "local_ready",
            "figure3_c_subject_system_depth_correspondence",
            "Matched free-viewing and target-search participant-by-ROI matrices",
            "none",
        ),
        "3E": (
            "local_ready",
            "figure3_e_descriptive_model_landscape",
            "Complete 15-model behavioral and neural landscape",
            "none",
        ),
    }
    for panel_id, (status, stem, content, next_action) in inventory_updates.items():
        mask = inventory["panel_id"].eq(panel_id)
        if int(mask.sum()) != 1:
            raise RuntimeError(f"Inventory row {panel_id} is not unique")
        inventory.loc[mask, ["status", "output_stem", "content", "next_action"]] = [
            status,
            stem,
            content,
            next_action,
        ]
    inventory_staged = output_root / f".subfigure_inventory.csv.{token}.staged"
    inventory.to_csv(inventory_staged, index=False, lineterminator="\n")
    staged_files["subfigure_inventory.csv"] = inventory_staged
    readme_staged = output_root / f".README.md.{token}.staged"
    readme_staged.write_text(current_pack_readme_text(output_root), encoding="utf-8")
    staged_files["README.md"] = readme_staged

    protected_after = {
        name: base.sha256_file(output_root / name) for name in protected_before
    }
    if protected_after != protected_before:
        raise RuntimeError("A protected neural surface display changed during figure replacement")

    adaptive = model_scores[model_scores["model_id"].eq("adaptivenn_deit_small")]
    if len(adaptive) != 1:
        raise RuntimeError("AdaptiveNN is not represented exactly once in the complete model panel")
    keep = model_scores["model_id"].ne("adaptivenn_deit_small")
    all_model_rho = float(
        spearmanr(model_scores["behavior_score"], model_scores["neural_mean_four_composites"]).statistic
    )
    without_adaptive_rho = float(
        spearmanr(
            model_scores.loc[keep, "behavior_score"],
            model_scores.loc[keep, "neural_mean_four_composites"],
        ).statistic
    )
    adaptive_row = adaptive.iloc[0]

    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["decisions"] = dict(config["decisions"])
    manifest["figure3_model_vs_depth_summary"] = "removed_from_figure"
    manifest["generator"] = {
        "path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": base.sha256_file(Path(__file__).resolve()),
    }
    manifest["config"] = {
        "path": str(config_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": base.sha256_file(config_path),
    }
    for input_path in (
        task_representation_path,
        Path(materials["image_path"]),
        Path(materials["deepgaze_path"]),
        resolve("data/raw/nsd_algonauts/fsaverage_display_geometry.npz"),
        resolve("data/raw/nsd_algonauts/fsaverage_display_geometry_manifest.json"),
        resolve("data/raw/nsd_algonauts/subj01/roi_masks/mapping_streams.npy"),
        resolve("data/raw/nsd_algonauts/subj01/roi_masks/lh.streams_fsaverage_space.npy"),
        resolve("data/raw/nsd_algonauts/subj01/roi_masks/rh.streams_fsaverage_space.npy"),
        Path(__file__).resolve(),
    ):
        add_or_replace_input(manifest, input_file_record(Path(input_path)))
    manifest["panel_inventory"] = inventory.fillna("").to_dict(orient="records")
    manifest["figure_design_replacement"] = {
        "status": "complete",
        "replacement_not_parallel_version": True,
        "scientific_values_changed": False,
        "new_output_directory_created": False,
        "compact_export_standard": {
            "titles_retained": True,
            "subtitles_removed": True,
            "embedded_panel_letters": False,
            "tight_crop_padding_inches": 0.02,
        },
        "figure2d": {
            "display": "paired_flattened_stream_roi_task_maps_shared_scale",
            **dict(render_audit["figure2d_task_surface"]),
        },
        "figure2e": "single_paired_roi_dot_plot",
        "figure3c": task_subject_roi_audit,
        "figure3d": (
            "former compressed statistical panel removed; label reserved for "
            "four direct DINOv2 cortical-depth accuracy maps"
        ),
        "figure3e": {
            "complete_frozen_model_panel_retained": True,
            "models": int(len(model_scores)),
            "all_model_spearman_rho": all_model_rho,
            "descriptive_rho_without_adaptivenn_not_used_for_claim": without_adaptive_rho,
            "adaptivenn_behavior_score": float(adaptive_row["behavior_score"]),
            "adaptivenn_neural_score": float(adaptive_row["neural_mean_four_composites"]),
            "adaptivenn_display": "neutral_open_marker",
            "all_models_directly_labeled": True,
        },
        "figure4b_adaptivenn_directly_labeled": True,
        "figure4d": "discrete_stage_scale_common_axes_no_model_highlight",
        "neural_surface_assets_unchanged": protected_after,
    }
    previous_output_paths = [str(record["path"]) for record in manifest["outputs"]]
    retained_output_paths = [
        path
        for path in previous_output_paths
        if Path(path).stem not in set(REMOVED_DESIGN_STEMS)
    ]
    manifest["outputs"] = []
    for path in retained_output_paths:
        if path in staged_files:
            manifest["outputs"].append(
                output_record_from_staged(staged_files[path], path)
            )
        else:
            manifest["outputs"].append(
                base.output_record(output_root, output_root / path)
            )
    manifest_staged = output_root / f".manifest.json.{token}.staged"
    manifest_staged.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    staged_files["manifest.json"] = manifest_staged
    try:
        for name, staged in staged_files.items():
            os.replace(base.io_path(staged), base.io_path(output_root / name))
    finally:
        for staged in staged_files.values():
            base.io_path(staged).unlink(missing_ok=True)

    for stem in REMOVED_DESIGN_STEMS:
        for suffix in formats:
            path = output_root / f"{stem}.{suffix}"
            if path.exists():
                path.unlink()
    base.verify_records(output_root, manifest["outputs"])
    return manifest["figure_design_replacement"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/paper1_preliminary_subfigures_local_v1.yaml"),
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--refresh-design-panels",
        action="store_true",
        help=(
            "Replace all locally rendered image and chart panels under the compact "
            "export standard; preserve the separate neural surfaces byte-for-byte."
        ),
    )
    parser.add_argument(
        "--integrate-behavioral-replay",
        action="store_true",
        help=(
            "Validate the downloaded behavioral display replay and add only "
            "Figures 2C1--2C4 to the existing standalone pack."
        ),
    )
    parser.add_argument(
        "--integrate-behavioral-claim-examples",
        action="store_true",
        help=(
            "Validate the downloaded ten-example replay and render all nine "
            "requested p1--p10 panels in the existing standalone directory."
        ),
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Allow an intentional redraw of existing Figure 2C replay panels.",
    )
    args = parser.parse_args(argv)
    operations = sum(
        bool(value)
        for value in (
            args.refresh_design_panels,
            args.integrate_behavioral_replay,
            args.integrate_behavioral_claim_examples,
        )
    )
    if operations > 1:
        parser.error("Choose one in-place update operation at a time")
    if args.replace and not (
        args.integrate_behavioral_replay or args.integrate_behavioral_claim_examples
    ):
        parser.error("--replace applies only to a behavioral replay integration")

    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parent_config_path = resolve(config["parent_layout_config"])
    parent = yaml.safe_load(parent_config_path.read_text(encoding="utf-8"))

    controlling = config["controlling_analysis_bundle"]
    bundle_id = str(controlling["analysis_bundle_id"])
    if parent["controlling_analysis_bundle"]["analysis_bundle_id"] != bundle_id:
        raise RuntimeError("Parent layout and standalone panels use different bundles")
    freeze_path = resolve(controlling["manifest"])
    freeze = base.load_json(freeze_path)
    if str(freeze.get("analysis_bundle_id")) != bundle_id:
        raise RuntimeError("Controlling analysis bundle identity changed")

    # The two bounded replay integrations validate their own frozen tables and
    # existing-pack provenance. They do not depend on the separate figure-asset
    # audit, publication tables, or neural ROI table, so return before opening
    # those unrelated assets. This also keeps a display-only replacement from
    # inheriting local ACL requirements that have no bearing on its validity.
    output_root = resolve(args.output_root or config["output_root"])
    if args.integrate_behavioral_claim_examples:
        replay = integrate_behavioral_claim_examples(
            output_root,
            config=config,
            config_path=config_path,
            parent=parent,
            freeze_path=freeze_path,
            freeze=freeze,
            bundle_id=bundle_id,
            replace=bool(args.replace),
        )
        print(f"output_root={output_root.relative_to(PROJECT_ROOT)}")
        print(f"candidate_sets={replay['candidate_sets']}")
        print(f"panels_per_candidate={replay['panels_per_candidate']}")
        print("cluster_access_performed=false")
        return 0
    if args.integrate_behavioral_replay:
        replay = integrate_behavioral_display_replay(
            output_root,
            config=config,
            config_path=config_path,
            freeze_path=freeze_path,
            freeze=freeze,
            bundle_id=bundle_id,
            replace=bool(args.replace),
        )
        print(f"output_root={output_root.relative_to(PROJECT_ROOT)}")
        print("figure2c_panels=local_ready")
        print("new_output_directory_created=false")
        print("scientific_result_changed=false")
        print(
            "maximum_heldout_image_ig_absolute_error="
            f"{replay['validation']['maximum_observed_absolute_image_ig_error']:.3g}"
        )
        print("protected_neural_surface_assets_unchanged=true")
        print("cluster_access_performed=false")
        return 0

    publication = parent["publication_materials"]
    publication_root = resolve(publication["root"])
    publication_manifest_path = resolve(publication["manifest"])
    publication_manifest = base.load_json(publication_manifest_path)
    if publication_manifest.get("status") != "complete":
        raise RuntimeError("Publication materials are incomplete")
    if str(publication_manifest["controlling_input"]["bundle_id"]) != bundle_id:
        raise RuntimeError("Publication materials are bound to another bundle")
    if base.sha256_file(freeze_path) != str(
        publication_manifest["controlling_input"]["freeze_manifest_sha256"]
    ):
        raise RuntimeError("Freeze manifest changed after publication-table generation")
    base.verify_records(publication_root, publication_manifest["outputs"])

    audit = parent["figure_asset_audit"]
    audit_root = resolve(audit["root"])
    audit_manifest_path = resolve(audit["manifest"])
    audit_manifest = base.load_json(audit_manifest_path)
    if str(audit_manifest.get("controlling_analysis_bundle_id")) != bundle_id:
        raise RuntimeError("Figure-asset audit is bound to another bundle")
    if bool(audit_manifest.get("cluster_access_performed")):
        raise RuntimeError("Local-only audit unexpectedly records cluster access")
    base.verify_records(audit_root, audit_manifest["outputs"])

    neural_path = resolve(parent["neural_inputs"]["subject_roi"])
    neural_record = next(
        record
        for record in freeze["canonical_components"]["neural"]["files"]
        if record["path"] == neural_path.name
    )
    if base.sha256_file(neural_path) != str(neural_record["sha256"]):
        raise RuntimeError("Frozen neural ROI table changed")
    task_representation_path, _ = frozen_file_record(
        freeze, "task_analysis", "task_representation_axis.csv"
    )

    if args.refresh_design_panels:
        replacement = refresh_existing_design_panels(
            output_root,
            config=config,
            config_path=config_path,
            parent=parent,
            freeze=freeze,
            publication_root=publication_root,
            neural_path=neural_path,
            task_representation_path=task_representation_path,
        )
        print(f"output_root={output_root.relative_to(PROJECT_ROOT)}")
        print("replacement_not_parallel_version=true")
        print("scientific_values_changed=false")
        print(
            "task_roi_group_reconstruction_max_error="
            f"{replacement['figure3c']['maximum_absolute_group_reconstruction_error']:.3g}"
        )
        print("protected_neural_surface_assets_unchanged=true")
        print("cluster_access_performed=false")
        return 0
    if output_root.exists() and bool(config["refuse_overwrite"]):
        raise FileExistsError(f"Refusing to overwrite standalone panels: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=".paper1_preliminary_subfigures_local_v1_",
            dir=output_root.parent,
        )
    )

    try:
        base.configure_matplotlib()
        tables = {
            "model": base.read_csv(publication_root / "table_01_primary_model_scores.csv"),
            "association": base.read_csv(publication_root / "table_04_cross_axis_associations.csv"),
            "layers": base.read_csv(publication_root / "table_06_primary_layer_profiles.csv"),
            "task": base.read_csv(publication_root / "table_10_task_layer_influence.csv"),
            "subjects": base.read_csv(publication_root / "table_11_subject_cross_axis_diagnostics.csv"),
            "roi_task": base.read_csv(publication_root / "table_12_task_individual_roi_layer_localization.csv"),
        }

        candidates_path = resolve(audit["matched_images"])
        candidates = base.read_csv(candidates_path)
        example = parent["representative_behavior_example"]
        image_number = int(str(example["image_id"]))
        selected = candidates[
            pd.to_numeric(candidates["image_key"], errors="coerce").eq(image_number)
            & candidates["target_status"].eq(example["target_status"])
            & candidates["target_category"].eq(example["target_category"])
        ]
        if len(selected) != 1:
            raise RuntimeError("Representative behavior example is not unique")
        selected_row = selected.iloc[0]
        image_path = Path(str(selected_row["local_image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image = np.asarray(Image.open(image_path).convert("RGB"))
        bbox = json.loads(str(selected_row["bbox"]))

        behavior = parent["behavioral_inputs"]
        freeview_path = resolve(behavior["freeview_observations"])
        search_path = resolve(behavior["search_observations"])
        freeview = base.read_csv(freeview_path, low_memory=False)
        search = base.read_csv(search_path, low_memory=False)
        freeview = freeview[
            pd.to_numeric(freeview["image_id"], errors="coerce").eq(image_number)
            & freeview["outer_role"].eq("test")
        ].copy()
        search = search[
            pd.to_numeric(search["image_id"], errors="coerce").eq(image_number)
            & search["outer_role"].eq("test")
            & search["target_status"].eq(example["target_status"])
            & search["target_category"].eq(example["target_category"])
        ].copy()
        if bool(behavior["search_correct_only"]):
            search = search[pd.to_numeric(search["correct"], errors="coerce").eq(1)].copy()
        exclude_initial = bool(behavior["exclude_initial_center_fixation"])
        free_points, _ = base.collect_points(freeview, exclude_initial)
        search_points, _ = base.collect_points(search, exclude_initial)
        coverage = {
            "freeview_observers": int(freeview["subject_id"].nunique()),
            "search_observers": int(search["subject_id"].nunique()),
            "freeview_fixations": int(len(free_points)),
            "search_fixations": int(len(search_points)),
        }
        expected_coverage = {
            "freeview_observers": int(example["expected_freeview_observers"]),
            "search_observers": int(example["expected_search_observers"]),
            "freeview_fixations": int(example["expected_freeview_post_initial_fixations"]),
            "search_fixations": int(example["expected_search_post_initial_fixations"]),
        }
        if coverage != expected_coverage:
            raise RuntimeError(
                f"Representative-image coverage changed: {coverage} != {expected_coverage}"
            )

        parent_display = parent["display"]
        free_density = base.density_from_points(
            free_points,
            image.shape[1],
            image.shape[0],
            int(parent_display["density_grid_short_axis"]),
            float(parent_display["density_gaussian_sigma_fraction_short_axis"]),
        )
        search_density = base.density_from_points(
            search_points,
            image.shape[1],
            image.shape[0],
            int(parent_display["density_grid_short_axis"]),
            float(parent_display["density_gaussian_sigma_fraction_short_axis"]),
        )

        associations = tables["association"]
        associations = associations[
            associations["analysis_id"].eq(
                "coco__canonical__rank_128__fixation_weighted__rawr"
            )
        ].copy()
        task = tables["task"]
        task = task[
            task["analysis_id"].eq("canonical__full__target_present__raw_ig")
            & task["deletion_type"].eq("none")
            & task["region"].isin(base.SYSTEM_LABELS)
        ].copy()
        subjects = tables["subjects"]
        subjects = subjects[
            subjects["analysis_id"].eq(
                "coco__canonical__rank_128__fixation_weighted__rawr"
            )
            & subjects["analysis_level"].eq("within_model_layer")
            & subjects["region"].isin(base.SYSTEM_LABELS)
        ].copy()
        neural_roi = base.read_csv(neural_path, low_memory=False)
        neural_roi = neural_roi[
            neural_roi["preprocessing_profile"].eq("canonical_letterbox_14x14")
            & neural_roi["stratum"].eq("confirmatory")
            & neural_roi["roi"].isin(base.ROI_ORDER)
        ].copy()
        task_subject_rois, _ = derive_task_subject_roi_correspondence(
            base.read_csv(task_representation_path, low_memory=False),
            neural_roi,
            tables["roi_task"],
        )

        deepgaze_root = Path(str(freeze["deepgaze_import"]["inference_root"]))
        deepgaze_path = deepgaze_root / str(selected_row["deepgaze_map_path"])
        with np.load(deepgaze_path) as payload:
            deepgaze_density = np.asarray(
                payload["official_native_density_transfer"], dtype=np.float64
            )

        outputs: list[dict[str, Any]] = []
        render_local_panels(
            temporary,
            image=image,
            bbox=bbox,
            free_points=free_points,
            search_points=search_points,
            free_density=free_density,
            search_density=search_density,
            deepgaze_density=deepgaze_density,
            tables=tables,
            associations=associations,
            task=task,
            task_subject_rois=task_subject_rois,
            neural_roi=neural_roi,
            display=config["display"],
            decisions=config["decisions"],
            outputs=outputs,
        )

        inventory = pd.DataFrame(inventory_rows())
        inventory_path = temporary / "subfigure_inventory.csv"
        inventory.to_csv(inventory_path, index=False)
        outputs.append(base.output_record(temporary, inventory_path))
        write_readme(temporary, parent, config["decisions"], outputs)

        selection_payload = {
            "image_id": str(example["image_id"]),
            "target_category": str(example["target_category"]),
            "target_status": str(example["target_status"]),
            "model_score_used_for_selection": False,
            "coverage": coverage,
            "bbox_xywh": bbox,
            "image_path": str(image_path),
            "image_sha256": base.sha256_file(image_path),
            "identifier_embedded_in_panels": False,
            "display_label": str(config["decisions"]["example_image_display_label"]),
        }
        selection_path = temporary / "representative_image_selection.json"
        selection_path.write_text(
            json.dumps(selection_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        outputs.append(base.output_record(temporary, selection_path))

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "controlling_analysis_bundle_id": bundle_id,
            "frozen_bundle_mutated": False,
            "cluster_access_performed": False,
            "output_form": "standalone_subfigures",
            "embedded_panel_letters": False,
            "embedded_preliminary_watermark": False,
            "composites_preserved_as_internal_layout_reference": True,
            "figure3_model_system_table": "removed_from_figure",
            "config": {
                "path": str(config_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": base.sha256_file(config_path),
            },
            "parent_layout_config": {
                "path": str(parent_config_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": base.sha256_file(parent_config_path),
            },
            "generator": {
                "path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": base.sha256_file(Path(__file__).resolve()),
            },
            "inputs": [
                {
                    "path": str(freeze_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": base.sha256_file(freeze_path),
                },
                {
                    "path": str(publication_manifest_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": base.sha256_file(publication_manifest_path),
                },
                {
                    "path": str(audit_manifest_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": base.sha256_file(audit_manifest_path),
                },
                {
                    "path": str(candidates_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": base.sha256_file(candidates_path),
                },
                {
                    "path": str(freeview_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": base.sha256_file(freeview_path),
                },
                {
                    "path": str(search_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": base.sha256_file(search_path),
                },
                {
                    "path": str(neural_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": base.sha256_file(neural_path),
                },
                {"path": str(image_path), "sha256": base.sha256_file(image_path)},
                {"path": str(deepgaze_path), "sha256": base.sha256_file(deepgaze_path)},
            ],
            "decisions": config["decisions"],
            "representative_behavior_example": selection_payload,
            "panel_inventory": inventory.to_dict(orient="records"),
            "outputs": outputs,
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, output_root)
    except Exception:
        raise

    ready_count = sum(row["status"] == "local_ready" for row in inventory_rows())
    print(f"output_root={output_root.relative_to(PROJECT_ROOT)}")
    print(f"standalone_panels={ready_count}")
    print(f"image_files={sum(record['path'].endswith(('.png', '.pdf')) for record in outputs)}")
    print("embedded_panel_letters=false")
    print("cluster_access_performed=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
