#!/usr/bin/env python3
"""Import retained neural target scores into a cortical-surface-ready asset.

This is a display-material import, not a model fit.  It validates the archive
against the frozen Paper 1 audit, selects one prespecified DINOv2
representation, and maps bilateral ROI target indices back to fsaverage vertex
indices without extracting the large source CSV files to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence
import uuid

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "hma.paper1.neural_surface_targets.v1"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def output_record(root: Path, path: Path, *, rows: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": path.relative_to(root).as_posix(),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }
    if rows is not None:
        record["rows"] = int(rows)
    return record


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_controlling_freeze(config: Mapping[str, Any]) -> dict[str, Any]:
    controlling = config["controlling_analysis_bundle"]
    path = resolve(controlling["manifest"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_id = str(controlling["analysis_bundle_id"])
    if payload.get("status") != "complete":
        raise RuntimeError(f"Controlling analysis manifest is not complete: {path}")
    if str(payload.get("analysis_bundle_id")) != expected_id:
        raise RuntimeError("Controlling analysis bundle identity changed")
    return payload


def verify_frozen_component_file(
    freeze: Mapping[str, Any], component_name: str, relative_path: str
) -> tuple[Path, dict[str, Any]]:
    component = freeze["canonical_components"][component_name]
    records = {str(item["path"]): item for item in component["files"]}
    if relative_path not in records:
        raise RuntimeError(
            f"Frozen component {component_name!r} does not record {relative_path!r}"
        )
    record = dict(records[relative_path])
    path = resolve(component["root"]) / relative_path
    if not path.is_file():
        raise FileNotFoundError(path)
    if int(path.stat().st_size) != int(record["bytes"]):
        raise RuntimeError(f"Frozen file size changed: {path}")
    if sha256_file(path) != str(record["sha256"]):
        raise RuntimeError(f"Frozen file content changed: {path}")
    return path, record


def validate_member_name(name: str) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise RuntimeError(f"Unsafe archive member path: {name!r}")


def expected_member_paths(config: Mapping[str, Any]) -> dict[str, str]:
    source = config["source_archive"]
    root = str(source["member_root"]).rstrip("/")
    filename = str(source["filename"])
    subject = str(config["selection"]["subject_id"])
    return {
        str(roi): f"{root}/{subject}_{roi}/{filename}"
        for roi in source["expected_rois"]
    }


def single_value(frame: pd.DataFrame, column: str) -> Any:
    values = frame[column].drop_duplicates().tolist()
    if len(values) != 1:
        raise RuntimeError(f"Expected one {column} value, found {values[:5]}")
    return values[0]


def require_string_value(frame: pd.DataFrame, column: str, expected: str) -> None:
    observed = str(single_value(frame, column))
    if observed != str(expected):
        raise RuntimeError(f"{column} changed: expected {expected!r}, observed {observed!r}")


def require_integer_value(frame: pd.DataFrame, column: str, expected: int) -> None:
    observed = int(single_value(frame, column))
    if observed != int(expected):
        raise RuntimeError(f"{column} changed: expected {expected}, observed {observed}")


def load_surface_mapping(config: Mapping[str, Any]) -> dict[str, Any]:
    surface = config["surface_mapping"]
    mask_root = resolve(surface["roi_mask_root"])
    raw_mapping = np.load(mask_root / str(surface["mapping"]), allow_pickle=True).item()
    label_to_value = {str(label): int(value) for value, label in raw_mapping.items()}
    selected_rois = [str(item) for item in surface["selected_rois"]]
    missing_labels = sorted(set(selected_rois) - set(label_to_value))
    if missing_labels:
        raise RuntimeError(f"Selected visual-stream labels are absent: {missing_labels}")

    hemispheres: dict[str, dict[str, np.ndarray]] = {}
    expected_vertices = int(surface["expected_fsaverage_vertices_per_hemisphere"])
    for hemisphere in surface["hemispheres"]:
        hemisphere = str(hemisphere)
        challenge = np.asarray(
            np.load(mask_root / str(surface["challenge_mask_pattern"]).format(hemisphere=hemisphere)),
            dtype=np.int64,
        )
        fsaverage = np.asarray(
            np.load(mask_root / str(surface["fsaverage_mask_pattern"]).format(hemisphere=hemisphere)),
            dtype=np.int64,
        )
        inclusion = np.asarray(
            np.load(
                mask_root
                / str(surface["fsaverage_inclusion_pattern"]).format(hemisphere=hemisphere)
            ),
            dtype=bool,
        )
        if fsaverage.shape != (expected_vertices,) or inclusion.shape != (expected_vertices,):
            raise RuntimeError(f"Unexpected fsaverage array shape for {hemisphere}")
        if int(inclusion.sum()) != int(challenge.size):
            raise RuntimeError(f"Challenge/fsaverage vertex count differs for {hemisphere}")
        if bool(config["validation"]["require_challenge_fsaverage_mask_identity"]):
            if not np.array_equal(challenge, fsaverage[inclusion]):
                raise RuntimeError(
                    f"Challenge and fsaverage stream labels are not positionally identical for {hemisphere}"
                )
        hemispheres[hemisphere] = {
            "challenge": challenge,
            "fsaverage": fsaverage,
            "inclusion": inclusion,
            "included_fsaverage_indices": np.flatnonzero(inclusion),
        }

    concatenation_order = [str(item) for item in surface["response_concatenation_order"]]
    if concatenation_order != [str(item) for item in surface["hemispheres"]]:
        raise RuntimeError("Surface mapping must preserve the declared response concatenation order")
    return {
        "mask_root": mask_root,
        "label_to_value": label_to_value,
        "selected_rois": selected_rois,
        "hemispheres": hemispheres,
        "concatenation_order": concatenation_order,
        "expected_vertices": expected_vertices,
    }


def roi_target_vertex_map(mapping: Mapping[str, Any], roi: str) -> pd.DataFrame:
    """Map bilateral ROI response indices to challenge and fsaverage vertices."""

    label_value = int(mapping["label_to_value"][roi])
    pieces: list[pd.DataFrame] = []
    offset = 0
    for hemisphere in mapping["concatenation_order"]:
        data = mapping["hemispheres"][hemisphere]
        challenge_vertices = np.flatnonzero(data["challenge"] == label_value)
        fsaverage_vertices = data["included_fsaverage_indices"][challenge_vertices]
        if not np.all(data["fsaverage"][fsaverage_vertices] == label_value):
            raise RuntimeError(f"Surface label mismatch for {hemisphere} {roi}")
        count = int(challenge_vertices.size)
        pieces.append(
            pd.DataFrame(
                {
                    "target_index": np.arange(offset, offset + count, dtype=np.int64),
                    "hemisphere": hemisphere,
                    "hemisphere_roi_target_index": np.arange(count, dtype=np.int64),
                    "challenge_vertex_index": challenge_vertices.astype(np.int64),
                    "fsaverage_vertex_index": fsaverage_vertices.astype(np.int64),
                }
            )
        )
        offset += count
    return pd.concat(pieces, ignore_index=True)


def frozen_row(
    frame: pd.DataFrame,
    selection: Mapping[str, Any],
    roi: str,
) -> pd.Series:
    mask = (
        frame["model_id"].astype(str).eq(str(selection["model_id"]))
        & frame["preprocessing_profile"].astype(str).eq(str(selection["preprocessing_profile"]))
        & frame["subject_id"].astype(str).eq(str(selection["subject_id"]))
        & frame["roi"].astype(str).eq(roi)
        & frame["representation_id"].astype(str).eq(str(selection["representation_id"]))
        & pd.to_numeric(frame["split_seed"], errors="coerce").eq(int(selection["split_seed"]))
    )
    selected = frame.loc[mask]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one frozen row for {roi}, found {len(selected)}")
    return selected.iloc[0]


def validate_and_select_member(
    frame: pd.DataFrame,
    *,
    roi: str,
    selection: Mapping[str, Any],
    expected_representations: set[str],
    vertex_map: pd.DataFrame,
    frozen_roi_row: pd.Series,
    frozen_calibration_row: pd.Series,
    tolerance: float,
    require_all_valid: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    observed_representations = set(frame["representation_id"].astype(str).unique())
    if observed_representations != expected_representations:
        raise RuntimeError(f"Representation set changed for {roi}: {observed_representations}")
    if frame.duplicated(["representation_id", "target_index"]).any():
        raise RuntimeError(f"Duplicate representation/target rows found for {roi}")

    selected = frame.loc[
        frame["representation_id"].astype(str).eq(str(selection["representation_id"]))
    ].copy()
    if selected.empty:
        raise RuntimeError(f"No selected representation rows for {roi}")
    for column, key in (
        ("model_id", "model_id"),
        ("subject_id", "subject_id"),
        ("preprocessing_profile", "preprocessing_profile"),
        ("representation_id", "representation_id"),
        ("canonical_representation_id", "canonical_representation_id"),
        ("anchor", "anchor"),
        ("layer", "layer"),
        ("split_id", "split_id"),
    ):
        require_string_value(selected, column, str(selection[key]))
    require_string_value(selected, "roi", roi)
    for column, key in (
        ("split_seed", "split_seed"),
        ("n_train", "n_train"),
        ("n_validation", "n_validation"),
        ("n_test", "n_test"),
    ):
        require_integer_value(selected, column, int(selection[key]))

    numeric_columns = [
        "target_index",
        "original_num_targets",
        "valid_noise_ceiling_targets",
        "zero_noise_ceiling_targets",
        "invalid_noise_ceiling_targets",
        "raw_pearson_r",
        "noise_normalized_score",
        "noise_ceiling",
    ]
    for column in numeric_columns:
        selected[column] = pd.to_numeric(selected[column], errors="raise")
    selected["target_index"] = selected["target_index"].astype(np.int64)
    selected = selected.sort_values("target_index", kind="stable").reset_index(drop=True)
    if selected["target_index"].duplicated().any():
        raise RuntimeError(f"Duplicate target indices found for {roi}")

    original_targets = int(single_value(selected, "original_num_targets"))
    valid_targets = int(single_value(selected, "valid_noise_ceiling_targets"))
    zero_targets = int(single_value(selected, "zero_noise_ceiling_targets"))
    invalid_targets = int(single_value(selected, "invalid_noise_ceiling_targets"))
    if original_targets != len(vertex_map):
        raise RuntimeError(
            f"Original target count differs from the bilateral ROI mask for {roi}: "
            f"{original_targets} vs {len(vertex_map)}"
        )
    if len(selected) != valid_targets:
        raise RuntimeError(f"Imported row count differs from valid target count for {roi}")
    if valid_targets + zero_targets + invalid_targets != original_targets:
        raise RuntimeError(f"Noise-ceiling target accounting failed for {roi}")
    if selected["target_index"].min() < 0 or selected["target_index"].max() >= original_targets:
        raise RuntimeError(f"Target index lies outside the ROI response dimension for {roi}")

    if require_all_valid:
        for column in ("valid_noise_ceiling", "valid_prediction_variance", "valid_target_variance"):
            truth = selected[column].astype(str).str.lower().eq("true")
            if not bool(truth.all()):
                raise RuntimeError(f"Non-valid retained target row found in {column} for {roi}")
    if not np.isfinite(selected["raw_pearson_r"].to_numpy(dtype=np.float64)).all():
        raise RuntimeError(f"Non-finite raw Pearson correlation found for {roi}")

    selected = selected.merge(vertex_map, on="target_index", how="left", validate="one_to_one")
    if selected["fsaverage_vertex_index"].isna().any():
        raise RuntimeError(f"A target could not be mapped to fsaverage for {roi}")

    recomputed_mean = float(selected["raw_pearson_r"].mean())
    aggregate_mean = float(frozen_roi_row["mean_raw_pearson_r"])
    calibration_mean = float(frozen_calibration_row["mean_raw_pearson_r_recomputed"])
    aggregate_error = abs(recomputed_mean - aggregate_mean)
    calibration_error = abs(recomputed_mean - calibration_mean)
    if aggregate_error > tolerance or calibration_error > tolerance:
        raise RuntimeError(
            f"Imported target correlations do not reproduce the frozen mean for {roi}: "
            f"errors {aggregate_error:.3g}, {calibration_error:.3g}"
        )
    if int(frozen_calibration_row["target_rows"]) != len(selected):
        raise RuntimeError(f"Frozen target calibration row count changed for {roi}")

    selected_columns = [
        "model_id",
        "subject_id",
        "roi",
        "representation_id",
        "canonical_representation_id",
        "anchor",
        "layer",
        "preprocessing_profile",
        "target_index",
        "hemisphere",
        "hemisphere_roi_target_index",
        "challenge_vertex_index",
        "fsaverage_vertex_index",
        "raw_pearson_r",
        "noise_normalized_score",
        "noise_ceiling",
        "n_test",
        "split_id",
        "split_digest",
    ]
    compact = selected[selected_columns].copy()
    summary = {
        "roi": roi,
        "original_targets": original_targets,
        "imported_valid_targets": int(len(compact)),
        "excluded_zero_noise_ceiling_targets": zero_targets,
        "excluded_invalid_noise_ceiling_targets": invalid_targets,
        "left_hemisphere_targets": int((vertex_map["hemisphere"] == "lh").sum()),
        "right_hemisphere_targets": int((vertex_map["hemisphere"] == "rh").sum()),
        "mean_raw_pearson_r": recomputed_mean,
        "median_raw_pearson_r": float(compact["raw_pearson_r"].median()),
        "raw_pearson_r_q025": float(compact["raw_pearson_r"].quantile(0.025)),
        "raw_pearson_r_q975": float(compact["raw_pearson_r"].quantile(0.975)),
        "fraction_positive_raw_pearson_r": float((compact["raw_pearson_r"] > 0).mean()),
        "frozen_roi_mean_raw_pearson_r": aggregate_mean,
        "absolute_error_vs_frozen_roi_mean": aggregate_error,
        "split_id": str(single_value(compact, "split_id")),
        "n_test": int(single_value(compact, "n_test")),
    }
    return compact, summary


def render_readme(
    *,
    bundle_id: str,
    archive_sha256: str,
    selection: Mapping[str, Any],
    summaries: pd.DataFrame,
) -> str:
    table_lines = [
        "| Visual-stream region | Scored targets | Excluded targets | Mean held-out r | Positive targets |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summaries.itertuples(index=False):
        excluded = int(row.excluded_zero_noise_ceiling_targets) + int(
            row.excluded_invalid_noise_ceiling_targets
        )
        table_lines.append(
            f"| {row.roi} | {int(row.imported_valid_targets):,} | {excluded:,} | "
            f"{float(row.mean_raw_pearson_r):.3f} | "
            f"{100.0 * float(row.fraction_positive_raw_pearson_r):.1f}% |"
        )
    return "\n".join(
        [
            "# Paper 1 neural surface target asset",
            "",
            "This directory contains the locally prepared numerical material for Figure 3A.",
            "No neural model was fitted or rerun during this import.",
            "",
            "Each displayed value is a Pearson correlation computed across the fixed set of",
            f"{int(selection['n_test']):,} held-out images for one cortical target. It therefore",
            "measures how accurately the model predicts variation in that target's response",
            "across unseen images; it is not the response magnitude for one image.",
            "",
            f"The selected representation is DINOv2 `{selection['layer']}` for",
            f"`{selection['subject_id']}` under `{selection['preprocessing_profile']}`. The map",
            "uses the seven non-overlapping visual-stream regions. Targets excluded by the",
            "prespecified positive, finite noise-ceiling rule remain unpainted rather than",
            "being assigned an artificial value.",
            "",
            *table_lines,
            "",
            "`selected_target_scores.csv` gives the transparent target-to-vertex mapping.",
            "`surface_target_scores.npz` gives full-length fsaverage arrays for both",
            "hemispheres. Standard fsaverage surface coordinates and triangle faces are still",
            "needed to render the anatomical surface; they are geometry only, not scientific",
            "measurements.",
            "",
            f"Controlling analysis bundle: `{bundle_id}`.",
            f"Source archive SHA-256: `{archive_sha256}`.",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/paper1_neural_surface_targets_v1.yaml"),
    )
    args = parser.parse_args(argv)
    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if str(config.get("schema_version")) != SCHEMA_VERSION:
        raise RuntimeError("Unexpected neural-surface import config schema")

    freeze = load_controlling_freeze(config)
    bundle_id = str(config["controlling_analysis_bundle"]["analysis_bundle_id"])
    controlling = config["controlling_analysis_bundle"]
    component_name = str(controlling["neural_component"])
    frozen_files: dict[str, tuple[Path, dict[str, Any]]] = {}
    for key in (
        "neural_subject_roi_table",
        "neural_target_calibration_table",
        "neural_target_file_audit",
    ):
        relative = str(controlling[key])
        frozen_files[key] = verify_frozen_component_file(freeze, component_name, relative)

    archive = resolve(config["source_archive"]["path"])
    if not archive.is_file():
        raise FileNotFoundError(archive)
    archive_sha256 = sha256_file(archive)
    if archive_sha256 != str(config["source_archive"]["sha256"]):
        raise RuntimeError("Downloaded neural target archive SHA-256 does not match")

    audit = pd.read_csv(frozen_files["neural_target_file_audit"][0], low_memory=False)
    roi_table = pd.read_csv(frozen_files["neural_subject_roi_table"][0], low_memory=False)
    calibration = pd.read_csv(
        frozen_files["neural_target_calibration_table"][0], low_memory=False
    )
    mapping = load_surface_mapping(config)
    expected_paths = expected_member_paths(config)
    selected_rois = mapping["selected_rois"]
    selection = config["selection"]
    expected_representations = set(selection["expected_representations_per_file"])
    tolerance = float(config["validation"]["aggregate_absolute_tolerance"])

    selected_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    member_records: list[dict[str, Any]] = []
    with tarfile.open(archive, mode="r:gz") as handle:
        members = handle.getmembers()
        for member in members:
            validate_member_name(member.name)
            if not member.isfile():
                raise RuntimeError(f"Archive contains a non-file member: {member.name}")
        observed_names = {member.name for member in members}
        expected_names = set(expected_paths.values())
        if observed_names != expected_names or len(members) != len(expected_names):
            raise RuntimeError("Archive member set differs from the prespecified 15 target files")

        path_to_roi = {path: roi for roi, path in expected_paths.items()}
        for member in sorted(members, key=lambda item: item.name):
            extracted = handle.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Could not read archive member: {member.name}")
            payload = extracted.read()
            member_sha256 = sha256_bytes(payload)
            audit_rows = audit.loc[audit["relative_path"].astype(str).eq(member.name)]
            if len(audit_rows) != 1:
                raise RuntimeError(f"Frozen audit has {len(audit_rows)} records for {member.name}")
            audit_row = audit_rows.iloc[0]
            if bool(config["validation"]["require_member_hash_match_to_frozen_audit"]):
                if member_sha256 != str(audit_row["source_sha256"]):
                    raise RuntimeError(f"Archive member differs from frozen audit: {member.name}")
            if len(payload) != int(audit_row["source_bytes"]):
                raise RuntimeError(f"Archive member size differs from frozen audit: {member.name}")
            member_record = {
                "path": member.name,
                "bytes": int(len(payload)),
                "sha256": member_sha256,
                "frozen_target_rows": int(audit_row["target_rows"]),
            }
            member_records.append(member_record)

            roi = path_to_roi[member.name]
            if roi not in selected_rois:
                continue
            frame = pd.read_csv(io.BytesIO(payload), low_memory=False)
            if len(frame) != int(audit_row["target_rows"]):
                raise RuntimeError(f"CSV row count differs from frozen audit for {roi}")
            vertex_map = roi_target_vertex_map(mapping, roi)
            frozen_roi = frozen_row(roi_table, selection, roi)
            frozen_calibration = frozen_row(calibration, selection, roi)
            compact, summary = validate_and_select_member(
                frame,
                roi=roi,
                selection=selection,
                expected_representations=expected_representations,
                vertex_map=vertex_map,
                frozen_roi_row=frozen_roi,
                frozen_calibration_row=frozen_calibration,
                tolerance=tolerance,
                require_all_valid=bool(config["validation"]["require_all_valid_target_rows"]),
            )
            label_value = int(mapping["label_to_value"][roi])
            compact.insert(compact.columns.get_loc("roi") + 1, "roi_label_value", label_value)
            summary["roi_label_value"] = label_value
            selected_frames.append(compact)
            summary_rows.append(summary)

    if {str(item["roi"]) for item in summary_rows} != set(selected_rois):
        raise RuntimeError("Not every selected visual-stream region was imported")
    compact_scores = pd.concat(selected_frames, ignore_index=True)
    roi_order = {roi: index for index, roi in enumerate(selected_rois)}
    compact_scores["_roi_order"] = compact_scores["roi"].map(roi_order)
    compact_scores = compact_scores.sort_values(
        ["_roi_order", "target_index"], kind="stable"
    ).drop(columns="_roi_order").reset_index(drop=True)
    summaries = pd.DataFrame(summary_rows)
    summaries["_roi_order"] = summaries["roi"].map(roi_order)
    summaries = summaries.sort_values("_roi_order").drop(columns="_roi_order").reset_index(drop=True)

    expected_vertices = int(mapping["expected_vertices"])
    surface_arrays: dict[str, np.ndarray] = {}
    for hemisphere in mapping["concatenation_order"]:
        hemi_scores = compact_scores.loc[compact_scores["hemisphere"].eq(hemisphere)]
        raw = np.full(expected_vertices, np.nan, dtype=np.float32)
        noise_normalized = np.full(expected_vertices, np.nan, dtype=np.float32)
        vertices = hemi_scores["fsaverage_vertex_index"].to_numpy(dtype=np.int64)
        if np.unique(vertices).size != vertices.size:
            raise RuntimeError(f"A surface vertex was assigned by more than one ROI in {hemisphere}")
        raw[vertices] = hemi_scores["raw_pearson_r"].to_numpy(dtype=np.float32)
        noise_normalized[vertices] = hemi_scores["noise_normalized_score"].to_numpy(
            dtype=np.float32
        )
        surface_arrays[f"{hemisphere}_raw_pearson_r"] = raw
        surface_arrays[f"{hemisphere}_noise_normalized_score"] = noise_normalized
        surface_arrays[f"{hemisphere}_scored_vertex"] = np.isfinite(raw)
        surface_arrays[f"{hemisphere}_challenge_vertex"] = mapping["hemispheres"][hemisphere][
            "inclusion"
        ].astype(bool)
        surface_arrays[f"{hemisphere}_stream_label"] = mapping["hemispheres"][hemisphere][
            "fsaverage"
        ].astype(np.int16)

    output_root = resolve(config["output_root"])
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite neural surface target asset: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_root.parent / f".{output_root.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        scores_path = temporary / "selected_target_scores.csv"
        compact_scores.to_csv(scores_path, index=False)
        summary_path = temporary / "roi_validation.csv"
        summaries.to_csv(summary_path, index=False)
        arrays_path = temporary / "surface_target_scores.npz"
        np.savez_compressed(arrays_path, **surface_arrays)
        config_copy = temporary / "config.yaml"
        shutil.copyfile(config_path, config_copy)
        readme_path = temporary / "README.md"
        readme_path.write_text(
            render_readme(
                bundle_id=bundle_id,
                archive_sha256=archive_sha256,
                selection=selection,
                summaries=summaries,
            ),
            encoding="utf-8",
        )

        output_records = [
            output_record(temporary, config_copy),
            output_record(temporary, readme_path),
            output_record(temporary, scores_path, rows=len(compact_scores)),
            output_record(temporary, summary_path, rows=len(summaries)),
            output_record(temporary, arrays_path),
        ]
        pooled = compact_scores["raw_pearson_r"].to_numpy(dtype=np.float64)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "version": str(config["version"]),
            "status": "complete",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "analysis_bundle_id": bundle_id,
            "scientific_result_changed": False,
            "neural_model_fitted_or_rerun": False,
            "display_role": "figure3a_anatomical_heldout_target_correlation",
            "source_archive": {
                "path": str(archive.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "bytes": int(archive.stat().st_size),
                "sha256": archive_sha256,
                "members": member_records,
            },
            "verified_frozen_files": {
                key: {
                    "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "bytes": int(record["bytes"]),
                    "sha256": str(record["sha256"]),
                }
                for key, (path, record) in frozen_files.items()
            },
            "selection": dict(selection),
            "surface_mapping": {
                "atlas": str(config["surface_mapping"]["atlas"]),
                "selected_rois": selected_rois,
                "response_concatenation_order": mapping["concatenation_order"],
                "fsaverage_vertices_per_hemisphere": expected_vertices,
                "scored_vertices": int(len(compact_scores)),
                "original_visual_stream_targets": int(summaries["original_targets"].sum()),
                "excluded_zero_noise_ceiling_targets": int(
                    summaries["excluded_zero_noise_ceiling_targets"].sum()
                ),
                "excluded_invalid_noise_ceiling_targets": int(
                    summaries["excluded_invalid_noise_ceiling_targets"].sum()
                ),
            },
            "pooled_target_description": {
                "mean_raw_pearson_r": float(np.mean(pooled)),
                "median_raw_pearson_r": float(np.median(pooled)),
                "raw_pearson_r_q025": float(np.quantile(pooled, 0.025)),
                "raw_pearson_r_q975": float(np.quantile(pooled, 0.975)),
                "fraction_positive_raw_pearson_r": float(np.mean(pooled > 0)),
                "weighting_note": "vertex-pooled description for display audit; not a manuscript inferential estimate",
            },
            "outputs": output_records,
            "pending_display_input": "standard fsaverage surface coordinates and triangle faces",
        }
        write_json(temporary / "manifest.json", manifest)
        os.replace(temporary, output_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(f"PAPER1_NEURAL_SURFACE_TARGET_IMPORT_PASS {output_root}")
    print(f"selected_target_rows={len(compact_scores)}")
    print(f"selected_rois={len(summaries)}")
    print(f"source_archive_sha256={archive_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
