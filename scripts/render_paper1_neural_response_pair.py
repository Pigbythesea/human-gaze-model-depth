#!/usr/bin/env python3
"""Reconstruct and render the Paper 1 predicted/measured cortical pair.

The script consumes the retained reduced DINOv2 representation and the local
Algonauts subject-01 responses.  It repeats only the frozen linear neural
readout, verifies every ROI mean against the controlling analysis bundle, and
then renders one model-blind representative held-out image on fsaverage.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
from typing import Any, Mapping, Sequence
import uuid

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.import_paper1_neural_surface_targets_v1 import (  # noqa: E402
    load_surface_mapping,
    roi_target_vertex_map,
)
from scripts.paper1_cortical_rendering import render_inflated_panel  # noqa: E402
from hma.neural.encoding import (  # noqa: E402
    evaluate_encoding,
    fit_ridge_encoding,
    predict_ridge_encoding,
)


ANALYSIS_BUNDLE_ID = "c6ff4565906b3d15eb454daead97efeac54c2aa548b06817ad2dd031360abb75"
REPLAY_ARCHIVE_SHA256 = "899421896e1dce5e6357bff48e747bcfdc852f95dbdc7da260c10988cb1cd4c2"
REPRESENTATION_ID = "p1.vit_small_patch14_dinov2.canonical.a3"
MODEL_ID = "vit_small_patch14_dinov2"
PREPROCESSING_PROFILE = "canonical_letterbox_14x14"
SUBJECT_ID = "subj01"
LAYER = "blocks.8"
SPLIT_ID = "shared_stimulus_a59b8d6b5b5dd068"
SPLIT_SEED = 123
EXPECTED_SELECTED_IMAGE_ID = "train-1550_nsd-11858"
EXPECTED_SELECTED_GLOBAL_INDEX = 1549
EXPECTED_ROIS = (
    "early",
    "midventral",
    "midlateral",
    "midparietal",
    "ventral",
    "lateral",
    "parietal",
)
AGGREGATE_TOLERANCE = 5e-7
EXPECTED_ORIGINAL_TARGETS = 37_851
EXPECTED_VALID_TARGETS = 37_830
TEXT = "#20242A"
MUTED = "#555B63"


@dataclass(frozen=True)
class RoiSpec:
    roi: str
    rank: int
    alpha: float
    original_targets: int
    valid_targets: int
    expected_mean_r: float
    archived_mean_r: float
    valid_mask: np.ndarray
    lh_columns: np.ndarray
    rh_columns: np.ndarray
    vertex_map: pd.DataFrame


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def project_relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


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
        raise RuntimeError(f"Recorded output size changed: {path}")
    if sha256_file(path) != str(record["sha256"]):
        raise RuntimeError(f"Recorded output content changed: {path}")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_controlling_neural_table(freeze_path: Path) -> tuple[dict[str, Any], Path]:
    freeze = read_json(freeze_path)
    if freeze.get("status") != "complete":
        raise RuntimeError("Controlling analysis bundle is not complete")
    if str(freeze.get("analysis_bundle_id")) != ANALYSIS_BUNDLE_ID:
        raise RuntimeError("Controlling analysis bundle identity changed")
    component = freeze["canonical_components"]["neural"]
    relative = "neural_subject_roi_v2.csv"
    records = {str(item["path"]): item for item in component["files"]}
    if relative not in records:
        raise RuntimeError("Frozen neural subject/ROI table is not recorded")
    path = resolve(component["root"]) / relative
    record = records[relative]
    if int(path.stat().st_size) != int(record["bytes"]):
        raise RuntimeError("Frozen neural subject/ROI table size changed")
    if sha256_file(path) != str(record["sha256"]):
        raise RuntimeError("Frozen neural subject/ROI table content changed")
    return freeze, path


def canonical_member_name(name: str) -> str:
    pure = PurePosixPath(name)
    if pure.is_absolute() or not pure.parts or any(part in {"", ".", ".."} for part in pure.parts):
        raise RuntimeError(f"Unsafe archive member path: {name!r}")
    return pure.as_posix()


def load_verified_archive(
    archive_path: Path,
    checksum_path: Path,
) -> tuple[dict[str, bytes], dict[int, np.ndarray], np.ndarray]:
    checksum_tokens = checksum_path.read_text(encoding="utf-8").split()
    if len(checksum_tokens) < 2 or checksum_tokens[0] != REPLAY_ARCHIVE_SHA256:
        raise RuntimeError("Replay archive checksum sidecar is unexpected")
    observed_archive_sha = sha256_file(archive_path)
    if observed_archive_sha != REPLAY_ARCHIVE_SHA256:
        raise RuntimeError(
            f"Replay archive checksum changed: {observed_archive_sha} != {REPLAY_ARCHIVE_SHA256}"
        )

    expected_names = {
        "SHA256SUMS",
        "array_member_sha256.tsv",
        "a3_rank256.npy",
        "a3_rank512.npy",
        "image_ids.npy",
    }
    for roi in EXPECTED_ROIS:
        expected_names.update(
            {
                f"{roi}_encoding_scores.csv",
                f"{roi}_feature_reduction_metadata.json",
                f"{roi}_fixed_representation_artifact.json",
                f"{roi}_metadata.json",
            }
        )

    payloads: dict[str, bytes] = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isdir() and member.name in {".", "./"}:
                continue
            name = canonical_member_name(member.name)
            if not member.isfile():
                raise RuntimeError(f"Replay archive contains a non-file member: {member.name}")
            if name in payloads:
                raise RuntimeError(f"Duplicate replay archive member: {name}")
            handle = archive.extractfile(member)
            if handle is None:
                raise RuntimeError(f"Could not read replay archive member: {name}")
            payloads[name] = handle.read()
    if set(payloads) != expected_names:
        missing = sorted(expected_names - set(payloads))
        extra = sorted(set(payloads) - expected_names)
        raise RuntimeError(f"Replay archive member set changed; missing={missing}, extra={extra}")

    internal_hashes: dict[str, str] = {}
    for line in payloads["SHA256SUMS"].decode("utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        internal_hashes[canonical_member_name(name.strip())] = digest
    if set(internal_hashes) != expected_names - {"SHA256SUMS"}:
        raise RuntimeError("Replay archive internal checksum inventory changed")
    for name, expected in internal_hashes.items():
        observed = sha256_bytes(payloads[name])
        if observed != expected:
            raise RuntimeError(f"Replay archive member checksum changed: {name}")

    rank_arrays = {
        rank: np.asarray(np.load(io.BytesIO(payloads[f"a3_rank{rank}.npy"])), dtype=np.float32)
        for rank in (256, 512)
    }
    image_ids = np.asarray(
        np.load(io.BytesIO(payloads["image_ids.npy"]), allow_pickle=True), dtype=object
    ).ravel()
    image_ids = np.asarray([str(item) for item in image_ids], dtype=object)
    for rank, values in rank_arrays.items():
        if values.shape != (9841, rank) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise RuntimeError(f"Unexpected retained representation array for rank {rank}: {values.shape}")
    if image_ids.shape != (9841,) or len(set(image_ids.tolist())) != len(image_ids):
        raise RuntimeError("Retained image identifier array is malformed")

    array_rows = list(
        csv.DictReader(io.StringIO(payloads["array_member_sha256.tsv"].decode("utf-8")), delimiter="\t")
    )
    if {row["roi"] for row in array_rows} != set(EXPECTED_ROIS):
        raise RuntimeError("Replay array-to-ROI inventory changed")
    for row in array_rows:
        rank = 256 if row["roi"] in {"lateral", "midparietal"} else 512
        if row["selected_array_sha256"] != internal_hashes[f"a3_rank{rank}.npy"]:
            raise RuntimeError(f"Retained representation binding changed for {row['roi']}")
        if row["image_ids_sha256"] != internal_hashes["image_ids.npy"]:
            raise RuntimeError(f"Retained image-order binding changed for {row['roi']}")
    return payloads, rank_arrays, image_ids


def selected_table_row(frame: pd.DataFrame, roi: str) -> pd.Series:
    mask = (
        frame["model_id"].astype(str).eq(MODEL_ID)
        & frame["preprocessing_profile"].astype(str).eq(PREPROCESSING_PROFILE)
        & frame["subject_id"].astype(str).eq(SUBJECT_ID)
        & frame["roi"].astype(str).eq(roi)
        & frame["representation_id"].astype(str).eq(REPRESENTATION_ID)
        & frame["split_id"].astype(str).eq(SPLIT_ID)
        & pd.to_numeric(frame["split_seed"], errors="coerce").eq(SPLIT_SEED)
    )
    selected = frame.loc[mask]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one frozen neural row for {roi}, found {len(selected)}")
    return selected.iloc[0]


def selected_archive_score(payload: bytes, roi: str) -> Mapping[str, str]:
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))
    selected = [row for row in rows if row.get("representation_id") == REPRESENTATION_ID]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one retained encoding-score row for {roi}")
    return selected[0]


def artifact_representation(artifact: Mapping[str, Any], roi: str) -> Mapping[str, Any]:
    selected = [
        item for item in artifact["representations"] if item.get("representation_id") == REPRESENTATION_ID
    ]
    if len(selected) != 1:
        raise RuntimeError(f"Expected one retained fixed representation for {roi}")
    return selected[0]


def require_equal(observed: Any, expected: Any, label: str) -> None:
    if str(observed) != str(expected):
        raise RuntimeError(f"{label} changed: expected {expected!r}, observed {observed!r}")


def build_roi_specs(
    payloads: Mapping[str, bytes],
    frozen_table: pd.DataFrame,
    surface_mapping: Mapping[str, Any],
    noise_ceiling_root: Path,
) -> tuple[list[RoiSpec], list[str], list[str], list[str]]:
    base_outer: list[str] | None = None
    base_test: list[str] | None = None
    base_validation: list[str] | None = None
    specs: list[RoiSpec] = []
    for roi in EXPECTED_ROIS:
        artifact = json.loads(payloads[f"{roi}_fixed_representation_artifact.json"])
        metadata = json.loads(payloads[f"{roi}_metadata.json"])
        selected_rep = artifact_representation(artifact, roi)
        archived = selected_archive_score(payloads[f"{roi}_encoding_scores.csv"], roi)
        frozen = selected_table_row(frozen_table, roi)

        require_equal(artifact["schema_version"], "hma.neural.fixed_representation_encoding.v1", f"{roi} artifact schema")
        require_equal(artifact["split_id"], SPLIT_ID, f"{roi} split")
        require_equal(artifact["split_seed"], SPLIT_SEED, f"{roi} split seed")
        require_equal(selected_rep["model_id"], MODEL_ID, f"{roi} model")
        require_equal(selected_rep["preprocessing_profile"], PREPROCESSING_PROFILE, f"{roi} preprocessing")
        require_equal(selected_rep["layer"], LAYER, f"{roi} layer")
        require_equal(archived["subject_id"], SUBJECT_ID, f"{roi} subject")
        require_equal(archived["roi"], roi, f"{roi} ROI")
        require_equal(archived["split_id"], SPLIT_ID, f"{roi} archived split")
        require_equal(archived["layer"], LAYER, f"{roi} archived layer")

        rank = int(selected_rep["selected_pca_rank"])
        alpha = float(selected_rep["selected_alpha"])
        expected_mean = float(frozen["mean_raw_pearson_r"])
        archived_mean = float(archived["mean_raw_pearson_r"])
        original_targets = int(frozen["original_num_targets"])
        valid_targets = int(frozen["num_targets"])
        for column, expected in (
            ("pca_rank", rank),
            ("alpha", alpha),
            ("original_num_targets", original_targets),
            ("num_targets", valid_targets),
            ("n_train", 7873),
            ("n_validation", 1575),
            ("n_test", 1968),
        ):
            if float(archived[column]) != float(expected) or float(frozen[column]) != float(expected):
                raise RuntimeError(f"{roi} {column} disagrees across retained and frozen records")
        if abs(archived_mean - expected_mean) > AGGREGATE_TOLERANCE:
            raise RuntimeError(f"{roi} retained/frozen mean correlation differs")

        vertex_map = roi_target_vertex_map(surface_mapping, roi)
        if len(vertex_map) != original_targets:
            raise RuntimeError(f"{roi} surface target count differs from the frozen response count")
        ceiling_path = noise_ceiling_root / f"{roi}.npy"
        ceilings = np.asarray(np.load(ceiling_path), dtype=np.float32).ravel()
        if ceilings.size != original_targets:
            raise RuntimeError(f"{roi} noise-ceiling target count changed")
        valid_mask = np.isfinite(ceilings) & (ceilings > 0.0)
        if int(valid_mask.sum()) != valid_targets:
            raise RuntimeError(f"{roi} finite-positive noise-ceiling mask changed")
        mask_metadata = metadata["noise_ceiling_target_mask"]
        if (
            int(mask_metadata["original_num_targets"]) != original_targets
            or int(mask_metadata["valid_noise_ceiling_targets"]) != valid_targets
            or str(mask_metadata["noise_ceiling_mask_rule"]) != "finite_positive_noise_ceiling"
        ):
            raise RuntimeError(f"{roi} retained noise-ceiling description changed")

        label_value = int(surface_mapping["label_to_value"][roi])
        lh_columns_all = np.flatnonzero(
            surface_mapping["hemispheres"]["lh"]["challenge"] == label_value
        )
        rh_columns_all = np.flatnonzero(
            surface_mapping["hemispheres"]["rh"]["challenge"] == label_value
        )
        if lh_columns_all.size + rh_columns_all.size != original_targets:
            raise RuntimeError(f"{roi} challenge-space column count changed")
        lh_valid = valid_mask[: lh_columns_all.size]
        rh_valid = valid_mask[lh_columns_all.size :]
        specs.append(
            RoiSpec(
                roi=roi,
                rank=rank,
                alpha=alpha,
                original_targets=original_targets,
                valid_targets=valid_targets,
                expected_mean_r=expected_mean,
                archived_mean_r=archived_mean,
                valid_mask=valid_mask,
                lh_columns=lh_columns_all[lh_valid],
                rh_columns=rh_columns_all[rh_valid],
                vertex_map=vertex_map,
            )
        )

        outer = [str(item) for item in artifact["outer_train_image_ids"]]
        test = [str(item) for item in artifact["test_image_ids"]]
        validation = [str(item) for item in artifact["validation_image_ids"]]
        if len(outer) != 7873 or len(test) != 1968 or len(validation) != 1575:
            raise RuntimeError(f"{roi} retained split sizes changed")
        if base_outer is None:
            base_outer, base_test, base_validation = outer, test, validation
        elif outer != base_outer or test != base_test or validation != base_validation:
            raise RuntimeError(f"{roi} image split differs across ROIs")

    assert base_outer is not None and base_test is not None and base_validation is not None
    if sum(spec.original_targets for spec in specs) != EXPECTED_ORIGINAL_TARGETS:
        raise RuntimeError("Combined original stream target count changed")
    if sum(spec.valid_targets for spec in specs) != EXPECTED_VALID_TARGETS:
        raise RuntimeError("Combined valid stream target count changed")
    return specs, base_outer, base_test, base_validation


def ordered_indices(image_ids: np.ndarray, selected_ids: Sequence[str]) -> np.ndarray:
    index = {str(image_id): position for position, image_id in enumerate(image_ids.tolist())}
    missing = [image_id for image_id in selected_ids if image_id not in index]
    if missing:
        raise RuntimeError(f"Retained split contains unknown image IDs: {missing[:3]}")
    return np.asarray([index[image_id] for image_id in selected_ids], dtype=np.int64)


def gather_bilateral(
    lh: np.ndarray,
    rh: np.ndarray,
    row_indices: np.ndarray,
    spec: RoiSpec,
) -> np.ndarray:
    left = np.asarray(lh[np.ix_(row_indices, spec.lh_columns)], dtype=np.float32)
    right = np.asarray(rh[np.ix_(row_indices, spec.rh_columns)], dtype=np.float32)
    values = np.ascontiguousarray(np.concatenate((left, right), axis=1), dtype=np.float32)
    if values.shape != (len(row_indices), spec.valid_targets) or not np.isfinite(values).all():
        raise RuntimeError(f"Unexpected response matrix for {spec.roi}: {values.shape}")
    return values


def select_representative_image(
    lh: np.ndarray,
    rh: np.ndarray,
    test_indices: np.ndarray,
    test_ids: Sequence[str],
    specs: Sequence[RoiSpec],
) -> dict[str, Any]:
    squared_sum = np.zeros(len(test_indices), dtype=np.float64)
    target_count = 0
    for spec in specs:
        left = np.asarray(lh[np.ix_(test_indices, spec.lh_columns)], dtype=np.float32)
        right = np.asarray(rh[np.ix_(test_indices, spec.rh_columns)], dtype=np.float32)
        squared_sum += np.einsum("ij,ij->i", left, left, dtype=np.float64)
        squared_sum += np.einsum("ij,ij->i", right, right, dtype=np.float64)
        target_count += spec.valid_targets
        del left, right
    if target_count != EXPECTED_VALID_TARGETS:
        raise RuntimeError("Representative-image selection target count changed")
    rms = np.sqrt(squared_sum / target_count)
    median = float(np.median(rms))
    distances = np.abs(rms - median)
    minimum = float(np.min(distances))
    tied_positions = np.flatnonzero(np.isclose(distances, minimum, rtol=0.0, atol=1e-15))
    tied = sorted((str(test_ids[position]), int(position)) for position in tied_positions)
    selected_id, selected_position = tied[0]
    if selected_id != EXPECTED_SELECTED_IMAGE_ID:
        raise RuntimeError(
            f"Model-blind representative-image selection changed: {selected_id} != {EXPECTED_SELECTED_IMAGE_ID}"
        )
    return {
        "method": "held-out image closest to the median pooled measured-response RMS",
        "prediction_or_model_score_used": False,
        "heldout_images_considered": int(len(test_ids)),
        "pooled_valid_visual_stream_targets": int(target_count),
        "median_measured_response_rms": median,
        "minimum_absolute_distance_to_median": minimum,
        "equidistant_candidate_image_ids": [item[0] for item in tied],
        "tie_break_rule": "lexicographically smallest image identifier",
        "selected_image_id": selected_id,
        "selected_test_position": int(selected_position),
        "selected_measured_response_rms": float(rms[selected_position]),
    }


def assign_surface_values(
    surfaces: dict[str, np.ndarray],
    spec: RoiSpec,
    values: np.ndarray,
) -> None:
    valid_map = spec.vertex_map.loc[spec.valid_mask].reset_index(drop=True)
    if len(valid_map) != len(values):
        raise RuntimeError(f"{spec.roi} valid surface mapping differs from response vector")
    for hemisphere in ("lh", "rh"):
        rows = valid_map["hemisphere"].astype(str).eq(hemisphere).to_numpy()
        vertices = valid_map.loc[rows, "fsaverage_vertex_index"].to_numpy(dtype=np.int64)
        selected_values = np.asarray(values[rows], dtype=np.float32)
        if np.isfinite(surfaces[hemisphere][vertices]).any():
            raise RuntimeError(f"Overlapping visual-stream surface assignment for {spec.roi}")
        surfaces[hemisphere][vertices] = selected_values


def reconstruct_surfaces(
    lh: np.ndarray,
    rh: np.ndarray,
    rank_arrays: Mapping[int, np.ndarray],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    selected_test_position: int,
    specs: Sequence[RoiSpec],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    predicted = {hemisphere: np.full(163842, np.nan, dtype=np.float32) for hemisphere in ("lh", "rh")}
    measured = {hemisphere: np.full(163842, np.nan, dtype=np.float32) for hemisphere in ("lh", "rh")}
    feature_splits = {
        rank: (
            np.ascontiguousarray(values[train_indices], dtype=np.float32),
            np.ascontiguousarray(values[test_indices], dtype=np.float32),
        )
        for rank, values in rank_arrays.items()
    }
    validations: list[dict[str, Any]] = []
    for spec in specs:
        print(
            f"[neural-pair] reconstructing {spec.roi}: targets={spec.valid_targets} "
            f"rank={spec.rank} alpha={spec.alpha:g}",
            flush=True,
        )
        y_train = gather_bilateral(lh, rh, train_indices, spec)
        y_test = gather_bilateral(lh, rh, test_indices, spec)
        x_train, x_test = feature_splits[spec.rank]
        model = fit_ridge_encoding(x_train, y_train, alpha=spec.alpha)
        del y_train
        predictions = predict_ridge_encoding(model, x_test)
        target_scores = evaluate_encoding(predictions, y_test, metric="correlation")
        observed_mean = float(target_scores.mean())
        absolute_error = abs(observed_mean - spec.expected_mean_r)
        if absolute_error > AGGREGATE_TOLERANCE:
            raise RuntimeError(
                f"{spec.roi} replay does not reproduce the frozen mean correlation: "
                f"{observed_mean} vs {spec.expected_mean_r}"
            )
        selected_prediction = np.asarray(predictions[selected_test_position], dtype=np.float32)
        selected_measurement = np.asarray(y_test[selected_test_position], dtype=np.float32)
        assign_surface_values(predicted, spec, selected_prediction)
        assign_surface_values(measured, spec, selected_measurement)
        validations.append(
            {
                "roi": spec.roi,
                "original_targets": spec.original_targets,
                "valid_targets": spec.valid_targets,
                "pca_rank": spec.rank,
                "ridge_alpha": spec.alpha,
                "frozen_mean_raw_pearson_r": spec.expected_mean_r,
                "replayed_mean_raw_pearson_r": observed_mean,
                "absolute_error": absolute_error,
            }
        )
        print(
            f"[neural-pair] {spec.roi} frozen-mean check: "
            f"r={observed_mean:.9f}, error={absolute_error:.3g}",
            flush=True,
        )
        del y_test, model, predictions, target_scores
        gc.collect()
    for label, surfaces in (("predicted", predicted), ("measured", measured)):
        count = sum(int(np.isfinite(surfaces[hemisphere]).sum()) for hemisphere in ("lh", "rh"))
        if count != EXPECTED_VALID_TARGETS:
            raise RuntimeError(f"{label} surface coverage changed: {count}")
    return predicted, measured, validations


def nice_ceiling(value: float) -> float:
    if not np.isfinite(value) or value <= 0:
        raise RuntimeError(f"Cannot construct a color scale from {value}")
    exponent = math.floor(math.log10(value))
    base = 10.0**exponent
    fraction = value / base
    for candidate in (1.0, 2.0, 2.5, 5.0, 10.0):
        if fraction <= candidate:
            return float(candidate * base)
    raise AssertionError("Unreachable nice-scale branch")


def shared_display_scale(
    predicted: Mapping[str, np.ndarray],
    measured: Mapping[str, np.ndarray],
    quantile: float,
) -> dict[str, Any]:
    if not 0.9 <= quantile <= 1.0:
        raise ValueError("Display-scale quantile must be within 0.9..1.0")
    finite: dict[str, np.ndarray] = {}
    for label, surfaces in (("predicted", predicted), ("measured", measured)):
        values = np.concatenate(
            [surfaces[hemisphere][np.isfinite(surfaces[hemisphere])] for hemisphere in ("lh", "rh")]
        ).astype(np.float64, copy=False)
        finite[label] = values
    raw_limit = max(float(np.quantile(np.abs(values), quantile)) for values in finite.values())
    limit = nice_ceiling(raw_limit)
    return {
        "center": 0.0,
        "symmetric_limit": limit,
        "selection_quantile": float(quantile),
        "raw_quantile_limit_before_rounding": raw_limit,
        "predicted_range": [float(finite["predicted"].min()), float(finite["predicted"].max())],
        "measured_range": [float(finite["measured"].min()), float(finite["measured"].max())],
        "predicted_absolute_quantile": float(np.quantile(np.abs(finite["predicted"]), quantile)),
        "measured_absolute_quantile": float(np.quantile(np.abs(finite["measured"]), quantile)),
        "predicted_clipped_fraction": float(np.mean(np.abs(finite["predicted"]) > limit)),
        "measured_clipped_fraction": float(np.mean(np.abs(finite["measured"]) > limit)),
        "colormap": "RdBu_r",
        "colorbar_label": "Response amplitude (dataset units)",
    }


def render_surface_panel(
    *,
    geometry: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    title: str,
    subtitle: str,
    scale: Mapping[str, Any],
    stem: str,
    output_root: Path,
    token: str,
) -> dict[str, Path]:
    limit = float(scale["symmetric_limit"])
    cmap = mpl.colormaps[str(scale["colormap"])]
    norm = mpl.colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    return render_inflated_panel(
        geometry=geometry,
        scores=scores,
        cmap=cmap,
        norm=norm,
        title=title,
        subtitle=subtitle,
        colorbar_label=str(scale["colorbar_label"]),
        colorbar_ticks=(-limit, 0.0, limit),
        output_root=output_root,
        stem=f".{stem}.{token}",
        formats=("png", "pdf"),
        dpi=300,
    )


def atomic_text(path: Path, text: str, token: str) -> Path:
    temporary = path.parent / f".{path.name}.{token}.tmp"
    temporary.write_text(text, encoding="utf-8", newline="\n")
    return temporary


def output_record_from_temporary(temporary: Path, final_name: str) -> dict[str, Any]:
    return {
        "path": final_name,
        "bytes": int(temporary.stat().st_size),
        "sha256": sha256_file(temporary),
    }


def updated_readme() -> str:
    return """# Paper 1 standalone subfigure pack

Each locally supported panel is exported independently as a high-resolution PNG
and a vector PDF. Panel letters are present in filenames and the inventory only;
they are not drawn inside the images. The earlier composites remain internal
layout references and should not be used as publication artwork.

The behavioral source image is labeled **Example image**. Its COCO identifier
(000000104326) is retained for provenance but does not appear inside the panels.

## Completed predicted/measured cortical pair

Figures 1C and 1D show predicted and measured responses for the same held-out
NSD image, subject, cortical vertices, and color scale. The displayed model is
DINOv2 ViT-S/14 at middle depth (`blocks.8`). The example image was selected
without using model predictions: among the 1,968 held-out images, it was closest
to the median measured-response magnitude pooled over the seven non-overlapping
visual-stream regions.

The retained reduced representation was sufficient to repeat the frozen linear
readout locally. Every region reproduced its frozen mean held-out correlation
within 5e-7 before either panel was written. No DINOv2 inference, dimensionality
reduction, neural-data recomputation, or cluster job was needed. These panels
are an illustration of one held-out case and do not replace the aggregate
neural results.

Both panels use the same smooth-shaded inflated fsaverage geometry, camera
positions, cortical mask, and jointly selected high-contrast response scale.

## Panels still awaiting material

- 2C1 through 2C4: DINOv2 `blocks.2`, `blocks.5`, `blocks.8`, and `blocks.11`
  fixation-density predictions for the selected behavioral image. These require
  the approved bounded behavioral display replay.

No placeholder images are exported for those panels.

## Neural prediction-accuracy surface

Figure 3A is included as an independently editable PNG and PDF. It shows
target-level held-out Pearson correlation for DINOv2 middle depth in subject 01
across lateral and medial views of both hemispheres. It uses retained target
scores; no neural fitting was performed for that panel.

## Removed panel

Figure 3's model-by-system table is excluded from this image pack. The exact
numbers remain available for a manuscript table.

The frozen scientific results were not changed.
"""


def inventory_payload(inventory: pd.DataFrame) -> str:
    frame = inventory.copy()
    changes = {
        "1C": (
            "local_ready",
            "figure1_c_predicted_cortical_response",
            "Predicted cortical response for one held-out image",
            "none",
        ),
        "1D": (
            "local_ready",
            "figure1_d_measured_cortical_response",
            "Measured cortical response paired to 1C",
            "none",
        ),
    }
    for panel_id, (status, stem, content, next_action) in changes.items():
        rows = frame["panel_id"].astype(str).eq(panel_id)
        if int(rows.sum()) != 1:
            raise RuntimeError(f"Expected one inventory row for {panel_id}")
        frame.loc[rows, ["status", "output_stem", "content", "next_action"]] = [
            status,
            stem,
            content,
            next_action,
        ]
    return frame.to_csv(index=False, lineterminator="\n")


def sorted_output_records(records: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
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


def add_or_replace_input(manifest: dict[str, Any], record: Mapping[str, Any]) -> None:
    by_path = {str(item["path"]): dict(item) for item in manifest["inputs"]}
    by_path[str(record["path"])] = dict(record)
    manifest["inputs"] = [by_path[path] for path in sorted(by_path)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/paper1_preliminary_subfigures_local_v1"),
    )
    parser.add_argument("--display-scale-quantile", type=float, default=0.99)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)

    output_root = resolve(args.output_root)
    if not output_root.is_dir() or not (output_root / "manifest.json").is_file():
        raise RuntimeError("The existing standalone-panel directory is required; no new output directory is created")
    archive_path = output_root / "paper1_neural_replay_inputs.tgz"
    checksum_path = output_root / "paper1_neural_replay_inputs.tgz.sha256"
    freeze_path = resolve("outputs/paper1_analysis_v2/freeze/manifest.json")
    pack_manifest_path = output_root / "manifest.json"
    inventory_path = output_root / "subfigure_inventory.csv"
    readme_path = output_root / "README.md"
    final_paths = {
        "predicted_png": output_root / "figure1_c_predicted_cortical_response.png",
        "predicted_pdf": output_root / "figure1_c_predicted_cortical_response.pdf",
        "measured_png": output_root / "figure1_d_measured_cortical_response.png",
        "measured_pdf": output_root / "figure1_d_measured_cortical_response.pdf",
    }
    if not args.replace and any(path.exists() for path in final_paths.values()):
        raise FileExistsError("Figure 1 cortical-pair output already exists; use --replace for an intentional redraw")

    pack_manifest = read_json(pack_manifest_path)
    if pack_manifest.get("status") != "complete" or pack_manifest.get("controlling_analysis_bundle_id") != ANALYSIS_BUNDLE_ID:
        raise RuntimeError("Existing standalone pack is not bound to the controlling bundle")
    for record in pack_manifest["outputs"]:
        verify_recorded_file(output_root, record)

    _, frozen_table_path = verify_controlling_neural_table(freeze_path)
    frozen_table = pd.read_csv(frozen_table_path, low_memory=False)
    payloads, rank_arrays, image_ids = load_verified_archive(archive_path, checksum_path)
    surface_config = yaml.safe_load(resolve("configs/paper1_neural_surface_targets_v1.yaml").read_text(encoding="utf-8"))
    surface_mapping = load_surface_mapping(surface_config)
    noise_ceiling_root = resolve("data/raw/nsd_algonauts/subj01/noise_ceilings")
    specs, outer_train_ids, test_ids, validation_ids = build_roi_specs(
        payloads, frozen_table, surface_mapping, noise_ceiling_root
    )
    if set(outer_train_ids) & set(test_ids) or set(outer_train_ids) | set(test_ids) != set(image_ids.tolist()):
        raise RuntimeError("Retained outer-train/test partition is not a complete disjoint image partition")
    if not set(validation_ids).issubset(outer_train_ids):
        raise RuntimeError("Retained validation images are not within outer training")
    train_indices = ordered_indices(image_ids, outer_train_ids)
    test_indices = ordered_indices(image_ids, test_ids)

    fmri_root = resolve("data/raw/nsd_algonauts/subj01/training_split/training_fmri")
    lh_fmri_path = fmri_root / "lh_training_fmri.npy"
    rh_fmri_path = fmri_root / "rh_training_fmri.npy"
    lh = np.load(lh_fmri_path, mmap_mode="r")
    rh = np.load(rh_fmri_path, mmap_mode="r")
    expected_lh = len(surface_mapping["hemispheres"]["lh"]["challenge"])
    expected_rh = len(surface_mapping["hemispheres"]["rh"]["challenge"])
    if lh.shape != (9841, expected_lh) or rh.shape != (9841, expected_rh):
        raise RuntimeError(f"Consolidated response matrix shape changed: lh={lh.shape}, rh={rh.shape}")

    selection = select_representative_image(lh, rh, test_indices, test_ids, specs)
    selected_global_index = int(test_indices[int(selection["selected_test_position"])])
    if selected_global_index != EXPECTED_SELECTED_GLOBAL_INDEX:
        raise RuntimeError("Selected held-out image global index changed")
    selection["selected_global_image_index_zero_based"] = selected_global_index
    selection["selected_source_image"] = project_relative(
        resolve(
            f"data/raw/nsd_algonauts/subj01/training_split/training_images/"
            f"{selection['selected_image_id']}.png"
        )
    )
    source_image_path = resolve(selection["selected_source_image"])
    selection["selected_source_image_sha256"] = sha256_file(source_image_path)
    print(
        f"[neural-pair] model-blind representative image: {selection['selected_image_id']} "
        f"(RMS={selection['selected_measured_response_rms']:.9f})",
        flush=True,
    )

    predicted, measured, validations = reconstruct_surfaces(
        lh,
        rh,
        rank_arrays,
        train_indices,
        test_indices,
        int(selection["selected_test_position"]),
        specs,
    )
    scale = shared_display_scale(predicted, measured, float(args.display_scale_quantile))
    if scale["predicted_clipped_fraction"] > 0.01 + 1e-12 or scale["measured_clipped_fraction"] > 0.01 + 1e-12:
        raise RuntimeError("Rounded shared display scale clips more than the declared one-percent bound")

    geometry_path = resolve("data/raw/nsd_algonauts/fsaverage_display_geometry.npz")
    geometry_manifest_path = resolve("data/raw/nsd_algonauts/fsaverage_display_geometry_manifest.json")
    geometry_manifest = read_json(geometry_manifest_path)
    if geometry_manifest.get("status") != "complete":
        raise RuntimeError("fsaverage display geometry is not complete")
    normalized_geometry = geometry_manifest["normalized_geometry"]
    if sha256_file(geometry_path) != str(normalized_geometry["sha256"]):
        raise RuntimeError("fsaverage display geometry content changed")
    with np.load(geometry_path) as loaded:
        geometry = {key: np.asarray(loaded[key]) for key in loaded.files}

    token = uuid.uuid4().hex
    temporary_paths: list[Path] = []
    try:
        subtitle = ""
        predicted_temp = render_surface_panel(
            geometry=geometry,
            scores=predicted,
            title="Predicted cortical response",
            subtitle=subtitle,
            scale=scale,
            stem="figure1_c_predicted_cortical_response",
            output_root=output_root,
            token=token,
        )
        measured_temp = render_surface_panel(
            geometry=geometry,
            scores=measured,
            title="Measured cortical response",
            subtitle=subtitle,
            scale=scale,
            stem="figure1_d_measured_cortical_response",
            output_root=output_root,
            token=token,
        )
        temporary_paths.extend(predicted_temp.values())
        temporary_paths.extend(measured_temp.values())

        inventory = pd.read_csv(inventory_path, keep_default_na=False)
        inventory_temp = atomic_text(inventory_path, inventory_payload(inventory), token)
        readme_temp = atomic_text(readme_path, updated_readme(), token)
        temporary_paths.extend((inventory_temp, readme_temp))

        output_records = {str(record["path"]): dict(record) for record in pack_manifest["outputs"]}
        additions = {
            "figure1_c_predicted_cortical_response.png": predicted_temp["png"],
            "figure1_c_predicted_cortical_response.pdf": predicted_temp["pdf"],
            "figure1_d_measured_cortical_response.png": measured_temp["png"],
            "figure1_d_measured_cortical_response.pdf": measured_temp["pdf"],
            "subfigure_inventory.csv": inventory_temp,
            "README.md": readme_temp,
        }
        for final_name, temporary in additions.items():
            output_records[final_name] = output_record_from_temporary(temporary, final_name)

        inventory_updated = pd.read_csv(io.StringIO(inventory_temp.read_text(encoding="utf-8")), keep_default_na=False)
        panel_inventory = inventory_updated.to_dict(orient="records")
        now = datetime.now(timezone.utc).isoformat()
        pack_manifest["updated_at"] = now
        pack_manifest["frozen_bundle_mutated"] = False
        pack_manifest["cluster_access_performed"] = False
        pack_manifest["cluster_asset_retrieval_performed_by_user"] = True
        pack_manifest["cluster_job_submitted_for_figure1_neural_pair"] = False
        pack_manifest["decisions"]["figure1_predicted_measured_cortical_pair"] = "local_ready"
        pack_manifest["panel_inventory"] = panel_inventory
        pack_manifest["outputs"] = sorted_output_records(output_records)
        pack_manifest["config"] = file_record(
            resolve("configs/paper1_preliminary_subfigures_local_v1.yaml")
        )
        pack_manifest["figure1_neural_response_pair"] = {
            "status": "local_ready",
            "panel_stems": {
                "predicted": "figure1_c_predicted_cortical_response",
                "measured": "figure1_d_measured_cortical_response",
            },
            "subject_id": SUBJECT_ID,
            "model": "DINOv2 ViT-S/14",
            "model_id": MODEL_ID,
            "layer": LAYER,
            "displayed_depth": "middle depth (layer 9 of 12)",
            "representation_id": REPRESENTATION_ID,
            "preprocessing_profile": PREPROCESSING_PROFILE,
            "split_id": SPLIT_ID,
            "selection": selection,
            "surface_coverage": {
                "selected_nonoverlapping_rois": list(EXPECTED_ROIS),
                "original_targets": EXPECTED_ORIGINAL_TARGETS,
                "valid_positive_noise_ceiling_targets": EXPECTED_VALID_TARGETS,
                "excluded_zero_noise_ceiling_targets": EXPECTED_ORIGINAL_TARGETS - EXPECTED_VALID_TARGETS,
            },
            "display_scale": scale,
            "rendering": {
                "surface": "FreeSurfer fsaverage inflated",
                "backend": "PyVista smooth shading",
                "replacement_in_place": True,
                "separate_panel_normalization": False,
            },
            "validation": {
                "aggregate_absolute_tolerance": AGGREGATE_TOLERANCE,
                "all_roi_means_reproduced": True,
                "maximum_absolute_error": max(item["absolute_error"] for item in validations),
                "per_roi": validations,
            },
            "reconstruction_scope": {
                "display_only": True,
                "scientific_result_changed": False,
                "dinov2_inference_rerun": False,
                "pca_rerun": False,
                "neural_data_recomputed": False,
                "local_frozen_linear_readout_refit": True,
                "cluster_job_submitted": False,
            },
            "replay_archive_sha256": REPLAY_ARCHIVE_SHA256,
            "surface_geometry_manifest": project_relative(geometry_manifest_path),
            "surface_geometry_manifest_sha256": sha256_file(geometry_manifest_path),
            "renderer": file_record(Path(__file__).resolve()),
        }
        for input_path in (
            archive_path,
            checksum_path,
            lh_fmri_path,
            rh_fmri_path,
            source_image_path,
            resolve("scripts/paper1_cortical_rendering.py"),
        ):
            add_or_replace_input(pack_manifest, file_record(input_path))
        for roi in EXPECTED_ROIS:
            add_or_replace_input(pack_manifest, file_record(noise_ceiling_root / f"{roi}.npy"))
        for relative in (
            "mapping_streams.npy",
            "lh.streams_challenge_space.npy",
            "rh.streams_challenge_space.npy",
            "lh.streams_fsaverage_space.npy",
            "rh.streams_fsaverage_space.npy",
            "lh.all-vertices_fsaverage_space.npy",
            "rh.all-vertices_fsaverage_space.npy",
        ):
            add_or_replace_input(
                pack_manifest,
                file_record(resolve("data/raw/nsd_algonauts/subj01/roi_masks") / relative),
            )
        manifest_temp = atomic_text(
            pack_manifest_path,
            json.dumps(pack_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            token,
        )
        temporary_paths.append(manifest_temp)

        replacements = (
            (predicted_temp["png"], final_paths["predicted_png"]),
            (predicted_temp["pdf"], final_paths["predicted_pdf"]),
            (measured_temp["png"], final_paths["measured_png"]),
            (measured_temp["pdf"], final_paths["measured_pdf"]),
            (readme_temp, readme_path),
            (inventory_temp, inventory_path),
            (manifest_temp, pack_manifest_path),
        )
        for temporary, final in replacements:
            os.replace(temporary, final)
            if temporary in temporary_paths:
                temporary_paths.remove(temporary)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)

    print(f"PAPER1_NEURAL_RESPONSE_PAIR_PASS {output_root}")
    print(f"selected_image_id={selection['selected_image_id']}")
    print(f"valid_targets={EXPECTED_VALID_TARGETS}")
    print(f"shared_symmetric_limit={scale['symmetric_limit']}")
    print(f"maximum_roi_mean_absolute_error={max(item['absolute_error'] for item in validations):.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
