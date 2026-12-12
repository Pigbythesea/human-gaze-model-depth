#!/usr/bin/env python3
"""Normalize Paper 1 neural evidence and independently calibrate target scores.

The scientific hierarchy is target -> ROI -> subject.  ROI composites use an
equal-ROI mean within each subject; subject rows remain explicit for the joint
human-sample bootstrap.  Target-level intervals emitted here are descriptive
calibration only because voxels/vertices are spatially dependent and are not
an independent human sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml


SCHEMA_VERSION = "hma.paper1.analysis_v2.neural_normalization.v1"
CALIBRATION_ROLE = "descriptive_iid_target_calibration_not_human_sample_inference"
GLOBAL_KEY = ["representation_id", "subject_id", "roi", "split_seed"]


def _long_path(path: Path) -> str:
    value = str(path.resolve())
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return value
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


def _open(path: Path, mode: str = "rb", **kwargs: Any):
    return open(_long_path(path), mode, **kwargs)


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    with _open(path, "rb") as handle:
        return pd.read_csv(handle, **kwargs)


def read_json(path: Path) -> Any:
    with _open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with _open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, path)


def atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def pipe_join(values: Iterable[Any]) -> str:
    return "|".join(sorted({str(value) for value in values if pd.notna(value) and str(value) != ""}))


def model_dependence_map(blocks: Mapping[str, list[str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for block, models in blocks.items():
        for model in models:
            if model in result:
                raise ValueError(f"Model {model!r} occurs in multiple dependence blocks")
            result[model] = block
    return result


def roi_composite_map(composites: Mapping[str, list[str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for composite, rois in composites.items():
        for roi in rois:
            if roi in result:
                raise ValueError(f"ROI {roi!r} occurs in multiple composites")
            result[roi] = composite
    return result


def normalize_neural_tables(
    neural: pd.DataFrame,
    *,
    dependence_map: Mapping[str, str],
    roi_map: Mapping[str, str],
) -> dict[str, pd.DataFrame]:
    subject_roi = neural.copy()
    subject_roi.insert(0, "analysis_schema_version", SCHEMA_VERSION)
    subject_roi.insert(1, "dependence_block", subject_roi["model_id"].map(dependence_map).fillna(""))
    subject_roi.insert(2, "roi_composite", subject_roi["roi"].map(roi_map))
    if subject_roi["roi_composite"].isna().any():
        missing = sorted(subject_roi.loc[subject_roi["roi_composite"].isna(), "roi"].astype(str).unique())
        raise ValueError(f"ROIs absent from the frozen composite map: {missing}")

    identity = [
        "model_id", "runtime_model_id", "family", "model_role", "stratum",
        "representation_id", "canonical_representation_id", "anchor", "layer",
        "preprocessing_profile", "source_digest", "checkpoint_digest",
        "representation_contract_digest", "subject_id", "split_seed", "split_id",
        "dependence_block", "roi_composite",
    ]
    summary_rows: list[dict[str, Any]] = []
    for key, group in subject_roi.groupby(identity, dropna=False, sort=True):
        row = dict(zip(identity, key))
        primary = pd.to_numeric(group["mean_raw_pearson_r"], errors="coerce")
        sensitivity = pd.to_numeric(group["mean_noise_normalized_score"], errors="coerce")
        if not np.isfinite(primary).all() or not np.isfinite(sensitivity).all():
            raise ValueError(f"Nonfinite neural score in subject composite {key}")
        row.update(
            {
                "neural_raw_pearson_r": float(primary.mean()),
                "neural_noise_normalized_score": float(sensitivity.mean()),
                "roi_count": int(group["roi"].nunique()),
                "rois": pipe_join(group["roi"]),
                "roi_weighting": "equal_roi",
                "target_counts": pipe_join(group["num_targets"]),
                "pca_ranks": pipe_join(group["pca_rank"]),
                "ridge_alphas": pipe_join(group["ridge_alpha"]),
                "valid_noise_ceiling_fraction_min": float(
                    pd.to_numeric(group["valid_noise_ceiling_fraction"], errors="coerce").min()
                ),
            }
        )
        summary_rows.append(row)
    subject_composite = pd.DataFrame(summary_rows)
    subject_composite.insert(0, "analysis_schema_version", SCHEMA_VERSION)

    representation_identity = [
        "model_id", "family", "stratum", "representation_id", "canonical_representation_id",
        "anchor", "layer", "preprocessing_profile", "split_seed",
        "dependence_block", "roi_composite",
    ]
    representation_rows: list[dict[str, Any]] = []
    for key, group in subject_composite.groupby(representation_identity, dropna=False, sort=True):
        row = dict(zip(representation_identity, key))
        primary = pd.to_numeric(group["neural_raw_pearson_r"], errors="coerce").to_numpy(np.float64)
        sensitivity = pd.to_numeric(group["neural_noise_normalized_score"], errors="coerce").to_numpy(np.float64)
        n = len(primary)
        if n < 1:
            raise ValueError("Empty neural representation group")
        row.update(
            {
                "neural_raw_pearson_r": float(np.mean(primary)),
                "neural_noise_normalized_score": float(np.mean(sensitivity)),
                "subject_count": n,
                "subjects": pipe_join(group["subject_id"]),
                "split_ids": pipe_join(group["split_id"]),
                "subject_standard_deviation_raw_pearson_r": float(np.std(primary, ddof=1)) if n > 1 else math.nan,
                "subject_standard_error_raw_pearson_r": float(np.std(primary, ddof=1) / math.sqrt(n)) if n > 1 else math.nan,
                "subject_weighting": "equal_subject",
                "roi_weighting": "equal_roi_within_subject",
            }
        )
        representation_rows.append(row)
    representation_composite = pd.DataFrame(representation_rows)
    representation_composite.insert(0, "analysis_schema_version", SCHEMA_VERSION)

    confirmatory_subjects = subject_composite[subject_composite["stratum"] == "confirmatory"].copy()
    model_subject_identity = [
        "model_id", "family", "preprocessing_profile", "dependence_block", "subject_id",
        "split_seed", "roi_composite",
    ]
    model_subject_rows: list[dict[str, Any]] = []
    for key, group in confirmatory_subjects.groupby(model_subject_identity, dropna=False, sort=True):
        row = dict(zip(model_subject_identity, key))
        anchors = set(group["anchor"].astype(str))
        if anchors != {"a1", "a2", "a3", "a4"} or len(group) != 4:
            raise ValueError(f"Confirmatory model-subject composite lacks four anchors: {key}, {anchors}")
        row.update(
            {
                "neural_raw_pearson_r": float(pd.to_numeric(group["neural_raw_pearson_r"]).mean()),
                "neural_noise_normalized_score": float(
                    pd.to_numeric(group["neural_noise_normalized_score"]).mean()
                ),
                "anchor_count": 4,
                "representation_ids": pipe_join(group["representation_id"]),
                "anchor_weighting": "equal_anchor",
                "roi_weighting": "equal_roi_within_subject",
            }
        )
        model_subject_rows.append(row)
    model_subject_composite = pd.DataFrame(model_subject_rows)
    model_subject_composite.insert(0, "analysis_schema_version", SCHEMA_VERSION)

    model_identity = [
        "model_id", "family", "preprocessing_profile", "dependence_block", "roi_composite"
    ]
    model_rows: list[dict[str, Any]] = []
    for key, group in model_subject_composite.groupby(model_identity, dropna=False, sort=True):
        row = dict(zip(model_identity, key))
        if set(group["subject_id"].astype(str)) != {"subj01", "subj02", "subj03", "subj04"}:
            raise ValueError(f"Confirmatory model composite lacks the four frozen subjects: {key}")
        primary = pd.to_numeric(group["neural_raw_pearson_r"]).to_numpy(np.float64)
        sensitivity = pd.to_numeric(group["neural_noise_normalized_score"]).to_numpy(np.float64)
        row.update(
            {
                "neural_raw_pearson_r": float(primary.mean()),
                "neural_noise_normalized_score": float(sensitivity.mean()),
                "subject_count": len(primary),
                "subject_standard_deviation_raw_pearson_r": float(primary.std(ddof=1)),
                "subject_standard_error_raw_pearson_r": float(primary.std(ddof=1) / math.sqrt(len(primary))),
                "subject_weighting": "equal_subject",
                "anchor_weighting": "equal_anchor_within_subject",
                "roi_weighting": "equal_roi_within_subject",
            }
        )
        model_rows.append(row)
    model_composite = pd.DataFrame(model_rows)
    model_composite.insert(0, "analysis_schema_version", SCHEMA_VERSION)

    return {
        "subject_roi": subject_roi,
        "subject_composite": subject_composite,
        "representation_composite": representation_composite,
        "model_subject_composite": model_subject_composite,
        "model_composite": model_composite,
    }


def summarize_target_group(group: pd.DataFrame) -> dict[str, Any]:
    pearson = pd.to_numeric(group["pearson_r"], errors="coerce").to_numpy(np.float64)
    normalized = pd.to_numeric(group["noise_normalized_score"], errors="coerce").to_numpy(np.float64)
    valid_noise = group["valid_noise_ceiling"].astype(bool).to_numpy()
    valid_prediction = group["valid_prediction_variance"].astype(bool).to_numpy()
    valid_target = group["valid_target_variance"].astype(bool).to_numpy()
    finite = np.isfinite(pearson)
    if not finite.all():
        raise ValueError("Target Pearson scores must all be finite")
    n = len(pearson)
    standard_deviation = float(np.std(pearson, ddof=1)) if n > 1 else math.nan
    standard_error = standard_deviation / math.sqrt(n) if n > 1 else math.nan
    quantiles = np.quantile(pearson, [0.025, 0.25, 0.5, 0.75, 0.975])
    target_indices = pd.to_numeric(group["target_index"], errors="raise").astype(np.int64)
    return {
        "target_rows": n,
        "target_index_unique": int(target_indices.nunique()),
        "target_index_min": int(target_indices.min()),
        "target_index_max": int(target_indices.max()),
        "mean_raw_pearson_r_recomputed": float(np.mean(pearson)),
        "median_raw_pearson_r_recomputed": float(np.median(pearson)),
        "std_raw_pearson_r_recomputed": standard_deviation,
        "raw_pearson_r_q025": float(quantiles[0]),
        "raw_pearson_r_q25": float(quantiles[1]),
        "raw_pearson_r_q75": float(quantiles[3]),
        "raw_pearson_r_q975": float(quantiles[4]),
        "fraction_positive_raw_pearson_r": float(np.mean(pearson > 0)),
        "mean_noise_normalized_score_recomputed": float(np.mean(normalized[np.isfinite(normalized)])),
        "median_noise_normalized_score_recomputed": float(np.median(normalized[np.isfinite(normalized)])),
        "valid_noise_ceiling_targets_recomputed": int(valid_noise.sum()),
        "valid_prediction_variance_targets": int(valid_prediction.sum()),
        "valid_target_variance_targets": int(valid_target.sum()),
        "iid_target_standard_error_raw_pearson_r": standard_error,
        "iid_target_normal_ci_low": float(np.mean(pearson) - 1.959963984540054 * standard_error),
        "iid_target_normal_ci_high": float(np.mean(pearson) + 1.959963984540054 * standard_error),
        "target_interval_role": CALIBRATION_ROLE,
    }


def scan_target_files(
    *,
    target_entries: list[Mapping[str, Any]],
    source_by_path: Mapping[str, Mapping[str, Any]],
    snapshot_root: Path,
    checkpoint_path: Path,
    config_sha256: str,
    source_manifest_sha256: str,
    tolerance: float,
    progress_files: int,
    file_limit: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    selected_entries = target_entries[:file_limit] if file_limit is not None else target_entries
    header = {
        "record_type": "header",
        "schema_version": SCHEMA_VERSION,
        "config_sha256": config_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "selected_target_files": len(selected_entries),
    }
    records: dict[str, dict[str, Any]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        if not lines or lines[0] != header:
            raise RuntimeError(
                f"Existing target checkpoint is incompatible: {checkpoint_path}. "
                "Use a new --output-root for a different contract or scan scope."
            )
        records = {row["relative_path"]: row for row in lines[1:]}
    else:
        checkpoint_path.write_text(json.dumps(header, sort_keys=True) + "\n", encoding="utf-8")

    usecols = [
        "model_id", "representation_id", "preprocessing_profile", "subject_id", "roi",
        "split_seed", "target_index", "pearson_r", "noise_normalized_score",
        "valid_noise_ceiling", "valid_prediction_variance", "valid_target_variance",
        "source_digest", "checkpoint_digest", "representation_contract_digest",
    ]
    processed_bytes = sum(int(source_by_path[path].get("bytes", 0)) for path in records)
    for index, entry in enumerate(selected_entries, 1):
        relative = str(entry["path"])
        if relative in records:
            continue
        target_path = snapshot_root / Path(relative)
        paired_relative = relative.rsplit("/", 1)[0] + "/encoding_scores.csv"
        paired_entry = source_by_path.get(paired_relative)
        if paired_entry is None:
            raise ValueError(f"Missing paired neural aggregate in source manifest: {paired_relative}")
        target = read_csv(target_path, usecols=usecols, low_memory=False)
        paired = read_csv(snapshot_root / Path(paired_relative), low_memory=False)
        duplicate_targets = int(target.duplicated(["representation_id", "target_index"]).sum())
        summaries: list[dict[str, Any]] = []
        paired_failures: list[dict[str, Any]] = []
        for representation_id, group in target.groupby("representation_id", sort=False):
            identity_columns = [
                "model_id", "preprocessing_profile", "subject_id", "roi", "split_seed",
                "source_digest", "checkpoint_digest", "representation_contract_digest",
            ]
            identities = group[identity_columns].drop_duplicates()
            if len(identities) != 1:
                raise ValueError(f"Inconsistent identity fields in {relative} representation {representation_id}")
            summary = {"representation_id": str(representation_id), **identities.iloc[0].to_dict()}
            summary.update(summarize_target_group(group))
            summary["target_file"] = relative
            summary["target_file_sha256"] = entry["sha256"]
            match = paired[paired["representation_id"].astype(str) == str(representation_id)]
            if len(match) != 1:
                raise ValueError(f"Paired aggregate match count {len(match)} for {relative} {representation_id}")
            aggregate = match.iloc[0]
            comparisons = {
                "mean_raw_pearson_r": (
                    summary["mean_raw_pearson_r_recomputed"], float(aggregate["mean_raw_pearson_r"])
                ),
                "median_raw_pearson_r": (
                    summary["median_raw_pearson_r_recomputed"], float(aggregate["median_raw_pearson_r"])
                ),
                "std_score": (summary["std_raw_pearson_r_recomputed"], float(aggregate["std_score"])),
                "mean_noise_normalized_score": (
                    summary["mean_noise_normalized_score_recomputed"], float(aggregate["mean_noise_normalized_score"])
                ),
                "median_noise_normalized_score": (
                    summary["median_noise_normalized_score_recomputed"], float(aggregate["median_noise_normalized_score"])
                ),
                "num_targets": (float(summary["target_rows"]), float(aggregate["num_targets"])),
                "valid_noise_ceiling_targets": (
                    float(summary["valid_noise_ceiling_targets_recomputed"]),
                    float(aggregate["valid_noise_ceiling_targets"]),
                ),
            }
            errors = {name: abs(observed - expected) for name, (observed, expected) in comparisons.items()}
            summary.update({f"paired_aggregate_absolute_error_{name}": value for name, value in errors.items()})
            failures = [name for name, value in errors.items() if not math.isfinite(value) or value > tolerance]
            if summary["target_index_unique"] != summary["target_rows"]:
                failures.append("target_index_uniqueness")
            if failures:
                paired_failures.append({"representation_id": representation_id, "failures": failures})
            summaries.append(summary)
        file_record = {
            "record_type": "target_file",
            "relative_path": relative,
            "source_sha256": entry["sha256"],
            "source_bytes": int(entry["bytes"]),
            "target_rows": len(target),
            "representations": len(summaries),
            "duplicate_representation_target_rows": duplicate_targets,
            "paired_aggregate_failures": paired_failures,
            "summaries": summaries,
        }
        with checkpoint_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(file_record, sort_keys=True) + "\n")
            handle.flush()
        records[relative] = file_record
        processed_bytes += int(entry["bytes"])
        if index % progress_files == 0 or index == len(selected_entries):
            print(
                f"TARGET_SCAN files={len(records)}/{len(selected_entries)} "
                f"source_gib={processed_bytes / 1024**3:.2f}",
                flush=True,
            )

    ordered = [records[str(entry["path"])] for entry in selected_entries]
    file_rows = []
    calibration_rows = []
    maximum_errors: dict[str, float] = {}
    for record in ordered:
        file_rows.append({key: value for key, value in record.items() if key != "summaries"})
        calibration_rows.extend(record["summaries"])
        for summary in record["summaries"]:
            for key, value in summary.items():
                if key.startswith("paired_aggregate_absolute_error_"):
                    maximum_errors[key] = max(maximum_errors.get(key, 0.0), float(value))
    return pd.DataFrame(calibration_rows), pd.DataFrame(file_rows), maximum_errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_analysis_v2.yaml"))
    parser.add_argument("--output-root", type=Path, help="Override analysis output root.")
    parser.add_argument("--target-file-limit", type=int, help="Diagnostic-only prefix of target files.")
    parser.add_argument("--skip-target-scan", action="store_true", help="Diagnostic normalization smoke test only.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    config_path = resolve_path(project_root, args.config)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config_hash = sha256_file(config_path)
    frozen_root = resolve_path(project_root, config["paths"]["output_root"])
    output_root = (args.output_root or frozen_root) / "neural"
    output_root.mkdir(parents=True, exist_ok=True)
    run_kind = "frozen" if args.output_root is None and args.target_file_limit is None and not args.skip_target_scan else "diagnostic_override"
    if run_kind == "frozen":
        input_audit = read_json(frozen_root / "audits" / "input_audit.json")
        behavioral_manifest = read_json(frozen_root / "behavioral" / "manifest.json")
        if input_audit.get("status") != "pass" or behavioral_manifest.get("status") != "complete":
            raise RuntimeError("Frozen neural normalization requires passing input and behavioral manifests")

    neural_root = resolve_path(project_root, config["paths"]["neural_publication_root"])
    neural_path = neural_root / "encoding_scores.csv"
    neural = read_csv(neural_path, low_memory=False)
    dependence_map = model_dependence_map(config["dependence_blocks"])
    roi_map = roi_composite_map(config["roi_composites"])
    tables = normalize_neural_tables(neural, dependence_map=dependence_map, roi_map=roi_map)
    expected = config["expected_coverage"]["neural"]
    expected_counts = {
        "subject_roi": expected["aggregate_rows"],
        "subject_composite": 2320,
        "representation_composite": 580,
        "model_subject_composite": 480,
        "model_composite": 120,
    }
    for name, count in expected_counts.items():
        if len(tables[name]) != count:
            raise ValueError(f"Normalized neural {name} rows {len(tables[name])} != {count}")
    output_files: dict[str, Any] = {}
    for name, frame in tables.items():
        path = output_root / f"neural_{name}_v2.csv"
        atomic_csv(frame, path)
        output_files[name] = {"path": path.name, "rows": len(frame), "sha256": sha256_file(path)}
        print(f"NORMALIZED table={name} rows={len(frame)}", flush=True)

    calibration = pd.DataFrame()
    file_audit = pd.DataFrame()
    maximum_errors: dict[str, float] = {}
    target_entries: list[Mapping[str, Any]] = []
    source_manifest_hash = config["immutable_identities"]["evidence_source_manifest_sha256"]
    if not args.skip_target_scan:
        manifest_path = resolve_path(project_root, config["paths"]["evidence_source_manifest"])
        manifest = read_json(manifest_path)
        source_by_path = {row["path"]: row for row in manifest["files"]}
        target_entries = sorted(
            (row for row in manifest["files"] if row["path"].endswith("/encoding_target_scores.csv")),
            key=lambda row: row["path"],
        )
        snapshot_root = resolve_path(project_root, config["paths"]["evidence_snapshot_root"])
        calibration, file_audit, maximum_errors = scan_target_files(
            target_entries=target_entries,
            source_by_path=source_by_path,
            snapshot_root=snapshot_root,
            checkpoint_path=output_root / "target_scan_checkpoint.jsonl",
            config_sha256=config_hash,
            source_manifest_sha256=source_manifest_hash,
            tolerance=float(config["neural_normalizer"]["target_reaggregation_absolute_tolerance"]),
            progress_files=int(config["neural_normalizer"]["target_scan_progress_files"]),
            file_limit=args.target_file_limit,
        )
        if args.target_file_limit is None:
            if len(file_audit) != expected["target_score_files"] or len(calibration) != expected["aggregate_rows"]:
                raise ValueError(
                    f"Target calibration coverage files={len(file_audit)}, rows={len(calibration)}"
                )
            if int(file_audit["duplicate_representation_target_rows"].sum()) != 0:
                raise ValueError("Duplicate representation-target keys in target evidence")
            failure_files = int(file_audit["paired_aggregate_failures"].map(len).gt(0).sum())
            if failure_files:
                raise ValueError(f"Target reaggregation failed in {failure_files} files")

            merged = calibration.merge(
                neural,
                on=GLOBAL_KEY,
                how="outer",
                validate="one_to_one",
                indicator=True,
                suffixes=("_target", "_global"),
            )
            if set(merged["_merge"]) != {"both"}:
                raise ValueError(f"Target/global neural key mismatch: {merged['_merge'].value_counts().to_dict()}")
            global_comparisons = {
                "mean_raw_pearson_r": "mean_raw_pearson_r_recomputed",
                "median_raw_pearson_r": "median_raw_pearson_r_recomputed",
                "std_score": "std_raw_pearson_r_recomputed",
                "mean_noise_normalized_score": "mean_noise_normalized_score_recomputed",
                "median_noise_normalized_score": "median_noise_normalized_score_recomputed",
                "num_targets": "target_rows",
                "valid_noise_ceiling_targets": "valid_noise_ceiling_targets_recomputed",
            }
            tolerance = float(config["neural_normalizer"]["target_reaggregation_absolute_tolerance"])
            for source_column, recomputed_column in global_comparisons.items():
                error = np.abs(
                    pd.to_numeric(merged[source_column], errors="coerce")
                    - pd.to_numeric(merged[recomputed_column], errors="coerce")
                )
                maximum_errors[f"global_aggregate_absolute_error_{source_column}"] = float(error.max())
                if (~np.isfinite(error) | (error > tolerance)).any():
                    raise ValueError(f"Global target reaggregation mismatch for {source_column}")

        calibration_path = output_root / "neural_target_calibration_v2.csv"
        file_audit_path = output_root / "neural_target_file_audit_v2.csv"
        atomic_csv(calibration, calibration_path)
        atomic_csv(file_audit, file_audit_path)
        output_files["target_calibration"] = {
            "path": calibration_path.name, "rows": len(calibration), "sha256": sha256_file(calibration_path)
        }
        output_files["target_file_audit"] = {
            "path": file_audit_path.name, "rows": len(file_audit), "sha256": sha256_file(file_audit_path)
        }

    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if run_kind == "frozen" else "diagnostic_complete",
        "run_kind": run_kind,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "source_neural_path": str(neural_path),
        "source_neural_sha256": sha256_file(neural_path),
        "source_neural_rows": len(neural),
        "aggregation_policy": {
            "target_to_roi": "mean_raw_pearson_r_from_retained_target_scores",
            "roi_to_composite": "equal_roi_within_subject",
            "subject": "preserved_for_human_sample_bootstrap_then_equal_subject_point",
            "anchor_to_model": "equal_anchor_within_subject",
        },
        "target_calibration": {
            "files": len(file_audit),
            "rows": len(calibration),
            "source_manifest_sha256": source_manifest_hash,
            "maximum_reaggregation_errors": maximum_errors,
            "interval_role": CALIBRATION_ROLE,
            "spatial_dependence_limitation": (
                "Voxel/vertex target intervals assume IID targets and are descriptive calibration only; "
                "paper inference resamples human subjects, not targets."
            ),
            "checkpoint": "target_scan_checkpoint.jsonl" if not args.skip_target_scan else "",
        },
        "outputs": output_files,
    }
    manifest_path = output_root / "manifest.json"
    atomic_json(manifest_payload, manifest_path)
    print(f"PAPER1_NEURAL_V2_NORMALIZATION_{'PASS' if run_kind == 'frozen' else 'DIAGNOSTIC_PASS'}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
