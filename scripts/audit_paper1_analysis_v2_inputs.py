#!/usr/bin/env python3
"""Fail-closed input and provenance gate for the Paper 1 v2 analysis lane.

This script deliberately does not compute a scientific result.  It proves that
the immutable behavioral materialization, restored cell evidence, neural
aggregate, target-level neural files, frozen representation contract, model
dependence map, and ROI map are mutually compatible inputs for later reducers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd
import yaml


SCHEMA_VERSION = "hma.paper1.analysis_v2.input_audit.v1"


def _long_path(path: Path) -> str:
    """Return a Windows extended-length path, leaving POSIX paths unchanged."""
    value = str(path.resolve())
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return value
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


def _open(path: Path, mode: str = "rb", **kwargs: Any):
    return open(_long_path(path), mode, **kwargs)


def _stat(path: Path) -> os.stat_result:
    return os.stat(_long_path(path))


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with _open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with _open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_yaml(path: Path) -> Any:
    with _open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def parse_sha256_manifest(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with _open(path, "r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise ValueError(f"Malformed SHA-256 manifest line {line_number}: {raw!r}")
            rows.append((parts[0].lower(), parts[1].lstrip("*").replace("\\", "/")))
    return rows


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, Counter):
        return dict(sorted(value.items()))
    if hasattr(value, "item"):
        return value.item()
    return value


@dataclass
class Check:
    name: str
    status: str
    evidence_level: str
    observed: Any = None
    expected: Any = None
    detail: str = ""


class Audit:
    def __init__(self) -> None:
        self.checks: list[Check] = []

    def add(
        self,
        name: str,
        passed: bool,
        *,
        level: str,
        observed: Any = None,
        expected: Any = None,
        detail: str = "",
    ) -> None:
        self.checks.append(
            Check(
                name=name,
                status="pass" if passed else "fail",
                evidence_level=level,
                observed=_jsonable(observed),
                expected=_jsonable(expected),
                detail=detail,
            )
        )
        label = "PASS" if passed else "FAIL"
        print(f"{label:4s} [{level}] {name}")
        if not passed and detail:
            print(f"     {detail}")

    @property
    def passed(self) -> bool:
        return all(item.status == "pass" for item in self.checks)


def _required_columns(
    audit: Audit,
    name: str,
    observed: Iterable[str],
    required: Iterable[str],
    level: str,
) -> None:
    observed_set = set(observed)
    required_set = set(required)
    missing = sorted(required_set - observed_set)
    audit.add(
        name,
        not missing,
        level=level,
        observed=sorted(observed_set),
        expected=sorted(required_set),
        detail=f"missing columns: {missing}" if missing else "",
    )


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    with _open(path, "rb") as handle:
        return pd.read_csv(handle, **kwargs)


def _read_csv_header(path: Path) -> list[str]:
    with _open(path, "r", encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle))


def _family_map(blocks: Mapping[str, list[str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    duplicates: list[str] = []
    for block, models in blocks.items():
        for model in models:
            if model in result:
                duplicates.append(model)
            result[model] = block
    if duplicates:
        raise ValueError(f"Models assigned to multiple dependence blocks: {duplicates}")
    return result


def _roi_map(composites: Mapping[str, list[str]]) -> tuple[dict[str, str], list[str]]:
    result: dict[str, str] = {}
    duplicates: list[str] = []
    for composite, rois in composites.items():
        for roi in rois:
            if roi in result:
                duplicates.append(roi)
            result[roi] = composite
    return result, duplicates


def audit_evidence(
    audit: Audit,
    config: Mapping[str, Any],
    project_root: Path,
    evidence_root_override: Path | None,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    paths = config["paths"]
    expected = config["expected_coverage"]["evidence"]
    identities = config["immutable_identities"]

    if evidence_root_override is None:
        handoff_root = resolve_path(project_root, paths["evidence_handoff_root"])
        snapshot_root = resolve_path(project_root, paths["evidence_snapshot_root"])
        completion_path = resolve_path(project_root, paths["evidence_completion"])
        manifest_path = resolve_path(project_root, paths["evidence_source_manifest"])
        validation_path = resolve_path(project_root, paths["evidence_import_validation"])
    else:
        handoff_root = evidence_root_override.resolve()
        snapshot_root = handoff_root / "snapshot"
        completion_path = handoff_root / "paper1_analysis_evidence_20260805_no_activations.complete.json"
        manifest_path = handoff_root / "paper1_analysis_evidence_20260805_no_activations.source_manifest.json"
        validation_path = snapshot_root / "_paper1_analysis_evidence" / "import_validation.json"

    required_paths = [handoff_root, snapshot_root, completion_path, manifest_path, validation_path]
    missing = [str(path) for path in required_paths if not os.path.exists(_long_path(path))]
    audit.add(
        "restored evidence paths exist",
        not missing,
        level="L1",
        observed={"missing": missing, "snapshot_root": str(snapshot_root)},
        expected="all handoff metadata and snapshot paths",
    )
    if missing:
        return snapshot_root, {}

    manifest_hash = sha256_file(manifest_path)
    audit.add(
        "source manifest SHA-256",
        manifest_hash == identities["evidence_source_manifest_sha256"],
        level="L1",
        observed=manifest_hash,
        expected=identities["evidence_source_manifest_sha256"],
    )

    completion = read_json(completion_path)
    validation = read_json(validation_path)
    manifest = read_json(manifest_path)
    for label, payload in (("completion", completion), ("import validation", validation), ("source manifest", manifest)):
        audit.add(
            f"evidence {label} schema",
            payload.get("schema_version") == expected["schema_version"],
            level="L1",
            observed=payload.get("schema_version"),
            expected=expected["schema_version"],
        )

    audit.add(
        "evidence completion status",
        completion.get("status") == "complete",
        level="L1",
        observed=completion.get("status"),
        expected="complete",
    )
    audit.add(
        "evidence import validation status",
        validation.get("status") == "complete",
        level="L1",
        observed=validation.get("status"),
        expected="complete",
    )

    count_fields = {
        "completion source file count": completion.get("source_file_count"),
        "manifest file count": manifest.get("file_count"),
        "validated file count": validation.get("validated_file_count"),
    }
    for name, observed in count_fields.items():
        audit.add(name, observed == expected["file_count"], level="L1", observed=observed, expected=expected["file_count"])
    byte_fields = {
        "completion source bytes": completion.get("source_bytes"),
        "manifest source bytes": manifest.get("source_bytes"),
        "validated source bytes": validation.get("validated_source_bytes"),
    }
    for name, observed in byte_fields.items():
        audit.add(name, observed == expected["source_bytes"], level="L1", observed=observed, expected=expected["source_bytes"])

    manifest_identity_fields = {
        "completion": completion.get("source_manifest_sha256"),
        "import validation": validation.get("source_manifest_sha256"),
    }
    for label, observed in manifest_identity_fields.items():
        audit.add(
            f"{label} binds source manifest",
            observed == manifest_hash,
            level="L1",
            observed=observed,
            expected=manifest_hash,
        )

    observed_classes = manifest.get("coverage_counts", {})
    audit.add(
        "evidence file-class coverage",
        observed_classes == expected["file_classes"],
        level="L1",
        observed=observed_classes,
        expected=expected["file_classes"],
        detail="coverage class counts differ" if observed_classes != expected["file_classes"] else "",
    )

    entries = manifest.get("files", [])
    duplicate_paths = [path for path, count in Counter(row.get("path") for row in entries).items() if count > 1]
    audit.add(
        "source manifest paths are unique",
        not duplicate_paths,
        level="L1",
        observed={"duplicate_count": len(duplicate_paths), "examples": duplicate_paths[:20]},
        expected={"duplicate_count": 0},
    )
    activation_paths = [row.get("path") for row in entries if Path(row.get("path", "")).name == "activations.npz"]
    audit.add(
        "neural activation cache exclusion",
        (not expected["activations_included"]) and not activation_paths,
        level="L1",
        observed={"activation_files": len(activation_paths)},
        expected={"activation_files": 0},
        detail="activations are deliberately cluster-retained refit caches, not analysis inputs",
    )

    source_by_path: dict[str, dict[str, Any]] = {row["path"]: row for row in entries}
    if config["input_gate"].get("verify_evidence_file_sizes", True):
        missing_files: list[str] = []
        size_mismatches: list[dict[str, Any]] = []
        observed_bytes = 0
        for row in entries:
            candidate = snapshot_root / Path(row["path"])
            try:
                size = _stat(candidate).st_size
            except FileNotFoundError:
                missing_files.append(row["path"])
                continue
            observed_bytes += size
            if size != row["bytes"]:
                size_mismatches.append({"path": row["path"], "observed": size, "expected": row["bytes"]})
        audit.add(
            "restored evidence file presence and sizes",
            not missing_files and not size_mismatches and observed_bytes == expected["source_bytes"],
            level="L1",
            observed={
                "files_found": len(entries) - len(missing_files),
                "bytes": observed_bytes,
                "missing_examples": missing_files[:20],
                "size_mismatch_examples": size_mismatches[:20],
            },
            expected={"files_found": expected["file_count"], "bytes": expected["source_bytes"]},
        )

    return snapshot_root, source_by_path


def audit_behavior(
    audit: Audit,
    config: Mapping[str, Any],
    project_root: Path,
    snapshot_root: Path,
    source_by_path: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    paths = config["paths"]
    identities = config["immutable_identities"]
    expected = config["expected_coverage"]["behavioral"]
    behavior_root = resolve_path(project_root, paths["behavioral_publication_root"])
    checksum_path = resolve_path(project_root, paths["behavioral_checksum_manifest"])
    representation_contract = resolve_path(project_root, paths["representation_contract"])

    contract_hash = sha256_file(representation_contract)
    audit.add(
        "representation contract SHA-256",
        contract_hash == identities["representation_contract_sha256"],
        level="L0",
        observed=contract_hash,
        expected=identities["representation_contract_sha256"],
    )
    checksum_hash = sha256_file(checksum_path)
    audit.add(
        "behavioral checksum manifest SHA-256",
        checksum_hash == identities["behavioral_checksum_manifest_sha256"],
        level="L2",
        observed=checksum_hash,
        expected=identities["behavioral_checksum_manifest_sha256"],
    )

    checksum_rows = parse_sha256_manifest(checksum_path)
    checksum_failures: list[dict[str, str]] = []
    if config["input_gate"].get("verify_all_materialized_sha256", True):
        import_root = resolve_path(project_root, paths["behavioral_import_root"])
        for expected_hash, relative in checksum_rows:
            candidate = import_root / Path(relative)
            if not os.path.exists(_long_path(candidate)):
                checksum_failures.append({"path": relative, "problem": "missing"})
                continue
            observed_hash = sha256_file(candidate)
            if observed_hash != expected_hash:
                checksum_failures.append(
                    {"path": relative, "problem": "sha256", "observed": observed_hash, "expected": expected_hash}
                )
        audit.add(
            "all behavioral materialization SHA-256 entries",
            not checksum_failures,
            level="L2-L4",
            observed={"entries": len(checksum_rows), "failures": checksum_failures[:20]},
            expected={"entries": 29, "failures": []},
        )

    aggregate_path = behavior_root / "aggregate.csv"
    aggregate_hash = sha256_file(aggregate_path)
    audit.add(
        "behavioral aggregate SHA-256",
        aggregate_hash == identities["behavioral_aggregate_sha256"],
        level="L3",
        observed=aggregate_hash,
        expected=identities["behavioral_aggregate_sha256"],
    )

    aggregate_manifest = read_json(behavior_root / "aggregate_manifest.json")
    count_mapping = {
        "completed_cells": "completed_cells",
        "aggregate_rows": "aggregate_rows",
        "per_image_rows": "per_image_rows",
        "selection_rows": "selection_rows",
        "matched_task_effect_rows": "matched_task_effect_rows",
    }
    for manifest_key, expected_key in count_mapping.items():
        audit.add(
            f"behavioral manifest {manifest_key}",
            aggregate_manifest.get(manifest_key) == expected[expected_key],
            level="L2-L3",
            observed=aggregate_manifest.get(manifest_key),
            expected=expected[expected_key],
        )

    metadata_hashes = aggregate_manifest.get("cell_metadata_sha256", {})
    metadata_binding_failures: list[dict[str, Any]] = []
    for relative, expected_hash in metadata_hashes.items():
        source = source_by_path.get(relative)
        if source is None:
            metadata_binding_failures.append({"path": relative, "problem": "not in restored source manifest"})
        elif source.get("sha256") != expected_hash:
            metadata_binding_failures.append(
                {
                    "path": relative,
                    "problem": "hash mismatch",
                    "materialization": expected_hash,
                    "restored": source.get("sha256"),
                }
            )
    audit.add(
        "materialization binds restored behavioral cell metadata",
        len(metadata_hashes) == expected["completed_cells"] and not metadata_binding_failures,
        level="L1-L3",
        observed={"bound_metadata": len(metadata_hashes), "failures": metadata_binding_failures[:20]},
        expected={"bound_metadata": expected["completed_cells"], "failures": []},
    )

    aggregate = _read_csv(aggregate_path, low_memory=False)
    selection = _read_csv(behavior_root / "selection.csv", low_memory=False)
    _required_columns(
        audit,
        "behavioral aggregate schema",
        aggregate.columns,
        [
            "dataset", "model_id", "representation_id", "preprocessing_profile", "fold", "layer",
            "requested_rank", "realized_rank", "condition", "result_group", "control_role",
            "fixations", "images", "information_gain_bits_per_fixation",
            "equal_image_information_gain_bits", "bootstrap_ci_low", "bootstrap_ci_high",
        ],
        "L3",
    )
    _required_columns(
        audit,
        "behavioral selection schema",
        selection.columns,
        [
            "dataset", "model_id", "preprocessing_profile", "fold", "layer", "candidate",
            "selection_rank", "validation_ig_bits_per_fixation", "selected",
        ],
        "L2",
    )
    audit.add("behavioral aggregate row count", len(aggregate) == expected["aggregate_rows"], level="L3", observed=len(aggregate), expected=expected["aggregate_rows"])
    audit.add("behavioral selection row count", len(selection) == expected["selection_rows"], level="L2", observed=len(selection), expected=expected["selection_rows"])
    audit.add(
        "behavioral dataset coverage",
        set(aggregate["dataset"].dropna().astype(str)) == set(expected["datasets"]),
        level="L3",
        observed=set(aggregate["dataset"].dropna().astype(str)),
        expected=set(expected["datasets"]),
    )
    audit.add(
        "behavioral preprocessing-profile coverage",
        set(aggregate["preprocessing_profile"].dropna().astype(str)) == set(expected["profiles"]),
        level="L3",
        observed=set(aggregate["preprocessing_profile"].dropna().astype(str)),
        expected=set(expected["profiles"]),
    )
    primary_numeric = pd.to_numeric(aggregate["information_gain_bits_per_fixation"], errors="coerce")
    audit.add(
        "behavioral primary scores are finite",
        bool(primary_numeric.map(math.isfinite).all()),
        level="L3",
        observed={"nonfinite": int((~primary_numeric.map(math.isfinite)).sum())},
        expected={"nonfinite": 0},
    )
    key = [
        "dataset", "model_id", "preprocessing_profile", "fold", "layer", "requested_rank",
        "condition", "result_group", "control_role", "control_transform",
    ]
    duplicate_count = int(aggregate.duplicated(key).sum())
    audit.add(
        "behavioral aggregate keys are unique",
        duplicate_count == 0,
        level="L3",
        observed={"duplicate_rows": duplicate_count, "key": key},
        expected={"duplicate_rows": 0},
    )

    metadata_identity: dict[tuple[str, str], tuple[str, str, str]] = {}
    identity_conflicts: list[dict[str, Any]] = []
    metadata_cells: list[dict[str, Any]] = []
    contract_digests: set[str] = set()
    for relative in sorted(metadata_hashes):
        metadata = read_json(snapshot_root / Path(relative))
        cell = metadata.get("cell", {})
        metadata_cells.append(cell)
        if cell.get("control_role") != "confirmatory":
            continue
        rep_id = str(cell.get("representation_id", ""))
        profile = str(cell.get("preprocessing_profile", ""))
        representations = metadata.get("artifact_manifest_provenance", {}).get("representations", [])
        matches = [row for row in representations if row.get("representation_id") == rep_id]
        if len(matches) != 1:
            identity_conflicts.append({"path": relative, "problem": "representation provenance match", "matches": len(matches)})
            continue
        rep = matches[0]
        identity = (
            str(rep.get("source_digest", "")),
            str(rep.get("checkpoint_digest", "")),
            str(rep.get("representation_contract_digest", "")),
        )
        contract_digests.add(identity[2])
        identity_key = (rep_id, profile)
        previous = metadata_identity.get(identity_key)
        if previous is not None and previous != identity:
            identity_conflicts.append({"path": relative, "problem": "inconsistent repeated identity", "key": identity_key})
        metadata_identity[identity_key] = identity
    audit.add(
        "behavioral cell metadata identity consistency",
        len(metadata_cells) == expected["completed_cells"] and not identity_conflicts,
        level="L1-L2",
        observed={"cells": len(metadata_cells), "unique_representation_profiles": len(metadata_identity), "conflicts": identity_conflicts[:20]},
        expected={"cells": expected["completed_cells"], "conflicts": []},
    )
    audit.add(
        "behavioral representation contract digest",
        contract_digests == {identities["representation_contract_digest"]},
        level="L0-L2",
        observed=contract_digests,
        expected={identities["representation_contract_digest"]},
    )

    cell_df = pd.DataFrame(metadata_cells)
    confirm = cell_df[cell_df["control_role"] == "confirmatory"].copy()
    behavior_rep_sets: dict[str, set[str]] = {}
    for profile, expected_reps in (
        ("canonical_letterbox_14x14", expected["canonical_representations"]),
        ("checkpoint_native", expected["native_representations"]),
    ):
        subset = confirm[confirm["preprocessing_profile"] == profile]
        reps = set(subset["representation_id"].astype(str))
        models = set(subset["model_id"].astype(str))
        behavior_rep_sets[profile] = reps
        audit.add(
            f"behavioral confirmatory coverage: {profile}",
            len(reps) == expected_reps and len(models) == expected["confirmatory_models"],
            level="L2",
            observed={"representations": len(reps), "models": len(models)},
            expected={"representations": expected_reps, "models": expected["confirmatory_models"]},
        )

    return {
        "behavior_root": behavior_root,
        "metadata_identity": metadata_identity,
        "representation_sets": behavior_rep_sets,
        "confirmatory_models": set(confirm["model_id"].astype(str)),
    }


def audit_neural(
    audit: Audit,
    config: Mapping[str, Any],
    project_root: Path,
    snapshot_root: Path,
    source_by_path: Mapping[str, Mapping[str, Any]],
    behavior: Mapping[str, Any],
) -> dict[str, Any]:
    paths = config["paths"]
    identities = config["immutable_identities"]
    expected = config["expected_coverage"]["neural"]
    neural_root = resolve_path(project_root, paths["neural_publication_root"])
    neural_import_root = resolve_path(project_root, paths["neural_import_root"])
    aggregate_path = neural_root / "encoding_scores.csv"

    import_validation = read_json(neural_import_root / "_paper1_completed_run_handoff" / "import_validation.json")
    audit.add(
        "completed neural import validation",
        import_validation.get("status") == "pass" and import_validation.get("core", {}).get("status") == "pass",
        level="L3",
        observed={"status": import_validation.get("status"), "core": import_validation.get("core", {}).get("status")},
        expected={"status": "pass", "core": "pass"},
    )
    aggregate_hash = sha256_file(aggregate_path)
    audit.add(
        "neural aggregate SHA-256",
        aggregate_hash == identities["neural_encoding_scores_sha256"],
        level="L3",
        observed=aggregate_hash,
        expected=identities["neural_encoding_scores_sha256"],
    )
    neural = _read_csv(aggregate_path, low_memory=False)
    _required_columns(
        audit,
        "neural aggregate schema",
        neural.columns,
        [
            "model_id", "representation_id", "family", "stratum", "anchor",
            "preprocessing_profile", "source_digest", "checkpoint_digest",
            "representation_contract_digest", "subject_id", "roi", "mean_raw_pearson_r",
            "median_raw_pearson_r", "mean_noise_normalized_score", "pca_rank",
        ],
        "L3",
    )
    audit.add("neural aggregate row count", len(neural) == expected["aggregate_rows"], level="L3", observed=len(neural), expected=expected["aggregate_rows"])
    # Positive/task controls can intentionally repeat one representation across
    # stochastic policy seeds (currently ScanDiff 123/456/789). Confirmatory
    # rows have one frozen seed and are checked as a stricter complete grid
    # below.
    neural_key = ["representation_id", "subject_id", "roi", "split_seed"]
    duplicate_count = int(neural.duplicated(neural_key).sum())
    audit.add(
        "neural representation-subject-ROI-seed keys are unique",
        duplicate_count == 0,
        level="L3",
        observed={"duplicate_rows": duplicate_count, "key": neural_key},
        expected={"duplicate_rows": 0, "key": neural_key},
    )
    scores = pd.to_numeric(neural["mean_raw_pearson_r"], errors="coerce")
    audit.add(
        "neural primary scores are finite",
        bool(scores.map(math.isfinite).all()),
        level="L3",
        observed={"nonfinite": int((~scores.map(math.isfinite)).sum())},
        expected={"nonfinite": 0},
    )

    family_map = _family_map(config["dependence_blocks"])
    expected_models = set(family_map)
    roi_map, duplicate_rois = _roi_map(config["roi_composites"])
    audit.add(
        "dependence-block model assignments are unique",
        len(config["dependence_blocks"]) == 6 and len(family_map) == expected["confirmatory_models"],
        level="L0",
        observed={"blocks": len(config["dependence_blocks"]), "models": len(family_map)},
        expected={"blocks": 6, "models": expected["confirmatory_models"]},
        detail="blocks are an inference control, not a scientific taxonomy",
    )
    audit.add(
        "ROI composite assignments are unique and exhaustive",
        not duplicate_rois and set(roi_map) == set(expected["rois"]),
        level="L0",
        observed={"duplicates": duplicate_rois, "rois": set(roi_map)},
        expected={"duplicates": [], "rois": set(expected["rois"])},
    )

    confirm_all = neural[neural["stratum"] == "confirmatory"].copy()
    observed_models = set(confirm_all["model_id"].astype(str))
    audit.add(
        "confirmatory model panel matches dependence map",
        observed_models == expected_models == behavior["confirmatory_models"],
        level="L0-L3",
        observed={
            "neural": observed_models,
            "behavioral": behavior["confirmatory_models"],
            "dependence_map": expected_models,
        },
        expected=expected_models,
    )

    neural_rep_sets: dict[str, set[str]] = {}
    for profile, expected_rows in (
        ("canonical_letterbox_14x14", expected["canonical_confirmatory_rows"]),
        ("checkpoint_native", expected["native_confirmatory_rows"]),
    ):
        subset = confirm_all[confirm_all["preprocessing_profile"] == profile].copy()
        reps = set(subset["representation_id"].astype(str))
        subjects = set(subset["subject_id"].astype(str))
        rois = set(subset["roi"].astype(str))
        anchors = set(subset["anchor"].astype(str))
        neural_rep_sets[profile] = reps
        expected_grid = len(reps) * len(subjects) * len(rois)
        grid_unique = len(subset.drop_duplicates(["representation_id", "subject_id", "roi"]))
        passed = (
            len(subset) == expected_rows
            and len(reps) == expected["representations_per_profile"]
            and subjects == set(expected["subjects"])
            and rois == set(expected["rois"])
            and anchors == {"a1", "a2", "a3", "a4"}
            and grid_unique == expected_grid == expected_rows
        )
        audit.add(
            f"neural confirmatory grid: {profile}",
            passed,
            level="L3",
            observed={
                "rows": len(subset), "representations": len(reps), "subjects": subjects,
                "rois": rois, "anchors": anchors, "unique_grid_rows": grid_unique,
            },
            expected={
                "rows": expected_rows, "representations": expected["representations_per_profile"],
                "subjects": set(expected["subjects"]), "rois": set(expected["rois"]),
                "anchors": {"a1", "a2", "a3", "a4"}, "unique_grid_rows": expected_rows,
            },
        )
        audit.add(
            f"behavior-neural exact representation join: {profile}",
            reps == behavior["representation_sets"][profile],
            level="L2-L3",
            observed={
                "neural_only": reps - behavior["representation_sets"][profile],
                "behavioral_only": behavior["representation_sets"][profile] - reps,
            },
            expected={"neural_only": set(), "behavioral_only": set()},
        )

    contract_digests = set(confirm_all["representation_contract_digest"].dropna().astype(str))
    audit.add(
        "neural representation contract digest",
        contract_digests == {identities["representation_contract_digest"]},
        level="L0-L3",
        observed=contract_digests,
        expected={identities["representation_contract_digest"]},
    )

    neural_identities: dict[tuple[str, str], tuple[str, str, str]] = {}
    neural_identity_conflicts: list[dict[str, Any]] = []
    for (rep_id, profile), group in confirm_all.groupby(["representation_id", "preprocessing_profile"], dropna=False):
        values = group[["source_digest", "checkpoint_digest", "representation_contract_digest"]].drop_duplicates()
        if len(values) != 1:
            neural_identity_conflicts.append({"representation_id": rep_id, "profile": profile, "identities": len(values)})
            continue
        row = values.iloc[0]
        neural_identities[(str(rep_id), str(profile))] = tuple(str(row[column]) for column in values.columns)  # type: ignore[assignment]
    cross_identity_failures: list[dict[str, Any]] = []
    for key, neural_identity in neural_identities.items():
        behavioral_identity = behavior["metadata_identity"].get(key)
        if behavioral_identity != neural_identity:
            cross_identity_failures.append(
                {"representation_profile": key, "behavioral": behavioral_identity, "neural": neural_identity}
            )
    audit.add(
        "behavior-neural source/checkpoint/contract identities",
        not neural_identity_conflicts and not cross_identity_failures,
        level="L1-L3",
        observed={
            "neural_identities": len(neural_identities),
            "internal_conflicts": neural_identity_conflicts[:20],
            "cross_axis_failures": cross_identity_failures[:20],
        },
        expected={"neural_identities": 120, "internal_conflicts": [], "cross_axis_failures": []},
    )

    target_paths = sorted(
        relative for relative in source_by_path if relative.endswith("/encoding_target_scores.csv")
    )
    target_required = {
        "model_id", "representation_id", "preprocessing_profile", "source_digest",
        "checkpoint_digest", "representation_contract_digest", "subject_id", "roi",
        "target_index", "pearson_r", "noise_ceiling", "noise_normalized_score",
        "pca_rank", "ridge_alpha", "split_id", "split_digest",
    }
    bad_headers: list[dict[str, Any]] = []
    if config["input_gate"].get("inspect_all_neural_target_headers", True):
        for relative in target_paths:
            header = set(_read_csv_header(snapshot_root / Path(relative)))
            missing = sorted(target_required - header)
            if missing:
                bad_headers.append({"path": relative, "missing": missing})
    audit.add(
        "neural target-level evidence headers",
        len(target_paths) == expected["target_score_files"] and not bad_headers,
        level="L1",
        observed={"files": len(target_paths), "bad_header_examples": bad_headers[:20]},
        expected={"files": expected["target_score_files"], "bad_header_examples": []},
    )

    return {
        "neural_root": neural_root,
        "representation_sets": neural_rep_sets,
        "target_score_files": len(target_paths),
    }


def write_outputs(
    audit: Audit,
    config: Mapping[str, Any],
    config_path: Path,
    project_root: Path,
    output_root_override: Path | None,
    context: Mapping[str, Any],
) -> Path:
    output_root = output_root_override or resolve_path(project_root, config["paths"]["output_root"])
    audit_root = output_root / "audits"
    audit_root.mkdir(parents=True, exist_ok=True)
    status = "pass" if audit.passed else "fail"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "historical_cross_axis_used_as_input": False,
        "evidence_policy": {
            "behavioral": "immutable L2 per-image rows plus bound cell metadata",
            "neural": "immutable L3 subject/ROI aggregates plus restored L1 target scores",
            "neural_activations": "excluded; retained cluster-side for bounded refit only",
            "historical_L4": "forbidden as v2 statistical input",
        },
        "summary": {
            "checks": len(audit.checks),
            "passed": sum(item.status == "pass" for item in audit.checks),
            "failed": sum(item.status == "fail" for item in audit.checks),
        },
        "context": {key: _jsonable(value) for key, value in context.items()},
        "checks": [asdict(item) for item in audit.checks],
    }
    output_json = audit_root / "input_audit.json"
    temporary = output_json.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_jsonable)
        handle.write("\n")
    os.replace(temporary, output_json)

    output_csv = audit_root / "input_audit_checks.csv"
    rows = []
    for item in audit.checks:
        record = asdict(item)
        record["observed"] = json.dumps(record["observed"], sort_keys=True, default=_jsonable)
        record["expected"] = json.dumps(record["expected"], sort_keys=True, default=_jsonable)
        rows.append(record)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return output_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_analysis_v2.yaml"))
    parser.add_argument(
        "--evidence-root",
        type=Path,
        help="Override the handoff root containing snapshot/ and the handoff metadata.",
    )
    parser.add_argument("--output-root", type=Path, help="Override the v2 output root.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    config_path = resolve_path(project_root, args.config)
    config = read_yaml(config_path)
    if config.get("schema_version") != "hma.paper1.analysis_v2.contract.v1":
        raise ValueError(f"Unsupported analysis contract: {config.get('schema_version')!r}")
    if not config.get("input_gate", {}).get("forbid_historical_cross_axis_as_input", False):
        raise ValueError("The v2 contract must forbid historical cross-axis artifacts as inputs")

    audit = Audit()
    snapshot_root, source_by_path = audit_evidence(
        audit, config, project_root, args.evidence_root
    )
    context: dict[str, Any] = {"snapshot_root": str(snapshot_root)}
    if source_by_path:
        behavior = audit_behavior(
            audit, config, project_root, snapshot_root, source_by_path
        )
        neural = audit_neural(
            audit, config, project_root, snapshot_root, source_by_path, behavior
        )
        context.update(
            {
                "behavior_root": str(behavior["behavior_root"]),
                "neural_root": str(neural["neural_root"]),
                "restored_manifest_files": len(source_by_path),
                "neural_target_score_files": neural["target_score_files"],
            }
        )
    else:
        audit.add(
            "downstream input audits executed",
            False,
            level="L0-L3",
            observed="skipped because restored evidence was unavailable",
            expected="executed",
        )

    output = write_outputs(
        audit, config, config_path, project_root, args.output_root, context
    )
    print(f"PAPER1_ANALYSIS_V2_INPUT_AUDIT_{'PASS' if audit.passed else 'FAIL'}")
    print(f"audit={output}")
    return 0 if audit.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
