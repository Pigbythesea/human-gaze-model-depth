#!/usr/bin/env python3
"""Fail-closed final audit and identity freeze for canonical Paper 1 v2 outputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "hma.paper1.analysis_v2.freeze.v1"

COMPONENTS = {
    "behavioral": "hma.paper1.analysis_v2.behavioral_reduction.v1",
    "neural": "hma.paper1.analysis_v2.neural_normalization.v1",
    "cross_axis": "hma.paper1.analysis_v2.cross_axis.v1",
    "task_analysis": "hma.paper1.analysis_v2.task_analysis.v1",
    "deepgaze_native_control": "hma.paper1.deepgaze_native_v2.reduction.v2",
}

CODE_AND_CONTRACT_FILES = [
    "configs/paper1_analysis_v2.yaml",
    "configs/paper1_behavioral_linear_fixation_v1.yaml",
    "configs/paper1_representation_contract.yaml",
    "configs/paper1_cross_axis_v2.yaml",
    "configs/paper1_task_analysis_v2.yaml",
    "configs/paper1_deepgaze_native_v2.yaml",
    "configs/external_models/checkpoint_locks/deepgaze_iie.json",
    "scripts/audit_paper1_analysis_v2_inputs.py",
    "scripts/reduce_paper1_behavioral_v2.py",
    "scripts/normalize_paper1_neural_v2.py",
    "scripts/analyze_paper1_cross_axis_v2.py",
    "scripts/analyze_paper1_task_v2.py",
    "scripts/prepare_paper1_deepgaze_native_v2.py",
    "scripts/run_paper1_deepgaze_native_v2.py",
    "scripts/reduce_paper1_deepgaze_native_v2.py",
    "scripts/package_paper1_deepgaze_native_v2.py",
    "scripts/import_paper1_deepgaze_native_v2.py",
    "scripts/freeze_paper1_analysis_v2.py",
    "src/hma/behavioral/linear_fixation.py",
    "src/hma/representations.py",
    "src/hma/preprocessing.py",
]


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def require_equal(observed: Any, expected: Any, label: str) -> None:
    if observed != expected:
        raise RuntimeError(f"{label}: observed={observed!r}, expected={expected!r}")


def resolve_project(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def csv_rows(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        rows = sum(1 for _ in handle)
    return max(0, rows - 1)


def manifest_file_records(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        if "path" in value and "sha256" in value:
            yield value
        for child in value.values():
            yield from manifest_file_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from manifest_file_records(child)


def validate_record(root: Path, record: Mapping[str, Any], label: str) -> dict[str, Any]:
    relative = Path(str(record["path"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"Unsafe {label} path: {relative}")
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    observed_sha256 = sha256_file(path)
    require_equal(observed_sha256, str(record["sha256"]), f"{label} hash")
    if "bytes" in record:
        require_equal(path.stat().st_size, int(record["bytes"]), f"{label} bytes")
    if "rows" in record:
        if not (path.name.endswith(".csv") or path.name.endswith(".csv.gz")):
            raise RuntimeError(f"Rows declared for non-CSV output: {path}")
        require_equal(csv_rows(path), int(record["rows"]), f"{label} rows")
    return {
        "path": relative.as_posix(),
        "bytes": path.stat().st_size,
        "sha256": observed_sha256,
        **({"rows": int(record["rows"])} if "rows" in record else {}),
    }


def validate_component(output_root: Path, name: str, expected_schema: str) -> dict[str, Any]:
    root = output_root / name
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require_equal(manifest.get("schema_version"), expected_schema, f"{name} schema")
    require_equal(manifest.get("status"), "complete", f"{name} status")
    records: dict[str, dict[str, Any]] = {}
    for record in manifest_file_records({"outputs": manifest.get("outputs"), "replicates": manifest.get("replicate_files")}):
        validated = validate_record(root, record, f"{name} output")
        relative = validated["path"]
        if relative in records:
            require_equal(records[relative]["sha256"], validated["sha256"], f"{name} duplicate record")
        records[relative] = validated

    extras: dict[str, dict[str, Any]] = {}
    if name == "neural":
        checkpoint = root / str(manifest["target_calibration"]["checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        header: Mapping[str, Any] | None = None
        target_paths: set[str] = set()
        record_count = 0
        with checkpoint.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                record = json.loads(line)
                record_count += 1
                record_type = record.get("record_type")
                if record_type == "header":
                    if header is not None or line_number != 1:
                        raise RuntimeError("Neural checkpoint must contain exactly one leading header")
                    header = record
                elif record_type == "target_file":
                    relative_path = str(record["relative_path"])
                    if relative_path in target_paths:
                        raise RuntimeError(f"Duplicate neural checkpoint target: {relative_path}")
                    target_paths.add(relative_path)
                    require_equal(record.get("duplicate_representation_target_rows"), 0, "neural target duplicates")
                    require_equal(record.get("paired_aggregate_failures"), [], "neural target reaggregation")
                else:
                    raise RuntimeError(f"Unknown neural checkpoint record type at line {line_number}: {record_type!r}")
        if header is None:
            raise RuntimeError("Neural checkpoint header is missing")
        expected_targets = int(manifest["target_calibration"]["files"])
        require_equal(header.get("schema_version"), expected_schema, "neural checkpoint schema")
        require_equal(header.get("config_sha256"), manifest["config_sha256"], "neural checkpoint config")
        require_equal(
            header.get("source_manifest_sha256"),
            manifest["target_calibration"]["source_manifest_sha256"],
            "neural checkpoint source manifest",
        )
        require_equal(header.get("selected_target_files"), expected_targets, "neural checkpoint header targets")
        require_equal(len(target_paths), expected_targets, "neural checkpoint target records")
        require_equal(record_count, expected_targets + 1, "neural checkpoint total records")
        extras[checkpoint.relative_to(root).as_posix()] = {
            "path": checkpoint.relative_to(root).as_posix(),
            "bytes": checkpoint.stat().st_size,
            "sha256": sha256_file(checkpoint),
            "records": record_count,
            "target_records": len(target_paths),
        }
    if name == "task_analysis":
        audit_path = root / "audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        require_equal(audit.get("status"), "pass", "task audit status")
        require_equal(audit.get("task_manifest_sha256"), sha256_file(manifest_path), "task audit manifest hash")
        extras["audit.json"] = {
            "path": "audit.json",
            "bytes": audit_path.stat().st_size,
            "sha256": sha256_file(audit_path),
        }

    observed_files = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() and path != manifest_path
    }
    expected_files = set(records) | set(extras)
    require_equal(observed_files, expected_files, f"{name} exact file coverage")
    all_files = {**records, **extras}
    total_bytes = manifest_path.stat().st_size + sum(record["bytes"] for record in all_files.values())
    return {
        "root": root.relative_to(PROJECT_ROOT).as_posix(),
        "schema_version": expected_schema,
        "manifest_sha256": sha256_file(manifest_path),
        "files_excluding_manifest": len(all_files),
        "total_bytes_including_manifest": total_bytes,
        "files": [all_files[key] for key in sorted(all_files)],
        "manifest": manifest,
    }


def validate_linkage(components: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    behavioral = components["behavioral"]["manifest"]
    neural = components["neural"]["manifest"]
    cross = components["cross_axis"]["manifest"]
    task = components["task_analysis"]["manifest"]
    deepgaze = components["deepgaze_native_control"]["manifest"]

    core_hash = sha256_file(PROJECT_ROOT / "configs" / "paper1_analysis_v2.yaml")
    cross_hash = sha256_file(PROJECT_ROOT / "configs" / "paper1_cross_axis_v2.yaml")
    task_hash = sha256_file(PROJECT_ROOT / "configs" / "paper1_task_analysis_v2.yaml")
    deepgaze_hash = sha256_file(PROJECT_ROOT / "configs" / "paper1_deepgaze_native_v2.yaml")
    require_equal(behavioral["config_sha256"], core_hash, "behavioral/core contract")
    require_equal(neural["config_sha256"], core_hash, "neural/core contract")
    require_equal(cross["core_contract_sha256"], core_hash, "cross/core contract")
    require_equal(cross["config_sha256"], cross_hash, "cross contract")
    require_equal(task["core_contract_sha256"], core_hash, "task/core contract")
    require_equal(task["cross_axis_contract_sha256"], cross_hash, "task/cross contract")
    require_equal(task["config_sha256"], task_hash, "task contract")
    require_equal(deepgaze["config_sha256"], deepgaze_hash, "DeepGaze contract")

    upstream = task["upstream_manifests"]
    for name in ("behavioral", "neural", "cross_axis"):
        require_equal(upstream[name], components[name]["manifest_sha256"], f"task upstream {name}")

    require_equal(behavioral["bootstrap_replicates"], 10000, "behavioral bootstrap count")
    require_equal(behavioral["source_per_image_rows"], 5911660, "behavioral source rows")
    require_equal(behavioral["primary_rank_image_rows"], 1182332, "behavioral primary image rows")
    require_equal(behavioral["point_comparison_failures"], 0, "behavioral point comparisons")
    require_equal(behavioral["corrected_primary_interval_containment_failures"], 0, "behavioral intervals")
    require_equal(neural["source_neural_rows"], 8700, "neural source rows")
    require_equal(cross["historical_cross_axis_used_as_input"], False, "cross historical exclusion")
    require_equal(cross["exact_family_permutation_support"], 4608, "cross exact permutation support")
    require_equal(cross["joint_image_subject_bootstrap_replicates"], 10000, "cross bootstrap count")
    require_equal(task["historical_task_modulation_used_as_input"], False, "task historical exclusion")
    require_equal(task["joint_image_subject_bootstrap_replicates"], 10000, "task bootstrap count")
    require_equal(task["matched_pair_rows"], 160320, "task paired rows")
    require_equal(len(task["unavailable_task_axes"]), 4, "task unavailable axes")
    require_equal(deepgaze["bootstrap_replicates"], 10000, "DeepGaze bootstrap count")
    require_equal(
        all(record["native_matched_interval_lower_positive"] for record in deepgaze["qualification"].values()),
        True,
        "DeepGaze positive-control qualification",
    )
    return {
        "core_contract_sha256": core_hash,
        "cross_axis_contract_sha256": cross_hash,
        "task_contract_sha256": task_hash,
        "deepgaze_contract_sha256": deepgaze_hash,
        "historical_cross_axis_used_as_input": False,
        "historical_task_modulation_used_as_input": False,
        "task_interpretation_boundary": task["interpretation_boundary"],
        "dependence_blocks_role": cross["inference_separation"]["family_null"],
    }


def validate_deepgaze_import(
    inference_root: Path,
    validation_path: Path,
    reduction_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    inference_manifest_path = inference_root / "manifest.json"
    inference = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    require_equal(inference.get("schema_version"), "hma.paper1.deepgaze_native_v2.inference.v2", "inference schema")
    require_equal(inference.get("status"), "complete", "inference status")
    require_equal(validation.get("schema_version"), "hma.paper1.deepgaze_native_v2.import_validation.v1", "import schema")
    require_equal(validation.get("status"), "complete", "import status")
    inference_sha256 = sha256_file(inference_manifest_path)
    map_manifest_path = inference_root / inference["map_manifest"]["path"]
    map_manifest_sha256 = sha256_file(map_manifest_path)
    require_equal(inference_sha256, validation["inference_manifest_sha256"], "import inference manifest")
    require_equal(map_manifest_sha256, validation["map_manifest_sha256"], "import map manifest")
    require_equal(inference_sha256, reduction_manifest["inference_manifest_sha256"], "reduction inference manifest")
    require_equal(inference["runner_sha256"], reduction_manifest["inference_runner_sha256"], "reduction runner")
    require_equal(
        inference["runtime_identity_sha256"],
        reduction_manifest["inference_runtime_identity_sha256"],
        "reduction runtime",
    )
    require_equal(validation["retained_maps"], 2623, "import retained maps")
    return {
        "inference_root": str(inference_root),
        "import_validation_path": str(validation_path),
        "import_validation_sha256": sha256_file(validation_path),
        "archive_sha256": validation["archive_sha256"],
        "inference_manifest_sha256": inference_sha256,
        "map_manifest_sha256": map_manifest_sha256,
        "retained_maps": validation["retained_maps"],
        "runtime_identity_sha256": inference["runtime_identity_sha256"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/paper1_analysis_v2"))
    parser.add_argument("--deepgaze-inference-root", type=Path, required=True)
    parser.add_argument("--deepgaze-import-validation", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = resolve_project(args.output_root)
    freeze_root = output_root / "freeze"
    partial_root = output_root / "freeze.partial"
    if freeze_root.exists():
        raise FileExistsError(f"Refusing to replace existing freeze: {freeze_root}")
    if partial_root.exists():
        raise FileExistsError(f"Inspect or move incomplete freeze first: {partial_root}")

    components = {
        name: validate_component(output_root, name, schema) for name, schema in COMPONENTS.items()
    }
    linkage = validate_linkage(components)
    deepgaze_import = validate_deepgaze_import(
        args.deepgaze_inference_root.resolve(),
        args.deepgaze_import_validation.resolve(),
        components["deepgaze_native_control"]["manifest"],
    )
    code_files = []
    for relative in CODE_AND_CONTRACT_FILES:
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code_files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)})

    identity_payload = {
        "components": {name: record["manifest_sha256"] for name, record in components.items()},
        "code_and_contracts": {record["path"]: record["sha256"] for record in code_files},
        "deepgaze_import": deepgaze_import,
        "linkage": linkage,
    }
    bundle_id = canonical_sha256(identity_payload)
    total_files = sum(record["files_excluding_manifest"] + 1 for record in components.values())
    total_bytes = sum(record["total_bytes_including_manifest"] for record in components.values())
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analysis_bundle_id": bundle_id,
        "canonical_components": {
            name: {key: value for key, value in record.items() if key != "manifest"}
            for name, record in components.items()
        },
        "canonical_file_count": total_files,
        "canonical_bytes": total_bytes,
        "code_and_contract_files": code_files,
        "deepgaze_import": deepgaze_import,
        "linkage": linkage,
        "excluded_noncanonical_directories": [
            "deepgaze_native_control.failed_incomplete_v1_20260807",
            "deepgaze_native_control_coco_fix_diagnostic",
            "deepgaze_native_control_gold_status_smoke",
            "deepgaze_native_control_legacy_pilot",
            "task_analysis_invalid_rawswap_20260805",
        ],
        "freeze_policy": {
            "figures_tables_writeup_generated_after_freeze": True,
            "canonical_components_only": sorted(COMPONENTS),
            "diagnostic_and_invalid_outputs_excluded": True,
        },
    }

    partial_root.mkdir(parents=True)
    manifest_path = partial_root / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checksum_path = partial_root / "canonical_files.sha256"
    with checksum_path.open("w", encoding="utf-8", newline="\n") as handle:
        for name, record in sorted(components.items()):
            handle.write(f"{record['manifest_sha256']}  {record['root']}/manifest.json\n")
            for item in record["files"]:
                handle.write(f"{item['sha256']}  {record['root']}/{item['path']}\n")
    os.replace(partial_root, freeze_root)
    print("PAPER1_ANALYSIS_V2_FREEZE_PASS")
    print(f"bundle_id={bundle_id}")
    print(f"manifest={freeze_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
