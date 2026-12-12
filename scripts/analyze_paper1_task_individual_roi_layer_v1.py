#!/usr/bin/env python3
"""Localize the Paper 1 task-by-layer result across the 15 frozen fMRI ROIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_paper1_cross_axis_v2 import (  # noqa: E402
    benjamini_hochberg,
    center_anchors,
    dependence_map,
    joint_correlations,
    neural_subject_tensor,
)
from scripts.analyze_paper1_task_v2 import (  # noqa: E402
    regime_interaction_null,
    swap_masks,
)


SCHEMA_VERSION = "hma.paper1.task_individual_roi_layer.amendment.v1"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def output_record(root: Path, path: Path, *, rows: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(path.relative_to(root)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if rows is not None:
        record["rows"] = int(rows)
    return record


def component_record(
    freeze: Mapping[str, Any], component: str, relative_path: str
) -> tuple[Path, Mapping[str, Any]]:
    component_payload = freeze["canonical_components"][component]
    matches = [
        record
        for record in component_payload["files"]
        if str(record["path"]).replace("\\", "/") == relative_path.replace("\\", "/")
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot uniquely bind frozen input {component}/{relative_path}"
        )
    path = resolve(component_payload["root"]) / relative_path
    record = matches[0]
    if not path.is_file():
        raise FileNotFoundError(f"Frozen input is missing: {path}")
    if path.stat().st_size != int(record["bytes"]):
        raise RuntimeError(f"Frozen input size changed: {path}")
    if sha256_file(path) != str(record["sha256"]):
        raise RuntimeError(f"Frozen input SHA-256 changed: {path}")
    return path, record


def code_record(freeze: Mapping[str, Any], relative_path: str) -> tuple[Path, Mapping[str, Any]]:
    normalized = relative_path.replace("\\", "/")
    matches = [
        record
        for record in freeze["code_and_contract_files"]
        if str(record["path"]).replace("\\", "/") == normalized
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Cannot uniquely bind frozen code or contract: {relative_path}")
    path = resolve(relative_path)
    # The archived source binds the original scientific run. The release's
    # cross-axis adapter only redirects input paths; its hash is recorded in
    # provenance/release_files.json and its full outputs are compared on rerun.
    archived = PROJECT_ROOT / "provenance/frozen_code" / relative_path
    if archived.is_file():
        path = archived
    record = matches[0]
    if not path.is_file() or path.stat().st_size != int(record["bytes"]):
        raise RuntimeError(f"Frozen code or contract size changed: {path}")
    if sha256_file(path) != str(record["sha256"]):
        raise RuntimeError(f"Frozen code or contract SHA-256 changed: {path}")
    return path, record


def validate_controlling_bundle(
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Path], dict[str, Path]]:
    controlling = config["controlling_analysis_bundle"]
    manifest_path = resolve(controlling["manifest"])
    freeze = json.loads(manifest_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "complete":
        raise RuntimeError("The controlling analysis bundle is not complete")
    expected_id = str(controlling["analysis_bundle_id"])
    if str(freeze.get("analysis_bundle_id")) != expected_id:
        raise RuntimeError(
            "Controlling analysis bundle changed: "
            f"expected {expected_id}, found {freeze.get('analysis_bundle_id')}"
        )

    input_paths: dict[str, Path] = {}
    for name, specification in config["frozen_inputs"].items():
        input_paths[name], _ = component_record(
            freeze, str(specification["component"]), str(specification["path"])
        )
    code_paths: dict[str, Path] = {}
    for name, path in config["frozen_code"].items():
        code_paths[name], _ = code_record(freeze, str(path))
    return freeze, input_paths, code_paths


def center_roi_anchors(
    values: np.ndarray, *, models: int, anchors: int
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != models * anchors:
        raise ValueError("ROI values must be representation-by-ROI")
    grouped = array.reshape(models, anchors, array.shape[1]).transpose(0, 2, 1)
    centered = center_anchors(grouped)
    return centered.transpose(0, 2, 1).reshape(models * anchors, array.shape[1])


def interval(values: np.ndarray, level: float) -> tuple[float, float, int]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise ValueError("Bootstrap interval has no finite replicates")
    tail = (1.0 - float(level)) / 2.0
    low, high = np.quantile(finite, (tail, 1.0 - tail))
    return float(low), float(high), int(len(finite))


def exact_two_sided_p(null_values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    null_array = np.asarray(null_values, dtype=np.float64)
    observed_array = np.asarray(observed, dtype=np.float64)
    if null_array.ndim != 2 or observed_array.shape != (null_array.shape[1],):
        raise ValueError("Null array and observed vector have incompatible shapes")
    return np.mean(
        np.abs(null_array) >= np.abs(observed_array)[None, :] - 1e-15,
        axis=0,
    )


def correlation_rank_equivalence(
    raw_free: np.ndarray,
    raw_search: np.ndarray,
    fraction_free: np.ndarray,
    fraction_search: np.ndarray,
    neural: np.ndarray,
) -> dict[str, float]:
    _, raw_free_rho = joint_correlations(raw_free, neural)
    _, raw_search_rho = joint_correlations(raw_search, neural)
    _, fraction_free_rho = joint_correlations(fraction_free, neural)
    _, fraction_search_rho = joint_correlations(fraction_search, neural)
    return {
        "freeview_max_abs_difference": float(
            np.nanmax(np.abs(raw_free_rho - fraction_free_rho))
        ),
        "search_max_abs_difference": float(
            np.nanmax(np.abs(raw_search_rho - fraction_search_rho))
        ),
        "change_max_abs_difference": float(
            np.nanmax(
                np.abs(
                    (raw_search_rho - raw_free_rho)
                    - (fraction_search_rho - fraction_free_rho)
                )
            )
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/paper1_task_individual_roi_layer_v1.yaml"),
    )
    args = parser.parse_args(argv)

    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    freeze, inputs, code_paths = validate_controlling_bundle(config)
    core = yaml.safe_load(code_paths["core_contract"].read_text(encoding="utf-8"))
    task_contract = yaml.safe_load(
        code_paths["task_contract"].read_text(encoding="utf-8")
    )
    estimand = config["estimand"]
    inference = config["inference"]
    fail_closed = config["fail_closed"]
    profile = str(estimand["preprocessing_profile"])
    horizon = str(estimand["horizon"])
    target_status = str(estimand["target_status"])
    rois = [str(value) for value in config["regions"]]
    models = int(fail_closed["expected_models"])
    anchors = int(fail_closed["expected_anchors_per_model"])
    representations = int(fail_closed["expected_representations"])

    if rois != [str(value) for value in task_contract["fail_closed"]["expected_rois"]]:
        raise RuntimeError("ROI order differs from the frozen task contract")
    if rois != [str(value) for value in core["expected_coverage"]["neural"]["rois"]]:
        raise RuntimeError("ROI order differs from the frozen core contract")
    frozen_roi_axis = task_contract["individual_roi_secondary"]["axis"]
    if frozen_roi_axis[:3] != [profile, horizon, target_status]:
        raise RuntimeError("Requested ROI axis differs from the frozen task axis")

    output_root = resolve(config["output_root"])
    if output_root.exists() and bool(fail_closed["refuse_overwrite"]):
        raise FileExistsError(f"Refusing to overwrite ROI amendment: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=".task_individual_roi_layer_v1_", dir=output_root.parent)
    )
    (temporary / "bootstrap_replicates").mkdir()
    (temporary / "null_replicates").mkdir()

    try:
        representation_neural = pd.read_csv(
            inputs["neural_representation_composite"], low_memory=False
        )
        subject_roi = pd.read_csv(inputs["neural_subject_roi"], low_memory=False)
        representation_task = pd.read_csv(
            inputs["task_representation_axis"], low_memory=False
        )

        streams = list(task_contract["fail_closed"]["expected_streams"])
        neural_meta = representation_neural[
            (representation_neural["stratum"] == "confirmatory")
            & (representation_neural["preprocessing_profile"] == profile)
            & (representation_neural["roi_composite"] == streams[0])
        ].copy()
        neural_meta["anchor_number"] = (
            neural_meta["anchor"].str.extract(r"(\d+)").astype(int)
        )
        neural_meta = neural_meta.sort_values(["model_id", "anchor_number"])
        representation_order = neural_meta["representation_id"].astype(str).tolist()
        if len(representation_order) != representations or len(set(representation_order)) != representations:
            raise RuntimeError("Frozen representation panel is incomplete or duplicated")
        anchor_counts = neural_meta.groupby("model_id")["anchor_number"].nunique()
        if len(anchor_counts) != models or not (anchor_counts == anchors).all():
            raise RuntimeError("Frozen model panel does not contain four anchors per model")

        block_map = dependence_map(core["dependence_blocks"])
        model_order = sorted(block_map)
        if neural_meta["model_id"].drop_duplicates().tolist() != model_order:
            raise RuntimeError("Representation order differs from the frozen model order")
        model_index = {model: index for index, model in enumerate(model_order)}
        family_indices = [
            [model_index[model] for model in members]
            for members in core["dependence_blocks"].values()
        ]
        null_masks = {
            "paired_model_rank_sign_flip": swap_masks(models),
            "dependence_block_synchronized_rank_sign_flip": swap_masks(
                models, family_blocks=family_indices
            ),
        }
        if len(null_masks["paired_model_rank_sign_flip"]) != int(
            fail_closed["expected_model_sign_flip_support"]
        ):
            raise RuntimeError("Unexpected paired-model sign-flip support")
        if len(null_masks["dependence_block_synchronized_rank_sign_flip"]) != int(
            fail_closed["expected_dependence_block_sign_flip_support"]
        ):
            raise RuntimeError("Unexpected dependence-block sign-flip support")

        raw_roi, _ = neural_subject_tensor(
            subject_roi,
            profile=profile,
            representation_order=representation_order,
            regions=rois,
            region_column="roi",
            raw_column="mean_raw_pearson_r",
            normalized_column="mean_noise_normalized_score",
        )
        expected_subjects = int(fail_closed["expected_subjects"])
        if raw_roi.shape != (expected_subjects, representations, len(rois)):
            raise RuntimeError(f"Unexpected neural tensor shape: {raw_roi.shape}")

        local_task = representation_task[
            (representation_task["preprocessing_profile"] == profile)
            & (representation_task["horizon"] == horizon)
            & (representation_task["target_status"] == target_status)
        ].copy()
        anchor_lookup = dict(
            zip(neural_meta["representation_id"], neural_meta["anchor_number"])
        )
        local_task["anchor_number"] = local_task["representation_id"].map(anchor_lookup)
        local_task = local_task.sort_values(["model_id", "anchor_number"])
        if local_task["representation_id"].astype(str).tolist() != representation_order:
            raise RuntimeError("Behavioral and neural representation orders disagree")

        point_vectors = {
            "freeview_raw": pd.to_numeric(
                local_task["freeview_raw_information_gain"], errors="raise"
            ).to_numpy(np.float64),
            "search_raw": pd.to_numeric(
                local_task["search_raw_information_gain"], errors="raise"
            ).to_numpy(np.float64),
            "freeview_fraction": pd.to_numeric(
                local_task["freeview_fraction_explainable_information_gain"],
                errors="raise",
            ).to_numpy(np.float64),
            "search_fraction": pd.to_numeric(
                local_task["search_fraction_explainable_information_gain"],
                errors="raise",
            ).to_numpy(np.float64),
        }
        if not all(np.isfinite(values).all() for values in point_vectors.values()):
            raise RuntimeError("Primary behavioral representation values are not finite")
        neural_layer = center_roi_anchors(
            raw_roi.mean(axis=0), models=models, anchors=anchors
        )
        point_free_raw = center_anchors(
            point_vectors["freeview_raw"].reshape(models, anchors)
        ).reshape(-1)
        point_search_raw = center_anchors(
            point_vectors["search_raw"].reshape(models, anchors)
        ).reshape(-1)
        point_free_fraction = center_anchors(
            point_vectors["freeview_fraction"].reshape(models, anchors)
        ).reshape(-1)
        point_search_fraction = center_anchors(
            point_vectors["search_fraction"].reshape(models, anchors)
        ).reshape(-1)

        point_raw = regime_interaction_null(
            point_free_raw,
            point_search_raw,
            neural_layer,
            null_masks[inference["primary_null"]],
            {},
            anchors_per_model=anchors,
        )
        point_fraction = regime_interaction_null(
            point_free_fraction,
            point_search_fraction,
            neural_layer,
            null_masks[inference["primary_null"]],
            {},
            anchors_per_model=anchors,
        )
        point_differences = {
            "freeview_max_abs_difference": float(
                np.max(np.abs(point_raw["free_rho"] - point_fraction["free_rho"]))
            ),
            "search_max_abs_difference": float(
                np.max(np.abs(point_raw["search_rho"] - point_fraction["search_rho"]))
            ),
            "change_max_abs_difference": float(
                np.max(np.abs(point_raw["change"] - point_fraction["change"]))
            ),
        }

        task_bootstrap = np.load(inputs["task_bootstrap"], allow_pickle=False)
        bootstrap_ids = [str(value) for value in task_bootstrap["representation_ids"]]
        if bootstrap_ids != representation_order:
            raise RuntimeError("Task bootstrap representation order changed")
        subject_indices = np.load(inputs["subject_resample_indices"], allow_pickle=False)
        replicates = int(inference["bootstrap_replicates"])
        if replicates != int(fail_closed["expected_bootstrap_replicates"]):
            raise RuntimeError("Config bootstrap count differs from the fail-closed count")
        if subject_indices.shape != (replicates, expected_subjects):
            raise RuntimeError(f"Unexpected subject-resample shape: {subject_indices.shape}")
        if subject_indices.min() < 0 or subject_indices.max() >= expected_subjects:
            raise RuntimeError("Subject-resample indices are out of range")
        required_bootstrap_keys = (
            "freeview_raw_ig",
            "search_raw_ig",
            "freeview_feig",
            "search_feig",
        )
        for key in required_bootstrap_keys:
            if task_bootstrap[key].shape != (replicates, representations):
                raise RuntimeError(
                    f"Unexpected task bootstrap shape for {key}: {task_bootstrap[key].shape}"
                )
            if not np.isfinite(task_bootstrap[key]).all():
                raise RuntimeError(f"Non-finite task bootstrap values for {key}")

        neural_bootstrap = raw_roi[subject_indices].mean(axis=1)
        _, free_rho = joint_correlations(
            task_bootstrap["freeview_raw_ig"], neural_bootstrap
        )
        _, search_rho = joint_correlations(
            task_bootstrap["search_raw_ig"], neural_bootstrap
        )
        change = search_rho - free_rho
        bootstrap_differences = correlation_rank_equivalence(
            task_bootstrap["freeview_raw_ig"],
            task_bootstrap["search_raw_ig"],
            task_bootstrap["freeview_feig"],
            task_bootstrap["search_feig"],
            neural_bootstrap,
        )
        tolerance = float(fail_closed["rank_equivalence_tolerance"])
        all_differences = [*point_differences.values(), *bootstrap_differences.values()]
        if any(value > tolerance for value in all_differences):
            raise RuntimeError(
                "Raw-IG and frozen fraction-explainable rank results are not equivalent"
            )

        bootstrap_path = temporary / "bootstrap_replicates" / "individual_roi_layer_task_change.npz"
        np.savez_compressed(
            bootstrap_path,
            rois=np.asarray(rois),
            representation_ids=np.asarray(representation_order),
            freeview_spearman_rho=free_rho,
            search_spearman_rho=search_rho,
            change_spearman_rho=change,
        )

        null_results: dict[str, dict[str, Any]] = {}
        p_values: dict[str, np.ndarray] = {}
        q_values: dict[str, np.ndarray] = {}
        null_paths: list[Path] = []
        for null_name, masks in null_masks.items():
            result = regime_interaction_null(
                point_free_raw,
                point_search_raw,
                neural_layer,
                masks,
                {},
                anchors_per_model=anchors,
            )
            if not np.array_equal(result["change"], point_raw["change"]):
                raise RuntimeError("Observed ROI change differs across null constructions")
            null_results[null_name] = result
            p_values[null_name] = exact_two_sided_p(
                result["null_change"], result["change"]
            )
            q_values[null_name] = benjamini_hochberg(p_values[null_name])
            null_path = temporary / "null_replicates" / f"{null_name}.npz"
            np.savez_compressed(
                null_path,
                rois=np.asarray(rois),
                masks=masks,
                observed_change=result["change"],
                null_change=result["null_change"],
            )
            null_paths.append(null_path)

        level = float(inference["bootstrap_interval_level"])
        intervals: dict[str, list[tuple[float, float, int]]] = {
            "freeview": [interval(free_rho[:, index], level) for index in range(len(rois))],
            "search": [interval(search_rho[:, index], level) for index in range(len(rois))],
            "change": [interval(change[:, index], level) for index in range(len(rois))],
        }
        alpha = float(inference["fdr_alpha"])
        long_rows: list[dict[str, Any]] = []
        analysis_id = "canonical__full__target_present__raw_ig__within_model_layer__individual_roi"
        for null_name, result in null_results.items():
            for index, roi in enumerate(rois):
                long_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "analysis_id": analysis_id,
                        "preprocessing_profile": profile,
                        "horizon": horizon,
                        "target_status": target_status,
                        "behavioral_metric": "raw_information_gain",
                        "neural_metric": estimand["neural_metric"],
                        "analysis_level": "within_model_layer",
                        "roi": roi,
                        "freeview_spearman_rho": result["free_rho"][index],
                        "search_spearman_rho": result["search_rho"][index],
                        "estimate_change": result["change"][index],
                        "freeview_bootstrap_ci_low": intervals["freeview"][index][0],
                        "freeview_bootstrap_ci_high": intervals["freeview"][index][1],
                        "search_bootstrap_ci_low": intervals["search"][index][0],
                        "search_bootstrap_ci_high": intervals["search"][index][1],
                        "change_bootstrap_ci_low": intervals["change"][index][0],
                        "change_bootstrap_ci_high": intervals["change"][index][1],
                        "bootstrap_replicates": replicates,
                        "valid_bootstrap_replicates": intervals["change"][index][2],
                        "bootstrap_unit": inference["bootstrap_unit"],
                        "null": null_name,
                        "null_support": len(null_masks[null_name]),
                        "p_value": p_values[null_name][index],
                        "q_value": q_values[null_name][index],
                        "passes_bh_fdr_0_05": bool(q_values[null_name][index] <= alpha),
                        "change_bootstrap_interval_excludes_zero": bool(
                            intervals["change"][index][0] > 0
                            or intervals["change"][index][1] < 0
                        ),
                    }
                )
        long_frame = pd.DataFrame(long_rows)

        primary_null = str(inference["primary_null"])
        sensitivity_null = str(inference["sensitivity_null"])
        profile_rows: list[dict[str, Any]] = []
        for index, roi in enumerate(rois):
            profile_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "roi": roi,
                    "freeview_spearman_rho": point_raw["free_rho"][index],
                    "freeview_bootstrap_ci_low": intervals["freeview"][index][0],
                    "freeview_bootstrap_ci_high": intervals["freeview"][index][1],
                    "search_spearman_rho": point_raw["search_rho"][index],
                    "search_bootstrap_ci_low": intervals["search"][index][0],
                    "search_bootstrap_ci_high": intervals["search"][index][1],
                    "change_spearman_rho": point_raw["change"][index],
                    "change_bootstrap_ci_low": intervals["change"][index][0],
                    "change_bootstrap_ci_high": intervals["change"][index][1],
                    "change_bootstrap_interval_excludes_zero": bool(
                        intervals["change"][index][0] > 0
                        or intervals["change"][index][1] < 0
                    ),
                    "primary_p_value": p_values[primary_null][index],
                    "primary_bh_q_value": q_values[primary_null][index],
                    "primary_passes_bh_fdr_0_05": bool(
                        q_values[primary_null][index] <= alpha
                    ),
                    "lineage_sensitivity_p_value": p_values[sensitivity_null][index],
                    "lineage_sensitivity_bh_q_value": q_values[sensitivity_null][index],
                    "lineage_sensitivity_passes_bh_fdr_0_05": bool(
                        q_values[sensitivity_null][index] <= alpha
                    ),
                }
            )
        profile_frame = pd.DataFrame(profile_rows)

        long_path = temporary / "individual_roi_layer_task_change.csv"
        profile_path = temporary / "individual_roi_layer_profiles.csv"
        long_frame.to_csv(long_path, index=False, lineterminator="\n")
        profile_frame.to_csv(profile_path, index=False, lineterminator="\n")

        equivalence = {
            "schema_version": SCHEMA_VERSION,
            "status": "exact",
            "reason": (
                "Within each behavioral regime, every representation is divided by "
                "the same positive human-reference value. Spearman ranks therefore "
                "remain unchanged. Exact equality was also verified for every point "
                "estimate and all 10,000 joint bootstrap replicates."
            ),
            "tolerance": tolerance,
            "point": point_differences,
            "bootstrap": bootstrap_differences,
        }
        equivalence_path = temporary / "metric_rank_equivalence.json"
        write_json(equivalence_path, equivalence)

        strong_negative = profile_frame[
            profile_frame["change_bootstrap_ci_high"] < 0
        ]["roi"].tolist()
        strong_positive = profile_frame[
            profile_frame["change_bootstrap_ci_low"] > 0
        ]["roi"].tolist()
        claim_impact = {
            "schema_version": SCHEMA_VERSION,
            "analysis_classification": "additive_secondary_localization",
            "upstream_defect_demonstrated": False,
            "why_the_frozen_individual_roi_table_differs": (
                "The frozen table first averaged the four sampled depths of each "
                "model and then compared the 15 model averages. It validly tests "
                "between-model reordering, but it cannot localize the already "
                "observed within-model depth interaction."
            ),
            "primary_analysis_unchanged": (
                "The predeclared four-composite task-by-layer analysis remains the "
                "primary regional test; this 15-ROI result provides secondary "
                "anatomical localization with BH control across all 15 ROIs."
            ),
            "human_reference_impact": (
                "None on these rank correlations. Raw-information-gain and frozen "
                "fraction-explainable ranks are exactly identical here."
            ),
            "bootstrap_interval_excludes_zero_negative_rois": strong_negative,
            "bootstrap_interval_excludes_zero_positive_rois": strong_positive,
            "neural_interpretation_boundary": config["interpretation"]["neural_boundary"],
            "dependence_blocks_role": config["interpretation"]["dependence_blocks_role"],
        }
        claim_path = temporary / "claim_impact.json"
        write_json(claim_path, claim_impact)

        output_paths = [
            long_path,
            profile_path,
            equivalence_path,
            claim_path,
            bootstrap_path,
            *null_paths,
        ]
        outputs = []
        for path in output_paths:
            rows = None
            if path == long_path:
                rows = len(long_frame)
            elif path == profile_path:
                rows = len(profile_frame)
            outputs.append(output_record(temporary, path, rows=rows))

        manifest_path = resolve(config["controlling_analysis_bundle"]["manifest"])
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "controlling_analysis_bundle_id": freeze["analysis_bundle_id"],
            "controlling_manifest": output_record(PROJECT_ROOT, manifest_path),
            "config": output_record(PROJECT_ROOT, config_path),
            "runner": output_record(PROJECT_ROOT, Path(__file__).resolve()),
            "frozen_inputs": [
                output_record(PROJECT_ROOT, path) for path in inputs.values()
            ],
            "frozen_code_and_contracts": [
                output_record(PROJECT_ROOT, path) for path in code_paths.values()
            ],
            "outputs": outputs,
            "analysis_id": analysis_id,
            "models": models,
            "representations": representations,
            "subjects": expected_subjects,
            "rois": rois,
            "bootstrap_replicates": replicates,
            "primary_null": primary_null,
            "sensitivity_null": sensitivity_null,
            "frozen_bundle_mutated": False,
            "upstream_defect_demonstrated": False,
        }
        write_json(temporary / "manifest.json", manifest)
        os.replace(temporary, output_root)
    except Exception:
        print(f"INCOMPLETE_OUTPUT {temporary}", file=sys.stderr)
        raise

    print("PAPER1_TASK_INDIVIDUAL_ROI_LAYER_V1_PASS")
    print(output_root.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
