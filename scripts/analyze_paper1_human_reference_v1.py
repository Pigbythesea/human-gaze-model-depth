#!/usr/bin/env python3
"""Create the versioned Paper 1 human-reference scientific amendment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hma.behavioral.human_reference import (  # noqa: E402
    calibrate_human_kde,
    score_human_reference,
    weighted_mean,
)
from hma.behavioral.linear_fixation import (  # noqa: E402
    fit_spatial_prior,
    leave_one_observer_out_gold_ig,
    load_observations_csv,
    prepare_fixation_samples,
)


SCHEMA_VERSION = "hma.paper1.human_reference.amendment.v1"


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


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")


def validate_controlling_bundle(config: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    record = config["controlling_analysis_bundle"]
    manifest_path = resolve(record["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed_id = str(manifest.get("analysis_bundle_id"))
    expected_id = str(record["analysis_bundle_id"])
    if observed_id != expected_id:
        raise RuntimeError(
            f"Controlling analysis bundle changed: expected {expected_id}, found {observed_id}"
        )
    behavioral_path = resolve(record["behavioral_aggregate"])
    candidates = [
        item
        for item in manifest["canonical_components"]["behavioral"]["files"]
        if item["path"] == behavioral_path.name
    ]
    if len(candidates) != 1:
        raise RuntimeError("Cannot uniquely bind the frozen behavioral aggregate")
    if sha256_file(behavioral_path) != candidates[0]["sha256"]:
        raise RuntimeError("Behavioral aggregate no longer matches the frozen bundle")
    return manifest, behavioral_path


def aggregate_value(
    rows: Sequence[Mapping[str, Any]],
    value_key: str,
    *,
    equalize_targets: bool,
    expected_target_categories: int,
) -> float:
    if not equalize_targets:
        return weighted_mean(rows, value_key)
    frame: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        frame.setdefault(str(row["target_category"]), []).append(row)
    if len(frame) != expected_target_categories:
        raise RuntimeError(
            f"Expected {expected_target_categories} target categories, found {len(frame)}"
        )
    return float(np.mean([weighted_mean(members, value_key) for members in frame.values()]))


def paired_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    replicates: int,
    seed: int,
    equalize_targets: bool,
    expected_target_categories: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    keys = (
        "old_human_information_gain_bits_per_fixation",
        "human_information_gain_bits_per_fixation",
    )
    outputs = {"old": [], "corrected": []}
    if equalize_targets:
        strata: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            strata.setdefault(str(row["target_category"]), []).append(row)
        if len(strata) != expected_target_categories:
            raise RuntimeError("Search bootstrap target-category count mismatch")
        ordered = [strata[key] for key in sorted(strata)]
        for _ in range(int(replicates)):
            values = {"old": [], "corrected": []}
            for members in ordered:
                indices = rng.integers(0, len(members), len(members))
                selected = [members[index] for index in indices]
                values["old"].append(weighted_mean(selected, keys[0]))
                values["corrected"].append(weighted_mean(selected, keys[1]))
            outputs["old"].append(float(np.mean(values["old"])))
            outputs["corrected"].append(float(np.mean(values["corrected"])))
    else:
        for _ in range(int(replicates)):
            indices = rng.integers(0, len(rows), len(rows))
            selected = [rows[index] for index in indices]
            outputs["old"].append(weighted_mean(selected, keys[0]))
            outputs["corrected"].append(weighted_mean(selected, keys[1]))
    old = np.asarray(outputs["old"], dtype=np.float64)
    corrected = np.asarray(outputs["corrected"], dtype=np.float64)
    return {"old": old, "corrected": corrected, "difference": corrected - old}


def interval(values: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - float(level)) / 2.0
    return tuple(float(value) for value in np.quantile(values, (tail, 1.0 - tail)))


def frozen_human_value(
    frame: pd.DataFrame,
    *,
    condition: str,
    result_group: str,
    profile: str,
    tolerance: float,
) -> tuple[float, int, int]:
    subset = frame[
        frame["condition"].eq(condition)
        & frame["result_group"].eq(result_group)
        & frame["preprocessing_profile"].eq(profile)
    ]
    if subset.empty:
        raise RuntimeError(f"Frozen behavioral result is missing {condition}/{result_group}")
    values = np.asarray(
        pd.to_numeric(
            subset["gold_information_gain_bits_per_fixation"], errors="raise"
        ).unique(),
        dtype=np.float64,
    )
    images = pd.to_numeric(subset["images"], errors="raise").unique()
    fixations = pd.to_numeric(subset["fixations"], errors="raise").unique()
    if len(images) != 1 or len(fixations) != 1:
        raise RuntimeError(f"Frozen human values disagree within {condition}/{result_group}")
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise RuntimeError(f"Frozen human value is invalid within {condition}/{result_group}")
    if float(np.ptp(values)) > float(tolerance):
        raise RuntimeError(f"Frozen human values disagree within {condition}/{result_group}")
    return float(np.median(values)), int(images[0]), int(fixations[0])


def output_record(root: Path, path: Path, *, rows: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(path.relative_to(root)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if rows is not None:
        record["rows"] = int(rows)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/paper1_human_reference_v1.yaml")
    )
    args = parser.parse_args()

    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frozen_manifest, behavioral_path = validate_controlling_bundle(config)
    behavior_path = resolve(config["behavioral_contract"])
    behavior = yaml.safe_load(behavior_path.read_text(encoding="utf-8"))
    frozen_behavior = pd.read_csv(behavioral_path, low_memory=False)

    output_root = resolve(config["output_root"])
    if output_root.exists() and bool(config["fail_closed"]["refuse_overwrite"]):
        raise FileExistsError(f"Refusing to overwrite human-reference amendment: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=".human_reference_v1_", dir=output_root.parent)
    )
    (temporary / "bootstrap_replicates").mkdir()

    geometry_config = config["geometry"]
    geometry = {
        "mode": geometry_config["mode"],
        "canvas": geometry_config["canvas"],
    }
    target_size = tuple(int(value) for value in geometry_config["target_size"])
    estimator = config["estimator"]
    uncertainty = config["uncertainty"]
    fail_closed = config["fail_closed"]
    profile = str(geometry_config["preprocessing_profile"])
    observation_cache: dict[Path, Any] = {}
    input_records: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    corrected_reference: dict[tuple[str, str], float] = {}
    complete_coverage: dict[tuple[str, str], bool] = {}
    replicate_records: list[dict[str, Any]] = []

    try:
        for condition_index, condition_spec in enumerate(config["conditions"]):
            condition = str(condition_spec["condition"])
            observation_path = resolve(condition_spec["observations"])
            if observation_path not in observation_cache:
                observation_cache[observation_path] = load_observations_csv(
                    observation_path
                )
                input_records.append(output_record(PROJECT_ROOT, observation_path))
            samples = prepare_fixation_samples(
                observation_cache[observation_path],
                geometry_spec=geometry,
                target_size=target_size,
                horizon=str(condition_spec["horizon"]),
                correct_only=bool(condition_spec["correct_only"]),
                exclude_initial_center=bool(condition_spec["exclude_initial_center"]),
            )
            relevant = [
                sample
                for sample in samples
                if sample.outer_role
                in {estimator["calibration_role"], estimator["evaluation_role"]}
            ]
            minimum_observers = int(estimator["eligibility_minimum_observers"])
            calibration_samples = [
                sample
                for sample in relevant
                if sample.outer_role == estimator["calibration_role"]
            ]
            eligible_calibration_samples = [
                sample
                for sample in calibration_samples
                if len(sample.observer_counts) >= minimum_observers
            ]
            expected_calibration = condition_spec["expected_calibration_coverage"]
            if len(calibration_samples) != int(expected_calibration["total_images"]):
                raise RuntimeError(f"Unexpected calibration coverage in {condition}")
            if len(eligible_calibration_samples) != int(
                expected_calibration["eligible_images"]
            ):
                raise RuntimeError(
                    f"Unexpected human-eligible calibration coverage in {condition}"
                )
            selection_prior = fit_spatial_prior(
                samples,
                fit_roles=("train",),
                validation_role="validation",
                sigma_grid=behavior["probe"]["prior_sigma_grid"],
                uniform_floor_grid=behavior["probe"]["prior_uniform_floor_grid"],
            )
            final_prior = fit_spatial_prior(
                samples,
                fit_roles=("train", "validation"),
                validation_role=None,
                sigma_grid=[selection_prior.sigma],
                uniform_floor_grid=[selection_prior.uniform_floor],
            )
            print(f"HUMAN_REFERENCE_CALIBRATE {condition}", flush=True)
            fit = calibrate_human_kde(
                samples,
                selection_prior,
                calibration_role=str(estimator["calibration_role"]),
                boundary_mode=str(estimator["boundary_mode"]),
                bandwidth_min=float(estimator["bandwidth_min"]),
                bandwidth_max=float(estimator["bandwidth_max"]),
                bandwidth_coarse_points=int(estimator["bandwidth_coarse_points"]),
                bandwidth_log_tolerance=float(
                    estimator["bandwidth_log_tolerance"]
                ),
                bandwidth_refine_maxiter=int(
                    estimator["bandwidth_refine_maxiter"]
                ),
                uniform_mixture_min=float(estimator["uniform_mixture_min"]),
                uniform_mixture_max=float(estimator["uniform_mixture_max"]),
                uniform_mixture_tolerance=float(
                    estimator["uniform_mixture_tolerance"]
                ),
                uniform_mixture_maxiter=int(
                    estimator["uniform_mixture_maxiter"]
                ),
                minimum_observers=minimum_observers,
            )
            calibration_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "condition": condition,
                    "calibration_role": estimator["calibration_role"],
                    "calibration_total_images": len(calibration_samples),
                    "calibration_total_fixations": int(
                        sum(sample.counts.sum() for sample in calibration_samples)
                    ),
                    "calibration_human_eligible_images": fit.calibration_images,
                    "calibration_human_eligible_fixations": fit.calibration_fixations,
                    "calibration_excluded_images": len(calibration_samples)
                    - fit.calibration_images,
                    "eligibility_minimum_observers": minimum_observers,
                    "sigma_pixels": fit.sigma_pixels,
                    "sigma_canvas_fraction": fit.sigma_pixels / target_size[1],
                    "uniform_mixture": fit.uniform_mixture,
                    "validation_human_log_likelihood_bits_per_fixation": fit.validation_log_likelihood_bits_per_fixation,
                    "validation_human_information_gain_bits_per_fixation": fit.validation_information_gain_bits_per_fixation,
                    "spatial_prior_sigma": selection_prior.sigma,
                    "spatial_prior_uniform_floor": selection_prior.uniform_floor,
                    "human_parameters_selected_independently": True,
                }
            )
            for evaluation_index, item in enumerate(fit.optimization_trace):
                trace_rows.append(
                    {
                        "condition": condition,
                        "evaluation_index": evaluation_index,
                        **item,
                    }
                )
            scored = score_human_reference(
                samples,
                final_prior,
                fit,
                roles=(str(estimator["evaluation_role"]),),
                boundary_mode=str(estimator["boundary_mode"]),
                minimum_observers=minimum_observers,
            )
            group_index = {group: index for index, group in enumerate(final_prior.groups)}
            sample_index = {
                (sample.image_id, sample.group): sample
                for sample in samples
                if sample.outer_role == estimator["evaluation_role"]
            }
            for row in scored:
                sample = sample_index[(row["image_id"], row["group"])]
                prior_map = final_prior.densities[group_index[sample.group]]
                row["old_human_information_gain_bits_per_fixation"] = (
                    leave_one_observer_out_gold_ig(
                        sample,
                        prior_map,
                        sigma=final_prior.sigma,
                        uniform_floor=final_prior.uniform_floor,
                    )
                )
                row.update(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "condition": condition,
                        "preprocessing_profile": profile,
                        "human_sigma_pixels": fit.sigma_pixels,
                        "human_uniform_mixture": fit.uniform_mixture,
                        "spatial_prior_sigma": final_prior.sigma,
                        "spatial_prior_uniform_floor": final_prior.uniform_floor,
                    }
                )
                per_image_rows.append(row)

            for result_index, result_group in enumerate(condition_spec["result_groups"]):
                result_group = str(result_group)
                subset = (
                    scored
                    if not condition.startswith("coco_search")
                    else [
                        row for row in scored if row["target_status"] == result_group
                    ]
                )
                if not subset:
                    raise RuntimeError(f"No human rows for {condition}/{result_group}")
                equalize_targets = result_group.startswith("target_")
                evaluation_samples = [
                    sample
                    for sample in samples
                    if sample.outer_role == estimator["evaluation_role"]
                    and (
                        not condition.startswith("coco_search")
                        or sample.target_status == result_group
                    )
                ]
                expected_evaluation = condition_spec["expected_evaluation_coverage"][
                    result_group
                ]
                expected_total_images = int(expected_evaluation["total_images"])
                expected_eligible_images = int(
                    expected_evaluation["eligible_images"]
                )
                if len(evaluation_samples) != expected_total_images:
                    raise RuntimeError(
                        f"Unexpected total image count for {condition}/{result_group}: "
                        f"{len(evaluation_samples)}"
                    )
                if len(subset) != expected_eligible_images:
                    raise RuntimeError(
                        f"Unexpected human-eligible image count for "
                        f"{condition}/{result_group}: {len(subset)}"
                    )
                corrected = aggregate_value(
                    subset,
                    "human_information_gain_bits_per_fixation",
                    equalize_targets=equalize_targets,
                    expected_target_categories=int(
                        fail_closed["expected_search_target_categories"]
                    ),
                )
                old = aggregate_value(
                    subset,
                    "old_human_information_gain_bits_per_fixation",
                    equalize_targets=equalize_targets,
                    expected_target_categories=int(
                        fail_closed["expected_search_target_categories"]
                    ),
                )
                frozen_old, frozen_images, frozen_fixations = frozen_human_value(
                    frozen_behavior,
                    condition=condition,
                    result_group=result_group,
                    profile=profile,
                    tolerance=float(
                        fail_closed["old_reference_reproduction_tolerance"]
                    ),
                )
                observed_total_fixations = int(
                    sum(sample.counts.sum() for sample in evaluation_samples)
                )
                observed_eligible_fixations = int(
                    sum(int(row["fixation_count"]) for row in subset)
                )
                if (
                    frozen_images != len(evaluation_samples)
                    or frozen_fixations != observed_total_fixations
                ):
                    raise RuntimeError(
                        f"Frozen counts disagree for {condition}/{result_group}"
                    )
                if abs(old - frozen_old) > float(
                    fail_closed["old_reference_reproduction_tolerance"]
                ):
                    raise RuntimeError(
                        f"Old human reference failed reproduction for {condition}/{result_group}: "
                        f"{old} versus {frozen_old}"
                    )
                replicates = paired_bootstrap(
                    subset,
                    replicates=int(uncertainty["bootstrap_replicates"]),
                    seed=int(uncertainty["seed"])
                    + condition_index * 10
                    + result_index,
                    equalize_targets=equalize_targets,
                    expected_target_categories=int(
                        fail_closed["expected_search_target_categories"]
                    ),
                )
                safe_name = f"{condition}__{result_group}".replace("/", "_")
                replicate_path = temporary / "bootstrap_replicates" / f"{safe_name}.npz"
                np.savez_compressed(replicate_path, **replicates)
                replicate_records.append(output_record(temporary, replicate_path))
                old_interval = interval(replicates["old"], uncertainty["interval_level"])
                corrected_interval = interval(
                    replicates["corrected"], uncertainty["interval_level"]
                )
                difference_interval = interval(
                    replicates["difference"], uncertainty["interval_level"]
                )
                corrected_reference[(condition, result_group)] = corrected
                complete_coverage[(condition, result_group)] = len(subset) == len(
                    evaluation_samples
                )
                aggregate_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "condition": condition,
                        "result_group": result_group,
                        "preprocessing_profile": profile,
                        "total_images": len(evaluation_samples),
                        "total_fixations": observed_total_fixations,
                        "human_eligible_images": len(subset),
                        "human_eligible_fixations": observed_eligible_fixations,
                        "human_ineligible_images": len(evaluation_samples) - len(subset),
                        "human_coverage_fraction_images": len(subset)
                        / len(evaluation_samples),
                        "pooling": (
                            estimator["search_pooling"]
                            if equalize_targets
                            else estimator["pooling"]
                        ),
                        "old_human_information_gain_bits_per_fixation": old,
                        "old_human_bootstrap_ci_low": old_interval[0],
                        "old_human_bootstrap_ci_high": old_interval[1],
                        "corrected_human_information_gain_bits_per_fixation": corrected,
                        "corrected_human_bootstrap_ci_low": corrected_interval[0],
                        "corrected_human_bootstrap_ci_high": corrected_interval[1],
                        "correction_bits_per_fixation": corrected - old,
                        "correction_bootstrap_ci_low": difference_interval[0],
                        "correction_bootstrap_ci_high": difference_interval[1],
                        "equal_image_corrected_human_information_gain_bits": float(
                            np.mean(
                                [
                                    float(
                                        row[
                                            "human_information_gain_bits_per_fixation"
                                        ]
                                    )
                                    for row in subset
                                ]
                            )
                        ),
                        "human_sigma_pixels": fit.sigma_pixels,
                        "human_uniform_mixture": fit.uniform_mixture,
                        "bootstrap_replicates": int(
                            uncertainty["bootstrap_replicates"]
                        ),
                    }
                )
                print(
                    f"HUMAN_REFERENCE_RESULT {condition}/{result_group} "
                    f"old={old:.9f} corrected={corrected:.9f} "
                    f"ci=[{corrected_interval[0]:.9f},{corrected_interval[1]:.9f}] "
                    f"eligible={len(subset)}/{len(evaluation_samples)}",
                    flush=True,
                )

        adjusted = frozen_behavior.copy()
        adjusted["human_reference_v1_information_gain_bits_per_fixation"] = np.nan
        adjusted["human_reference_v1_fraction"] = np.nan
        adjusted["human_reference_v1_status"] = "not_recomputed_nonprimary_profile"
        adjusted["human_reference_v1_interval_status"] = (
            "not_computed_use_raw_information_gain_as_primary"
        )
        for (condition, result_group), value in corrected_reference.items():
            selection = (
                adjusted["condition"].eq(condition)
                & adjusted["result_group"].eq(result_group)
                & adjusted["preprocessing_profile"].eq(profile)
            )
            adjusted.loc[
                selection,
                "human_reference_v1_information_gain_bits_per_fixation",
            ] = value
            adjusted.loc[selection, "human_reference_v1_fraction"] = (
                pd.to_numeric(
                    adjusted.loc[selection, "information_gain_bits_per_fixation"],
                    errors="raise",
                )
                / value
            )
            adjusted.loc[selection, "human_reference_v1_status"] = (
                "corrected_validation_calibrated_leave_one_observer_out"
                if complete_coverage[(condition, result_group)]
                else "corrected_human_eligible_subset_only"
            )
            if not complete_coverage[(condition, result_group)]:
                adjusted.loc[selection, "human_reference_v1_fraction"] = np.nan
                adjusted.loc[selection, "human_reference_v1_interval_status"] = (
                    "requires_model_rescoring_on_human_eligible_images"
                )

        calibration_path = temporary / "calibration.csv"
        trace_path = temporary / "calibration_trace.csv"
        per_image_path = temporary / "human_reference_per_image.csv"
        aggregate_path = temporary / "human_reference_aggregate.csv"
        adjusted_path = temporary / "behavioral_points_human_adjusted_v1.csv"
        write_csv(calibration_path, calibration_rows)
        write_csv(trace_path, trace_rows)
        write_csv(per_image_path, per_image_rows)
        write_csv(aggregate_path, aggregate_rows)
        adjusted.to_csv(adjusted_path, index=False, lineterminator="\n")

        claim_impact = {
            "schema_version": SCHEMA_VERSION,
            "defect_classifications": [
                {
                    "class": "human_reference_calibration_defect",
                    "cause": (
                        "The leave-one-observer-out KDE reused bandwidth and "
                        "uniform-mixture parameters selected for the "
                        "image-independent spatial prior."
                    ),
                },
                {
                    "class": "search_human_reference_coverage_reporting_defect",
                    "cause": (
                        "Search image-target cases with only one correct observer "
                        "cannot support other-observer prediction. The frozen result "
                        "omitted their undefined human scores but retained total-image "
                        "counts in the aggregate metadata."
                    ),
                },
            ],
            "corrected_scope": {
                "dataset": "COCO",
                "preprocessing_profile": profile,
                "conditions": [
                    {
                        "condition": row["condition"],
                        "result_group": row["result_group"],
                        "value": row[
                            "corrected_human_information_gain_bits_per_fixation"
                        ],
                        "total_images": row["total_images"],
                        "human_eligible_images": row["human_eligible_images"],
                    }
                    for row in aggregate_rows
                ],
            },
            "must_recalculate": [
                "fraction_explainable_information_gain",
                "fraction_explainable bootstrap intervals",
                "percent-of-human statements",
                "above-human or below-human statements",
            ],
            "unaffected": [
                "raw information gain in bits per fixation",
                "model and layer rankings based on raw information gain",
                "rank-based behavioral-neural associations",
                "neural encoding results",
            ],
            "not_repaired_here": [
                "noncanonical preprocessing-profile human references",
                "the invalid DeepGaze native-residual subtraction control",
                "model/human fractions for search until model scores are recomputed on the human-eligible image subset",
                "paired model/human ratio intervals",
            ],
            "publication_rule": (
                "Use raw information gain as the primary table quantity; treat the "
                "corrected leave-one-observer-out result as a finite-observer human "
                "reference, not a hard upper bound. Do not infer ratio intervals by "
                "dividing marginal confidence limits, and do not form a search ratio "
                "until the model and human quantities use identical eligible images."
            ),
        }
        claim_path = temporary / "claim_impact.json"
        write_json(claim_path, claim_impact)

        outputs = [
            output_record(temporary, calibration_path, rows=len(calibration_rows)),
            output_record(temporary, trace_path, rows=len(trace_rows)),
            output_record(temporary, per_image_path, rows=len(per_image_rows)),
            output_record(temporary, aggregate_path, rows=len(aggregate_rows)),
            output_record(temporary, adjusted_path, rows=len(adjusted)),
            output_record(temporary, claim_path),
            *replicate_records,
        ]
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "controlling_analysis_bundle_id": frozen_manifest["analysis_bundle_id"],
            "controlling_manifest": output_record(PROJECT_ROOT, resolve(config["controlling_analysis_bundle"]["manifest"])),
            "config": output_record(PROJECT_ROOT, config_path),
            "behavioral_contract": output_record(PROJECT_ROOT, behavior_path),
            "behavioral_aggregate": output_record(PROJECT_ROOT, behavioral_path),
            "source_module": output_record(
                PROJECT_ROOT, PROJECT_ROOT / "src/hma/behavioral/human_reference.py"
            ),
            "runner": output_record(PROJECT_ROOT, Path(__file__).resolve()),
            "inputs": sorted(input_records, key=lambda item: item["path"]),
            "outputs": outputs,
            "conditions": calibration_rows,
            "frozen_bundle_mutated": False,
            "test_fixations_used_for_parameter_selection": False,
        }
        write_json(temporary / "manifest.json", manifest)
        os.replace(temporary, output_root)
    except Exception:
        print(f"INCOMPLETE_OUTPUT {temporary}", file=sys.stderr)
        raise

    print("PAPER1_HUMAN_REFERENCE_V1_PASS")
    print(output_root.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
