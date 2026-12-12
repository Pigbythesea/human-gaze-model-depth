#!/usr/bin/env python3
"""Rebuild Paper 1 behavioral aggregates from immutable held-out image rows.

The historical cell aggregate attached an unweighted image-bootstrap interval
to a fixation-weighted point estimate.  This reducer recomputes every point
estimate, proves agreement where the historical point was valid, and creates
paired intervals whose resampled statistic exactly matches the named point.
Only the frozen primary rank receives 10,000-replicate cell intervals; all rank
sensitivities retain independently reconstructed points and are bootstrapped in
the downstream joint cross-axis sensitivity analysis.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


SCHEMA_VERSION = "hma.paper1.analysis_v2.behavioral_reduction.v1"
IDENTITY_COLUMNS = [
    "dataset",
    "model_id",
    "preprocessing_profile",
    "fold",
    "layer",
    "requested_rank",
    "condition",
    "result_group",
    "control_role",
    "control_transform",
]
POINT_COLUMNS = [
    "information_gain_bits_per_fixation",
    "equal_image_information_gain_bits",
    "gold_information_gain_bits_per_fixation",
    "fraction_explainable_information_gain",
    "nss",
    "cc",
    "sim",
    "kl",
]
IMAGE_NUMERIC_COLUMNS = [
    "fixation_count",
    "information_gain_bits_per_fixation",
    "gold_information_gain_bits_per_fixation",
    "nss",
    "cc",
    "sim",
    "kl",
]


def _long_path(path: Path) -> str:
    value = str(path.resolve())
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return value
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


def _open(path: Path, mode: str = "rb", **kwargs: Any):
    return open(_long_path(path), mode, **kwargs)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with _open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def normalize_identity(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame[IDENTITY_COLUMNS].copy()
    for column in IDENTITY_COLUMNS:
        result[column] = result[column].fillna("").astype(str)
    # The cell writer names image-level free-view groups ``freeview`` but the
    # aggregate writer intentionally uses the full condition label for every
    # non-search result. Search aggregates instead split on target status.
    # Encode that materialization transform explicitly before exact joining.
    search = result["condition"].str.startswith("coco_search")
    result.loc[~search, "result_group"] = result.loc[~search, "condition"]
    if "target_status" in frame.columns:
        target_status = frame["target_status"].fillna("").astype(str)
        result.loc[search, "result_group"] = target_status.loc[search]
    return result


def stable_seed(base_seed: int, values: Sequence[str]) -> int:
    payload = "\x1f".join(values).encode("utf-8")
    suffix = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return int((int(base_seed) + suffix) % (2**32 - 1))


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full_like(numerator, np.nan, dtype=np.float64)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0)
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def finite_quantiles(values: np.ndarray, probabilities: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    low = np.full(values.shape[1], np.nan, dtype=np.float64)
    high = np.full(values.shape[1], np.nan, dtype=np.float64)
    for column in range(values.shape[1]):
        finite = values[:, column][np.isfinite(values[:, column])]
        if finite.size:
            low[column], high[column] = np.quantile(finite, probabilities)
    return low, high


def bootstrap_matrix(
    values: np.ndarray,
    weights: np.ndarray,
    gold: np.ndarray,
    strata: np.ndarray,
    *,
    replicates: int,
    seed: int,
    batch_size: int,
    equal_target_primary: bool,
    stratified: bool,
) -> dict[str, np.ndarray]:
    """Paired image bootstrap for all outcomes sharing one sample matrix.

    Each matrix column is one aggregate group and each row is the same held-out
    image/task unit.  A single multinomial draw is reused across columns, which
    both preserves pairing and makes the computation tractable.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    gold = np.asarray(gold, dtype=np.float64)
    strata = np.asarray(strata, dtype=object)
    if values.ndim != 2 or weights.shape != values.shape or gold.shape != values.shape:
        raise ValueError("values, weights, and gold must be equally shaped 2D matrices")
    if len(strata) != values.shape[0]:
        raise ValueError("strata length must equal the image dimension")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Behavioral value and fixation-weight matrices must be finite and positive")

    n_images, n_outcomes = values.shape
    output = {
        "fixation_weighted": np.empty((replicates, n_outcomes), dtype=np.float64),
        "equal_image": np.empty((replicates, n_outcomes), dtype=np.float64),
        "gold": np.empty((replicates, n_outcomes), dtype=np.float64),
        "fraction_explainable": np.empty((replicates, n_outcomes), dtype=np.float64),
    }
    if equal_target_primary or stratified:
        stratum_indices = [np.flatnonzero(strata == label) for label in sorted(set(strata.astype(str)))]
    else:
        stratum_indices = [np.arange(n_images)]
    if any(len(indices) == 0 for indices in stratum_indices):
        raise ValueError("Bootstrap stratum cannot be empty")

    rng = np.random.default_rng(int(seed))
    for start in range(0, int(replicates), int(batch_size)):
        stop = min(start + int(batch_size), int(replicates))
        batch = stop - start
        global_numerator = np.zeros((batch, n_outcomes), dtype=np.float64)
        global_denominator = np.zeros((batch, n_outcomes), dtype=np.float64)
        equal_sum = np.zeros((batch, n_outcomes), dtype=np.float64)
        equal_count = 0
        global_gold_numerator = np.zeros((batch, n_outcomes), dtype=np.float64)
        global_gold_denominator = np.zeros((batch, n_outcomes), dtype=np.float64)
        equal_target_values = np.zeros((batch, n_outcomes), dtype=np.float64)
        equal_target_gold = np.zeros((batch, n_outcomes), dtype=np.float64)
        equal_target_gold_count = np.zeros((batch, n_outcomes), dtype=np.int32)

        for indices in stratum_indices:
            size = len(indices)
            probabilities = np.full(size, 1.0 / size, dtype=np.float64)
            counts = rng.multinomial(size, probabilities, size=batch).astype(np.float64, copy=False)
            local_values = values[indices]
            local_weights = weights[indices]
            weighted_numerator = counts @ (local_values * local_weights)
            weighted_denominator = counts @ local_weights
            local_primary = safe_ratio(weighted_numerator, weighted_denominator)
            equal_sum += counts @ local_values
            equal_count += size

            finite_gold = np.isfinite(gold[indices])
            gold_numerator = counts @ (np.nan_to_num(gold[indices], nan=0.0) * local_weights)
            gold_denominator = counts @ (local_weights * finite_gold)
            local_gold = safe_ratio(gold_numerator, gold_denominator)

            if equal_target_primary:
                equal_target_values += local_primary
                valid_gold = np.isfinite(local_gold)
                equal_target_gold += np.nan_to_num(local_gold, nan=0.0)
                equal_target_gold_count += valid_gold
            else:
                global_numerator += weighted_numerator
                global_denominator += weighted_denominator
                global_gold_numerator += gold_numerator
                global_gold_denominator += gold_denominator

        if equal_target_primary:
            primary = equal_target_values / float(len(stratum_indices))
            boot_gold = safe_ratio(equal_target_gold, equal_target_gold_count.astype(np.float64))
        else:
            primary = safe_ratio(global_numerator, global_denominator)
            boot_gold = safe_ratio(global_gold_numerator, global_gold_denominator)
        equal_image = equal_sum / float(equal_count)
        output["fixation_weighted"][start:stop] = primary
        output["equal_image"][start:stop] = equal_image
        output["gold"][start:stop] = boot_gold
        fraction = safe_ratio(primary, boot_gold)
        fraction[~(boot_gold > 0)] = np.nan
        output["fraction_explainable"][start:stop] = fraction
    return output


class PointAccumulator:
    def __init__(self, groups: int) -> None:
        self.groups = groups
        self.images = np.zeros(groups, dtype=np.int64)
        self.fixations = np.zeros(groups, dtype=np.float64)
        self.weighted_ig = np.zeros(groups, dtype=np.float64)
        self.equal_ig = np.zeros(groups, dtype=np.float64)
        self.gold_weighted = np.zeros(groups, dtype=np.float64)
        self.gold_fixations = np.zeros(groups, dtype=np.float64)
        self.metric_sums = {metric: np.zeros(groups, dtype=np.float64) for metric in ("nss", "cc", "sim", "kl")}
        self.metric_counts = {metric: np.zeros(groups, dtype=np.int64) for metric in ("nss", "cc", "sim", "kl")}
        self.search_categories: dict[tuple[int, str], np.ndarray] = defaultdict(lambda: np.zeros(4, dtype=np.float64))

    def add(self, frame: pd.DataFrame, group_ids: np.ndarray) -> None:
        n = self.groups
        fixations = pd.to_numeric(frame["fixation_count"], errors="coerce").to_numpy(np.float64)
        ig = pd.to_numeric(frame["information_gain_bits_per_fixation"], errors="coerce").to_numpy(np.float64)
        if not np.isfinite(fixations).all() or not np.isfinite(ig).all() or (fixations <= 0).any():
            raise ValueError("Per-image fixation counts and IG must be finite; fixation counts must be positive")
        self.images += np.bincount(group_ids, minlength=n)
        self.fixations += np.bincount(group_ids, weights=fixations, minlength=n)
        self.weighted_ig += np.bincount(group_ids, weights=fixations * ig, minlength=n)
        self.equal_ig += np.bincount(group_ids, weights=ig, minlength=n)

        gold = pd.to_numeric(frame["gold_information_gain_bits_per_fixation"], errors="coerce").to_numpy(np.float64)
        finite_gold = np.isfinite(gold)
        self.gold_weighted += np.bincount(
            group_ids[finite_gold], weights=fixations[finite_gold] * gold[finite_gold], minlength=n
        )
        self.gold_fixations += np.bincount(group_ids[finite_gold], weights=fixations[finite_gold], minlength=n)
        for metric in self.metric_sums:
            values = pd.to_numeric(frame[metric], errors="coerce").to_numpy(np.float64)
            finite = np.isfinite(values)
            self.metric_sums[metric] += np.bincount(group_ids[finite], weights=values[finite], minlength=n)
            self.metric_counts[metric] += np.bincount(group_ids[finite], minlength=n)

        is_search = frame["condition"].astype(str).str.startswith("coco_search").to_numpy()
        if is_search.any():
            local = pd.DataFrame(
                {
                    "group_id": group_ids[is_search],
                    "target_category": frame.loc[is_search, "target_category"].fillna("").astype(str).to_numpy(),
                    "weighted_ig": fixations[is_search] * ig[is_search],
                    "fixations": fixations[is_search],
                    "gold_weighted": np.where(finite_gold[is_search], fixations[is_search] * gold[is_search], 0.0),
                    "gold_fixations": np.where(finite_gold[is_search], fixations[is_search], 0.0),
                }
            )
            grouped = local.groupby(["group_id", "target_category"], sort=False)[
                ["weighted_ig", "fixations", "gold_weighted", "gold_fixations"]
            ].sum()
            for (group_id, category), row in grouped.iterrows():
                self.search_categories[(int(group_id), str(category))] += row.to_numpy(np.float64)

    def finalize(self, historical: pd.DataFrame) -> pd.DataFrame:
        result = historical.copy()
        weighted = safe_ratio(self.weighted_ig, self.fixations)
        equal = safe_ratio(self.equal_ig, self.images.astype(np.float64))
        gold = safe_ratio(self.gold_weighted, self.gold_fixations)
        search_groups = set(
            result.loc[result["condition"].astype(str).str.startswith("coco_search"), "group_id"].astype(int)
        )
        for group_id in search_groups:
            category_rows = [values for (gid, _), values in self.search_categories.items() if gid == group_id]
            if len(category_rows) != 18:
                raise ValueError(f"Search group {group_id} expected 18 target categories, found {len(category_rows)}")
            matrix = np.stack(category_rows)
            weighted[group_id] = float(np.mean(matrix[:, 0] / matrix[:, 1]))
            finite = matrix[:, 3] > 0
            gold[group_id] = float(np.mean(matrix[finite, 2] / matrix[finite, 3])) if finite.any() else math.nan
        result["images"] = self.images
        result["fixations"] = np.rint(self.fixations).astype(np.int64)
        result["information_gain_bits_per_fixation"] = weighted
        result["equal_image_information_gain_bits"] = equal
        result["gold_information_gain_bits_per_fixation"] = gold
        result["fraction_explainable_information_gain"] = np.where(gold > 0, weighted / gold, np.nan)
        for metric in self.metric_sums:
            result[metric] = safe_ratio(self.metric_sums[metric], self.metric_counts[metric].astype(np.float64))
        return result


def build_bootstrap_matrix(
    frame: pd.DataFrame, group_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    local = frame.copy()
    local["sample_key"] = (
        local["image_id"].fillna("").astype(str)
        + "\x1f" + local["target_category"].fillna("").astype(str)
        + "\x1f" + local["target_status"].fillna("").astype(str)
    )
    sample_codes, samples = pd.factorize(local["sample_key"], sort=True)
    ordered_groups = np.asarray(sorted(int(value) for value in group_ids), dtype=np.int64)
    column_lookup = {group_id: column for column, group_id in enumerate(ordered_groups)}
    columns = local["group_id"].map(column_lookup).to_numpy(np.int64)
    n_samples = len(samples)
    shape = (n_samples, len(ordered_groups))
    flat = sample_codes.astype(np.int64) * shape[1] + columns
    if len(np.unique(flat)) != len(flat):
        raise ValueError("Duplicate image/task unit within one behavioral aggregate group")
    expected = shape[0] * shape[1]
    if len(flat) != expected:
        raise ValueError(
            f"Incomplete paired bootstrap matrix: observed {len(flat)} cells, expected {expected}"
        )
    values = np.full(shape, np.nan, dtype=np.float64)
    weights = np.full(shape, np.nan, dtype=np.float64)
    gold = np.full(shape, np.nan, dtype=np.float64)
    values[sample_codes, columns] = pd.to_numeric(local["information_gain_bits_per_fixation"], errors="coerce")
    weights[sample_codes, columns] = pd.to_numeric(local["fixation_count"], errors="coerce")
    gold[sample_codes, columns] = pd.to_numeric(local["gold_information_gain_bits_per_fixation"], errors="coerce")
    if np.isnan(values).any() or np.isnan(weights).any():
        raise ValueError("Paired bootstrap matrix contains missing IG or fixation weights")
    first = local.drop_duplicates("sample_key").set_index("sample_key")
    strata = first.loc[list(samples), "target_category"].fillna("").astype(str).to_numpy(object)
    return ordered_groups, values, weights, gold, strata


def write_deterministic_gzip_csv(path: Path, chunks: Iterable[pd.DataFrame]) -> int:
    temporary = path.with_suffix(path.suffix + ".tmp")
    rows = 0
    with temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                first = True
                for chunk in chunks:
                    chunk.to_csv(text, index=False, header=first, lineterminator="\n")
                    rows += len(chunk)
                    first = False
    os.replace(temporary, path)
    return rows


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_analysis_v2.yaml"))
    parser.add_argument("--output-root", type=Path, help="Override analysis output root (useful for smoke tests).")
    parser.add_argument("--bootstrap-replicates", type=int, help="Override the frozen replicate count for testing only.")
    parser.add_argument("--chunksize", type=int, help="Override source CSV chunksize.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    config_path = resolve_path(project_root, args.config)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    input_audit = resolve_path(project_root, config["paths"]["output_root"]) / "audits" / "input_audit.json"
    if args.output_root is None:
        if not input_audit.exists() or json.loads(input_audit.read_text(encoding="utf-8")).get("status") != "pass":
            raise RuntimeError("The frozen output lane requires a passing v2 input audit")

    behavior_root = resolve_path(project_root, config["paths"]["behavioral_publication_root"])
    source_path = behavior_root / "per_image.csv"
    historical_path = behavior_root / "aggregate.csv"
    output_root = (args.output_root or resolve_path(project_root, config["paths"]["output_root"])) / "behavioral"
    bootstrap_root = output_root / "bootstrap_replicates"
    output_root.mkdir(parents=True, exist_ok=True)
    bootstrap_root.mkdir(parents=True, exist_ok=True)

    reducer = config["behavioral_reducer"]
    chunksize = int(args.chunksize or reducer["source_chunksize"])
    frozen_replicates = int(config["inference"]["image_bootstrap_replicates"])
    replicates = int(args.bootstrap_replicates or frozen_replicates)
    run_kind = "frozen" if replicates == frozen_replicates and args.output_root is None else "diagnostic_override"
    primary_rank = str(reducer["primary_requested_rank"])
    tolerance = float(reducer["point_comparison_absolute_tolerance"])

    string_dtypes = {column: "string" for column in set(IDENTITY_COLUMNS + [
        "representation_id", "runtime_model_id", "image_id", "target_category", "target_status", "group"
    ])}
    historical = pd.read_csv(historical_path, dtype=string_dtypes, low_memory=False)
    historical.insert(0, "group_id", np.arange(len(historical), dtype=np.int64))
    identity_index = pd.MultiIndex.from_frame(normalize_identity(historical))
    if not identity_index.is_unique:
        raise ValueError("Historical aggregate identity is not unique")

    required_columns = list(dict.fromkeys(
        IDENTITY_COLUMNS
        + [
            "representation_id", "runtime_model_id", "image_id", "target_category", "target_status", "group",
            "realized_rank", "fraction_explainable_information_gain",
        ]
        + IMAGE_NUMERIC_COLUMNS
    ))
    accumulator = PointAccumulator(len(historical))
    bootstrap_parts: list[pd.DataFrame] = []
    normalized_parts: list[pd.DataFrame] = []
    source_rows = 0

    reader = pd.read_csv(
        source_path,
        usecols=required_columns,
        dtype=string_dtypes,
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk_number, chunk in enumerate(reader, 1):
        chunk_index = pd.MultiIndex.from_frame(normalize_identity(chunk))
        group_ids = identity_index.get_indexer(chunk_index)
        if (group_ids < 0).any():
            examples = normalize_identity(chunk.loc[group_ids < 0]).head(10).to_dict("records")
            raise ValueError(f"Per-image rows without aggregate identity: {examples}")
        accumulator.add(chunk, group_ids)
        source_rows += len(chunk)
        primary_mask = chunk["requested_rank"].fillna("").astype(str).eq(primary_rank).to_numpy()
        if primary_mask.any():
            primary = chunk.loc[primary_mask].copy()
            primary.insert(0, "group_id", group_ids[primary_mask])
            keep = reducer["normalized_primary_image_columns"]
            normalized_parts.append(primary[keep].copy())
            bootstrap_parts.append(
                primary[
                    [
                        "group_id", "image_id", "target_category", "target_status", "fixation_count",
                        "information_gain_bits_per_fixation", "gold_information_gain_bits_per_fixation",
                    ]
                ].copy()
            )
        print(f"STREAM chunk={chunk_number} rows={source_rows}", flush=True)

    expected_source_rows = int(config["expected_coverage"]["behavioral"]["per_image_rows"])
    if source_rows != expected_source_rows:
        raise ValueError(f"Per-image row count {source_rows} != {expected_source_rows}")
    recomputed = accumulator.finalize(historical)

    comparison = recomputed[["group_id"] + IDENTITY_COLUMNS].copy()
    max_errors: dict[str, float] = {}
    comparison_failures = 0
    for column in ["images", "fixations"] + POINT_COLUMNS:
        old = pd.to_numeric(historical[column], errors="coerce").to_numpy(np.float64)
        new = pd.to_numeric(recomputed[column], errors="coerce").to_numpy(np.float64)
        aligned_nan = np.isnan(old) & np.isnan(new)
        difference = np.abs(old - new)
        difference[aligned_nan] = 0.0
        finite_difference = difference[np.isfinite(difference)]
        max_error = float(finite_difference.max()) if finite_difference.size else 0.0
        invalid = (~aligned_nan) & (~np.isfinite(difference) | (difference > tolerance))
        comparison[f"historical_{column}"] = old
        comparison[f"recomputed_{column}"] = new
        comparison[f"absolute_error_{column}"] = difference
        comparison[f"pass_{column}"] = ~invalid
        max_errors[column] = max_error
        comparison_failures += int(invalid.sum())
    if comparison_failures:
        raise ValueError(
            f"Recomputed behavioral points disagree with historical valid points: "
            f"failures={comparison_failures}, maxima={max_errors}"
        )

    primary_image_path = output_root / "primary_rank_image_scores.csv.gz"
    primary_rows = write_deterministic_gzip_csv(primary_image_path, normalized_parts)
    bootstrap_frame = pd.concat(bootstrap_parts, ignore_index=True)
    primary_group_ids = set(historical.loc[historical["requested_rank"].astype(str) == primary_rank, "group_id"].astype(int))
    if set(bootstrap_frame["group_id"].astype(int)) != primary_group_ids:
        raise ValueError("Primary-rank image rows do not cover exactly the primary aggregate groups")

    for column in (
        "fixation_weighted_bootstrap_ci_low", "fixation_weighted_bootstrap_ci_high",
        "equal_image_bootstrap_ci_low", "equal_image_bootstrap_ci_high",
        "gold_bootstrap_ci_low", "gold_bootstrap_ci_high",
        "fraction_explainable_bootstrap_ci_low", "fraction_explainable_bootstrap_ci_high",
    ):
        recomputed[column] = np.nan
    recomputed["bootstrap_replicates"] = 0
    recomputed["bootstrap_scheme_id"] = ""
    recomputed["interval_status"] = "not_computed_rank_sensitivity"
    recomputed["fraction_explainable_interval_status"] = "not_computed_rank_sensitivity"

    scheme_columns = ["dataset", "fold", "condition", "result_group"]
    primary_aggregate = historical[historical["group_id"].isin(primary_group_ids)].copy()
    bootstrap_files: list[dict[str, Any]] = []
    quantile_probabilities = (
        (1.0 - float(config["inference"]["interval_level"])) / 2.0,
        1.0 - (1.0 - float(config["inference"]["interval_level"])) / 2.0,
    )
    for scheme_values, scheme_groups in primary_aggregate.groupby(scheme_columns, dropna=False, sort=True):
        scheme_strings = tuple("" if pd.isna(value) else str(value) for value in scheme_values)
        scheme_id = "__".join(value.replace("/", "-").replace(" ", "_") or "none" for value in scheme_strings)
        group_ids = scheme_groups["group_id"].astype(int).to_numpy()
        local = bootstrap_frame[bootstrap_frame["group_id"].isin(group_ids)].copy()
        ordered_groups, values, weights, gold, strata = build_bootstrap_matrix(local, group_ids)
        dataset, _, condition, _ = scheme_strings
        equal_target = condition.startswith("coco_search")
        stratified = dataset == "cat2000" or equal_target
        if equal_target and len(set(strata.astype(str))) != 18:
            raise ValueError(f"{scheme_id} expected 18 target categories")
        seed = stable_seed(int(config["inference"]["random_seed"]), scheme_strings)
        arrays = bootstrap_matrix(
            values,
            weights,
            gold,
            strata,
            replicates=replicates,
            seed=seed,
            batch_size=int(reducer["bootstrap_batch_size"]),
            equal_target_primary=equal_target,
            stratified=stratified,
        )
        point_gold = pd.to_numeric(
            recomputed.loc[ordered_groups, "gold_information_gain_bits_per_fixation"], errors="coerce"
        ).to_numpy(np.float64)
        point_feig_defined = np.isfinite(point_gold) & (point_gold > 0)
        arrays["fraction_explainable"][:, ~point_feig_defined] = np.nan
        interval_columns = {
            "fixation_weighted": ("fixation_weighted_bootstrap_ci_low", "fixation_weighted_bootstrap_ci_high"),
            "equal_image": ("equal_image_bootstrap_ci_low", "equal_image_bootstrap_ci_high"),
            "gold": ("gold_bootstrap_ci_low", "gold_bootstrap_ci_high"),
            "fraction_explainable": (
                "fraction_explainable_bootstrap_ci_low", "fraction_explainable_bootstrap_ci_high"
            ),
        }
        for array_name, (low_column, high_column) in interval_columns.items():
            low, high = finite_quantiles(arrays[array_name], quantile_probabilities)
            recomputed.loc[ordered_groups, low_column] = low
            recomputed.loc[ordered_groups, high_column] = high
        recomputed.loc[ordered_groups, "bootstrap_replicates"] = replicates
        recomputed.loc[ordered_groups, "bootstrap_scheme_id"] = scheme_id
        recomputed.loc[ordered_groups, "interval_status"] = "complete"
        recomputed.loc[
            ordered_groups[point_feig_defined], "fraction_explainable_interval_status"
        ] = "complete"
        recomputed.loc[
            ordered_groups[~point_feig_defined], "fraction_explainable_interval_status"
        ] = "undefined_nonpositive_or_missing_aggregate_gold"

        replicate_path = bootstrap_root / f"{scheme_id}.npz"
        temporary = replicate_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.asarray(SCHEMA_VERSION),
                group_ids=ordered_groups,
                seed=np.asarray(seed, dtype=np.uint64),
                fixation_weighted=arrays["fixation_weighted"],
                equal_image=arrays["equal_image"],
                gold=arrays["gold"],
                fraction_explainable=arrays["fraction_explainable"],
            )
        os.replace(temporary, replicate_path)
        bootstrap_files.append(
            {
                "scheme_id": scheme_id,
                "path": str(replicate_path.relative_to(output_root)).replace("\\", "/"),
                "sha256": sha256_file(replicate_path),
                "bytes": replicate_path.stat().st_size,
                "groups": len(ordered_groups),
                "images_or_task_units": values.shape[0],
                "replicates": replicates,
                "seed": seed,
                "equal_target_primary": equal_target,
                "stratified": stratified,
            }
        )
        print(
            f"BOOTSTRAP scheme={scheme_id} units={values.shape[0]} groups={len(ordered_groups)} "
            f"replicates={replicates}",
            flush=True,
        )

    old_low = pd.to_numeric(historical["bootstrap_ci_low"], errors="coerce")
    old_high = pd.to_numeric(historical["bootstrap_ci_high"], errors="coerce")
    comparison["historical_bootstrap_ci_low"] = old_low
    comparison["historical_bootstrap_ci_high"] = old_high
    comparison["historical_ci_contains_primary"] = (
        (old_low <= pd.to_numeric(recomputed["information_gain_bits_per_fixation"], errors="coerce"))
        & (old_high >= pd.to_numeric(recomputed["information_gain_bits_per_fixation"], errors="coerce"))
    )
    comparison["v2_fixation_weighted_ci_low"] = recomputed["fixation_weighted_bootstrap_ci_low"]
    comparison["v2_fixation_weighted_ci_high"] = recomputed["fixation_weighted_bootstrap_ci_high"]
    comparison["v2_ci_contains_primary"] = (
        (recomputed["fixation_weighted_bootstrap_ci_low"] <= recomputed["information_gain_bits_per_fixation"])
        & (recomputed["fixation_weighted_bootstrap_ci_high"] >= recomputed["information_gain_bits_per_fixation"])
    )

    drop_historical = ["bootstrap_ci_low", "bootstrap_ci_high", "bootstrap_replicates"]
    recomputed = recomputed.drop(columns=[column for column in drop_historical if column in recomputed.columns])
    recomputed.insert(0, "analysis_schema_version", SCHEMA_VERSION)
    recomputed.insert(1, "analysis_run_kind", run_kind)
    aggregate_output = output_root / "behavioral_aggregate_v2.csv"
    comparison_output = output_root / "historical_point_comparison.csv"
    atomic_csv(recomputed, aggregate_output)
    atomic_csv(comparison, comparison_output)

    primary_mask = recomputed["requested_rank"].astype(str) == primary_rank
    v2_containment_failures = int((~comparison.loc[primary_mask, "v2_ci_contains_primary"]).sum())
    historical_containment_failures = int((~comparison.loc[primary_mask, "historical_ci_contains_primary"]).sum())
    if v2_containment_failures:
        raise ValueError(f"Corrected primary intervals exclude their own point in {v2_containment_failures} rows")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_kind": run_kind,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "source_per_image_path": str(source_path),
        "source_per_image_sha256": sha256_file(source_path),
        "source_per_image_rows": source_rows,
        "historical_aggregate_sha256": sha256_file(historical_path),
        "recomputed_aggregate_rows": len(recomputed),
        "primary_rank": primary_rank,
        "primary_rank_aggregate_rows": int(primary_mask.sum()),
        "primary_rank_image_rows": primary_rows,
        "bootstrap_replicates": replicates,
        "point_comparison_tolerance": tolerance,
        "point_comparison_failures": comparison_failures,
        "point_comparison_max_absolute_errors": max_errors,
        "historical_primary_interval_containment_failures": historical_containment_failures,
        "corrected_primary_interval_containment_failures": v2_containment_failures,
        "primary_fraction_explainable_defined_rows": int(
            (
                primary_mask
                & (recomputed["fraction_explainable_interval_status"] == "complete")
            ).sum()
        ),
        "primary_fraction_explainable_undefined_rows": int(
            (
                primary_mask
                & (
                    recomputed["fraction_explainable_interval_status"]
                    == "undefined_nonpositive_or_missing_aggregate_gold"
                )
            ).sum()
        ),
        "outputs": {
            "aggregate": {"path": aggregate_output.name, "sha256": sha256_file(aggregate_output)},
            "comparison": {"path": comparison_output.name, "sha256": sha256_file(comparison_output)},
            "primary_image_scores": {
                "path": primary_image_path.name,
                "sha256": sha256_file(primary_image_path),
                "rows": primary_rows,
            },
            "bootstrap_replicates": bootstrap_files,
        },
    }
    manifest_path = output_root / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    print(f"PAPER1_BEHAVIORAL_V2_REDUCTION_{'PASS' if run_kind == 'frozen' else 'DIAGNOSTIC_PASS'}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
