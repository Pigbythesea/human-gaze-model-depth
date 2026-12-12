"""Join corrected behavioral v1 scores to the digest-locked completed neural run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STREAMS = (
    "early_retinotopic",
    "dorsal_lateral_parietal",
    "ventral_semantic",
    "category_selective",
)
NEURAL_STREAM_ALIASES = {
    "dorsal_parietal_spatial_selection": "dorsal_lateral_parietal",
    "floc_category": "category_selective",
    "ventral_category": "ventral_semantic",
}
STREAM_COMPOSITE_ROIS = {
    "early_retinotopic": ("V1", "V2", "V3", "hV4", "early"),
    "dorsal_lateral_parietal": ("lateral", "midlateral", "midparietal", "parietal"),
    "ventral_semantic": ("midventral", "ventral"),
    "category_selective": ("face", "place", "body", "word"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper1_behavioral_linear_fixation_v1.yaml")
    parser.add_argument(
        "--behavior",
        default="outputs/paper1_publication_v1/behavioral_linear_fixation/aggregate.csv",
    )
    parser.add_argument("--neural")
    parser.add_argument(
        "--matched-task",
        default="outputs/paper1_publication_v1/behavioral_linear_fixation/matched_task_effects.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/paper1_publication_v1/cross_axis",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--permutation-replicates", type=int, default=10000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    behavior_path = resolve(args.behavior)
    neural_path = resolve(args.neural) if args.neural else find_neural_scores(config)
    behavior = read_csv(behavior_path)
    neural = read_csv(neural_path)
    matched_task_path = resolve(args.matched_task)
    matched_task = read_csv(matched_task_path)
    joined = build_representation_axis(behavior, neural)
    if len(joined) != 60 * len(STREAMS):
        raise ValueError(
            f"Expected 240 exact representation/stream joins, found {len(joined)}"
        )
    model_axis = build_model_axis(joined)
    if len(model_axis) != 15 * len(STREAMS):
        raise ValueError(f"Expected 60 model/stream rows, found {len(model_axis)}")
    correlations = compute_correlations(
        joined,
        model_axis,
        bootstrap_replicates=int(args.bootstrap_replicates),
        permutation_replicates=int(args.permutation_replicates),
        seed=int(config["seed"]),
    )
    task_axis = build_task_axis(matched_task, neural)
    if len(task_axis) != 60 * 2 * len(STREAMS):
        raise ValueError(f"Expected 480 representation/status/stream task rows, found {len(task_axis)}")
    output = resolve(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "representation_stream_axis.csv", joined)
    write_csv(output / "model_stream_axis.csv", model_axis)
    write_csv(output / "stream_correlations.csv", correlations)
    write_csv(output / "task_modulation_axis.csv", task_axis)
    provenance = {
        "schema_version": "hma.paper1.behavioral_v1.cross_axis.v1",
        "behavior_source": relative_or_absolute(behavior_path),
        "behavior_sha256": sha256(behavior_path),
        "neural_source": relative_or_absolute(neural_path),
        "neural_sha256": sha256(neural_path),
        "matched_task_source": relative_or_absolute(matched_task_path),
        "matched_task_sha256": sha256(matched_task_path),
        "primary_join_key": "representation_id + preprocessing_profile",
        "primary_behavior": {
            "dataset": "coco",
            "condition": "coco_freeview__full",
            "rank": 128,
            "profile": "canonical_letterbox_14x14",
        },
        "neural_metric": "mean_raw_pearson_r",
        "streams": list(STREAMS),
        "neural_stream_aliases": NEURAL_STREAM_ALIASES,
        "neural_stream_composite_rois": STREAM_COMPOSITE_ROIS,
        "model_level_units": 15,
        "representation_level_units": 60,
        "layer_centering": "within model before cross-representation correlation",
        "task_extensions": ["target_present", "target_absent"],
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("PAPER1_BEHAVIORAL_V1_CROSS_AXIS_PASS")
    print(f"BEHAVIOR_SHA256={provenance['behavior_sha256']}")
    print(f"NEURAL_SHA256={provenance['neural_sha256']}")
    print(output.relative_to(PROJECT_ROOT))
    return 0


def build_representation_axis(
    behavior_rows: Sequence[dict[str, str]],
    neural_rows: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    behavior = [
        row
        for row in behavior_rows
        if row["dataset"] == "coco"
        and row["condition"] == "coco_freeview__full"
        and row["requested_rank"] == "128"
        and row["preprocessing_profile"] == "canonical_letterbox_14x14"
        and row.get("control_role") == "confirmatory"
    ]
    if len(behavior) != 60:
        raise ValueError(f"Expected 60 primary behavioral representations, found {len(behavior)}")
    behavior_by_rep = unique_by(behavior, "representation_id")
    neural_groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in neural_rows:
        stream = canonical_neural_stream(row)
        if (
            row.get("stratum") == "confirmatory"
            and row.get("preprocessing_profile") == "canonical_letterbox_14x14"
            and stream in STREAMS
        ):
            neural_groups[(row["representation_id"], stream)].append(row)
    output = []
    for representation_id, behavior_row in sorted(behavior_by_rep.items()):
        for stream in STREAMS:
            neural = neural_groups.get((representation_id, stream), [])
            if not neural:
                raise ValueError(
                    f"Missing neural rows for representation={representation_id} stream={stream}"
                )
            neural_score = float(
                np.mean([float(row["mean_raw_pearson_r"]) for row in neural])
            )
            noise_normalized = float(
                np.mean([float(row["mean_noise_normalized_score"]) for row in neural])
            )
            reference = neural[0]
            output.append(
                {
                    "representation_id": representation_id,
                    "model_id": behavior_row["model_id"],
                    "family": reference["family"],
                    "anchor": reference["anchor"],
                    "layer": behavior_row["layer"],
                    "stream": stream,
                    "behavior_information_gain": float(
                        behavior_row["information_gain_bits_per_fixation"]
                    ),
                    "behavior_fraction_explainable_ig": float(
                        behavior_row["fraction_explainable_information_gain"]
                    ),
                    "behavior_ci_low": float(behavior_row["bootstrap_ci_low"]),
                    "behavior_ci_high": float(behavior_row["bootstrap_ci_high"]),
                    "neural_raw_pearson_r": neural_score,
                    "neural_noise_normalized_score": noise_normalized,
                    "neural_subject_roi_rows": len(neural),
                    "neural_component_streams": "|".join(
                        sorted({row["stream"] for row in neural})
                    ),
                    "neural_rois": "|".join(sorted({row["roi"] for row in neural})),
                    "exact_representation_join": "yes",
                }
            )
    centered: dict[str, dict[str, float]] = defaultdict(dict)
    for model_id in sorted({row["model_id"] for row in output}):
        model_rows = [row for row in output if row["model_id"] == model_id]
        behavior_mean = float(
            np.mean(
                list(
                    {
                        row["representation_id"]: row["behavior_information_gain"]
                        for row in model_rows
                    }.values()
                )
            )
        )
        for stream in STREAMS:
            neural_mean = float(
                np.mean(
                    [
                        row["neural_raw_pearson_r"]
                        for row in model_rows
                        if row["stream"] == stream
                    ]
                )
            )
            centered[model_id][f"neural::{stream}"] = neural_mean
        centered[model_id]["behavior"] = behavior_mean
    for row in output:
        row["behavior_within_model_centered"] = (
            row["behavior_information_gain"] - centered[row["model_id"]]["behavior"]
        )
        row["neural_within_model_centered"] = (
            row["neural_raw_pearson_r"]
            - centered[row["model_id"]][f"neural::{row['stream']}"]
        )
    return output


def build_model_axis(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for model_id in sorted({row["model_id"] for row in rows}):
        model_rows = [row for row in rows if row["model_id"] == model_id]
        behavior_by_rep = {
            row["representation_id"]: float(row["behavior_information_gain"])
            for row in model_rows
        }
        for stream in STREAMS:
            stream_rows = [row for row in model_rows if row["stream"] == stream]
            output.append(
                {
                    "model_id": model_id,
                    "family": stream_rows[0]["family"],
                    "stream": stream,
                    "behavior_information_gain": float(
                        np.mean(list(behavior_by_rep.values()))
                    ),
                    "neural_raw_pearson_r": float(
                        np.mean([row["neural_raw_pearson_r"] for row in stream_rows])
                    ),
                    "representations": len(stream_rows),
                }
            )
    return output


def compute_correlations(
    representation_rows: Sequence[dict[str, Any]],
    model_rows: Sequence[dict[str, Any]],
    *,
    bootstrap_replicates: int,
    permutation_replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    output = []
    for stream in STREAMS:
        model_stream = [row for row in model_rows if row["stream"] == stream]
        model_x = np.asarray(
            [row["behavior_information_gain"] for row in model_stream], dtype=np.float64
        )
        model_y = np.asarray(
            [row["neural_raw_pearson_r"] for row in model_stream], dtype=np.float64
        )
        families = [row["family"] for row in model_stream]
        model_bootstrap = clustered_bootstrap_correlation(
            model_x,
            model_y,
            families,
            replicates=bootstrap_replicates,
            rng=rng,
        )
        model_null = permutation_null(
            model_x,
            model_y,
            replicates=permutation_replicates,
            rng=rng,
        )
        output.append(
            correlation_row(
                stream,
                level="model",
                x=model_x,
                y=model_y,
                bootstrap=model_bootstrap,
                null=model_null,
            )
        )
        representation_stream = [
            row for row in representation_rows if row["stream"] == stream
        ]
        rep_x = np.asarray(
            [row["behavior_within_model_centered"] for row in representation_stream],
            dtype=np.float64,
        )
        rep_y = np.asarray(
            [row["neural_within_model_centered"] for row in representation_stream],
            dtype=np.float64,
        )
        model_labels = [row["model_id"] for row in representation_stream]
        rep_bootstrap = clustered_bootstrap_correlation(
            rep_x,
            rep_y,
            model_labels,
            replicates=bootstrap_replicates,
            rng=rng,
        )
        rep_null = within_cluster_permutation_null(
            rep_x,
            rep_y,
            model_labels,
            replicates=permutation_replicates,
            rng=rng,
        )
        output.append(
            correlation_row(
                stream,
                level="within_model_layer_centered",
                x=rep_x,
                y=rep_y,
                bootstrap=rep_bootstrap,
                null=rep_null,
            )
        )
    return output


def build_task_axis(
    matched_rows: Sequence[dict[str, str]],
    neural_rows: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    matched = [
        row
        for row in matched_rows
        if row["requested_rank"] == "128"
        and row["preprocessing_profile"] == "canonical_letterbox_14x14"
        and row.get("control_role") == "confirmatory"
    ]
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in matched:
        grouped[(row["representation_id"], row["target_status"])].append(row)
    neural_index: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in neural_rows:
        stream = canonical_neural_stream(row)
        if (
            row.get("stratum") == "confirmatory"
            and row.get("preprocessing_profile") == "canonical_letterbox_14x14"
            and stream in STREAMS
        ):
            neural_index[(row["representation_id"], stream)].append(
                float(row["mean_raw_pearson_r"])
            )
    output = []
    representation_ids = sorted({row["representation_id"] for row in matched})
    for representation_id in representation_ids:
        for status in ("target_present", "target_absent"):
            members = grouped.get((representation_id, status), [])
            if not members:
                raise ValueError(f"Missing search result {representation_id} {status}")
            target_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in members:
                target_groups[row["target_category"]].append(row)
            search_score = float(
                np.mean(
                    [
                        np.average(
                            [
                                float(row["search_information_gain"])
                                for row in target_rows
                            ],
                            weights=[
                                float(row["search_fixations"])
                                for row in target_rows
                            ],
                        )
                        for target_rows in target_groups.values()
                    ]
                )
            )
            freeview_score = float(
                np.mean(
                    [
                        np.mean(
                            [
                                float(row["freeview_information_gain"])
                                for row in target_rows
                            ]
                        )
                        for target_rows in target_groups.values()
                    ]
                )
            )
            delta_score = float(
                np.mean(
                    [
                        np.mean(
                            [
                                float(row["matched_task_delta_information_gain"])
                                for row in target_rows
                            ]
                        )
                        for target_rows in target_groups.values()
                    ]
                )
            )
            example = members[0]
            for stream in STREAMS:
                neural = neural_index.get((representation_id, stream), [])
                if not neural:
                    raise ValueError(
                        "Missing neural rows for task-axis "
                        f"representation={representation_id} stream={stream}"
                    )
                output.append(
                    {
                        "representation_id": representation_id,
                        "model_id": example["model_id"],
                        "stream": stream,
                        "search_status": status,
                        "freeview_information_gain": freeview_score,
                        "search_information_gain": search_score,
                        "task_modulation_information_gain": delta_score,
                        "matched_search_trials": len(members),
                        "matched_target_categories": len(target_groups),
                        "neural_raw_pearson_r": float(np.mean(neural)),
                    }
                )
    return output


def canonical_neural_stream(row: dict[str, str]) -> str:
    """Map completed-run component labels onto the four frozen composites."""
    stream = row.get("stream", "")
    if stream in STREAMS:
        return stream
    if stream in NEURAL_STREAM_ALIASES:
        return NEURAL_STREAM_ALIASES[stream]
    roi = row.get("roi", "").lower()
    for composite, rois in STREAM_COMPOSITE_ROIS.items():
        if roi in {value.lower() for value in rois}:
            return composite
    return ""


def clustered_bootstrap_correlation(
    x: np.ndarray,
    y: np.ndarray,
    clusters: Sequence[str],
    *,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, cluster in enumerate(clusters):
        groups[str(cluster)].append(index)
    keys = sorted(groups)
    values = []
    for _ in range(int(replicates)):
        sampled_keys = rng.choice(keys, size=len(keys), replace=True)
        indices = [
            index
            for key in sampled_keys
            for index in groups[str(key)]
        ]
        if len(indices) >= 3 and np.std(x[indices]) > 0 and np.std(y[indices]) > 0:
            values.append(float(pearsonr(x[indices], y[indices]).statistic))
    return np.asarray(values, dtype=np.float64)


def permutation_null(
    x: np.ndarray,
    y: np.ndarray,
    *,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    return np.asarray(
        [float(pearsonr(rng.permutation(x), y).statistic) for _ in range(int(replicates))],
        dtype=np.float64,
    )


def within_cluster_permutation_null(
    x: np.ndarray,
    y: np.ndarray,
    clusters: Sequence[str],
    *,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, cluster in enumerate(clusters):
        groups[str(cluster)].append(index)
    values = []
    for _ in range(int(replicates)):
        shuffled = x.copy()
        for indices in groups.values():
            shuffled[indices] = rng.permutation(shuffled[indices])
        values.append(float(pearsonr(shuffled, y).statistic))
    return np.asarray(values, dtype=np.float64)


def correlation_row(
    stream: str,
    *,
    level: str,
    x: np.ndarray,
    y: np.ndarray,
    bootstrap: np.ndarray,
    null: np.ndarray,
) -> dict[str, Any]:
    pearson = float(pearsonr(x, y).statistic)
    spearman = float(spearmanr(x, y).statistic)
    return {
        "stream": stream,
        "analysis_level": level,
        "units": len(x),
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
        "bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
        "permutation_two_sided_p": float(
            (1 + np.sum(np.abs(null) >= abs(pearson))) / (len(null) + 1)
        ),
        "bootstrap_replicates": len(bootstrap),
        "permutation_replicates": len(null),
    }


def find_neural_scores(config: dict[str, Any]) -> Path:
    candidates = [
        resolve(config["cross_axis"]["neural_root"])
        / "outputs"
        / "paper1_publication_v0"
        / "neural_encoding"
        / "encoding_scores.csv",
        resolve("outputs/paper1_publication_v0/neural_encoding/encoding_scores.csv"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "The completed neural encoding_scores.csv was not found at either the "
        "imported local snapshot or the cluster publication root"
    )


def unique_by(rows: Sequence[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    output = {}
    for row in rows:
        value = row[key]
        if value in output:
            raise ValueError(f"Duplicate {key}: {value}")
        output[value] = row
    return output


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def relative_or_absolute(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
