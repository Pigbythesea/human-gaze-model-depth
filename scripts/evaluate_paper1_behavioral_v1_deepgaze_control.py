"""Evaluate final DeepGaze IIE image logits with the matched v1 training prior."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import zoom


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hma.behavioral.linear_fixation import (  # noqa: E402
    bootstrap_image_interval,
    fit_spatial_prior,
    leave_one_observer_out_gold_ig,
    load_observations_csv,
    normalized_exp,
    per_image_metrics,
    prepare_fixation_samples,
)
from hma.external.artifacts import load_external_arrays  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper1_behavioral_linear_fixation_v1.yaml")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--dataset", choices=["coco", "cat2000"], required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-verify-hashes", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    dataset_config = config["datasets"][args.dataset]
    if args.dataset == "coco":
        observation_path = resolve(dataset_config["freeview_observations"])
        exclude_center = True
    else:
        if args.fold is None:
            raise ValueError("CAT2000 nonlinear controls require --fold")
        observation_path = resolve(
            dataset_config["observation_pattern"].format(fold=args.fold)
        )
        exclude_center = False
    target_size = tuple(int(value) for value in config["probe"]["target_size"])
    samples = prepare_fixation_samples(
        load_observations_csv(observation_path),
        geometry_spec={
            "mode": "isotropic_mean_colour_letterbox",
            "canvas": [224, 224],
        },
        target_size=target_size,
        horizon="full",
        correct_only=False,
        exclude_initial_center=exclude_center,
    )
    inner_prior = fit_spatial_prior(
        samples,
        fit_roles=("train",),
        validation_role="validation",
        sigma_grid=config["probe"]["prior_sigma_grid"],
        uniform_floor_grid=config["probe"]["prior_uniform_floor_grid"],
    )
    prior = fit_spatial_prior(
        samples,
        fit_roles=("train", "validation"),
        validation_role=None,
        sigma_grid=[inner_prior.sigma],
        uniform_floor_grid=[inner_prior.uniform_floor],
    )
    image_ids, outputs, manifest = load_external_arrays(
        resolve(args.artifact),
        category="outputs",
        keys=["human_gaze_density"],
        verify_hashes=not args.no_verify_hashes,
    )
    predictions = outputs["human_gaze_density"]
    image_index = {image_id: index for index, image_id in enumerate(image_ids)}
    centerbias_template = np.load(resolve("data/precomputed/deepgaze/centerbias_mit1003.npy"))
    centerbias = resize_log_density(centerbias_template, predictions.shape[-2:])
    group_index = {group: index for index, group in enumerate(prior.groups)}
    rows = []
    for sample in samples:
        if sample.outer_role != "test":
            continue
        if sample.image_id not in image_index:
            raise KeyError(f"DeepGaze artifact is missing test image {sample.image_id}")
        probability = np.asarray(predictions[image_index[sample.image_id]], dtype=np.float64)
        probability = np.squeeze(probability)
        probability /= max(float(probability.sum()), 1.0e-12)
        image_residual = np.log(np.clip(probability, 1.0e-12, None)) - centerbias
        target_residual = resize_bilinear(image_residual, target_size)
        prior_map = prior.densities[group_index[sample.group]]
        matched = normalized_exp(np.log(np.clip(prior_map, 1.0e-12, None)) + target_residual)
        row = per_image_metrics(sample, matched, prior_map)
        row["gold_information_gain_bits_per_fixation"] = leave_one_observer_out_gold_ig(
            sample,
            prior_map,
            sigma=prior.sigma,
            uniform_floor=prior.uniform_floor,
        )
        rows.append(row)
    if not rows:
        raise ValueError("No held-out DeepGaze control rows were evaluated")
    fixations = sum(float(row["fixation_count"]) for row in rows)
    ig = sum(
        float(row["information_gain_bits_per_fixation"]) * float(row["fixation_count"])
        for row in rows
    ) / fixations
    gold_rows = [
        row for row in rows if math.isfinite(float(row["gold_information_gain_bits_per_fixation"]))
    ]
    gold = (
        sum(
            float(row["gold_information_gain_bits_per_fixation"])
            * float(row["fixation_count"])
            for row in gold_rows
        )
        / sum(float(row["fixation_count"]) for row in gold_rows)
        if gold_rows
        else math.nan
    )
    aggregate = {
        "schema_version": "hma.paper1.behavioral_v1.nonlinear_control.v1",
        "dataset": args.dataset,
        "fold": "" if args.fold is None else args.fold,
        "model_id": "deepgaze_iie",
        "control_role": "nonlinear_final_control",
        "condition": "coco_freeview__full" if args.dataset == "coco" else "cat2000__full",
        "images": len(rows),
        "fixations": int(fixations),
        "information_gain_bits_per_fixation": ig,
        "equal_image_information_gain_bits": float(
            np.mean([float(row["information_gain_bits_per_fixation"]) for row in rows])
        ),
        "gold_information_gain_bits_per_fixation": gold,
        "fraction_explainable_information_gain": ig / gold if gold > 0 else math.nan,
        "prior_sigma": prior.sigma,
        "prior_uniform_floor": prior.uniform_floor,
        "matched_prior": True,
        "mit_centerbias_removed_before_matched_prior": True,
        **bootstrap_image_interval(
            rows,
            value_key="information_gain_bits_per_fixation",
            replicates=int(config["probe"]["bootstrap_replicates"]),
            seed=int(config["seed"]),
            stratify_key=None,
        ),
    }
    for row in rows:
        row.update(
            {
                "dataset": args.dataset,
                "fold": "" if args.fold is None else args.fold,
                "model_id": "deepgaze_iie",
                "control_role": "nonlinear_final_control",
            }
        )
    output = resolve(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "aggregate.csv", [aggregate])
    write_csv(output / "per_image.csv", rows)
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "hma.paper1.behavioral_v1.nonlinear_control.v1",
                "artifact_provenance": manifest.get("provenance", {}),
                "matched_prior": True,
                "test_not_used_for_bandwidth_selection": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print("PAPER1_BEHAVIORAL_V1_DEEPGAZE_CONTROL_PASS")
    print(output.relative_to(PROJECT_ROOT))
    return 0


def resize_log_density(values: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    resized = zoom(
        np.asarray(values, dtype=np.float64),
        (target_shape[0] / values.shape[0], target_shape[1] / values.shape[1]),
        order=1,
        mode="nearest",
    )
    maximum = float(resized.max())
    return resized - (maximum + math.log(float(np.exp(resized - maximum).sum())))


def resize_bilinear(values: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as functional

    tensor = torch.as_tensor(values[None, None], dtype=torch.float64)
    return functional.interpolate(
        tensor, size=target_shape, mode="bilinear", align_corners=False
    )[0, 0].numpy()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


if __name__ == "__main__":
    sys.exit(main())
