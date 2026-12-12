"""Generate the frozen full-data Paper 1 behavioral v1 cluster campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hma.representations import (  # noqa: E402
    flattened_representation_rows,
    load_representation_contract,
)

def build_rows(
    config: dict[str, Any],
    *,
    confirmatory_by_profile: dict[str, Sequence[dict[str, Any]]],
    positive_controls: Sequence[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    dataset_cells = [
        ("coco", ""),
        ("salicon", ""),
        *[("cat2000", str(fold)) for fold in range(5)],
    ]
    export_specs: dict[tuple[str, str, str], dict[str, Any]] = {}
    analyses: list[dict[str, Any]] = []
    for profile, representations in confirmatory_by_profile.items():
        if len(representations) != 60:
            raise ValueError(
                f"Expected 60 confirmatory rows for {profile}, found {len(representations)}"
            )
        for representation in representations:
            for dataset, fold in dataset_cells:
                add_analysis(
                    config,
                    analyses,
                    export_specs,
                    representation=representation,
                    dataset=dataset,
                    fold=fold,
                    profile=profile,
                    control_role="confirmatory",
                )
    for representation in positive_controls:
        for dataset, fold in [
            ("coco", ""),
            *[("cat2000", str(fold)) for fold in range(5)],
        ]:
            add_analysis(
                config,
                analyses,
                export_specs,
                representation=representation,
                dataset=dataset,
                fold=fold,
                profile="canonical_letterbox_14x14",
                control_role="linear_positive_control",
            )
    negative_anchor = next(
        row
        for row in confirmatory_by_profile["canonical_letterbox_14x14"]
        if row["model_id"] == "resnet50" and row["feature_key"] == "layer4"
    )
    for transform in ("image_label_shuffle", "spatial_shuffle"):
        for dataset, fold in [
            ("coco", ""),
            *[("cat2000", str(fold)) for fold in range(5)],
        ]:
            add_analysis(
                config,
                analyses,
                export_specs,
                representation=negative_anchor,
                dataset=dataset,
                fold=fold,
                profile="canonical_letterbox_14x14",
                control_role="negative_control",
                control_transform=transform,
            )
    fixed = {
        "model_id": "paper1_fixed_gabor",
        "runtime_model_id": "paper1_fixed_gabor",
        "representation_id": "p1.fixed_gabor.canonical.spatial",
        "feature_key": "fixed_gabor.spatial",
        "source_digest": sha256(resolve("scripts/export_paper1_fixed_spatial_baseline.py")),
        "checkpoint_digest": "analytic_fixed_filters_no_checkpoint",
    }
    for dataset, fold in dataset_cells:
        add_analysis(
            config,
            analyses,
            export_specs,
            representation=fixed,
            dataset=dataset,
            fold=fold,
            profile="canonical_letterbox_14x14",
            control_role="low_level_fixed_control",
        )
    exports = []
    for key in sorted(export_specs):
        spec = export_specs[key]
        spec["layers"] = "|".join(sorted(spec.pop("_layers")))
        exports.append(spec)
    for index, row in enumerate(exports):
        row["export_index"] = index
    export_lookup = {
        (row["dataset"], row["model_id"], row["preprocessing_profile"]): row["export_index"]
        for row in exports
    }
    for index, row in enumerate(analyses):
        row["analysis_index"] = index
        row["export_index"] = export_lookup[
            (row["dataset"], row["model_id"], row["preprocessing_profile"])
        ]
    nonlinear_controls = []
    deepgaze_artifacts = {
        (row["dataset"], row["model_id"], row["preprocessing_profile"]): row
        for row in exports
    }
    for dataset, fold in [
        ("coco", ""),
        *[("cat2000", str(fold)) for fold in range(5)],
    ]:
        export = deepgaze_artifacts[
            (dataset, "deepgaze_iie", "canonical_letterbox_14x14")
        ]
        nonlinear_controls.append(
            {
                "dataset": dataset,
                "fold": fold,
                "model_id": "deepgaze_iie",
                "runtime_model_id": "deepgaze_iie",
                "preprocessing_profile": "canonical_letterbox_14x14",
                "artifact_dir": export["artifact_dir"],
                "output_dir": (
                    Path(config["publication_root"])
                    / "behavioral_linear_fixation"
                    / "nonlinear_controls"
                    / dataset
                    / (f"fold_{fold}" if fold else "shared")
                ).as_posix(),
                "control_role": "nonlinear_final_control",
                "export_index": export["export_index"],
            }
        )
    for index, row in enumerate(nonlinear_controls):
        row["control_index"] = index
    consumers_by_export: dict[int, list[str]] = defaultdict(list)
    nonlinear_by_export: dict[int, list[str]] = defaultdict(list)
    for row in analyses:
        consumers_by_export[int(row["export_index"])].append(row["output_dir"])
    for row in nonlinear_controls:
        nonlinear_by_export[int(row["export_index"])].append(row["output_dir"])
    for row in exports:
        export_index = int(row["export_index"])
        row["consumer_output_dirs"] = "|".join(
            sorted(consumers_by_export[export_index])
        )
        row["nonlinear_output_dirs"] = "|".join(
            sorted(nonlinear_by_export[export_index])
        )
    return exports, analyses, nonlinear_controls

def add_analysis(
    config: dict[str, Any],
    analyses: list[dict[str, Any]],
    export_specs: dict[tuple[str, str, str], dict[str, Any]],
    *,
    representation: dict[str, Any],
    dataset: str,
    fold: str,
    profile: str,
    control_role: str,
    control_transform: str = "",
) -> None:
    model_id = str(representation["model_id"])
    runtime_id = str(representation["runtime_model_id"])
    layer = str(representation["feature_key"])
    dataset_config = config["datasets"][dataset]
    key = (dataset, model_id, profile)
    artifact_dir = (
        Path(config["publication_root"])
        / "behavioral_linear_fixation"
        / "external"
        / dataset
        / model_id
        / profile
    ).as_posix()
    export = export_specs.setdefault(
        key,
        {
            "dataset": dataset,
            "model_id": model_id,
            "runtime_model_id": runtime_id,
            "preprocessing_profile": profile,
            "manifest": dataset_config["export_manifest"],
            "image_root": dataset_config["image_root"],
            "artifact_dir": artifact_dir,
            "output_dir": artifact_dir,
            "batch_size": export_batch_size(model_id),
            "seed": config["seed"],
            "control_role": control_role,
            "_layers": set(),
        },
    )
    export["_layers"].add(layer)
    output = (
        Path(config["publication_root"])
        / "behavioral_linear_fixation"
        / "cells"
        / dataset
        / model_id
        / profile
        / (f"fold_{fold}" if fold else "shared")
        / safe_name(layer + (f"__{control_transform}" if control_transform else ""))
    ).as_posix()
    analyses.append(
        {
            "dataset": dataset,
            "fold": fold,
            "model_id": model_id,
            "runtime_model_id": runtime_id,
            "preprocessing_profile": profile,
            "representation_id": representation["representation_id"],
            "layer": layer,
            "source_digest": representation.get("source_digest", ""),
            "checkpoint_digest": representation.get("checkpoint_digest", ""),
            "artifact_dir": artifact_dir,
            "output_dir": output,
            "control_role": control_role,
            "control_transform": control_transform,
        }
    )

def export_batch_size(model_id: str) -> int:
    if model_id in {"deepgaze_iie", "deepgaze_iii"}:
        return 4
    if model_id in {"mambavision_t", "hiera_tiny", "swinv2_tiny_window8_256"}:
        return 8
    return 16

def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()

def relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()

def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in value)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
