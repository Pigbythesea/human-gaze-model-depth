"""Execute one generated Paper 1 behavioral v1 export or analysis cell."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUBLICATION_ROOT = (PROJECT_ROOT / "outputs" / "paper1_publication_v1").resolve()
EXTERNAL_ENV_ROOT = (PROJECT_ROOT / "external" / "environments").resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        choices=["export", "analysis", "nonlinear_control", "cleanup", "materialize"],
        required=True,
    )
    parser.add_argument("--table")
    parser.add_argument("--index", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    try:
        if args.kind == "materialize":
            run(
                [
                    sys.executable,
                    "scripts/run_paper1_behavioral_linear_fixation_v1.py",
                    "--config",
                    "configs/paper1_behavioral_linear_fixation_v1.yaml",
                    "--from-cells",
                    "--cell-root",
                    "outputs/paper1_publication_v1/behavioral_linear_fixation/cells",
                ]
            )
            return 0
        if args.table is None or args.index is None:
            raise ValueError("--table and --index are required for indexed jobs")
        row = read_row(args.table, int(args.index))
        validate_row(row)
        print(
            "[progress] behavioral_v1_cell start "
            f"kind={args.kind} index={args.index} dataset={row.get('dataset','')} "
            f"model={row.get('model_id','')} layer={row.get('layer','')}",
            flush=True,
        )
        if args.kind == "export":
            run_export(row)
        elif args.kind == "nonlinear_control":
            command = [
                sys.executable,
                "scripts/evaluate_paper1_behavioral_v1_deepgaze_control.py",
                "--artifact",
                row["artifact_dir"],
                "--dataset",
                row["dataset"],
                "--output-dir",
                row["output_dir"],
            ]
            if row.get("fold"):
                command.extend(["--fold", row["fold"]])
            run(command)
        elif args.kind == "cleanup":
            cleanup_export(row)
        else:
            run(
                [
                    sys.executable,
                    "scripts/run_paper1_behavioral_linear_fixation_v1.py",
                    "--config",
                    "configs/paper1_behavioral_linear_fixation_v1.yaml",
                    "--cell-table",
                    args.table,
                    "--cell-index",
                    str(args.index),
                ]
            )
        print(
            "[progress] behavioral_v1_cell done "
            f"kind={args.kind} index={args.index} "
            f"elapsed_seconds={time.perf_counter()-started:.3f}",
            flush=True,
        )
        return 0
    except Exception as exc:
        failure = PUBLICATION_ROOT / "logs" / f"{args.kind}_{args.index}.log"
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(
            "\n".join(
                [
                    f"kind={args.kind}",
                    f"index={args.index}",
                    f"error_type={type(exc).__name__}",
                    f"error={exc}",
                    traceback.format_exc(),
                ]
            ),
            encoding="utf-8",
        )
        print(f"behavioral_v1_cell_failed={failure}", file=sys.stderr)
        return 1


def run_export(row: dict[str, str]) -> None:
    if row["model_id"] == "paper1_fixed_gabor":
        command = [
            sys.executable,
            "scripts/export_paper1_fixed_spatial_baseline.py",
            "--manifest",
            row["manifest"],
            "--image-root",
            row["image_root"],
            "--output",
            row["artifact_dir"],
            "--batch-size",
            row.get("batch_size", "32") or "32",
            "--seed",
            row.get("seed", "123") or "123",
        ]
    else:
        arguments = [
            "scripts/run_external_model.py",
            "--model",
            row["runtime_model_id"],
            "--publication-model-id",
            row["model_id"],
            "--manifest",
            row["manifest"],
            "--image-root",
            row["image_root"],
            "--batch-size",
            row.get("batch_size", "16") or "16",
            "--device",
            "cuda",
            "--seed",
            row.get("seed", "123") or "123",
            "--preprocessing-profile",
            row["preprocessing_profile"],
            "--artifact-scope",
            "full",
            "--artifact-key",
            "image_id",
            "--feature-layers",
            row["layers"],
            "--skip-efficiency-profile",
            "--output",
            row["artifact_dir"],
        ]
        command = external_model_command(row["runtime_model_id"], arguments)
    run(command)


def cleanup_export(row: dict[str, str]) -> None:
    artifact = resolve(row["artifact_dir"])
    if not (artifact / "manifest.json").is_file():
        raise FileNotFoundError(f"Feature artifact is missing before cleanup: {artifact}")
    consumers = [value for value in row.get("consumer_output_dirs", "").split("|") if value]
    nonlinear = [value for value in row.get("nonlinear_output_dirs", "").split("|") if value]
    if not consumers:
        raise ValueError("Cleanup row has no declared linear consumers")
    for value in consumers:
        output = resolve(value)
        for filename in (
            "aggregate.csv",
            "per_image.csv",
            "selection.csv",
            "readout_parameters.npz",
            "metadata.json",
        ):
            path = output / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Cannot clean artifact before validated consumer: {path}")
    for value in nonlinear:
        output = resolve(value)
        for filename in ("aggregate.csv", "per_image.csv", "metadata.json"):
            path = output / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(
                    f"Cannot clean artifact before nonlinear control: {path}"
                )
    bytes_removed = sum(
        path.stat().st_size for path in artifact.rglob("*") if path.is_file()
    )
    shutil.rmtree(artifact)
    receipt = (
        PUBLICATION_ROOT
        / "behavioral_linear_fixation"
        / "cleanup_receipts"
        / row["dataset"]
        / row["model_id"]
        / f"{row['preprocessing_profile']}.json"
    )
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "hma.paper1.behavioral_v1.cleanup.v1",
                "artifact_dir": row["artifact_dir"],
                "validated_linear_consumers": len(consumers),
                "validated_nonlinear_consumers": len(nonlinear),
                "bytes_removed": bytes_removed,
                "recoverability": "regenerate_from_locked_model_and_image_manifest",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"PAPER1_BEHAVIORAL_V1_CLEANUP_PASS={receipt.relative_to(PROJECT_ROOT)}")


def external_model_command(runtime_model_id: str, arguments: list[str]) -> list[str]:
    if runtime_model_id != Path(runtime_model_id).name:
        raise ValueError(f"Invalid runtime model ID: {runtime_model_id}")
    mode = os.environ.get("HMA_EXTERNAL_ENV_MODE", "prefix").strip().lower()
    prefix_models = {
        item
        for item in re.split(
            r"[,|:\s]+", os.environ.get("HMA_EXTERNAL_PREFIX_MODELS", "")
        )
        if item
    }
    if mode in {"active", "current", "sys_executable"} and runtime_model_id not in prefix_models:
        return [sys.executable, *arguments]
    env_root = Path(
        os.environ.get("HMA_EXTERNAL_ENV_ROOT", str(EXTERNAL_ENV_ROOT))
    ).expanduser().resolve()
    env_dir = (env_root / runtime_model_id).resolve()
    try:
        env_dir.relative_to(env_root)
    except ValueError as exc:
        raise ValueError(f"External environment escaped root: {env_dir}") from exc
    if not (env_dir / "conda-meta" / "history").is_file():
        raise FileNotFoundError(f"External model environment is not ready: {env_dir}")
    return [
        os.environ.get("CONDA_EXE", "conda"),
        "run",
        "--no-capture-output",
        "-p",
        str(env_dir),
        "python",
        *arguments,
    ]


def run(command: list[str]) -> None:
    print("command=" + " ".join(shlex.quote(part) for part in command), flush=True)
    environment = dict(os.environ)
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, env=environment)


def read_row(path: str, index: int) -> dict[str, str]:
    source = resolve(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if index < 0 or index >= len(rows):
        raise IndexError(f"Cell index {index} outside 0..{len(rows)-1}")
    return rows[index]


def validate_row(row: dict[str, str]) -> None:
    for key in ("artifact_dir", "output_dir"):
        if not row.get(key):
            continue
        path = resolve(row[key])
        try:
            path.relative_to(PUBLICATION_ROOT)
        except ValueError as exc:
            raise ValueError(f"v1 cell {key} is outside publication root: {path}") from exc


def resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


if __name__ == "__main__":
    sys.exit(main())
