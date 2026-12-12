#!/usr/bin/env python3
"""Run source-native DeepGaze IIE and retain analysis-ready spatial outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.ndimage import zoom


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hma.preprocessing import compute_letterbox_geometry, letterbox_spatial_map
from hma.saliency.precomputed import precomputed_map_key


SCHEMA_VERSION = "hma.paper1.deepgaze_native_v2.inference.v2"


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def logsumexp_2d(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    maximum = float(np.max(array))
    return maximum + float(np.log(np.sum(np.exp(array - maximum))))


def resize_centerbias(centerbias: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    resized = zoom(
        np.asarray(centerbias, dtype=np.float64),
        (target_shape[0] / centerbias.shape[0], target_shape[1] / centerbias.shape[1]),
        order=0,
        mode="nearest",
    )
    return resized - logsumexp_2d(resized)


def resize_bilinear(values: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    source = Image.fromarray(np.asarray(values, dtype=np.float32), mode="F")
    resized = source.resize((target_shape[1], target_shape[0]), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float64)


def normalize_probability(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    array = np.clip(array, 0.0, None)
    total = float(array.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Cannot normalize invalid probability map")
    return array / total


def transform_native_outputs(
    log_density: np.ndarray,
    centerbias: np.ndarray,
    *,
    canvas_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> dict[str, Any]:
    log_density = np.asarray(log_density, dtype=np.float64).squeeze()
    centerbias = np.asarray(centerbias, dtype=np.float64).squeeze()
    if log_density.ndim != 2 or centerbias.shape != log_density.shape:
        raise ValueError("Native log density and center bias must be equally shaped 2D maps")
    source_probability = normalize_probability(np.exp(log_density - float(np.max(log_density))))
    geometry = compute_letterbox_geometry(log_density.shape, canvas_shape)
    direct_canvas = letterbox_spatial_map(source_probability, geometry, normalize=False)
    direct_target = normalize_probability(resize_bilinear(direct_canvas, target_shape))

    residual_source = log_density - centerbias
    residual_canvas = letterbox_spatial_map(residual_source, geometry, normalize=False)
    residual_target = resize_bilinear(residual_canvas, target_shape)
    support_canvas = letterbox_spatial_map(np.ones(log_density.shape, dtype=np.float32), geometry)
    support_target = np.clip(resize_bilinear(support_canvas, target_shape), 0.0, 1.0)
    outside = support_target <= 1e-12
    padding_error = float(np.max(np.abs(residual_target[outside]))) if outside.any() else 0.0
    return {
        "official_native_density_transfer": direct_target.astype(np.float32),
        "native_image_residual": residual_target.astype(np.float32),
        "support_mask": support_target.astype(np.float32),
        "padding_residual_error": padding_error,
        "geometry": geometry,
    }


def scalar_text(arrays: Mapping[str, Any], key: str) -> str:
    if key not in arrays:
        raise RuntimeError(f"Retained DeepGaze map is missing provenance field {key}")
    return str(np.asarray(arrays[key]).item())


def runtime_identity_sha256(runtime: Mapping[str, Any]) -> str:
    """Bind retained maps to the numerical runtime used to create them."""

    payload = json.dumps(dict(runtime), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_resumable_map(
    output_path: Path,
    row: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    behavior_contract_sha256: str,
    image_manifest_sha256: str,
    centerbias_sha256: str,
    checkpoint_lock_sha256: str,
    runner_sha256: str,
    runtime_identity: str,
    runtime_device_name: str,
    source_mode: str,
    source_reference: str,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> dict[str, Any]:
    """Validate an atomically completed retained map and rebuild its manifest row."""

    with np.load(output_path, allow_pickle=False) as arrays:
        expected_text = {
            "schema_version": SCHEMA_VERSION,
            "source_mode": source_mode,
            "config_sha256": config_sha256,
            "behavior_contract_sha256": behavior_contract_sha256,
            "image_manifest_sha256": image_manifest_sha256,
            "centerbias_sha256": centerbias_sha256,
            "checkpoint_lock_sha256": checkpoint_lock_sha256,
            "runner_sha256": runner_sha256,
            "runtime_identity_sha256": runtime_identity,
            "runtime_device_name": runtime_device_name,
            "source_image_sha256": str(row["source_image_sha256"]),
            "map_id": str(row["map_id"]),
            "dataset": str(row["dataset"]),
            "image_id": str(row["image_id"]),
        }
        for key, expected in expected_text.items():
            if scalar_text(arrays, key) != expected:
                raise RuntimeError(f"Retained DeepGaze map provenance mismatch for {key}: {output_path}")
        if int(np.asarray(arrays["source_image_bytes"]).item()) != int(row["source_image_bytes"]):
            raise RuntimeError(f"Retained DeepGaze source byte count mismatch: {output_path}")
        if tuple(int(value) for value in arrays["source_shape_yx"]) != source_shape:
            raise RuntimeError(f"Retained DeepGaze source geometry mismatch: {output_path}")
        direct = np.asarray(arrays["official_native_density_transfer"], dtype=np.float64)
        residual = np.asarray(arrays["native_image_residual"], dtype=np.float64)
        support = np.asarray(arrays["support_mask"], dtype=np.float64)
        if direct.shape != target_shape or residual.shape != target_shape or support.shape != target_shape:
            raise RuntimeError(f"Retained DeepGaze target geometry mismatch: {output_path}")
        if not (np.isfinite(direct).all() and np.isfinite(residual).all() and np.isfinite(support).all()):
            raise RuntimeError(f"Retained DeepGaze map contains non-finite values: {output_path}")
        if float(np.min(direct)) < 0 or float(np.min(support)) < 0 or float(np.max(support)) > 1.0 + 1e-6:
            raise RuntimeError(f"Retained DeepGaze map violates value bounds: {output_path}")
        probability_error = abs(float(direct.sum()) - 1.0)
        outside = support <= 1e-12
        padding_error = float(np.max(np.abs(residual[outside]))) if outside.any() else 0.0
        source_lse = float(np.asarray(arrays["source_log_density_logsumexp"]).item())
        centerbias_lse = float(np.asarray(arrays["centerbias_logsumexp"]).item())
        maximum_probability_error = float(config["fail_closed"]["maximum_probability_sum_error"])
        maximum_padding_error = float(config["fail_closed"]["maximum_padding_residual_error"])
        maximum_source_lse_error = float(
            config["fail_closed"]["maximum_source_log_density_logsumexp_error"]
        )
        maximum_centerbias_lse_error = float(
            config["fail_closed"]["maximum_centerbias_logsumexp_error"]
        )
        if probability_error > maximum_probability_error:
            raise RuntimeError(f"Retained DeepGaze probability normalization failed: {output_path}")
        if padding_error > maximum_padding_error:
            raise RuntimeError(f"Retained DeepGaze residual padding invariant failed: {output_path}")
        if not np.isfinite(source_lse) or abs(source_lse) > maximum_source_lse_error:
            raise RuntimeError(f"Retained DeepGaze source log density is not normalized: {output_path}")
        if not np.isfinite(centerbias_lse) or abs(centerbias_lse) > maximum_centerbias_lse_error:
            raise RuntimeError(f"Retained DeepGaze center bias is not normalized: {output_path}")
        resized_height, resized_width = (int(value) for value in arrays["resized_shape"])
        offset_y, offset_x = (int(value) for value in arrays["offsets_yx"])
    return {
        "schema_version": SCHEMA_VERSION,
        "source_mode": source_mode,
        "dataset": str(row["dataset"]),
        "image_id": str(row["image_id"]),
        "map_id": str(row["map_id"]),
        "image_path": str(row["image_path"]),
        "source_reference": source_reference,
        "runner_sha256": runner_sha256,
        "runtime_identity_sha256": runtime_identity,
        "runtime_device_name": runtime_device_name,
        "source_height": source_shape[0],
        "source_width": source_shape[1],
        "resized_height": resized_height,
        "resized_width": resized_width,
        "offset_y": offset_y,
        "offset_x": offset_x,
        "source_log_density_logsumexp": source_lse,
        "centerbias_logsumexp": centerbias_lse,
        "probability_sum_error": probability_error,
        "padding_residual_error": padding_error,
        "output_path": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "output_sha256": sha256_file(output_path),
    }


def locate_checkpoint_file(torch: Any, filename: str) -> Path:
    candidates: list[Path] = [Path(torch.hub.get_dir()) / "checkpoints" / filename]
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        candidates.append(Path(torch_home) / "hub" / "checkpoints" / filename)
        candidates.append(Path(torch_home) / "checkpoints" / filename)
    candidates.extend(
        [
            PROJECT_ROOT / ".cache" / "torch" / "hub" / "checkpoints" / filename,
            PROJECT_ROOT / ".cache" / "torch_hub" / "checkpoints" / filename,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot locate loaded DeepGaze checkpoint component {filename}")


def verify_runtime(config: Mapping[str, Any], torch: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    package_version = importlib.metadata.version(config["deepgaze_package"])
    if package_version != str(config["deepgaze_package_version"]):
        raise RuntimeError(f"DeepGaze package version {package_version} is not frozen version")
    lock_path = resolve(config["checkpoint_lock"])
    if sha256_file(lock_path) != config["checkpoint_lock_sha256"]:
        raise RuntimeError("DeepGaze checkpoint lock hash mismatch")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    files = []
    for record in lock["files"]:
        if record["name"] == "centerbias_mit1003.npy":
            path = resolve(config["centerbias_path"])
        else:
            path = locate_checkpoint_file(torch, record["name"])
        observed = sha256_file(path)
        if observed != record["sha256"] or path.stat().st_size != int(record["size_bytes"]):
            raise RuntimeError(f"Checkpoint component mismatch: {record['name']}")
        files.append({"name": record["name"], "path": str(path), "bytes": path.stat().st_size, "sha256": observed})
    runtime = {
        "deepgaze_package_version": package_version,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }
    return {"lock_sha256": sha256_file(lock_path), "files": files}, runtime


def build_model(config: Mapping[str, Any], device_request: str) -> tuple[Any, Any, str, dict[str, Any], dict[str, Any]]:
    import torch
    import deepgaze_pytorch

    if device_request == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_request
    model_class = getattr(deepgaze_pytorch, config["model_class"])
    model = model_class(pretrained=True).to(device).eval()
    checkpoint, runtime = verify_runtime(config, torch)
    return torch, model, device, checkpoint, runtime


def legacy_map_path(config: Mapping[str, Any], row: Mapping[str, Any]) -> Path:
    dataset_config = config["datasets"][row["dataset"]]
    root = resolve(dataset_config["legacy_source_map_root"])
    if dataset_config["legacy_map_lookup"] == "image_id":
        return root / f"{row['image_id']}.npy"
    image_path = resolve(row["image_root"]) / Path(row["image_path"])
    return root / f"{precomputed_map_key(image_path.resolve())}.npy"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_deepgaze_native_v2.yaml"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--source-mode", choices=["inference", "legacy_cache"], default="inference")
    parser.add_argument("--datasets", default="cat2000,coco")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--allow-missing-legacy", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only atomically complete maps whose full frozen provenance and invariants validate.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runner_sha256 = sha256_file(Path(__file__).resolve())
    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config_sha256 = sha256_file(config_path)
    behavior_path = resolve(config["behavior_contract"])
    behavior_contract_sha256 = sha256_file(behavior_path)
    if behavior_contract_sha256 != config["behavior_contract_sha256"]:
        raise RuntimeError("DeepGaze contract does not bind the behavioral contract")
    centerbias_path = resolve(config["centerbias_path"])
    centerbias_sha256 = sha256_file(centerbias_path)
    if centerbias_sha256 != config["centerbias_sha256"]:
        raise RuntimeError("DeepGaze center-bias hash mismatch")
    image_manifest_path = resolve(config["image_manifest"])
    image_sidecar_path = image_manifest_path.with_suffix(".manifest.json")
    image_sidecar = json.loads(image_sidecar_path.read_text(encoding="utf-8"))
    if image_sidecar["config_sha256"] != config_sha256:
        raise RuntimeError("DeepGaze image manifest/config hash mismatch")
    if args.source_mode == "inference" and image_sidecar["status"] != "complete":
        raise RuntimeError("Frozen inference requires source-image hashes")
    image_manifest_sha256 = sha256_file(image_manifest_path)
    if image_sidecar["image_manifest_sha256"] != image_manifest_sha256:
        raise RuntimeError("DeepGaze image manifest hash mismatch")
    images = pd.read_csv(image_manifest_path, dtype=str, keep_default_na=False)
    selected_datasets = {value.strip() for value in args.datasets.split(",") if value.strip()}
    if not selected_datasets or not selected_datasets.issubset(config["datasets"]):
        raise ValueError(f"Invalid DeepGaze dataset selection: {sorted(selected_datasets)}")
    images = images[images["dataset"].isin(selected_datasets)].copy()
    if args.max_items is not None:
        images = images.iloc[: args.max_items].copy()

    output_root = resolve(args.output_root or config["inference_output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    map_root = output_root / "maps"
    map_root.mkdir(exist_ok=True)
    centerbias_template = np.load(centerbias_path, allow_pickle=False)
    canvas_shape = tuple(int(value) for value in config["geometry"]["canvas"])
    target_shape = tuple(int(value) for value in config["geometry"]["target_size"])

    torch = model = device = None
    checkpoint: dict[str, Any] = {"role": "legacy_cache_diagnostic"}
    runtime: dict[str, Any] = {"source_mode": args.source_mode}
    checkpoint_lock_sha256 = sha256_file(resolve(config["checkpoint_lock"]))
    if args.source_mode == "inference":
        torch, model, device, checkpoint, runtime = build_model(config, args.device)
    runtime_identity = runtime_identity_sha256(runtime)
    runtime_device_name = str(runtime.get("device_name", "not_applicable"))

    records: list[dict[str, Any]] = []
    missing = 0
    resumed = 0
    start = time.perf_counter()
    for ordinal, (_, row) in enumerate(images.iterrows(), start=1):
        dataset = row["dataset"]
        image_path = resolve(row["image_root"]) / Path(row["image_path"])
        if image_path.stat().st_size != int(row["source_image_bytes"]):
            raise RuntimeError(f"Source image size mismatch: {image_path}")
        if row["source_image_sha256"] and sha256_file(image_path) != row["source_image_sha256"]:
            raise RuntimeError(f"Source image hash mismatch: {image_path}")
        with Image.open(image_path) as image_handle:
            image = np.asarray(image_handle.convert("RGB"))
        if image.shape[:2] != (int(row["height"]), int(row["width"])):
            raise RuntimeError(f"Source image geometry mismatch: {image_path}")

        dataset_root = map_root / dataset
        dataset_root.mkdir(exist_ok=True)
        output_path = dataset_root / f"{row['map_id']}.npz"
        if args.source_mode == "legacy_cache":
            source_path = legacy_map_path(config, row)
            source_reference = str(source_path)
        else:
            source_reference = "official_deepgaze_iie_runtime"
        if args.resume and output_path.is_file():
            record = validate_resumable_map(
                output_path,
                row,
                config=config,
                config_sha256=config_sha256,
                behavior_contract_sha256=behavior_contract_sha256,
                image_manifest_sha256=image_manifest_sha256,
                centerbias_sha256=centerbias_sha256,
                checkpoint_lock_sha256=checkpoint_lock_sha256,
                runner_sha256=runner_sha256,
                runtime_identity=runtime_identity,
                runtime_device_name=runtime_device_name,
                source_mode=args.source_mode,
                source_reference=source_reference,
                source_shape=image.shape[:2],
                target_shape=target_shape,
            )
            record["output_path"] = str(output_path.relative_to(output_root)).replace("\\", "/")
            records.append(record)
            resumed += 1
            if ordinal % 25 == 0 or ordinal == len(images):
                elapsed = time.perf_counter() - start
                print(
                    f"DEEPGAZE_NATIVE {ordinal}/{len(images)} retained={len(records)} resumed={resumed} "
                    f"missing={missing} elapsed={elapsed:.1f}s",
                    flush=True,
                )
            continue

        if args.source_mode == "legacy_cache":
            if not source_path.is_file():
                missing += 1
                if args.allow_missing_legacy:
                    continue
                raise FileNotFoundError(source_path)
            source_probability = normalize_probability(np.load(source_path, allow_pickle=False))
            log_density = np.log(np.clip(source_probability, 1e-300, None))
        else:
            centerbias = resize_centerbias(centerbias_template, image.shape[:2])
            image_tensor = torch.as_tensor(
                image.transpose(2, 0, 1)[None].copy(), dtype=torch.float32, device=device
            )
            centerbias_tensor = torch.as_tensor(centerbias[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                output = model(image_tensor, centerbias_tensor)
            log_density = output.detach().cpu().numpy()[0].squeeze().astype(np.float64)
        native_centerbias = resize_centerbias(centerbias_template, image.shape[:2])
        source_log_density_logsumexp = logsumexp_2d(log_density)
        centerbias_logsumexp = logsumexp_2d(native_centerbias)
        if not np.isfinite(source_log_density_logsumexp) or abs(source_log_density_logsumexp) > float(
            config["fail_closed"]["maximum_source_log_density_logsumexp_error"]
        ):
            raise RuntimeError(f"Source log density is not normalized: {dataset}/{row['image_id']}")
        if not np.isfinite(centerbias_logsumexp) or abs(centerbias_logsumexp) > float(
            config["fail_closed"]["maximum_centerbias_logsumexp_error"]
        ):
            raise RuntimeError(f"Source center bias is not normalized: {dataset}/{row['image_id']}")
        transformed = transform_native_outputs(
            log_density,
            native_centerbias,
            canvas_shape=canvas_shape,
            target_shape=target_shape,
        )
        if transformed["padding_residual_error"] > float(
            config["fail_closed"]["maximum_padding_residual_error"]
        ):
            raise RuntimeError(f"Residual padding invariant failed: {dataset}/{row['image_id']}")
        direct = transformed["official_native_density_transfer"]
        probability_error = abs(float(direct.sum()) - 1.0)
        if probability_error > float(config["fail_closed"]["maximum_probability_sum_error"]):
            raise RuntimeError(f"Probability normalization failed: {dataset}/{row['image_id']}")
        geometry = transformed["geometry"]
        temporary = output_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.asarray(SCHEMA_VERSION),
                source_mode=np.asarray(args.source_mode),
                config_sha256=np.asarray(config_sha256),
                behavior_contract_sha256=np.asarray(behavior_contract_sha256),
                image_manifest_sha256=np.asarray(image_manifest_sha256),
                centerbias_sha256=np.asarray(centerbias_sha256),
                checkpoint_lock_sha256=np.asarray(checkpoint_lock_sha256),
                runner_sha256=np.asarray(runner_sha256),
                runtime_identity_sha256=np.asarray(runtime_identity),
                runtime_device_name=np.asarray(runtime_device_name),
                source_image_sha256=np.asarray(row["source_image_sha256"]),
                source_image_bytes=np.asarray(int(row["source_image_bytes"])),
                source_shape_yx=np.asarray(image.shape[:2], dtype=np.int64),
                map_id=np.asarray(row["map_id"]),
                dataset=np.asarray(dataset),
                image_id=np.asarray(row["image_id"]),
                official_native_density_transfer=direct,
                native_image_residual=transformed["native_image_residual"],
                support_mask=transformed["support_mask"],
                source_log_density_logsumexp=np.asarray(source_log_density_logsumexp),
                centerbias_logsumexp=np.asarray(centerbias_logsumexp),
                padding_residual_error=np.asarray(transformed["padding_residual_error"]),
                probability_sum_error=np.asarray(probability_error),
                affine_xy=np.asarray(geometry.affine_xy, dtype=np.float64),
                resized_shape=np.asarray([geometry.resized_height, geometry.resized_width]),
                offsets_yx=np.asarray([geometry.offset_y, geometry.offset_x]),
            )
        os.replace(temporary, output_path)
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "source_mode": args.source_mode,
                "dataset": dataset,
                "image_id": row["image_id"],
                "map_id": row["map_id"],
                "image_path": row["image_path"],
                "source_reference": source_reference,
                "runner_sha256": runner_sha256,
                "runtime_identity_sha256": runtime_identity,
                "runtime_device_name": runtime_device_name,
                "source_height": image.shape[0],
                "source_width": image.shape[1],
                "resized_height": geometry.resized_height,
                "resized_width": geometry.resized_width,
                "offset_y": geometry.offset_y,
                "offset_x": geometry.offset_x,
                "source_log_density_logsumexp": source_log_density_logsumexp,
                "centerbias_logsumexp": centerbias_logsumexp,
                "probability_sum_error": probability_error,
                "padding_residual_error": transformed["padding_residual_error"],
                "output_path": str(output_path.relative_to(output_root)).replace("\\", "/"),
                "output_bytes": output_path.stat().st_size,
                "output_sha256": sha256_file(output_path),
            }
        )
        if ordinal % 25 == 0 or ordinal == len(images):
            elapsed = time.perf_counter() - start
            print(
                f"DEEPGAZE_NATIVE {ordinal}/{len(images)} retained={len(records)} resumed={resumed} missing={missing} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    record_frame = pd.DataFrame(records)
    record_path = output_root / "map_manifest.csv"
    temporary_record = record_path.with_suffix(".csv.tmp")
    record_frame.to_csv(temporary_record, index=False, lineterminator="\n")
    os.replace(temporary_record, record_path)
    complete_grid = (
        args.source_mode == "inference"
        and args.max_items is None
        and selected_datasets == set(config["datasets"])
        and len(records) == int(config["fail_closed"]["expected_total_images"])
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if complete_grid else "diagnostic_complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_mode": args.source_mode,
        "config_path": str(config_path),
        "config_sha256": config_sha256,
        "behavior_contract_sha256": behavior_contract_sha256,
        "image_manifest_sha256": image_manifest_sha256,
        "centerbias_sha256": centerbias_sha256,
        "checkpoint": checkpoint,
        "runtime": runtime,
        "runner_sha256": runner_sha256,
        "runtime_identity_sha256": runtime_identity,
        "requested_images": len(images),
        "retained_images": len(records),
        "missing_legacy_images": missing,
        "resumed_images": resumed,
        "dataset_rows": {key: int(value) for key, value in record_frame.groupby("dataset").size().items()},
        "map_manifest": {
            "path": record_path.name,
            "rows": len(record_frame),
            "sha256": sha256_file(record_path),
        },
        "test_fixations_loaded": False,
        "retained_artifact_policy": "analysis_ready_64x64_density_residual_support_and_geometry",
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PAPER1_DEEPGAZE_NATIVE_V2_{'PASS' if complete_grid else 'DIAGNOSTIC_PASS'}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
