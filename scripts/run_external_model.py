"""Run one pinned external model and export the shared Matrix V2 artifact."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image


def _install_pillow_legacy_resampling_compatibility() -> None:
    """Provide Pillow aliases expected by Detectron2 0.6."""
    resampling = getattr(Image, "Resampling", None)
    aliases = {
        "LINEAR": "BILINEAR",
        "CUBIC": "BICUBIC",
        "ANTIALIAS": "LANCZOS",
    }
    for legacy_name, modern_name in aliases.items():
        if legacy_name in vars(Image):
            continue
        value = getattr(resampling, modern_name, None) if resampling is not None else None
        if value is None:
            value = getattr(Image, modern_name, None)
        if value is not None:
            setattr(Image, legacy_name, value)


_install_pillow_legacy_resampling_compatibility()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hma.external.adapters import build_adapter, hardware_metadata
from hma.external.artifacts import ExternalArtifactWriter, sha256_file, sha256_tree
from hma.external.registry import load_external_registry
from hma.preprocessing import letterbox_image, spatial_tensor_to_nchw
from hma.representations import (
    PRIMARY_PROFILE,
    load_representation_contract,
    model_representation_rows,
)
from hma.saliency.precomputed import precomputed_map_key
from hma.utils.paths import resolve_path


def run_external_model(
    model_id: str,
    *,
    manifest_path: str | Path,
    output_dir: str | Path,
    registry_path: str | Path = "configs/external_models/registry.yaml",
    image_root: str | Path = "data/raw/nsd_algonauts",
    split: str | None = None,
    subject_id: str | None = None,
    roi: str | None = None,
    max_items: int | None = None,
    batch_size: int = 8,
    device: str = "cuda",
    seed: int = 123,
    artifact_scope: str = "full",
    artifact_key: str = "image_id",
    profile_efficiency: bool = True,
    feature_layers: list[str] | None = None,
    publication_model_id: str | None = None,
    progress_interval: int | None = None,
    preprocessing_profile: str | None = None,
) -> Path:
    started = time.perf_counter()
    if artifact_key not in {"image_id", "map_key"}:
        raise ValueError(f"Unsupported artifact key: {artifact_key}")
    registry = load_external_registry(registry_path)
    model = dict(registry.model(model_id))
    canonical_id = str(model["id"])
    publication_id = str(publication_model_id or canonical_id)
    representation_contract = None
    representation_rows: list[dict[str, Any]] = []
    if preprocessing_profile:
        representation_contract = load_representation_contract()
        representation_rows = model_representation_rows(
            representation_contract,
            publication_id,
            profile=preprocessing_profile,
        )
        if not representation_rows:
            raise ValueError(
                f"No representation contract rows for {publication_id} / {preprocessing_profile}"
            )
        preprocessing = dict(model.get("preprocessing", {}))
        preprocessing["profile"] = str(preprocessing_profile)
        if preprocessing_profile == PRIMARY_PROFILE:
            canonical_canvas = publication_canvas_shape(
                representation_contract,
                publication_id,
                fallback=preprocessing.get("input_size", [224, 224]),
            )
            preprocessing["input_size"] = [
                int(canonical_canvas[0]),
                int(canonical_canvas[1]),
            ]
            preprocessing["crop_pct"] = 1.0
        model["preprocessing"] = preprocessing
        adapter_config = dict(model.get("adapter_config", {}))
        adapter_config["preprocessing_profile"] = str(preprocessing_profile)
        if preprocessing_profile == PRIMARY_PROFILE:
            adapter_config["crop_pct"] = 1.0
        model["adapter_config"] = adapter_config
    if publication_model_id:
        adapter_config = dict(model.get("adapter_config", {}))
        adapter_config["publication_model_id"] = str(publication_model_id)
        model["adapter_config"] = adapter_config
        model["publication_model_id"] = str(publication_model_id)
    if feature_layers is not None:
        requested_layers = [str(value) for value in feature_layers if str(value)]
        if not requested_layers:
            raise ValueError("--feature-layers must name at least one layer")
        available_layers = [str(value) for value in model.get("feature_layers", [])]
        missing_layers = [layer for layer in requested_layers if layer not in available_layers]
        if missing_layers:
            raise ValueError(
                f"Requested feature layers are not registered for {canonical_id}: {missing_layers}"
            )
        model["feature_layers"] = requested_layers
    source_dir = registry.workspace_path("sources") / canonical_id
    checkpoint_path = _checkpoint_path(registry, model)
    rows = _load_image_rows(
        manifest_path,
        image_root=image_root,
        split=split,
        subject_id=subject_id,
        roi=roi,
        max_items=max_items,
        artifact_key=artifact_key,
    )
    resolved_interval = _progress_interval(len(rows), progress_interval)
    _print_progress(
        "external_export start "
        f"model={canonical_id} images={len(rows)} batch_size={batch_size} "
        f"device={device} artifact_scope={artifact_scope} artifact_key={artifact_key} "
        f"layers={','.join(model.get('feature_layers', [])) or 'none'}"
    )
    adapter = build_adapter(
        str(model["adapter"]),
        model_id=canonical_id,
        model_config=model,
        source_dir=source_dir,
        checkpoint_path=checkpoint_path,
        device=device,
        seed=seed,
    )
    checkpoint_hash = _checkpoint_hash(canonical_id, checkpoint_path)
    environment_lock = resolve_path(
        f"configs/external_models/environment_locks/{canonical_id}.txt"
    )
    if not environment_lock.is_file():
        raise FileNotFoundError(
            f"External environment lock is missing: {environment_lock}"
        )
    provenance = {
        "model_id": canonical_id,
        "publication_model_id": publication_id,
        "repository": model["source"]["repository"],
        "repository_commit": model["source"]["commit"],
        "environment_hash": sha256_file(environment_lock),
        "checkpoint_hash": checkpoint_hash,
        "seed": seed,
        "hardware": hardware_metadata(adapter.torch),
        "preprocessing": model.get("preprocessing", {}),
        "adapter": model["adapter"],
        "artifact_key": artifact_key,
        "source_license": model["source"]["license"],
        "preprocessing_profile": str(preprocessing_profile or "checkpoint_native"),
        "representations": [
            {
                key: row[key]
                for key in (
                    "representation_id",
                    "anchor",
                    "feature_key",
                    "stratum",
                    "condition",
                    "preprocessing_profile",
                    "source_digest",
                    "checkpoint_digest",
                    "representation_contract_digest",
                )
            }
            for row in representation_rows
        ],
    }
    writer = ExternalArtifactWriter(
        resolve_path(output_dir),
        model_id=canonical_id,
        provenance=provenance,
        expected_mechanism_outputs=model.get("mechanism_outputs", []),
        artifact_scope=artifact_scope,
    )
    first_images: list[Image.Image] = []
    last_progress = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        image_ids = [row[artifact_key] for row in batch]
        images = [Image.open(row["image_path"]).convert("RGB") for row in batch]
        if preprocessing_profile == PRIMARY_PROFILE:
            canvas_shape = publication_canvas_shape(
                representation_contract,
                publication_id,
                fallback=model.get("preprocessing", {}).get(
                    "input_size", [224, 224]
                ),
            )
            letterboxed = []
            for image in images:
                transformed, _geometry = letterbox_image(image, canvas_shape)
                image.close()
                letterboxed.append(transformed)
            images = letterboxed
        if len(first_images) < 16:
            remaining = 16 - len(first_images)
            first_images.extend(image.copy() for image in images[:remaining])
        if hasattr(adapter, "set_batch_metadata"):
            adapter.set_batch_metadata(batch)
        output = adapter.run_batch(images, image_ids)
        if preprocessing_profile:
            output.features = canonicalize_publication_features(
                output.features,
                representation_rows=representation_rows,
            )
        writer.write_batch(
            image_ids=image_ids,
            features=output.features if artifact_scope == "full" else {},
            logits=output.logits,
            task_outputs=output.task_outputs,
            resource_allocation=output.resource_allocation,
            scanpaths=output.scanpaths,
        )
        for image in images:
            image.close()
        completed = min(start + len(batch), len(rows))
        if completed == len(rows) or completed - last_progress >= resolved_interval:
            last_progress = completed
            _print_progress(
                "external_export batch "
                f"model={canonical_id} completed={completed}/{len(rows)} "
                f"elapsed_seconds={time.perf_counter() - started:.3f}"
            )
    if profile_efficiency:
        _print_progress(
            "external_export efficiency_profile start "
            f"model={canonical_id} images={len(first_images[:16])}"
        )
        writer.set_efficiency(adapter.profile_efficiency(first_images[:16]))
        _print_progress(
            "external_export efficiency_profile done "
            f"model={canonical_id} elapsed_seconds={time.perf_counter() - started:.3f}"
        )
    for image in first_images:
        image.close()
    _print_progress(f"external_export finalize start model={canonical_id}")
    manifest_path = writer.finalize()
    _print_progress(
        "external_export done "
        f"model={canonical_id} manifest={manifest_path} "
        f"elapsed_seconds={time.perf_counter() - started:.3f}"
    )
    return manifest_path


def smoke_external_model(
    model_id: str,
    *,
    registry_path: str | Path = "configs/external_models/registry.yaml",
    device: str = "cuda",
    seed: int = 123,
) -> dict[str, Any]:
    registry = load_external_registry(registry_path)
    model = registry.model(model_id)
    canonical_id = str(model["id"])
    adapter = build_adapter(
        str(model["adapter"]),
        model_id=canonical_id,
        model_config=model,
        source_dir=registry.workspace_path("sources") / canonical_id,
        checkpoint_path=_checkpoint_path(registry, model),
        device=device,
        seed=seed,
    )
    return adapter.smoke()


def publication_canvas_shape(
    contract: dict[str, Any] | None,
    model_id: str,
    *,
    fallback: Any,
) -> tuple[int, int]:
    """Resolve the declared canonical model canvas without executing a model."""
    model = dict((contract or {}).get("models", {}).get(model_id, {}))
    value = model.get("canonical_canvas")
    if value is None:
        value = (
            dict((contract or {}).get("profiles", {}))
            .get(PRIMARY_PROFILE, {})
            .get("default_confirmatory_canvas")
            if model.get("stratum") == "confirmatory"
            else None
        )
    if value is None:
        value = dict(model.get("native_preprocessing", {})).get("canvas")
    if value is None:
        value = fallback
    if isinstance(value, int):
        return (int(value), int(value))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return (224, 224)
    return (int(value[0]), int(value[1]))


def canonicalize_publication_features(
    features: dict[str, Any],
    *,
    representation_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Standardize every declared spatial publication tensor to NCHW 14x14.

    Confirmatory adapters have already reconstructed patch grids before this
    boundary.  Positive-control tensors are resampled only when their contract
    explicitly declares a spatial NCHW/BHWC layout; query and trajectory token
    sequences retain their source-faithful nonspatial topology.
    """
    metadata = {str(row["feature_key"]): row for row in representation_rows}
    missing = sorted(set(features) - set(metadata))
    if missing:
        raise ValueError(
            f"Exported feature keys are absent from the representation contract: {missing}"
        )
    result: dict[str, Any] = {}
    for key, values in features.items():
        row = metadata[key]
        source_topology = str(
            row.get("source_tensor_topology", row.get("tensor_topology", "nchw"))
        ).lower()
        is_spatial = (
            row["stratum"] == "confirmatory"
            or source_topology in {"nchw", "nhwc", "bhwc"}
        )
        if is_spatial:
            shape = tuple(int(value) for value in values.shape)
            if len(shape) != 4:
                raise ValueError(
                    f"Spatial publication feature {key} must be source-faithfully spatialized "
                    f"before canonical resampling; received shape={shape}"
                )
            topology = "bhwc" if source_topology == "bhwc" else "nchw"
            result[key] = spatial_tensor_to_nchw(
                values,
                topology=topology,
                target_shape=(14, 14),
            )
        else:
            result[key] = values
    return result


def _load_image_rows(
    manifest_path: str | Path,
    *,
    image_root: str | Path,
    split: str | None,
    subject_id: str | None,
    roi: str | None,
    max_items: int | None,
    artifact_key: str = "image_id",
) -> list[dict[str, str]]:
    if artifact_key not in {"image_id", "map_key"}:
        raise ValueError(f"Unsupported artifact key: {artifact_key}")
    path = resolve_path(manifest_path)
    root = resolve_path(image_root)
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"image_id", "image_path"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Image manifest is missing columns: {sorted(missing)}")
        for record in reader:
            if split is not None and record.get("split") != split:
                continue
            if subject_id is not None and record.get("subject_id") != subject_id:
                continue
            if roi is not None and record.get("roi") != roi:
                continue
            image_id = str(record["image_id"])
            manifest_image_path = str(record["image_path"])
            map_key = precomputed_map_key(manifest_image_path)
            routing_key = image_id if artifact_key == "image_id" else map_key
            if routing_key in seen:
                continue
            image_path = Path(record["image_path"]).expanduser()
            if not image_path.is_absolute():
                image_path = root / image_path
            image_path = image_path.resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"External-model image not found: {image_path}")
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": str(image_path),
                    "manifest_image_path": manifest_image_path,
                    "map_key": map_key,
                    "task": str(record.get("task", "")),
                    "target_category": str(record.get("target_category", "")),
                }
            )
            seen.add(routing_key)
            if max_items is not None and len(rows) >= int(max_items):
                break
    if not rows:
        raise ValueError("No image rows matched the external-model filters")
    return rows


def _checkpoint_path(registry: Any, model: dict[str, Any]) -> Path | None:
    filename = model.get("checkpoint", {}).get("filename")
    if not filename:
        return None
    return registry.workspace_path("checkpoints") / str(model["id"]) / str(filename)


def _checkpoint_hash(model_id: str, checkpoint_path: Path | None) -> str | None:
    if checkpoint_path is not None and checkpoint_path.exists():
        return sha256_tree(checkpoint_path)
    lock_path = resolve_path(
        f"configs/external_models/checkpoint_locks/{model_id}.json"
    )
    if not lock_path.is_file():
        return None
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    value = payload.get("sha256")
    return str(value) if value else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--registry", default="configs/external_models/registry.yaml"
    )
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--image-root", default="data/raw/nsd_algonauts")
    parser.add_argument("--split")
    parser.add_argument("--subject-id")
    parser.add_argument("--roi")
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--artifact-scope",
        choices=["full", "resource_only"],
        default="full",
    )
    parser.add_argument(
        "--artifact-key",
        choices=["image_id", "map_key"],
        default="image_id",
        help="Identity written to the artifact; behavior exports must use map_key.",
    )
    parser.add_argument(
        "--feature-layers",
        default=None,
        help="Optional comma- or pipe-separated whitelist of feature layers to export.",
    )
    parser.add_argument(
        "--publication-model-id",
        default=None,
        help=(
            "Publication-level model id when one runtime adapter backs multiple "
            "declared candidates."
        ),
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=None,
        help=(
            "Images between progress prints. Defaults to roughly 20 updates per run."
        ),
    )
    parser.add_argument(
        "--preprocessing-profile",
        choices=["canonical_letterbox_14x14", "checkpoint_native"],
        default=None,
    )
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-efficiency-profile", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_only:
        result = smoke_external_model(
            args.model,
            registry_path=args.registry,
            device=args.device,
            seed=args.seed,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if not args.manifest or not args.output:
        raise SystemExit("--manifest and --output are required unless --smoke-only is used")
    manifest = run_external_model(
        args.model,
        manifest_path=args.manifest,
        output_dir=args.output,
        registry_path=args.registry,
        image_root=args.image_root,
        split=args.split,
        subject_id=args.subject_id,
        roi=args.roi,
        max_items=args.max_items,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        artifact_scope=args.artifact_scope,
        artifact_key=args.artifact_key,
        profile_efficiency=not args.skip_efficiency_profile,
        feature_layers=parse_feature_layers(args.feature_layers),
        publication_model_id=args.publication_model_id,
        progress_interval=args.progress_interval,
        preprocessing_profile=args.preprocessing_profile,
    )
    print(manifest)
    return 0


def parse_feature_layers(value: str | None) -> list[str] | None:
    if value is None or not str(value).strip():
        return None
    text = str(value).replace(",", "|")
    layers = [item.strip() for item in text.split("|") if item.strip()]
    if not layers:
        raise ValueError("--feature-layers did not contain any layer names")
    return layers


def _print_progress(message: str) -> None:
    print(f"[progress] {message}", flush=True)


def _progress_interval(total: int, configured: int | None) -> int:
    if configured is not None and int(configured) > 0:
        return int(configured)
    return max(1, int(total) // 20)


if __name__ == "__main__":
    sys.exit(main())
