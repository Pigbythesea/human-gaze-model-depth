"""Adapters executed inside pinned external-model environments."""

from __future__ import annotations

import importlib
import json
import math
import sys
import time
import statistics
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections import abc as collections_abc
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class ExternalIntegrationError(RuntimeError):
    """An actionable external integration failure."""


@dataclass
class ExternalBatchOutput:
    features: dict[str, Any]
    logits: Any | None = None
    task_outputs: dict[str, Any] = field(default_factory=dict)
    resource_allocation: dict[str, Any] = field(default_factory=dict)
    scanpaths: list[dict[str, Any]] = field(default_factory=list)


class ExternalModelAdapter(ABC):
    """Common model boundary required by Matrix V2."""

    def __init__(
        self,
        *,
        model_id: str,
        model_config: dict[str, Any],
        source_dir: str | Path,
        checkpoint_path: str | Path | None,
        device: str,
        seed: int,
    ) -> None:
        self.model_id = model_id
        self.model_config = dict(model_config)
        self.source_dir = Path(source_dir).expanduser().resolve()
        self.checkpoint_path = (
            Path(checkpoint_path).expanduser().resolve() if checkpoint_path else None
        )
        self.device = device
        self.seed = int(seed)
        self.layers = [str(value) for value in model_config.get("feature_layers", [])]
        self.adapter_config = dict(model_config.get("adapter_config", {}))
        if self.source_dir.is_dir() and str(self.source_dir) not in sys.path:
            sys.path.insert(0, str(self.source_dir))
        self.torch = _require_module("torch")
        _install_legacy_torch_six_compatibility(self.torch)
        self.torch.manual_seed(self.seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(self.seed)
        self.model = self.load_model()

    @abstractmethod
    def load_model(self) -> Any:
        """Load the pinned model and checkpoint."""

    @abstractmethod
    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        """Run one forward pass and expose all required outputs."""

    def extract_features(self, images: list[Image.Image]) -> dict[str, Any]:
        return self.run_batch(images, [str(index) for index in range(len(images))]).features

    def extract_resource_allocation(self, images: list[Image.Image]) -> dict[str, Any]:
        return self.run_batch(
            images, [str(index) for index in range(len(images))]
        ).resource_allocation

    def predict_scanpaths(
        self, images: list[Image.Image], image_ids: list[str]
    ) -> list[dict[str, Any]]:
        return self.run_batch(images, image_ids).scanpaths

    def profile_efficiency(
        self,
        images: list[Image.Image],
        *,
        warmup_runs: int = 5,
        measured_runs: int = 10,
        repeats: int = 5,
        min_repeats: int = 3,
        target_relative_ci_half_width: float | None = 0.05,
        benchmark_batch_size: int = 1,
        batch_metadata: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if not images:
            return {}
        torch = self.torch
        timing = self._profile_latency(
            images,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            repeats=repeats,
            min_repeats=min_repeats,
            target_relative_ci_half_width=target_relative_ci_half_width,
            benchmark_batch_size=benchmark_batch_size,
            batch_metadata=batch_metadata,
        )
        parameter_count = sum(int(parameter.numel()) for parameter in self.model.parameters())
        trainable_parameter_count = sum(
            int(parameter.numel())
            for parameter in self.model.parameters()
            if bool(getattr(parameter, "requires_grad", False))
        )
        theoretical_flops = self.adapter_config.get("full_token_flops")
        flop_profile = _profile_flops(
            self.model,
            self.preprocess(images[:1]),
        )
        realized_flops = flop_profile["total_flops"]
        if theoretical_flops is None and realized_flops is not None:
            theoretical_flops = realized_flops
        return {
            **timing,
            "parameters": parameter_count,
            "trainable_parameters": trainable_parameter_count,
            "hardware": hardware_metadata(torch),
            "theoretical_flops": (
                int(theoretical_flops) if theoretical_flops is not None else None
            ),
            "realized_flops": (
                int(realized_flops) if realized_flops is not None else None
            ),
            "fvcore_unsupported_ops": flop_profile["unsupported_ops"],
            "fvcore_uncalled_modules": flop_profile["uncalled_modules"],
        }

    def _profile_latency(
        self,
        images: list[Image.Image],
        *,
        warmup_runs: int,
        measured_runs: int,
        repeats: int,
        min_repeats: int,
        target_relative_ci_half_width: float | None,
        benchmark_batch_size: int,
        batch_metadata: list[dict[str, str]] | None,
    ) -> dict[str, Any]:
        """Measure true per-image latency with a precision-targeted batch-one protocol."""
        if not images:
            return {}
        if benchmark_batch_size <= 0 or benchmark_batch_size > len(images):
            raise ExternalIntegrationError(
                "Efficiency benchmark_batch_size must be within the fixed image sample"
            )
        if batch_metadata is not None and len(batch_metadata) != len(images):
            raise ExternalIntegrationError(
                "Efficiency batch metadata must align one-to-one with benchmark images"
            )
        maximum_repeats = max(1, int(repeats))
        minimum_repeats = min(maximum_repeats, max(1, int(min_repeats)))
        runs_per_repeat = max(1, int(measured_runs))
        cursor = 0

        def run_one_batch() -> None:
            nonlocal cursor
            indices = [
                (cursor + offset) % len(images)
                for offset in range(int(benchmark_batch_size))
            ]
            batch_images = [images[index] for index in indices]
            rows = (
                [dict(batch_metadata[index]) for index in indices]
                if batch_metadata is not None
                else []
            )
            setter = getattr(self, "set_batch_metadata", None)
            if callable(setter):
                setter(rows)
            image_ids = [
                str(rows[offset].get("image_id") or indices[offset])
                if rows
                else str(indices[offset])
                for offset in range(len(indices))
            ]
            self.run_batch(batch_images, image_ids)
            cursor = (cursor + int(benchmark_batch_size)) % len(images)

        for _ in range(max(0, int(warmup_runs))):
            run_one_batch()
        torch = self.torch
        cuda_synchronized = bool(
            self.device.startswith("cuda") and torch.cuda.is_available()
        )
        if cuda_synchronized:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        repeat_latencies: list[float] = []
        relative_half_width: float | None = None
        stop_reason = "maximum_repeats_reached"
        for _repeat in range(maximum_repeats):
            if cuda_synchronized:
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(runs_per_repeat):
                run_one_batch()
            if cuda_synchronized:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            repeat_latencies.append(
                1000.0
                * elapsed
                / (runs_per_repeat * int(benchmark_batch_size))
            )
            if len(repeat_latencies) >= minimum_repeats and len(repeat_latencies) > 1:
                mean_latency = statistics.mean(repeat_latencies)
                relative_half_width = (
                    1.96
                    * statistics.stdev(repeat_latencies)
                    / math.sqrt(len(repeat_latencies))
                    / mean_latency
                    if mean_latency > 0.0
                    else None
                )
                if (
                    target_relative_ci_half_width is not None
                    and relative_half_width is not None
                    and relative_half_width <= float(target_relative_ci_half_width)
                ):
                    stop_reason = "target_relative_ci_half_width_reached"
                    break
        mean_latency = statistics.mean(repeat_latencies)
        return {
            "latency_ms_per_image": mean_latency,
            "latency_ms_per_image_std": (
                statistics.stdev(repeat_latencies)
                if len(repeat_latencies) > 1
                else 0.0
            ),
            "latency_ms_per_image_cv": (
                statistics.stdev(repeat_latencies) / mean_latency
                if len(repeat_latencies) > 1 and mean_latency != 0.0
                else 0.0
            ),
            "latency_ms_per_image_min": min(repeat_latencies),
            "latency_ms_per_image_max": max(repeat_latencies),
            "latency_repeats_ms_per_image": repeat_latencies,
            "latency_relative_95ci_half_width": relative_half_width,
            "batch_size": int(benchmark_batch_size),
            "fixed_image_sample_size": len(images),
            "warmup_batches": int(warmup_runs),
            "measured_batches_per_repeat": runs_per_repeat,
            "timing_repeats": len(repeat_latencies),
            "minimum_timing_repeats": minimum_repeats,
            "maximum_timing_repeats": maximum_repeats,
            "target_relative_ci_half_width": target_relative_ci_half_width,
            "timing_stop_reason": stop_reason,
            "measured_image_executions": (
                len(repeat_latencies)
                * runs_per_repeat
                * int(benchmark_batch_size)
            ),
            "cuda_synchronized": cuda_synchronized,
            "peak_memory_bytes": (
                int(torch.cuda.max_memory_allocated()) if cuda_synchronized else 0
            ),
            "peak_reserved_memory_bytes": (
                int(torch.cuda.max_memory_reserved()) if cuda_synchronized else 0
            ),
        }

    def smoke(self) -> dict[str, Any]:
        image = Image.new("RGB", (224, 224), color=(127, 127, 127))
        output = self.run_batch([image], ["smoke"])
        if self.layers and set(output.features) != set(self.layers):
            raise ExternalIntegrationError(
                f"Smoke feature layers differ from registry: {sorted(output.features)}"
            )
        return {
            "feature_shapes": {
                layer: list(_to_numpy(values).shape)
                for layer, values in output.features.items()
            },
            "resource_outputs": sorted(output.resource_allocation),
            "task_outputs": sorted(output.task_outputs),
            "scanpath_records": len(output.scanpaths),
            "has_logits": output.logits is not None,
        }

    def preprocess(self, images: list[Image.Image]) -> Any:
        torch = self.torch
        torchvision = _require_module("torchvision")
        preprocessing = dict(self.model_config.get("preprocessing", {}))
        size = preprocessing.get("input_size", [224, 224])
        height, width = int(size[0]), int(size[1])
        mean = preprocessing.get("mean", [0.485, 0.456, 0.406])
        std = preprocessing.get("std", [0.229, 0.224, 0.225])
        crop_pct = float(preprocessing.get("crop_pct", 1.0))
        if crop_pct <= 0.0 or crop_pct > 1.0:
            raise ExternalIntegrationError("preprocessing.crop_pct must be in (0, 1]")
        interpolation = torchvision.transforms.InterpolationMode.BICUBIC
        resize_size: int | tuple[int, int]
        if height == width:
            resize_size = int(round(height / crop_pct))
        else:
            resize_size = (
                int(round(height / crop_pct)),
                int(round(width / crop_pct)),
            )
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize(resize_size, interpolation=interpolation),
                torchvision.transforms.CenterCrop((height, width)),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=mean, std=std),
            ]
        )
        return torch.stack([transform(image.convert("RGB")) for image in images]).to(self.device)


class ToMeAdapter(ExternalModelAdapter):
    """Paired static DeiT-S and ToMe-DeiT-S adapter with source tracing."""

    def load_model(self) -> Any:
        timm = _require_module("timm")
        transforms_factory = importlib.import_module("timm.data.transforms_factory")
        model_name = str(self.adapter_config.get("model_name", "deit_small_patch16_224"))
        model = timm.create_model(model_name, pretrained=False)
        merge_r = int(self.adapter_config.get("merge_r", 0))
        if merge_r > 0:
            tome = _require_module("tome")
            tome.patch.timm(
                model,
                trace_source=bool(self.adapter_config.get("trace_source", True)),
                prop_attn=bool(self.adapter_config.get("proportional_attention", True)),
            )
            model.r = merge_r
        _load_checkpoint(model, self.checkpoint_path, self.torch)
        return model.eval().to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        torch = self.torch
        tensor = self.preprocess(images)
        raw_features: dict[str, Any] = {}
        source_by_layer: dict[str, Any] = {}
        modules = dict(self.model.named_modules())
        handles = []

        def capture(layer: str):
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                raw_features[layer] = _first_tensor(output).detach().clone()
                info = getattr(self.model, "_tome_info", {})
                source = info.get("source")
                if source is not None:
                    source_by_layer[layer] = source.detach().clone()

            return hook

        for layer in self.layers:
            if layer not in modules:
                raise ExternalIntegrationError(f"ToMe layer not found: {layer}")
            handles.append(modules[layer].register_forward_hook(capture(layer)))
        try:
            with torch.inference_mode():
                logits = self.model(tensor)
        finally:
            for handle in handles:
                handle.remove()
        original_patch_count = int(
            getattr(getattr(self.model, "patch_embed", None), "num_patches", 196)
        )
        features: dict[str, Any] = {}
        for layer in self.layers:
            raw = raw_features[layer]
            source = source_by_layer.get(layer)
            if source is None:
                features[layer] = _tokens_to_nchw(
                    raw,
                    special_token_count=1,
                    expected_patch_count=original_patch_count,
                )
            else:
                features[layer] = _reconstruct_tome_original_grid(
                    raw,
                    source,
                    original_patch_count=original_patch_count,
                    special_token_count=1,
                )
        resource: dict[str, Any] = {
            f"realized_token_counts.{layer}": np.full(
                len(images), int(raw_features[layer].shape[1] - 1), dtype=np.int32
            )
            for layer in self.layers
        }
        if int(self.adapter_config.get("merge_r", 0)) == 0:
            resource["full_token_mask"] = np.ones(
                (len(images), original_patch_count), dtype=np.uint8
            )
        else:
            for layer, source in source_by_layer.items():
                resource[f"token_source_assignments.{layer}"] = source
        return ExternalBatchOutput(
            features=features,
            logits=logits,
            resource_allocation=resource,
        )


class DynamicViTAdapter(ExternalModelAdapter):
    """DynamicViT adapter that preserves token decisions in original patch coordinates."""

    def load_model(self) -> Any:
        dyvit = importlib.import_module("models.dyvit")
        architecture = str(self.adapter_config.get("architecture", "deit-s"))
        if architecture != "deit-s":
            raise ExternalIntegrationError(
                f"Unsupported DynamicViT architecture for Matrix V2: {architecture}"
            )
        keep_ratio = float(self.adapter_config.get("keep_ratio", 0.7))
        pruning_locations = [
            int(value)
            for value in self.adapter_config.get("pruning_locations", [3, 6, 9])
        ]
        model = dyvit.VisionTransformerDiffPruning(
            patch_size=16,
            embed_dim=384,
            depth=12,
            num_heads=6,
            mlp_ratio=4,
            qkv_bias=True,
            pruning_loc=pruning_locations,
            token_ratio=[keep_ratio, keep_ratio**2, keep_ratio**3],
        )
        _load_checkpoint(model, self.checkpoint_path, self.torch)
        return model.eval().to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        torch = self.torch
        tensor = self.preprocess(images)
        batch_index_select = getattr(_require_module("utils"), "batch_index_select")
        model = self.model
        with torch.inference_mode():
            batch_size = tensor.shape[0]
            x = model.patch_embed(tensor)
            original_patch_count = int(x.shape[1])
            cls_tokens = model.cls_token.expand(batch_size, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            x = model.pos_drop(x + model.pos_embed)
            original_indices = torch.arange(
                original_patch_count, device=x.device, dtype=torch.long
            ).unsqueeze(0).expand(batch_size, -1)
            prev_decision = torch.ones(
                batch_size, original_patch_count, 1, dtype=x.dtype, device=x.device
            )
            features: dict[str, Any] = {}
            resource: dict[str, Any] = {}
            pruning_index = 0
            for block_index, block in enumerate(model.blocks):
                if block_index in model.pruning_loc:
                    scores = model.score_predictor[pruning_index](
                        x[:, 1:], prev_decision
                    ).reshape(batch_size, -1, 2)[:, :, 0]
                    keep_count = int(original_patch_count * model.token_ratio[pruning_index])
                    local_keep = torch.argsort(scores, dim=1, descending=True)[:, :keep_count]
                    original_indices = batch_index_select(original_indices, local_keep)
                    cls_policy = torch.zeros(
                        batch_size, 1, dtype=local_keep.dtype, device=local_keep.device
                    )
                    x = batch_index_select(
                        x, torch.cat([cls_policy, local_keep + 1], dim=1)
                    )
                    prev_decision = batch_index_select(prev_decision, local_keep)
                    mask = torch.zeros(
                        batch_size,
                        original_patch_count,
                        dtype=torch.uint8,
                        device=x.device,
                    )
                    mask.scatter_(1, original_indices, 1)
                    resource[f"prediction_masks.stage_{pruning_index}"] = mask
                    resource[
                        f"retained_original_token_indices.stage_{pruning_index}"
                    ] = original_indices.clone()
                    resource[f"realized_token_counts.stage_{pruning_index}"] = torch.full(
                        (batch_size,), keep_count, dtype=torch.int32, device=x.device
                    )
                    x = block(x)
                    pruning_index += 1
                else:
                    x = block(x)
                layer = f"blocks.{block_index}"
                if layer in self.layers:
                    dense, retention_mask = _scatter_tokens_to_original_grid(
                        x,
                        original_indices,
                        original_patch_count=original_patch_count,
                        special_token_count=1,
                        append_mask_channel=True,
                    )
                    features[layer] = dense.detach().clone()
                    resource[f"retention_masks.{layer}"] = retention_mask
            normalized = model.norm(x)
            logits = model.head(model.pre_logits(normalized[:, 0]))
        missing = [layer for layer in self.layers if layer not in features]
        if missing:
            raise ExternalIntegrationError(f"DynamicViT layers not captured: {missing}")
        return ExternalBatchOutput(
            features=features,
            logits=logits,
            resource_allocation=resource,
        )


class SigLIPAdapter(ExternalModelAdapter):
    """Official Transformers SigLIP vision encoder adapter."""

    def load_model(self) -> Any:
        transformers = _require_module("transformers")
        checkpoint = str(self.checkpoint_path or self.adapter_config["checkpoint_id"])
        self.processor = transformers.AutoImageProcessor.from_pretrained(checkpoint)
        parent = transformers.AutoModel.from_pretrained(checkpoint)
        model = getattr(parent, "vision_model", parent)
        return model.eval().to(self.device)

    def preprocess(self, images: list[Image.Image]) -> Any:
        return self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        tensor = self.preprocess(images)
        modules = dict(self.model.named_modules())
        features, handles = {}, []
        for layer in self.layers:
            if layer not in modules:
                raise ExternalIntegrationError(f"SigLIP layer not found: {layer}")
            handles.append(
                modules[layer].register_forward_hook(
                    lambda _module, _inputs, output, name=layer: features.__setitem__(
                        name, _first_tensor(output).detach()
                    )
                )
            )
        try:
            with self.torch.inference_mode():
                output = self.model(pixel_values=tensor)
        finally:
            for handle in handles:
                handle.remove()
        features = {
            layer: _tokens_to_nchw(value, special_token_count=0)
            for layer, value in features.items()
        }
        logits = getattr(output, "pooler_output", None)
        return ExternalBatchOutput(features=features, logits=logits)


class MambaVisionAdapter(ExternalModelAdapter):
    """Official Hugging Face MambaVision adapter exposing four stage features."""

    def load_model(self) -> Any:
        transformers = _require_module("transformers")
        _require_module("timm")
        transforms_factory = importlib.import_module("timm.data.transforms_factory")
        checkpoint = str(self.checkpoint_path or self.adapter_config["checkpoint_id"])
        model = transformers.AutoModel.from_pretrained(
            checkpoint,
            trust_remote_code=True,
        )
        config = getattr(model, "config", None)
        preprocessing = dict(self.model_config.get("preprocessing", {}))
        input_size = preprocessing.get("input_size", getattr(config, "input_size", [224, 224]))
        if len(input_size) == 3:
            _channels, height, width = input_size
        else:
            height, width = input_size
        mean = getattr(config, "mean", preprocessing.get("mean", [0.485, 0.456, 0.406]))
        std = getattr(config, "std", preprocessing.get("std", [0.229, 0.224, 0.225]))
        crop_pct = getattr(config, "crop_pct", preprocessing.get("crop_pct", 1.0))
        crop_mode = getattr(config, "crop_mode", preprocessing.get("crop_mode", "center"))
        self.transform = transforms_factory.create_transform(
            input_size=(3, int(height), int(width)),
            is_training=False,
            mean=mean,
            std=std,
            crop_mode=crop_mode,
            crop_pct=float(crop_pct),
        )
        return model.eval().to(self.device)

    def preprocess(self, images: list[Image.Image]) -> Any:
        if (
            str(dict(self.model_config.get("preprocessing", {})).get("profile", ""))
            == "canonical_letterbox_14x14"
        ):
            return ExternalModelAdapter.preprocess(self, images)
        tensors = [self.transform(image.convert("RGB")) for image in images]
        return self.torch.stack(tensors, dim=0).to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        tensor = self.preprocess(images)
        with self.torch.inference_mode():
            output = self.model(tensor)
        if isinstance(output, tuple):
            pooled, stage_features = output
        else:
            pooled = getattr(output, "pooler_output", None)
            stage_features = getattr(output, "hidden_states", None)
        if stage_features is None:
            raise ExternalIntegrationError("MambaVision did not return stage features")
        stage_features = list(stage_features)
        features: dict[str, Any] = {}
        for layer in self.layers:
            if not layer.startswith("levels."):
                continue
            index = int(layer.split(".", 1)[1])
            if index >= len(stage_features):
                raise ExternalIntegrationError(
                    f"MambaVision stage for {layer} is unavailable"
                )
            features[layer] = _first_tensor(stage_features[index]).detach()
        missing = [layer for layer in self.layers if layer not in features]
        if missing:
            raise ExternalIntegrationError(f"MambaVision stages not captured: {missing}")
        logits = pooled
        return ExternalBatchOutput(features=features, logits=logits)


class TimmFeatureAdapter(ExternalModelAdapter):
    """Generic publication adapter for timm image-only feature backbones."""

    def load_model(self) -> Any:
        timm = _require_module("timm")
        model_name = str(self.adapter_config["model_name"])
        pretrained = bool(
            self.adapter_config.get("pretrained", self.checkpoint_path is None)
        )
        model_kwargs: dict[str, Any] = {}
        if (
            str(self.adapter_config.get("preprocessing_profile", ""))
            == "canonical_letterbox_14x14"
        ):
            model_kwargs.update(
                dict(self.adapter_config.get("canonical_model_kwargs", {}))
            )
        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            **model_kwargs,
        )
        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            _load_checkpoint(model, self.checkpoint_path, self.torch)
        return model.eval().to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        tensor = self.preprocess(images)
        modules = dict(self.model.named_modules())
        features: dict[str, Any] = {}
        handles = []
        for layer in self.layers:
            if layer not in modules:
                raise ExternalIntegrationError(f"timm feature layer not found: {layer}")
            handles.append(
                modules[layer].register_forward_hook(
                    lambda _module, _inputs, output, name=layer: features.__setitem__(
                        name, _first_tensor(output).detach()
                    )
                )
            )
        try:
            with self.torch.inference_mode():
                logits = self.model(tensor)
        finally:
            for handle in handles:
                handle.remove()
        missing = [layer for layer in self.layers if layer not in features]
        if missing:
            raise ExternalIntegrationError(f"timm feature layers not captured: {missing}")
        prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 0))
        patch_embed = getattr(self.model, "patch_embed", None)
        expected_patch_count = getattr(patch_embed, "num_patches", None)
        for layer, value in list(features.items()):
            if getattr(value, "ndim", None) == 3:
                features[layer] = _tokens_to_nchw(
                    value,
                    special_token_count=prefix_tokens,
                    expected_patch_count=(
                        int(expected_patch_count)
                        if expected_patch_count is not None
                        else None
                    ),
                )
        return ExternalBatchOutput(features=features, logits=logits)


class _AuditPendingAdapter(ExternalModelAdapter):
    audit_message = "Adapter requires an official checkpoint/API audit before execution."

    def load_model(self) -> Any:
        raise ExternalIntegrationError(self.audit_message)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        raise ExternalIntegrationError(self.audit_message)


class DINOv3Adapter(ExternalModelAdapter):
    """Official Hugging Face DINOv3 adapter prepared for gated local snapshots."""

    def load_model(self) -> Any:
        transformers = _require_module("transformers")
        checkpoint = str(self.checkpoint_path or self.adapter_config["checkpoint_id"])
        self.processor = transformers.AutoImageProcessor.from_pretrained(
            checkpoint,
            trust_remote_code=True,
        )
        model = transformers.AutoModel.from_pretrained(
            checkpoint,
            trust_remote_code=True,
        )
        return model.eval().to(self.device)

    def preprocess(self, images: list[Image.Image]) -> Any:
        return self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        tensor = self.preprocess(images)
        # transformers==4.56.0 DINOv3ViTModel exposes its transformer blocks
        # directly as ``model.layer``. Keep nested-container fallbacks for
        # compatible wrappers without moving the extraction boundary.
        blocks = getattr(self.model, "layer", None)
        if blocks is None:
            blocks = getattr(self.model, "layers", None)
        if blocks is None:
            for container_name in ("encoder", "model"):
                container = getattr(self.model, container_name, None)
                if container is None:
                    continue
                blocks = getattr(container, "layer", None)
                if blocks is None:
                    blocks = getattr(container, "layers", None)
                if blocks is not None:
                    break
        if blocks is None:
            raise ExternalIntegrationError(
                "DINOv3 encoder blocks are unavailable for direct pre-final-norm hooks"
            )
        raw_features: dict[str, Any] = {}
        handles = []
        for layer in self.layers:
            if not layer.startswith("blocks."):
                raise ExternalIntegrationError(f"Unsupported DINOv3 layer: {layer}")
            index = int(layer.split(".", 1)[1])
            if index >= len(blocks):
                raise ExternalIntegrationError(
                    f"DINOv3 block for {layer} is unavailable"
                )
            handles.append(
                blocks[index].register_forward_hook(
                    lambda _module, _inputs, output, name=layer: raw_features.__setitem__(
                        name, _first_tensor(output).detach().clone()
                    )
                )
            )
        try:
            with self.torch.inference_mode():
                output = self.model(pixel_values=tensor)
        finally:
            for handle in handles:
                handle.remove()
        special_token_count = int(
            self.adapter_config.get("special_token_count", 5)
        )
        features = {
            layer: _tokens_to_nchw(
                raw_features[layer],
                special_token_count=special_token_count,
            )
            for layer in self.layers
            if layer in raw_features
        }
        missing = [layer for layer in self.layers if layer not in features]
        if missing:
            raise ExternalIntegrationError(f"DINOv3 layers not captured: {missing}")
        logits = getattr(output, "pooler_output", None)
        if logits is None:
            last_hidden = getattr(output, "last_hidden_state", None)
            if last_hidden is not None:
                logits = last_hidden[:, 0]
        return ExternalBatchOutput(features=features, logits=logits)


class HieraAdapter(ExternalModelAdapter):
    """timm Hiera adapter using the model's official stage reroll operation."""

    def load_model(self) -> Any:
        timm = _require_module("timm")
        timm_data = importlib.import_module("timm.data")
        model_name = str(
            self.adapter_config.get(
                "model_name",
                "hiera_tiny_224.mae_in1k_ft_in1k",
            )
        )
        pretrained = bool(
            self.adapter_config.get("pretrained", self.checkpoint_path is None)
        )
        model = timm.create_model(model_name, pretrained=pretrained)
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            _load_checkpoint(model, self.checkpoint_path, self.torch)
        data_config = timm_data.resolve_model_data_config(model)
        self.transform = timm_data.create_transform(
            **data_config,
            is_training=False,
        )
        return model.eval().to(self.device)

    def preprocess(self, images: list[Image.Image]) -> Any:
        if (
            str(dict(self.model_config.get("preprocessing", {})).get("profile", ""))
            == "canonical_letterbox_14x14"
        ):
            return ExternalModelAdapter.preprocess(self, images)
        tensors = [self.transform(image.convert("RGB")) for image in images]
        return self.torch.stack(tensors, dim=0).to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        tensor = self.preprocess(images)
        stage_ends = [int(value) for value in getattr(self.model, "stage_ends", [])]
        requested_indices = []
        for layer in self.layers:
            if not layer.startswith("blocks."):
                raise ExternalIntegrationError(f"Unsupported Hiera layer: {layer}")
            block_index = int(layer.split(".", 1)[1])
            if block_index not in stage_ends:
                raise ExternalIntegrationError(
                    f"Hiera publication layer {layer} is not a stage end; "
                    f"official stage ends are {stage_ends}"
                )
            requested_indices.append(stage_ends.index(block_index))
        if len(set(requested_indices)) != len(requested_indices):
            raise ExternalIntegrationError("Hiera publication stages must be unique")
        with self.torch.inference_mode():
            final_tokens, intermediates = self.model.forward_intermediates(
                tensor,
                indices=requested_indices,
                norm=False,
                stop_early=False,
                output_fmt="NCHW",
                intermediates_only=False,
                coarse=True,
            )
            logits = self.model.forward_head(final_tokens)
        if len(intermediates) != len(self.layers):
            raise ExternalIntegrationError(
                "Hiera did not return one officially rerolled map per requested stage"
            )
        returned_stage_indices = sorted(requested_indices)
        by_stage = dict(zip(returned_stage_indices, intermediates))
        features = {
            layer: by_stage[stage_index].detach().clone()
            for layer, stage_index in zip(self.layers, requested_indices)
        }
        return ExternalBatchOutput(features=features, logits=logits)


class SwinAdapter(_AuditPendingAdapter):
    audit_message = "Swin requires a resolved official source pin and checkpoint lock."


class HATAdapter(ExternalModelAdapter):
    """Official HAT free-viewing adapter prepared around the demo inference API."""

    def load_model(self) -> Any:
        self._ensure_hat_assets()
        _install_pillow_legacy_resampling_compatibility()
        JsonConfig = importlib.import_module("common.config").JsonConfig
        hat_models = importlib.import_module("hat.models")
        config_path = self.source_dir / str(
            self.adapter_config.get("config_path", "configs/coco_freeview_dense_SSL.json")
        )
        if not config_path.is_file():
            raise ExternalIntegrationError(f"HAT config is missing: {config_path}")
        hparams = JsonConfig(str(config_path))
        hparams.Data.backbone_config = str(self._absolute_backbone_config())
        hparams.Train.parallel = False
        self.hparams = hparams
        with _hat_detectron2_resnet_stage_compatibility(self.torch):
            model = hat_models.HumanAttnTransformer(
                hparams.Data,
                num_decoder_layers=hparams.Model.n_dec_layers,
                hidden_dim=hparams.Model.embedding_dim,
                nhead=hparams.Model.n_heads,
                ntask=1 if hparams.Data.TAP == "FV" else 18,
                tgt_vocab_size=hparams.Data.patch_count + len(hparams.Data.special_symbols),
                num_output_layers=hparams.Model.num_output_layers,
                separate_fix_arch=hparams.Model.separate_fix_arch,
                train_encoder=hparams.Train.train_backbone,
                train_pixel_decoder=hparams.Train.train_pixel_decoder,
                use_dino=hparams.Train.use_dino_pretrained_model,
                dropout=hparams.Train.dropout,
                dim_feedforward=hparams.Model.hidden_dim,
                parallel_arch=hparams.Model.parallel_arch,
                dorsal_source=hparams.Model.dorsal_source,
                num_encoder_layers=hparams.Model.n_enc_layers,
                output_centermap="centermap_pred" in hparams.Train.losses,
                output_saliency="saliency_pred" in hparams.Train.losses,
                output_target_map="target_map_pred" in hparams.Train.losses,
                transfer_learning_setting=hparams.Train.transfer_learn,
                project_queries=hparams.Train.project_queries,
                is_pretraining=False,
                output_feature_map_name=hparams.Model.output_feature_map_name,
            )
        checkpoint = self._hat_checkpoint_file()
        payload = _torch_load(checkpoint, self.torch)
        state = payload.get("model", payload) if isinstance(payload, dict) else None
        if not isinstance(state, dict):
            raise ExternalIntegrationError(f"HAT checkpoint has no model state: {checkpoint}")
        normalized = _normalize_hat_checkpoint_state_dict(state)
        result = model.load_state_dict(normalized, strict=False)
        missing = [
            key
            for key in getattr(result, "missing_keys", [])
            if not key.endswith("num_batches_tracked")
        ]
        unexpected = list(getattr(result, "unexpected_keys", []))
        if missing or unexpected:
            raise ExternalIntegrationError(
                "HAT checkpoint did not match the official architecture; "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        for parameter in model.parameters():
            parameter.requires_grad = False
        return model.eval().to(self.device)

    def _ensure_hat_assets(self) -> None:
        if self.checkpoint_path is None or not self.checkpoint_path.is_dir():
            raise ExternalIntegrationError(f"HAT checkpoint directory is missing: {self.checkpoint_path}")
        required = [
            "M2F_R50.pkl",
            "M2F_R50_MSDeformAttnPixelDecoder.pkl",
            str(self.adapter_config.get("hat_checkpoint", "HAT_FV.pt")),
        ]
        missing = [name for name in required if not (self.checkpoint_path / name).is_file()]
        if missing:
            raise ExternalIntegrationError(
                f"HAT checkpoint directory is missing files: {missing}"
            )

    def _absolute_backbone_config(self) -> Path:
        source_config = self.source_dir / "configs" / "resnet50.yaml"
        if self.checkpoint_path is None:
            raise ExternalIntegrationError("HAT checkpoint path is unresolved")
        target = (
            self.checkpoint_path.parent
            / "generated_configs"
            / "hma_resnet50_absolute.yaml"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        weight_path = (self.checkpoint_path / "M2F_R50.pkl").resolve().as_posix()
        lines = source_config.read_text(encoding="utf-8").splitlines()
        rewritten = []
        replaced = False
        for line in lines:
            if line.strip().startswith("WEIGHTS:"):
                indent = line[: len(line) - len(line.lstrip())]
                rewritten.append(f'{indent}WEIGHTS: "{weight_path}"')
                replaced = True
            else:
                rewritten.append(line)
        if not replaced:
            raise ExternalIntegrationError(f"HAT backbone config has no WEIGHTS field: {source_config}")
        target.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
        return target

    def _hat_checkpoint_file(self) -> Path:
        if self.checkpoint_path is None:
            raise ExternalIntegrationError("HAT checkpoint path is unresolved")
        return self.checkpoint_path / str(
            self.adapter_config.get("hat_checkpoint", "HAT_FV.pt")
        )

    def preprocess(self, images: list[Image.Image]) -> Any:
        torchvision = _require_module("torchvision")
        size = (int(self.hparams.Data.im_h), int(self.hparams.Data.im_w))
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize(size=size),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        return self.torch.stack([transform(image.convert("RGB")) for image in images]).to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        if not images:
            raise ExternalIntegrationError("HAT requires at least one image")
        tensor = self.preprocess(images)
        task_ids = self.torch.full(
            (len(images),),
            int(self.adapter_config.get("task_id", 0)),
            dtype=self.torch.long,
            device=self.device,
        )
        with self.torch.inference_mode():
            dorsal_embs, dorsal_pos, dorsal_mask, high_res_featmaps = self.model.encode(tensor)
            decode = self._decode_greedy(
                dorsal_embs=dorsal_embs,
                dorsal_pos=dorsal_pos,
                dorsal_mask=dorsal_mask,
                high_res_featmaps=high_res_featmaps,
                task_ids=task_ids,
            )
        feature_candidates = {
            "dorsal_embeddings": dorsal_embs.permute(1, 0, 2).contiguous().detach().clone(),
            "high_res_feature_map": high_res_featmaps[0].detach().clone(),
        }
        feature_candidates.update(decode["decoder_features"])
        missing = [layer for layer in self.layers if layer not in feature_candidates]
        if missing:
            raise ExternalIntegrationError(f"HAT latent layers not captured: {missing}")
        scanpaths = self._scanpaths(
            image_ids=image_ids,
            images=images,
            normalized_fixations=decode["normalized_fixations"],
            stop_trace=decode["stop_trace"],
        )
        resource = self._resource_allocation(
            normalized_fixations=decode["normalized_fixations"],
            stop_trace=decode["stop_trace"],
            task_ids=task_ids,
        )
        probe_steps = sorted(_hat_requested_probe_steps(self.layers))
        if probe_steps:
            threshold = float(
                self.adapter_config.get(
                    "terminate_threshold",
                    getattr(self.hparams.Data, "terminate_threshold", 0.75),
                )
            )
            resource["decoder_activity_mask"] = _hat_decoder_activity_mask(
                decode["stop_trace"],
                probe_steps,
                threshold=threshold,
            )
            resource["decoder_probe_steps"] = np.broadcast_to(
                np.asarray(probe_steps, dtype=np.int32)[None, :],
                (len(images), len(probe_steps)),
            ).copy()
        return ExternalBatchOutput(
            features={layer: feature_candidates[layer] for layer in self.layers},
            task_outputs={
                "conditional_next_fixation": decode["first_fixation_map"],
                "foveation_maps": decode["first_fixation_map"],
                "termination": decode["stop_trace"],
            },
            resource_allocation=resource,
            scanpaths=scanpaths,
        )

    def _decode_greedy(
        self,
        *,
        dorsal_embs: Any,
        dorsal_pos: Any,
        dorsal_mask: Any,
        high_res_featmaps: Any,
        task_ids: Any,
    ) -> dict[str, Any]:
        utils = importlib.import_module("common.utils")
        evaluation = importlib.import_module("hat.evaluation")
        pa = self.hparams.Data
        batch_size = int(task_ids.shape[0])
        max_fixations = int(
            self.adapter_config.get("max_fixations", min(6, int(pa.max_traj_length)))
        )
        requested_probe_steps = _hat_requested_probe_steps(self.layers)
        normalized_fixations = self.torch.zeros(batch_size, 1, 2).fill_(0.5)
        action_mask = evaluation.get_IOR_mask(
            np.ones(batch_size) * 0.5,
            np.ones(batch_size) * 0.5,
            int(pa.im_h),
            int(pa.im_w),
            int(pa.IOR_radius),
        ).to(self.device).bool()
        stop_values = []
        first_fixation_map = None
        latest_query: dict[str, Any] = {}
        latest_memory: dict[str, Any] = {}
        query_layers = list(
            getattr(self.model, "transformer_ffn_layers", [])
        )
        cross_layers = list(
            getattr(self.model, "transformer_cross_attention_layers_dorsal", [])
        )
        if requested_probe_steps and (not query_layers or not cross_layers):
            raise ExternalIntegrationError(
                "HAT decoder query/working-memory modules are unavailable"
            )
        handles = []
        if requested_probe_steps:
            handles.append(
                query_layers[-1].register_forward_hook(
                    lambda _module, _inputs, output: latest_query.__setitem__(
                        "value", _first_tensor(output).detach().clone()
                    )
                )
            )

            def capture_memory(_module: Any, inputs: Any) -> None:
                if len(inputs) < 2:
                    raise ExternalIntegrationError(
                        "HAT cross-attention did not receive working memory"
                    )
                latest_memory["value"] = _first_tensor(inputs[1]).detach().clone()

            handles.append(cross_layers[0].register_forward_pre_hook(capture_memory))
        decoder_features: dict[str, Any] = {}
        last_probe_step = max(
            max_fixations - 1,
            max(requested_probe_steps, default=-1),
        )
        try:
            for _step in range(last_probe_step + 1):
                latest_query.clear()
                latest_memory.clear()
                padding_mask = self.torch.zeros(
                    batch_size,
                    normalized_fixations.shape[1],
                    dtype=self.torch.bool,
                )
                ys, ys_high = utils.transform_fixations(
                    normalized_fixations,
                    padding_mask,
                    pa,
                    False,
                    return_highres=True,
                )
                out = self.model.decode_and_predict(
                    dorsal_embs.clone(),
                    dorsal_pos,
                    dorsal_mask,
                    high_res_featmaps,
                    ys.to(self.device),
                    None,
                    ys_high.to(self.device),
                    task_ids,
                )
                if _step in requested_probe_steps:
                    if "value" not in latest_query or "value" not in latest_memory:
                        raise ExternalIntegrationError(
                            f"HAT decoder state was not captured at trajectory step {_step}"
                        )
                    decoder_features[f"decoder_query.step_{_step}"] = (
                        latest_query["value"].permute(1, 0, 2).contiguous()
                    )
                    decoder_features[f"visual_working_memory.step_{_step}"] = (
                        latest_memory["value"].permute(1, 0, 2).contiguous()
                    )
                if _step >= max_fixations:
                    continue
                fixation_map = out["pred_fixation_map"]
                if first_fixation_map is None:
                    first_fixation_map = fixation_map.detach().clone()
                stop_values.append(out["pred_termination"].detach().reshape(batch_size))
                probability = fixation_map.reshape(batch_size, -1).clone()
                if bool(getattr(pa, "enforce_IOR", True)):
                    probability = probability.masked_fill(action_mask, 0)
                next_word = self.torch.argmax(probability, dim=1).detach().cpu()
                norm_y = (next_word // int(pa.im_w)).to(dtype=self.torch.float32) / float(pa.im_h)
                norm_x = (next_word % int(pa.im_w)).to(dtype=self.torch.float32) / float(pa.im_w)
                normalized_fixations = self.torch.cat(
                    [
                        normalized_fixations,
                        self.torch.stack([norm_x, norm_y], dim=1).unsqueeze(1),
                    ],
                    dim=1,
                )
                new_mask = evaluation.get_IOR_mask(
                    norm_x.numpy(),
                    norm_y.numpy(),
                    int(pa.im_h),
                    int(pa.im_w),
                    int(pa.IOR_radius),
                ).to(self.device).bool()
                action_mask = self.torch.logical_or(action_mask, new_mask)
        finally:
            for handle in handles:
                handle.remove()
        if first_fixation_map is None:
            raise ExternalIntegrationError("HAT decode produced no fixation map")
        return {
            "first_fixation_map": first_fixation_map,
            "normalized_fixations": normalized_fixations.to(self.device),
            "stop_trace": self.torch.stack(stop_values, dim=1),
            "decoder_features": decoder_features,
        }

    def _scanpaths(
        self,
        *,
        image_ids: list[str],
        images: list[Image.Image],
        normalized_fixations: Any,
        stop_trace: Any,
    ) -> list[dict[str, Any]]:
        values = normalized_fixations.detach().cpu().numpy()
        stops = stop_trace.detach().cpu().numpy()
        threshold = float(
            self.adapter_config.get(
                "terminate_threshold",
                getattr(self.hparams.Data, "terminate_threshold", 0.75),
            )
        )
        records: list[dict[str, Any]] = []
        for batch_index, image_id in enumerate(image_ids):
            width, height = images[batch_index].size
            stop_indices = np.where(stops[batch_index] > threshold)[0]
            predicted_steps = (
                int(stop_indices[0]) + 1 if len(stop_indices) else values.shape[1] - 1
            )
            fixations = []
            for step_index, (x_norm, y_norm) in enumerate(
                values[batch_index, : predicted_steps + 1]
            ):
                fixations.append(
                    {
                        "step": step_index,
                        "x": float(x_norm) * width,
                        "y": float(y_norm) * height,
                        "x_norm": float(x_norm),
                        "y_norm": float(y_norm),
                        "stop": bool(
                            step_index > 0
                            and stops[batch_index, step_index - 1] > threshold
                        ),
                    }
                )
            records.append(
                {
                    "image_id": str(image_id),
                    "model_id": self.model_id,
                    "condition": "freeview_initial_center_greedy",
                    "fixations": fixations,
                    "scanpath_length": len(fixations),
                }
            )
        return records

    def _resource_allocation(
        self,
        *,
        normalized_fixations: Any,
        stop_trace: Any,
        task_ids: Any,
    ) -> dict[str, Any]:
        values = normalized_fixations.detach().cpu().numpy()
        stops = stop_trace.detach().cpu().numpy()
        threshold = float(
            self.adapter_config.get(
                "terminate_threshold",
                getattr(self.hparams.Data, "terminate_threshold", 0.75),
            )
        )
        counts = []
        lengths = []
        for batch_index in range(values.shape[0]):
            stop_indices = np.where(stops[batch_index] > threshold)[0]
            predicted_steps = (
                int(stop_indices[0]) + 1 if len(stop_indices) else values.shape[1] - 1
            )
            counts.append(predicted_steps + 1)
            points = values[batch_index, : predicted_steps + 1]
            scaled = points * np.asarray(
                [float(self.hparams.Data.im_w), float(self.hparams.Data.im_h)],
                dtype=np.float32,
            )
            lengths.append(
                float(np.linalg.norm(np.diff(scaled, axis=0), axis=1).sum())
                if len(scaled) > 1
                else 0.0
            )
        fovea_area = np.pi * float(self.hparams.Data.IOR_radius) ** 2
        return {
            "fixation_count": np.asarray(counts, dtype=np.int32),
            "selected_glimpses": normalized_fixations,
            "stopping_behavior": (stop_trace > threshold).to(dtype=self.torch.uint8),
            "task_condition": task_ids.detach().cpu().to(dtype=self.torch.int32).numpy(),
            "high_resolution_sampled_area": np.asarray(
                [count * fovea_area for count in counts],
                dtype=np.float32,
            ),
            "scanpath_length": np.asarray(lengths, dtype=np.float32),
        }

    def profile_efficiency(
        self,
        images: list[Image.Image],
        *,
        warmup_runs: int = 5,
        measured_runs: int = 10,
        repeats: int = 5,
        min_repeats: int = 3,
        target_relative_ci_half_width: float | None = 0.05,
        benchmark_batch_size: int = 1,
        batch_metadata: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if not images:
            return {}
        timing = self._profile_latency(
            images,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            repeats=repeats,
            min_repeats=min_repeats,
            target_relative_ci_half_width=target_relative_ci_half_width,
            benchmark_batch_size=benchmark_batch_size,
            batch_metadata=batch_metadata,
        )
        return {
            **timing,
            "parameters": sum(int(parameter.numel()) for parameter in self.model.parameters()),
            "hardware": hardware_metadata(self.torch),
            "theoretical_flops": None,
            "realized_flops": None,
        }


class ScanDiffAdapter(ExternalModelAdapter):
    """Official seeded reverse-diffusion adapter with trajectory latents."""

    def load_model(self) -> Any:
        hydra = _require_module("hydra")
        _require_module("omegaconf")
        timm = _require_module("timm")
        timm_data = importlib.import_module("timm.data")
        config_dir = self.source_dir / "configs"
        if not config_dir.is_dir():
            raise ExternalIntegrationError(f"ScanDiff config directory missing: {config_dir}")
        if self.checkpoint_path is None:
            raise ExternalIntegrationError("ScanDiff checkpoint directory is required")
        self.publication_model_id = str(
            self.adapter_config.get("publication_model_id", self.model_config.get("publication_model_id", self.model_id))
        )
        self.scandiff_variant = (
            "visual_search"
            if "visual_search" in self.publication_model_id
            else "freeview"
        )
        self.checkpoint_name = self._checkpoint_name()
        checkpoint_file = self.checkpoint_path / self.checkpoint_name
        task_embeddings_file = self.checkpoint_path / "task_embeddings.npy"
        if not checkpoint_file.is_file():
            raise ExternalIntegrationError(f"ScanDiff checkpoint missing: {checkpoint_file}")
        if not task_embeddings_file.is_file():
            raise ExternalIntegrationError(
                f"ScanDiff task embeddings missing: {task_embeddings_file}"
            )
        global_hydra = hydra.core.global_hydra.GlobalHydra.instance()
        if global_hydra.is_initialized():
            global_hydra.clear()
        with hydra.initialize_config_dir(
            version_base="1.3",
            config_dir=str(config_dir),
            job_name="hma_scandiff_adapter",
        ):
            cfg = hydra.compose(config_name="demo")
        self.cfg = cfg
        self.scanpath_length = int(cfg.data.max_len)
        self.task_embeddings = np.load(task_embeddings_file, allow_pickle=True).item()
        model = hydra.utils.instantiate(cfg.model)
        checkpoint = _torch_load(checkpoint_file, self.torch)
        state_dict = checkpoint.get("model", checkpoint)
        model.load_state_dict(state_dict)
        model.position_ids = model.position_ids.to(self.device)
        condition_model_name = str(
            self.adapter_config.get(
                "condition_feature_model",
                "vit_base_patch14_reg4_dinov2.lvd142m",
            )
        )
        self.condition_input_size = int(
            self.adapter_config.get("condition_input_size", 518)
        )
        self.condition_skip_tokens = int(
            self.adapter_config.get("condition_skip_tokens", 5)
        )
        self.condition_model = timm.create_model(
            condition_model_name,
            pretrained=True,
            num_classes=0,
        ).eval().to(self.device)
        data_config = timm_data.resolve_model_data_config(self.condition_model)
        self.condition_transform = timm_data.create_transform(
            **data_config,
            is_training=False,
        )
        self._batch_rows: list[dict[str, str]] = []
        create_diffusion = importlib.import_module(
            "src.utils.create_diffusion"
        ).create_diffusion
        diffusion_cfg = cfg.get("diffusion")
        self.diffusion = create_diffusion(
            cfg,
            timestep_respacing="",
            diffusion_steps=int(diffusion_cfg.num_timesteps),
            noise_schedule=str(diffusion_cfg.noise_schedule),
            predict_xstart=bool(diffusion_cfg.predict_xstart),
        )
        return model.eval().to(self.device)

    def set_batch_metadata(self, rows: list[dict[str, str]]) -> None:
        self._batch_rows = [dict(row) for row in rows]

    def preprocess(self, images: list[Image.Image]) -> Any:
        tensors = []
        for image in images:
            resized = image.convert("RGB").resize(
                (self.condition_input_size, self.condition_input_size)
            )
            tensors.append(self.condition_transform(resized))
        if not tensors:
            raise ExternalIntegrationError("ScanDiff requires at least one image")
        tensor = self.torch.stack(tensors).to(self.device)
        with self.torch.inference_mode():
            features = _first_tensor(self.condition_model.forward_features(tensor))
        if features.ndim == 4:
            features = features.flatten(2).transpose(1, 2).contiguous()
        if features.ndim != 3:
            raise ExternalIntegrationError(
                f"ScanDiff DINOv2 condition features must be rank 3, got {tuple(features.shape)}"
            )
        if self.condition_skip_tokens > 0 and features.shape[1] > self.condition_skip_tokens:
            features = features[:, self.condition_skip_tokens :, :]
        return features.detach()

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        batch_size = len(images)
        image_features = self.preprocess(images)
        task_embedding, task_policy = self._task_embedding_batch(batch_size)
        features: dict[str, Any] = {}
        if "dinov2_condition_tokens" in self.layers:
            features["dinov2_condition_tokens"] = image_features.detach().clone()
        trajectory_aliases = {
            "trajectory.0pct": "0pct",
            "trajectory.33pct": "33pct",
            "trajectory.67pct": "67pct",
            "trajectory.100pct": "100pct",
            "dit.final_block.trajectory_0pct": "0pct",
            "dit.final_block.trajectory_33pct": "33pct",
            "dit.final_block.trajectory_67pct": "67pct",
            "dit.final_block.trajectory_100pct": "100pct",
        }
        trajectory_layers = [
            layer for layer in self.layers if layer in trajectory_aliases
        ]
        allowed_trajectory_layers = set(trajectory_aliases)
        unsupported = [
            layer
            for layer in self.layers
            if layer != "dinov2_condition_tokens" and layer not in allowed_trajectory_layers
        ]
        if unsupported:
            raise ExternalIntegrationError(
                "ScanDiff publication latents must come from the official diffusion "
                f"trajectory; unsupported={unsupported}"
            )
        blocks = list(getattr(self.model, "blocks", []))
        if trajectory_layers and not blocks:
            raise ExternalIntegrationError("ScanDiff final DiT block is unavailable")
        latest_final_block: dict[str, Any] = {}
        handles = []
        if trajectory_layers:
            handles.append(
                blocks[-1].register_forward_hook(
                    lambda _module, _inputs, output: latest_final_block.__setitem__(
                        "value", _first_tensor(output).detach().clone()
                    )
                )
            )
        diffusion_steps = int(self.diffusion.num_timesteps)
        anchor_indices = _normalized_diffusion_anchor_indices(diffusion_steps)
        anchor_labels = {
            anchor_indices[0]: "0pct",
            anchor_indices[1]: "33pct",
            anchor_indices[2]: "67pct",
            anchor_indices[3]: "100pct",
        }
        try:
            with _isolated_torch_seed(self.torch, self.device, self.seed):
                initial_noise = self.torch.randn(
                    batch_size,
                    self.scanpath_length,
                    int(self.model.scanpath_emb_size),
                    dtype=self.torch.float32,
                    device=self.device,
                )
                samples = None
                iterator = self.diffusion.p_sample_loop_progressive(
                    self.model,
                    initial_noise.shape,
                    noise=initial_noise,
                    clip_denoised=False,
                    model_kwargs={
                        "y": image_features,
                        "task_embedding": task_embedding,
                    },
                    progress=False,
                    device=self.device,
                )
                for trajectory_index, sample in enumerate(iterator):
                    anchor_label = anchor_labels.get(trajectory_index)
                    requested_at_anchor = [
                        layer
                        for layer in trajectory_layers
                        if trajectory_aliases[layer] == anchor_label
                    ]
                    if requested_at_anchor:
                        if "value" not in latest_final_block:
                            raise ExternalIntegrationError(
                                "ScanDiff final-block trajectory state was not captured"
                            )
                        for layer in requested_at_anchor:
                            features[layer] = latest_final_block["value"].detach().clone()
                    samples = sample["sample"]
                if samples is None:
                    raise ExternalIntegrationError("ScanDiff diffusion produced no samples")
                coords = self.model.get_coords_and_time(samples)
                validity = self.model.token_validity_predictor(samples).argmax(dim=-1)
                lengths = self.torch.cumprod(validity, dim=-1).sum(dim=-1)
        finally:
            for handle in handles:
                handle.remove()
        missing = [layer for layer in self.layers if layer not in features]
        if missing:
            raise ExternalIntegrationError(f"ScanDiff layers not captured: {missing}")
        scanpaths: list[dict[str, Any]] = []
        coords_np = coords.detach().cpu().numpy()
        lengths_np = lengths.detach().cpu().numpy()
        for index, image_id in enumerate(image_ids):
            length = max(1, int(lengths_np[index]))
            scanpaths.append(
                {
                    "image_id": image_id,
                    "condition": task_policy[index],
                    "latent_probe": "official_reverse_diffusion_trajectory",
                    "sampling_seed": self.seed,
                    "fixations": coords_np[index, :length, :].tolist(),
                }
            )
        resource = {
            "diffusion_steps": np.full(
                batch_size, diffusion_steps, dtype=np.int32
            ),
            "sampling_seed": np.full(batch_size, self.seed, dtype=np.int32),
            "scanpath_length": lengths.detach().cpu().to(dtype=self.torch.int32).numpy(),
            "task_condition": np.asarray(
                [1 if policy.startswith("target_category:") else 0 for policy in task_policy],
                dtype=np.int32,
            ),
            "scandiff_variant_code": np.full(
                batch_size,
                1 if self.scandiff_variant == "visual_search" else 0,
                dtype=np.int32,
            ),
        }
        return ExternalBatchOutput(
            features=features,
            logits=samples.detach(),
            task_outputs={},
            resource_allocation=resource,
            scanpaths=scanpaths,
        )

    def _checkpoint_name(self) -> str:
        if self.scandiff_variant == "visual_search":
            return str(
                self.adapter_config.get(
                    "visual_search_checkpoint",
                    "scandiff_visualsearch.pth",
                )
            )
        return str(
            self.adapter_config.get(
                "freeview_checkpoint",
                "scandiff_freeview.pth",
            )
        )

    def _task_embedding_batch(self, batch_size: int) -> tuple[Any, list[str]]:
        if self.scandiff_variant != "visual_search":
            return (
                self._task_embedding_for_key("").unsqueeze(0).repeat(batch_size, 1),
                ["freeview_empty_task_embedding"] * batch_size,
            )
        if len(self._batch_rows) != batch_size:
            raise ExternalIntegrationError(
                "ScanDiff visual search requires one metadata row with a real target "
                "category for every image"
            )
        embeddings = []
        policies = []
        rows = self._batch_rows[:batch_size]
        for index in range(batch_size):
            row = rows[index]
            target = str(row.get("target_category") or "").strip()
            if not target:
                raise ExternalIntegrationError(
                    f"ScanDiff visual-search row {index} has no target category"
                )
            if target not in self.task_embeddings:
                raise ExternalIntegrationError(
                    f"ScanDiff task embedding missing for target category {target!r}"
                )
            embeddings.append(self._task_embedding_for_key(target))
            policies.append(f"target_category:{target}")
        return self.torch.stack(embeddings, dim=0), policies

    def _task_embedding_for_key(self, key: str) -> Any:
        if key not in self.task_embeddings:
            raise ExternalIntegrationError(f"ScanDiff task embedding missing: {key!r}")
        return self.torch.as_tensor(
            self.task_embeddings[key],
            dtype=self.torch.float32,
            device=self.device,
        )

    def profile_efficiency(
        self,
        images: list[Image.Image],
        *,
        warmup_runs: int = 5,
        measured_runs: int = 10,
        repeats: int = 5,
        min_repeats: int = 3,
        target_relative_ci_half_width: float | None = 0.05,
        benchmark_batch_size: int = 1,
        batch_metadata: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        payload = super().profile_efficiency(
            images,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            repeats=repeats,
            min_repeats=min_repeats,
            target_relative_ci_half_width=target_relative_ci_half_width,
            benchmark_batch_size=benchmark_batch_size,
            batch_metadata=batch_metadata,
        )
        denoiser_parameters = sum(int(parameter.numel()) for parameter in self.model.parameters())
        conditioner_parameters = sum(
            int(parameter.numel()) for parameter in self.condition_model.parameters()
        )
        denoiser_trainable = sum(
            int(parameter.numel())
            for parameter in self.model.parameters()
            if bool(getattr(parameter, "requires_grad", False))
        )
        conditioner_trainable = sum(
            int(parameter.numel())
            for parameter in self.condition_model.parameters()
            if bool(getattr(parameter, "requires_grad", False))
        )
        payload.update(
            {
                "parameters": denoiser_parameters + conditioner_parameters,
                "trainable_parameters": denoiser_trainable + conditioner_trainable,
                "denoiser_parameters": denoiser_parameters,
                "conditioner_parameters": conditioner_parameters,
                "profile_scope": "official_dinov2_conditioner_plus_reverse_diffusion",
                "scandiff_checkpoint": self.checkpoint_name,
                "scandiff_variant": self.scandiff_variant,
                "latent_probe": "official_reverse_diffusion_trajectory",
            }
        )
        return payload


class DeepGazeIIEAdapter(ExternalModelAdapter):
    """DeepGaze IIE ensemble with a stable pre-one-channel hidden latent."""

    def load_model(self) -> Any:
        deepgaze = _require_module("deepgaze_pytorch")
        centerbias_path = Path(
            self.adapter_config.get(
                "centerbias_path",
                "data/precomputed/deepgaze/centerbias_mit1003.npy",
            )
        )
        if not centerbias_path.is_absolute():
            centerbias_path = Path.cwd() / centerbias_path
        if not centerbias_path.is_file():
            raise ExternalIntegrationError(
                f"DeepGaze center-bias asset is missing: {centerbias_path}"
            )
        self.centerbias_template = np.asarray(
            np.load(centerbias_path),
            dtype=np.float32,
        )
        model = deepgaze.DeepGazeIIE(pretrained=True)
        return model.eval().to(self.device)

    def run_batch(
        self,
        images: list[Image.Image],
        image_ids: list[str],
    ) -> ExternalBatchOutput:
        if not images:
            raise ExternalIntegrationError("DeepGaze requires at least one image")
        shapes = {(image.height, image.width) for image in images}
        if len(shapes) != 1:
            raise ExternalIntegrationError(
                "DeepGaze batches require images with a common spatial shape"
            )
        arrays = [
            np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
            for image in images
        ]
        tensor = self.torch.as_tensor(
            np.stack(arrays, axis=0),
            dtype=self.torch.float32,
            device=self.device,
        )
        height, width = next(iter(shapes))
        centerbias = _resize_log_density(
            self.centerbias_template,
            target_shape=(height, width),
        )
        centerbias_tensor = self.torch.as_tensor(
            np.repeat(centerbias[None], len(images), axis=0),
            dtype=self.torch.float32,
            device=self.device,
        )
        allowed_layers = {"ensemble_saliency_hidden"}
        unsupported = [layer for layer in self.layers if layer not in allowed_layers]
        if unsupported:
            raise ExternalIntegrationError(
                "DeepGaze IIE publication latents must be ensemble-wide pre-readout "
                f"features; unsupported={unsupported}"
            )
        hidden_by_component, expected_components, handles = (
            _register_deepgaze_saliency_hidden_hooks(
                list(self.model.models),
            )
        )
        try:
            with self.torch.inference_mode():
                log_density = self.model(tensor, centerbias_tensor)
        finally:
            for handle in handles:
                handle.remove()
        features: dict[str, Any] = {}
        if "ensemble_saliency_hidden" in self.layers:
            features["ensemble_saliency_hidden"] = _concatenate_deepgaze_hidden(
                hidden_by_component,
                expected_components,
                label="DeepGaze IIE",
            )
        probability = self.torch.exp(log_density)
        if probability.ndim == 4 and probability.shape[1] == 1:
            probability = probability[:, 0]
        return ExternalBatchOutput(
            features=features,
            task_outputs={"human_gaze_density": probability},
        )


class DeepGazeIIIAdapter(ExternalModelAdapter):
    """DeepGaze III conditional next-fixation and greedy scanpath adapter."""

    def load_model(self) -> Any:
        deepgaze = _require_module("deepgaze_pytorch")
        self.centerbias_template = _load_deepgaze_centerbias(self.adapter_config)
        self.history_length = int(self.adapter_config.get("history_length", 4))
        self.max_fixations = int(self.adapter_config.get("max_fixations", 6))
        if self.history_length != 4:
            raise ExternalIntegrationError(
                "DeepGaze III official scanpath encoder requires four history slots"
            )
        if self.max_fixations <= 0:
            raise ExternalIntegrationError("DeepGaze III max_fixations must be positive")
        model = deepgaze.DeepGazeIII(pretrained=True)
        return model.eval().to(self.device)

    def run_batch(
        self,
        images: list[Image.Image],
        image_ids: list[str],
    ) -> ExternalBatchOutput:
        tensor, centerbias_tensor, height, width = _deepgaze_inputs(
            images,
            torch_module=self.torch,
            device=self.device,
            centerbias_template=self.centerbias_template,
        )
        x_hist, y_hist = _initial_center_history(
            len(images),
            width=width,
            height=height,
            history_length=self.history_length,
            torch_module=self.torch,
            device=self.device,
        )
        allowed_layers = {
            "backbone_readout_input",
            "ensemble_saliency_hidden",
        }
        unsupported = [layer for layer in self.layers if layer not in allowed_layers]
        if unsupported:
            raise ExternalIntegrationError(
                "DeepGaze III publication latents exclude history-only and one-channel "
                f"readouts; unsupported={unsupported}"
            )
        hidden_by_component, expected_components, handles = (
            _register_deepgaze_saliency_hidden_hooks(
                [self.model],
            )
        )
        backbone_readout: dict[str, Any] = {}
        if "backbone_readout_input" in self.layers:
            first_network = self.model.saliency_networks[0]
            handles.append(
                first_network.register_forward_pre_hook(
                    lambda _module, inputs: backbone_readout.__setitem__(
                        "value", _first_tensor(inputs).detach().clone()
                    )
                )
            )
        try:
            with self.torch.inference_mode():
                log_density = self.model(
                    tensor,
                    centerbias_tensor,
                    x_hist=x_hist,
                    y_hist=y_hist,
                )
        finally:
            for handle in handles:
                handle.remove()
        features: dict[str, Any] = {}
        if "backbone_readout_input" in self.layers:
            if "value" not in backbone_readout:
                raise ExternalIntegrationError(
                    "DeepGaze III concatenated backbone readout was not captured"
                )
            features["backbone_readout_input"] = backbone_readout["value"]
        if "ensemble_saliency_hidden" in self.layers:
            features["ensemble_saliency_hidden"] = _concatenate_deepgaze_hidden(
                hidden_by_component,
                expected_components,
                label="DeepGaze III",
            )
        probability = self.torch.exp(log_density)
        if probability.ndim == 4 and probability.shape[1] == 1:
            probability = probability[:, 0]
        scanpaths, resource = _deepgaze_greedy_scanpaths(
            self.model,
            tensor,
            centerbias_tensor,
            image_ids=image_ids,
            width=width,
            height=height,
            history_length=self.history_length,
            max_fixations=self.max_fixations,
            torch_module=self.torch,
        )
        resource["history_length"] = np.full(
            len(images), self.history_length, dtype=np.int32
        )
        resource["initial_history_valid_mask"] = np.concatenate(
            [
                np.ones((len(images), 1), dtype=np.uint8),
                np.zeros(
                    (len(images), max(0, self.history_length - 1)),
                    dtype=np.uint8,
                ),
            ],
            axis=1,
        )
        return ExternalBatchOutput(
            features=features,
            task_outputs={"conditional_next_fixation": probability},
            resource_allocation=resource,
            scanpaths=scanpaths,
        )


class DeepGazeMSDBAdapter(ExternalModelAdapter):
    """DeepGaze MSDB saliency-density adapter with backbone/readout hooks."""

    def load_model(self) -> Any:
        deepgaze = _require_module("deepgaze_pytorch")
        self.centerbias_template = _load_deepgaze_centerbias(self.adapter_config)
        self.pixel_per_dva = float(self.adapter_config.get("pixel_per_dva", 21.7))
        dataset = self.adapter_config.get("dataset")
        self.dataset = None if dataset in (None, "", "none") else int(dataset)
        if self.pixel_per_dva <= 0:
            raise ExternalIntegrationError("DeepGaze MSDB pixel_per_dva must be positive")
        model = deepgaze.DeepGazeMSDB(pretrained=True)
        model = model.to(self.device)
        model.train(False)
        return model

    def run_batch(
        self,
        images: list[Image.Image],
        image_ids: list[str],
    ) -> ExternalBatchOutput:
        tensor, centerbias_tensor, _height, _width = _deepgaze_inputs(
            images,
            torch_module=self.torch,
            device=self.device,
            centerbias_template=self.centerbias_template,
        )
        features, handles = _register_feature_hooks(
            self.model,
            self.layers,
            label="DeepGaze MSDB",
        )
        try:
            with self.torch.inference_mode():
                log_density = self.model(
                    tensor,
                    centerbias_tensor,
                    pixel_per_dva=self.pixel_per_dva,
                    dataset=self.dataset,
                )
        finally:
            for handle in handles:
                handle.remove()
        probability = self.torch.exp(log_density)
        if probability.ndim == 4 and probability.shape[1] == 1:
            probability = probability[:, 0]
        return ExternalBatchOutput(
            features=features,
            task_outputs={"human_gaze_density": probability},
        )


class AdaptiveNNAdapter(ExternalModelAdapter):
    """Official AdaptiveNN-DeiT-S adapter exposing policy states and glimpses."""

    def load_model(self) -> Any:
        self._use_vendored_timm()
        dynamic_deit = importlib.import_module("models.dynamic_deitS")
        seq_len = int(self.adapter_config.get("seq_l", 4))
        model = dynamic_deit.dynamic_deitS(
            seq_len=seq_len,
            feature_in_chans=int(self.adapter_config.get("feature_in_chans", 384)),
            recover_n=int(self.adapter_config.get("recover_n", 5)),
            remaining_blocks=int(self.adapter_config.get("remaining_blocks", 4)),
            glance_input_size=int(self.adapter_config.get("glance_input_size", 112)),
            glance_net_depth=int(self.adapter_config.get("glance_net_depth", 12)),
            glance_net_mlp_ratio=float(self.adapter_config.get("glance_net_mlp_ratio", 4)),
            glance_net_drop_path=float(self.adapter_config.get("glance_net_drop_path", 0.1)),
            focus_patch_size=int(self.adapter_config.get("focus_patch_size", 112)),
            focus_net_reg_size=int(self.adapter_config.get("focus_net_reg_size", 160)),
            focus_net_depth=int(self.adapter_config.get("focus_net_depth", 12)),
            focus_net_mlp_ratio=float(self.adapter_config.get("focus_net_mlp_ratio", 4)),
            focus_net_drop_path=float(self.adapter_config.get("focus_net_drop_path", 0.1)),
            multi_cls_drop_path=float(self.adapter_config.get("multi_cls_drop_path", 0.1)),
            policy_net_hidden_chans=int(self.adapter_config.get("policy_net_hidden_chans", 128)),
            policy_net_kernel_size=int(self.adapter_config.get("policy_net_kernel_size", 3)),
            pretrained=False,
            num_classes=int(self.adapter_config.get("num_classes", 1000)),
        )
        _load_checkpoint(model, self.checkpoint_path, self.torch)
        return model.eval().to(self.device)

    def _use_vendored_timm(self) -> None:
        vendor_root = self.source_dir / "models"
        if not (vendor_root / "timm").is_dir():
            raise ExternalIntegrationError(
                f"AdaptiveNN vendored timm package is missing: {vendor_root / 'timm'}"
            )
        vendor_root_text = str(vendor_root)
        if vendor_root_text in sys.path:
            sys.path.remove(vendor_root_text)
        sys.path.insert(0, vendor_root_text)
        existing = sys.modules.get("timm")
        existing_path = Path(str(getattr(existing, "__file__", ""))) if existing else None
        if existing_path and vendor_root not in existing_path.parents:
            for name in list(sys.modules):
                if name == "timm" or name.startswith("timm."):
                    sys.modules.pop(name, None)
            for name in list(sys.modules):
                if name == "models.dynamic_deitS" or name.startswith("models.dynamic_deitS."):
                    sys.modules.pop(name, None)

    def preprocess(self, images: list[Image.Image]) -> Any:
        if (
            str(dict(self.model_config.get("preprocessing", {})).get("profile", ""))
            == "canonical_letterbox_14x14"
        ):
            return ExternalModelAdapter.preprocess(self, images)
        torch = self.torch
        torchvision = _require_module("torchvision")
        input_size = int(self.adapter_config.get("input_size", 288))
        crop_pct = float(self.adapter_config.get("crop_pct", 0.925))
        if crop_pct <= 0.0 or crop_pct > 1.0:
            raise ExternalIntegrationError("AdaptiveNN crop_pct must be in (0, 1]")
        resize_size = int(input_size / crop_pct)
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize(
                    resize_size,
                    interpolation=torchvision.transforms.InterpolationMode.BICUBIC,
                ),
                torchvision.transforms.CenterCrop(input_size),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    mean=self.adapter_config.get("mean", [0.485, 0.456, 0.406]),
                    std=self.adapter_config.get("std", [0.229, 0.224, 0.225]),
                ),
            ]
        )
        return torch.stack([transform(image.convert("RGB")) for image in images]).to(self.device)

    def run_batch(self, images: list[Image.Image], image_ids: list[str]) -> ExternalBatchOutput:
        torch = self.torch
        tensor = self.preprocess(images)
        seq_len = int(self.adapter_config.get("seq_l", 4))
        post_update_states: dict[int, Any] = {}
        handles = []
        classifier_steps = getattr(self.model, "policy_net_classifier_list", [])
        for step_index, module in enumerate(classifier_steps[:seq_len], start=1):
            handles.append(
                module.register_forward_pre_hook(
                    lambda _module, inputs, step=step_index: post_update_states.__setitem__(
                        step,
                        _first_tensor(inputs).detach().clone(),
                    )
                )
            )
        try:
            with torch.inference_mode():
                output = self.model(tensor, seq_l=seq_len, flag="forward_backbone")
        finally:
            for handle in handles:
                handle.remove()
        states = [state.detach().clone() for state in output.get("states", [])]
        focus_logits = [value.detach().clone() for value in output.get("x_focus", [])]
        glance_logits = [value.detach().clone() for value in output.get("x_glance", [])]
        actions = [value.detach().clone() for value in output.get("actions", [])]
        state_values = [
            value.detach().clone() for value in output.get("_state_values", [])
        ]
        if not states:
            raise ExternalIntegrationError("AdaptiveNN did not expose the pre-glimpse state")
        state_candidates = {
            "state_after_0": states[0],
            "state_after_1": post_update_states.get(1),
            "state_after_2": post_update_states.get(2),
            "state_after_4": post_update_states.get(4),
        }
        features: dict[str, Any] = {}
        for layer in self.layers:
            state = state_candidates.get(layer)
            if state is not None:
                features[layer] = _tokens_to_nchw(
                    state,
                    special_token_count=0,
                )
        focus_regression = None
        if "outputs_reg_focus_net" in output and output["outputs_reg_focus_net"] is not None:
            focus_regression = output["outputs_reg_focus_net"].detach().clone()
        missing = [layer for layer in self.layers if layer not in features]
        if missing:
            raise ExternalIntegrationError(f"AdaptiveNN layers not captured: {missing}")
        selected_glimpses = torch.stack(actions, dim=1) if actions else None
        resource: dict[str, Any] = {
            "fixation_count": np.full(len(images), len(actions), dtype=np.int32),
            "high_resolution_sampled_area": np.full(
                len(images),
                len(actions)
                * int(self.adapter_config.get("focus_patch_size", 112)) ** 2,
                dtype=np.int32,
            ),
        }
        if selected_glimpses is not None:
            resource["selected_glimpses"] = selected_glimpses
        if state_values:
            resource["policy_state_values"] = torch.stack(state_values, dim=1)
        scanpaths = self._scanpaths(
            image_ids=image_ids,
            images=images,
            actions=actions,
        )
        logits = focus_logits[-1] if focus_logits else (glance_logits[-1] if glance_logits else None)
        return ExternalBatchOutput(
            features=features,
            logits=logits,
            task_outputs={
                "selected_glimpse_map": selected_glimpses,
                "focus_regression": focus_regression,
            },
            resource_allocation=resource,
            scanpaths=scanpaths,
        )

    def _scanpaths(
        self,
        *,
        image_ids: list[str],
        images: list[Image.Image],
        actions: list[Any],
    ) -> list[dict[str, Any]]:
        if not actions:
            return []
        focus_patch_size = int(self.adapter_config.get("focus_patch_size", 112))
        stacked = self.torch.stack(actions, dim=1).detach().cpu().numpy()
        records: list[dict[str, Any]] = []
        for batch_index, image_id in enumerate(image_ids):
            width, height = images[batch_index].size
            fixations = []
            for step_index, action in enumerate(stacked[batch_index]):
                x_norm, y_norm = float(action[0]), float(action[1])
                fixations.append(
                    {
                        "step": step_index,
                        "x": x_norm * max(1, width - focus_patch_size),
                        "y": y_norm * max(1, height - focus_patch_size),
                        "x_norm": x_norm,
                        "y_norm": y_norm,
                        "patch_size": focus_patch_size,
                    }
                )
            records.append(
                {
                    "image_id": image_id,
                    "model_id": self.model_id,
                    "fixations": fixations,
                    "scanpath_length": len(fixations),
                }
            )
        return records


class SemBAAdapter(_AuditPendingAdapter):
    audit_message = (
        "SemBA execution is blocked until an official source, checkpoint, "
        "license, and callable inference API are published."
    )


class SemBAFastAdapter(_AuditPendingAdapter):
    audit_message = (
        "SemBA-FAST execution is blocked until an official source, checkpoint, "
        "license, and target-present/absent inference API are published."
    )


def build_adapter(
    class_path: str,
    **kwargs: Any,
) -> ExternalModelAdapter:
    module_name, separator, class_name = class_path.partition(":")
    if not separator:
        raise ValueError("Adapter path must use 'module:ClassName' syntax")
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, class_name)
    return adapter_class(**kwargs)


def adapter_class_available(class_path: str) -> bool:
    try:
        module_name, separator, class_name = class_path.partition(":")
        return bool(separator) and hasattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError):
        return False


def hardware_metadata(torch: Any) -> dict[str, Any]:
    metadata = {
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(getattr(torch.version, "cuda", None)),
    }
    if torch.cuda.is_available():
        metadata["device_name"] = str(torch.cuda.get_device_name(0))
        metadata["device_capability"] = list(torch.cuda.get_device_capability(0))
    else:
        metadata["device_name"] = "cpu"
    return metadata


def _install_legacy_torch_six_compatibility(torch: Any) -> None:
    """Provide symbols required by pinned pre-1.0 timm releases."""
    legacy = getattr(torch, "_six", None)
    if legacy is None:
        try:
            legacy = importlib.import_module("torch._six")
        except ImportError:
            return
        setattr(torch, "_six", legacy)
    if not hasattr(legacy, "container_abcs"):
        legacy.container_abcs = collections_abc
    if not hasattr(legacy, "string_classes"):
        legacy.string_classes = (str,)
    if not hasattr(legacy, "inf"):
        legacy.inf = float("inf")


def _install_pillow_legacy_resampling_compatibility() -> None:
    """Provide Pillow aliases required by Detectron2 0.6 on Pillow >= 10."""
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


@contextmanager
def _hat_detectron2_resnet_stage_compatibility(torch: Any) -> Any:
    """Adapt official HAT ResNet weights to the installed Detectron2 key names."""
    module_class = torch.nn.modules.module.Module
    original_load_state_dict = module_class.load_state_dict

    def compatible_load_state_dict(module: Any, state_dict: Any, *args: Any, **kwargs: Any) -> Any:
        if _hat_resnet_needs_stage_prefix_stripped(module, state_dict):
            state_dict = _strip_state_dict_prefix(state_dict, "stages.")
        return original_load_state_dict(module, state_dict, *args, **kwargs)

    module_class.load_state_dict = compatible_load_state_dict
    try:
        yield
    finally:
        module_class.load_state_dict = original_load_state_dict


def _hat_resnet_needs_stage_prefix_stripped(module: Any, state_dict: Any) -> bool:
    keys = [str(key) for key in state_dict.keys()]
    if not any(key.startswith("stages.res") for key in keys):
        return False
    child_names = set(getattr(module, "_modules", {}).keys())
    return {"stem", "res2", "res3", "res4", "res5"}.issubset(child_names)


def _strip_state_dict_prefix(state_dict: Any, prefix: str) -> Any:
    rewritten = OrderedDict()
    for key, value in state_dict.items():
        text = str(key)
        if text.startswith(prefix):
            text = text[len(prefix):]
        rewritten[text] = value
    metadata = getattr(state_dict, "_metadata", None)
    if metadata is not None:
        rewritten._metadata = metadata  # type: ignore[attr-defined]
    return rewritten


def _normalize_hat_checkpoint_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    normalized = OrderedDict()
    for key, value in state_dict.items():
        text = str(key)
        if text.startswith("module."):
            text = text[7:]
        if text.startswith("encoder.backbone.stages."):
            text = "encoder.backbone." + text[len("encoder.backbone.stages."):]
        normalized[text] = value
    return normalized


def _load_checkpoint(model: Any, path: Path | None, torch: Any) -> None:
    if path is None or not path.exists():
        raise ExternalIntegrationError(f"Checkpoint is not ready: {path}")
    payload = _torch_load(path, torch)
    if isinstance(payload, dict):
        for key in ("model", "state_dict"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict):
        raise ExternalIntegrationError("Checkpoint does not contain a state dictionary")
    normalized = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in payload.items()
    }
    result = model.load_state_dict(normalized, strict=False)
    missing = [
        key
        for key in getattr(result, "missing_keys", [])
        if not key.endswith("num_batches_tracked")
    ]
    unexpected = list(getattr(result, "unexpected_keys", []))
    if missing or unexpected:
        raise ExternalIntegrationError(
            "Checkpoint does not match the registered architecture; "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}"
        )


def _torch_load(path: Path, torch: Any) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        return torch.load(path, map_location="cpu")


def _require_module(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ExternalIntegrationError(
            f"Required external dependency '{name}' is not installed in this model environment"
        ) from exc


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _first_tensor(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value
    if isinstance(value, dict):
        for key in (
            "x_norm_patchtokens",
            "last_hidden_state",
            "x",
            "features",
            "logits",
        ):
            if key in value:
                return _first_tensor(value[key])
        for candidate in value.values():
            try:
                return _first_tensor(candidate)
            except ExternalIntegrationError:
                continue
    if isinstance(value, (tuple, list)) and value:
        return _first_tensor(value[0])
    if hasattr(value, "last_hidden_state"):
        return value.last_hidden_state
    raise ExternalIntegrationError(f"Could not identify tensor output in {type(value)!r}")


def _square_side(token_count: int) -> int:
    side = int(round(float(token_count) ** 0.5))
    if side * side != int(token_count):
        raise ExternalIntegrationError(
            f"Patch-token count must form a square grid, got {token_count}"
        )
    return side


def _tokens_to_nchw(
    tokens: Any,
    *,
    special_token_count: int,
    expected_patch_count: int | None = None,
) -> Any:
    """Remove non-spatial tokens and return an explicit NCHW patch map."""

    if getattr(tokens, "ndim", None) != 3:
        raise ExternalIntegrationError(
            f"Expected BNC token tensor, got shape {tuple(tokens.shape)}"
        )
    if special_token_count < 0 or special_token_count >= int(tokens.shape[1]):
        raise ExternalIntegrationError(
            f"Invalid special-token count {special_token_count} for {tuple(tokens.shape)}"
        )
    patches = tokens[:, special_token_count:, :]
    patch_count = int(patches.shape[1])
    if expected_patch_count is not None and patch_count != int(expected_patch_count):
        raise ExternalIntegrationError(
            f"Expected {expected_patch_count} patch tokens, got {patch_count}"
        )
    side = _square_side(patch_count)
    return patches.transpose(1, 2).reshape(
        int(patches.shape[0]), int(patches.shape[2]), side, side
    ).contiguous()


def _scatter_tokens_to_original_grid(
    tokens: Any,
    original_indices: Any,
    *,
    original_patch_count: int,
    special_token_count: int,
    append_mask_channel: bool,
) -> tuple[Any, Any]:
    """Scatter adaptive tokens into their immutable original patch coordinates."""

    if getattr(tokens, "ndim", None) != 3 or getattr(original_indices, "ndim", None) != 2:
        raise ExternalIntegrationError("Adaptive token scatter expects BNC tokens and BN indices")
    patches = tokens[:, special_token_count:, :]
    if tuple(patches.shape[:2]) != tuple(original_indices.shape):
        raise ExternalIntegrationError(
            "Adaptive token count does not match retained original-index count"
        )
    if int(original_indices.min().item()) < 0 or int(original_indices.max().item()) >= int(
        original_patch_count
    ):
        raise ExternalIntegrationError("Retained token index is outside the original grid")
    batch_size, _retained, channels = patches.shape
    dense = patches.new_zeros(batch_size, original_patch_count, channels)
    dense.scatter_(
        1,
        original_indices.unsqueeze(-1).expand(-1, -1, channels),
        patches,
    )
    mask = patches.new_zeros(batch_size, original_patch_count, 1)
    mask.scatter_(
        1,
        original_indices.unsqueeze(-1),
        patches.new_ones(batch_size, original_indices.shape[1], 1),
    )
    if append_mask_channel:
        dense = patches.new_tensor(1.0) * dense
        dense = _require_module("torch").cat([dense, mask], dim=2)
    grid = _tokens_to_nchw(
        dense,
        special_token_count=0,
        expected_patch_count=original_patch_count,
    )
    return grid, mask[:, :, 0].to(dtype=_require_module("torch").uint8)


def _reconstruct_tome_original_grid(
    tokens: Any,
    source_assignments: Any,
    *,
    original_patch_count: int,
    special_token_count: int,
) -> Any:
    """Broadcast each ToMe group embedding back to every original patch member."""

    if getattr(tokens, "ndim", None) != 3 or getattr(source_assignments, "ndim", None) != 3:
        raise ExternalIntegrationError(
            "ToMe reconstruction expects BNC tokens and BNO source assignments"
        )
    if tuple(tokens.shape[:2]) != tuple(source_assignments.shape[:2]):
        raise ExternalIntegrationError(
            "ToMe current-token count does not match source-assignment rows"
        )
    expected_original_tokens = special_token_count + int(original_patch_count)
    if int(source_assignments.shape[2]) != expected_original_tokens:
        raise ExternalIntegrationError(
            "ToMe source assignments do not cover the expected original tokens"
        )
    membership = source_assignments[
        :, :, special_token_count:expected_original_tokens
    ].to(dtype=tokens.dtype)
    membership_per_patch = membership.sum(dim=1)
    if not bool((membership_per_patch > 0).all().item()):
        raise ExternalIntegrationError(
            "ToMe source assignments leave at least one original patch unmapped"
        )
    reconstructed = _require_module("torch").einsum(
        "bto,btc->boc",
        membership,
        tokens,
    )
    reconstructed = reconstructed / membership_per_patch.unsqueeze(-1)
    return _tokens_to_nchw(
        reconstructed,
        special_token_count=0,
        expected_patch_count=original_patch_count,
    )


def _hat_requested_probe_steps(layers: list[str]) -> set[int]:
    steps: set[int] = set()
    valid_prefixes = ("decoder_query.step_", "visual_working_memory.step_")
    for layer in layers:
        for prefix in valid_prefixes:
            if layer.startswith(prefix):
                try:
                    step = int(layer.removeprefix(prefix))
                except ValueError as error:
                    raise ExternalIntegrationError(
                        f"Invalid HAT trajectory layer: {layer}"
                    ) from error
                if step < 0:
                    raise ExternalIntegrationError(
                        f"HAT trajectory step must be non-negative: {layer}"
                    )
                steps.add(step)
    return steps


def _hat_decoder_activity_mask(
    stop_trace: Any,
    probe_steps: list[int],
    *,
    threshold: float,
) -> Any:
    """Mark whether a fixed-horizon HAT probe precedes predicted termination.

    Decoder states are deliberately exported on a common fixed horizon so
    every image has the same tensor schema.  A state at step ``s`` is active
    only when none of the termination decisions from steps ``0..s-1`` crossed
    the official threshold; later tensors are counterfactual continuations and
    must be filtered or reported with this mask.
    """

    if getattr(stop_trace, "ndim", None) != 2:
        raise ExternalIntegrationError("HAT stop trace must be a [batch, step] tensor")
    if not np.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
        raise ExternalIntegrationError("HAT termination threshold must be in [0, 1]")
    masks = []
    for step in probe_steps:
        if step < 0:
            raise ExternalIntegrationError("HAT probe steps must be non-negative")
        if int(step) > int(stop_trace.shape[1]):
            raise ExternalIntegrationError(
                "HAT probe step exceeds the available fixed-horizon stop trace"
            )
        prior = stop_trace[:, : min(int(step), int(stop_trace.shape[1]))]
        if int(prior.shape[1]) == 0:
            active = stop_trace.new_ones(
                (int(stop_trace.shape[0]),),
                dtype=_require_module("torch").uint8,
            )
        else:
            active = ~(prior > float(threshold)).any(dim=1)
            active = active.to(dtype=_require_module("torch").uint8)
        masks.append(active)
    if not masks:
        return stop_trace.new_empty(
            (int(stop_trace.shape[0]), 0),
            dtype=_require_module("torch").uint8,
        )
    result = stop_trace.new_empty(
        (int(stop_trace.shape[0]), len(masks)),
        dtype=_require_module("torch").uint8,
    )
    for column, active in enumerate(masks):
        result[:, column] = active
    return result


def _normalized_diffusion_anchor_indices(num_steps: int) -> tuple[int, int, int, int]:
    if int(num_steps) < 4:
        raise ExternalIntegrationError(
            "ScanDiff needs at least four reverse-diffusion steps for trajectory anchors"
        )
    final_index = int(num_steps) - 1
    return (
        0,
        int(round(final_index * 0.33)),
        int(round(final_index * 0.67)),
        final_index,
    )


@contextmanager
def _isolated_torch_seed(torch_module: Any, device: str, seed: int):
    """Make one diffusion replicate deterministic without leaking RNG state."""

    cuda_devices: list[int] = []
    if str(device).startswith("cuda") and torch_module.cuda.is_available():
        parsed = torch_module.device(device)
        cuda_devices = [
            int(parsed.index)
            if parsed.index is not None
            else int(torch_module.cuda.current_device())
        ]
    with torch_module.random.fork_rng(devices=cuda_devices, enabled=True):
        torch_module.manual_seed(int(seed))
        if cuda_devices:
            torch_module.cuda.manual_seed_all(int(seed))
        yield


def _register_feature_hooks(
    model: Any,
    layers: list[str],
    *,
    label: str,
) -> tuple[dict[str, Any], list[Any]]:
    modules = dict(model.named_modules())
    features: dict[str, Any] = {}
    handles = []
    for layer in layers:
        if layer not in modules:
            raise ExternalIntegrationError(f"{label} layer not found: {layer}")
        handles.append(
            modules[layer].register_forward_hook(
                lambda _module, _inputs, output, name=layer: features.__setitem__(
                    name, _first_tensor(output).detach().clone()
                )
            )
        )
    return features, handles


def _register_deepgaze_saliency_hidden_hooks(
    mixture_models: list[Any],
) -> tuple[dict[tuple[int, int], Any], list[tuple[int, int]], list[Any]]:
    """Capture every ensemble component immediately before its 1-channel conv."""

    hidden_by_component: dict[tuple[int, int], Any] = {}
    expected_components: list[tuple[int, int]] = []
    handles = []
    for mixture_index, mixture in enumerate(mixture_models):
        networks = list(getattr(mixture, "saliency_networks", []))
        if not networks:
            raise ExternalIntegrationError(
                f"DeepGaze mixture {mixture_index} has no saliency networks"
            )
        for component_index, network in enumerate(networks):
            component_key = (mixture_index, component_index)
            expected_components.append(component_key)
            modules = dict(network.named_modules())
            conv2 = modules.get("conv2")
            if conv2 is None:
                raise ExternalIntegrationError(
                    "DeepGaze saliency component has no final conv2 readout"
                )
            handles.append(
                conv2.register_forward_pre_hook(
                    lambda _module, inputs, key=component_key: hidden_by_component.__setitem__(
                        key,
                        _first_tensor(inputs).detach().clone(),
                    )
                )
            )
    return hidden_by_component, expected_components, handles


def _concatenate_deepgaze_hidden(
    hidden_by_component: dict[tuple[int, int], Any],
    expected_components: list[tuple[int, int]],
    *,
    label: str,
) -> Any:
    missing = [key for key in expected_components if key not in hidden_by_component]
    if missing:
        raise ExternalIntegrationError(
            f"{label} ensemble hidden components were not captured: {missing[:8]}"
        )
    ordered = [hidden_by_component[key] for key in expected_components]
    spatial_shapes = {tuple(value.shape[2:]) for value in ordered}
    batch_sizes = {int(value.shape[0]) for value in ordered}
    if len(spatial_shapes) != 1 or len(batch_sizes) != 1:
        raise ExternalIntegrationError(
            f"{label} ensemble hidden maps do not share batch/spatial geometry"
        )
    return _require_module("torch").cat(ordered, dim=1)


def _load_deepgaze_centerbias(adapter_config: dict[str, Any]) -> np.ndarray:
    centerbias_path = Path(
        adapter_config.get(
            "centerbias_path",
            "data/precomputed/deepgaze/centerbias_mit1003.npy",
        )
    )
    if not centerbias_path.is_absolute():
        centerbias_path = Path.cwd() / centerbias_path
    if not centerbias_path.is_file():
        raise ExternalIntegrationError(
            f"DeepGaze center-bias asset is missing: {centerbias_path}"
        )
    return np.asarray(np.load(centerbias_path), dtype=np.float32)


def _deepgaze_inputs(
    images: list[Image.Image],
    *,
    torch_module: Any,
    device: str,
    centerbias_template: np.ndarray,
) -> tuple[Any, Any, int, int]:
    if not images:
        raise ExternalIntegrationError("DeepGaze requires at least one image")
    shapes = {(image.height, image.width) for image in images}
    if len(shapes) != 1:
        raise ExternalIntegrationError(
            "DeepGaze batches require images with a common spatial shape"
        )
    arrays = [
        np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
        for image in images
    ]
    tensor = torch_module.as_tensor(
        np.stack(arrays, axis=0),
        dtype=torch_module.float32,
        device=device,
    )
    height, width = next(iter(shapes))
    centerbias = _resize_log_density(
        centerbias_template,
        target_shape=(height, width),
    )
    centerbias_tensor = torch_module.as_tensor(
        np.repeat(centerbias[None], len(images), axis=0),
        dtype=torch_module.float32,
        device=device,
    )
    return tensor, centerbias_tensor, height, width


def _initial_center_history(
    batch_size: int,
    *,
    width: int,
    height: int,
    history_length: int,
    torch_module: Any,
    device: str,
) -> tuple[Any, Any]:
    x = torch_module.full(
        (batch_size, history_length),
        float("nan"),
        dtype=torch_module.float32,
        device=device,
    )
    y = torch_module.full(
        (batch_size, history_length),
        float("nan"),
        dtype=torch_module.float32,
        device=device,
    )
    x[:, 0] = float((width - 1) / 2.0)
    y[:, 0] = float((height - 1) / 2.0)
    return x, y


def _deepgaze_greedy_scanpaths(
    model: Any,
    tensor: Any,
    centerbias_tensor: Any,
    *,
    image_ids: list[str],
    width: int,
    height: int,
    history_length: int,
    max_fixations: int,
    torch_module: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    x_hist, y_hist = _initial_center_history(
        len(image_ids),
        width=width,
        height=height,
        history_length=history_length,
        torch_module=torch_module,
        device=str(tensor.device),
    )
    scanpaths = [
        {
            "image_id": str(image_id),
            "seed": 0,
            "condition": "initial_center_greedy",
            "fixations": [],
        }
        for image_id in image_ids
    ]
    for _step in range(max_fixations):
        with torch_module.inference_mode():
            log_density = model(
                tensor,
                centerbias_tensor,
                x_hist=x_hist,
                y_hist=y_hist,
            )
        if log_density.ndim == 4 and log_density.shape[1] == 1:
            log_density = log_density[:, 0]
        flat = log_density.reshape(log_density.shape[0], -1)
        indices = torch_module.argmax(flat, dim=1)
        next_y = (indices // width).to(dtype=torch_module.float32)
        next_x = (indices % width).to(dtype=torch_module.float32)
        for row_index, record in enumerate(scanpaths):
            record["fixations"].append(
                {
                    "x": float(next_x[row_index].detach().cpu().item()),
                    "y": float(next_y[row_index].detach().cpu().item()),
                    "duration": None,
                }
            )
        x_hist = torch_module.cat([next_x[:, None], x_hist[:, :-1]], dim=1)
        y_hist = torch_module.cat([next_y[:, None], y_hist[:, :-1]], dim=1)
    resource = {
        "fixation_count": np.full(len(image_ids), max_fixations, dtype=np.int32),
        "stopping_behavior": np.zeros(len(image_ids), dtype=np.uint8),
        "scanpath_length": np.asarray(
            [
                _scanpath_length_pixels(record["fixations"])
                for record in scanpaths
            ],
            dtype=np.float32,
        ),
        "total_cost_per_image_task": np.full(
            len(image_ids), max_fixations, dtype=np.float32
        ),
    }
    return scanpaths, resource


def _scanpath_length_pixels(fixations: list[dict[str, Any]]) -> float:
    if len(fixations) < 2:
        return 0.0
    points = np.asarray(
        [[float(row["x"]), float(row["y"])] for row in fixations],
        dtype=np.float32,
    )
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _profile_flops(model: Any, tensor: Any) -> dict[str, Any]:
    try:
        analysis_class = importlib.import_module("fvcore.nn").FlopCountAnalysis
        analysis = analysis_class(model, tensor)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        total = int(analysis.total())
        unsupported = {
            str(key): int(value)
            for key, value in analysis.unsupported_ops().items()
        }
        uncalled = sorted(str(value) for value in analysis.uncalled_modules())
        return {
            "total_flops": total,
            "unsupported_ops": unsupported,
            "uncalled_modules": uncalled,
        }
    except (ImportError, RuntimeError, TypeError, ValueError):
        return {
            "total_flops": None,
            "unsupported_ops": {},
            "uncalled_modules": [],
        }


def _resize_log_density(
    values: np.ndarray,
    *,
    target_shape: tuple[int, int],
) -> np.ndarray:
    try:
        scipy_ndimage = importlib.import_module("scipy.ndimage")
        resized = scipy_ndimage.zoom(
            values,
            (
                target_shape[0] / values.shape[0],
                target_shape[1] / values.shape[1],
            ),
            order=0,
            mode="nearest",
        )
    except ImportError:
        image = Image.fromarray(np.asarray(values, dtype=np.float32), mode="F")
        resized = np.asarray(
            image.resize(
                (target_shape[1], target_shape[0]),
                Image.Resampling.NEAREST,
            ),
            dtype=np.float32,
        )
    maximum = float(np.max(resized))
    log_normalizer = maximum + float(np.log(np.sum(np.exp(resized - maximum))))
    return np.asarray(resized - log_normalizer, dtype=np.float32)
