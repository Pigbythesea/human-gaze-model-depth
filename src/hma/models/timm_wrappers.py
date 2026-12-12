"""Wrappers for image models provided by timm."""

from __future__ import annotations

import importlib
import math
from typing import Any

from hma.models.base import BaseModelWrapper


class TimmModelWrapper(BaseModelWrapper):
    """Thin wrapper around a timm image model."""

    def __init__(
        self,
        model_name: str,
        pretrained: bool = False,
        eval_mode: bool = True,
        features_only: bool = False,
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.eval_mode = eval_mode
        self.features_only = features_only

        try:
            timm = importlib.import_module("timm")
        except ImportError as exc:
            raise ImportError(
                "timm is required for TimmModelWrapper. Install model extras with "
                '`pip install -e ".[models]"` or `uv pip install -e ".[models]"`.'
            ) from exc

        create_kwargs = dict(kwargs)
        if features_only:
            create_kwargs["features_only"] = True
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            **create_kwargs,
        )

        if eval_mode and hasattr(self.model, "eval"):
            self.model.eval()

    def forward(self, images: Any) -> Any:
        """Run the wrapped model."""
        return self.model(images)

    def get_features(self, images: Any, layers: list[str] | None = None) -> Any:
        """Return model features when the wrapped model exposes them."""
        if layers and layers != ["embedding"]:
            return self._get_named_layer_features(images, layers)
        if hasattr(self.model, "forward_features"):
            return self.model.forward_features(images)
        return self.forward(images)

    def get_last_logits(self, images: Any) -> Any:
        """Return final logits from the wrapped model."""
        return self.forward(images)

    @property
    def metadata(self) -> dict[str, Any]:
        """Return model name and parameter count."""
        return {
            "model_name": self.model_name,
            "parameter_count": _count_parameters(self.model),
        }

    def _get_named_layer_features(self, images: Any, layers: list[str]) -> dict[str, Any]:
        modules = dict(_named_modules(self.model))
        missing = [layer for layer in layers if layer not in modules]
        if missing:
            available = ", ".join(sorted(modules)[:20])
            raise ValueError(
                f"Unknown timm layer(s): {missing}. Available module names include: {available}"
            )

        features: dict[str, Any] = {}
        handles = []

        def capture(layer_name: str):
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                features[layer_name] = _publication_spatial_output(
                    output,
                    model=self.model,
                    model_name=self.model_name,
                    layer_name=layer_name,
                )

            return hook

        for layer in layers:
            register = getattr(modules[layer], "register_forward_hook", None)
            if not callable(register):
                raise TypeError(f"Layer '{layer}' does not support forward hooks")
            handles.append(register(capture(layer)))

        try:
            self.forward(images)
        finally:
            for handle in handles:
                remove = getattr(handle, "remove", None)
                if callable(remove):
                    remove()

        missing_outputs = [layer for layer in layers if layer not in features]
        if missing_outputs:
            raise RuntimeError(
                f"Forward hooks did not capture outputs for layer(s): {missing_outputs}"
            )
        return features


def _count_parameters(model: Any) -> int:
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return 0

    total = 0
    for parameter in parameters():
        numel = getattr(parameter, "numel", None)
        if callable(numel):
            total += int(numel())
    return total


def _named_modules(model: Any) -> list[tuple[str, Any]]:
    named_modules = getattr(model, "named_modules", None)
    if callable(named_modules):
        return [(name, module) for name, module in named_modules() if name]
    return []


def _publication_spatial_output(
    output: Any,
    *,
    model: Any,
    model_name: str,
    layer_name: str,
) -> Any:
    """Convert publication ViT block tokens to patch-only spatial feature maps.

    The Paper 1 ViT, DeiT, DINOv2, and OpenCLIP/ImageNet-finetuned
    checkpoints all expose post-block tensors in ``[B, N, C]`` form.  Their
    prefix tokens are not image locations and therefore must not enter the
    spatial encoding analysis.  Rank-4 outputs from convolutional and
    hierarchical timm models are deliberately left untouched here.
    """

    if not _is_publication_vit(model_name):
        return output

    shape = getattr(output, "shape", None)
    if shape is None or len(shape) != 3:
        return output

    batch, token_count, channels = (int(value) for value in shape)
    prefix_tokens = _num_prefix_tokens(model)
    patch_count = token_count - prefix_tokens
    side = math.isqrt(patch_count)
    if patch_count <= 0 or side * side != patch_count:
        raise ValueError(
            f"Cannot spatialize {model_name}:{layer_name}: captured {token_count} "
            f"tokens with {prefix_tokens} prefix token(s), leaving "
            f"{patch_count} non-square patch tokens."
        )

    patches = output[:, prefix_tokens:, :]
    return patches.permute(0, 2, 1).reshape(batch, channels, side, side).contiguous()


def _is_publication_vit(model_name: str) -> bool:
    """Return whether a timm checkpoint belongs to the Paper 1 ViT lineage."""

    architecture = str(model_name).lower().split(".", 1)[0]
    return architecture.startswith(("vit_", "deit_"))


def _num_prefix_tokens(model: Any) -> int:
    """Read timm's authoritative prefix-token count for a ViT checkpoint."""

    value = getattr(model, "num_prefix_tokens", None)
    if value is None:
        raise ValueError(
            "A publication ViT checkpoint must expose timm's num_prefix_tokens "
            "metadata so special-token removal is explicit."
        )
    prefix_tokens = int(value)
    if prefix_tokens < 0:
        raise ValueError("num_prefix_tokens must be non-negative")
    return prefix_tokens
