"""Config-driven image preprocessing for torch vision models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from hma.utils.device import resolve_device


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class LetterboxGeometry:
    """Exact complete-FOV affine shared by images, maps, and fixation points."""

    original_height: int
    original_width: int
    canvas_height: int
    canvas_width: int
    resized_height: int
    resized_width: int
    # ``scale`` is the requested isotropic continuous scale.  Integer raster
    # dimensions can realize it slightly differently on the two axes, so the
    # exact image/map affine is recorded separately below.
    scale: float
    scale_y: float
    scale_x: float
    offset_y: int
    offset_x: int

    @property
    def affine_xy(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            (self.scale_x, 0.0, float(self.offset_x)),
            (0.0, self.scale_y, float(self.offset_y)),
        )


@dataclass(frozen=True)
class ResizeCropGeometry:
    """Exact resize/center-crop affine for checkpoint-native preprocessing."""

    original_height: int
    original_width: int
    canvas_height: int
    canvas_width: int
    resized_height: int
    resized_width: int
    scale_y: float
    scale_x: float
    crop_y: int
    crop_x: int

    @property
    def affine_xy(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            (self.scale_x, 0.0, float(-self.crop_x)),
            (0.0, self.scale_y, float(-self.crop_y)),
        )


def compute_resize_crop_geometry(
    original_shape: tuple[int, int],
    canvas_shape: tuple[int, int],
    *,
    resize_short_side: int | None = None,
    direct_resize: bool = False,
) -> ResizeCropGeometry:
    """Compute the affine used by direct resize or resize-short-side/center-crop."""

    original_height, original_width = (int(value) for value in original_shape)
    canvas_height, canvas_width = (int(value) for value in canvas_shape)
    if min(original_height, original_width, canvas_height, canvas_width) <= 0:
        raise ValueError("Image and canvas dimensions must be positive")
    if direct_resize:
        resized_height, resized_width = canvas_height, canvas_width
    else:
        short_side = int(resize_short_side or min(canvas_height, canvas_width))
        if short_side <= 0:
            raise ValueError("resize_short_side must be positive")
        if original_width <= original_height:
            resized_width = short_side
            resized_height = int(short_side * original_height / original_width)
        else:
            resized_height = short_side
            resized_width = int(short_side * original_width / original_height)
        resized_height = max(canvas_height, resized_height)
        resized_width = max(canvas_width, resized_width)
    crop_x = int(round((resized_width - canvas_width) / 2.0))
    crop_y = int(round((resized_height - canvas_height) / 2.0))
    return ResizeCropGeometry(
        original_height=original_height,
        original_width=original_width,
        canvas_height=canvas_height,
        canvas_width=canvas_width,
        resized_height=resized_height,
        resized_width=resized_width,
        scale_y=resized_height / float(original_height),
        scale_x=resized_width / float(original_width),
        crop_y=crop_y,
        crop_x=crop_x,
    )


def compute_letterbox_geometry(
    original_shape: tuple[int, int],
    canvas_shape: tuple[int, int],
) -> LetterboxGeometry:
    """Compute a deterministic isotropic complete-image letterbox transform."""
    original_height, original_width = (int(value) for value in original_shape)
    canvas_height, canvas_width = (int(value) for value in canvas_shape)
    if min(original_height, original_width, canvas_height, canvas_width) <= 0:
        raise ValueError("Image and canvas dimensions must be positive")
    scale = min(
        canvas_width / float(original_width),
        canvas_height / float(original_height),
    )
    resized_width = min(canvas_width, max(1, int(round(original_width * scale))))
    resized_height = min(canvas_height, max(1, int(round(original_height * scale))))
    offset_x = (canvas_width - resized_width) // 2
    offset_y = (canvas_height - resized_height) // 2
    return LetterboxGeometry(
        original_height=original_height,
        original_width=original_width,
        canvas_height=canvas_height,
        canvas_width=canvas_width,
        resized_height=resized_height,
        resized_width=resized_width,
        scale=scale,
        scale_y=resized_height / float(original_height),
        scale_x=resized_width / float(original_width),
        offset_y=offset_y,
        offset_x=offset_x,
    )


def letterbox_image(
    image: Image.Image,
    canvas_shape: tuple[int, int],
    *,
    fill_rgb: tuple[int, int, int] | None = None,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> tuple[Image.Image, LetterboxGeometry]:
    """Preserve the full image using isotropic mean-colour letterboxing."""
    rgb = image.convert("RGB")
    geometry = compute_letterbox_geometry(
        (rgb.height, rgb.width),
        canvas_shape,
    )
    if fill_rgb is None:
        pixels = np.asarray(rgb, dtype=np.float64)
        values = np.rint(np.mean(pixels, axis=(0, 1))).clip(0, 255).astype(np.uint8)
        fill_rgb = tuple(int(value) for value in values)
    resized = rgb.resize(
        (geometry.resized_width, geometry.resized_height),
        resample=resample,
    )
    canvas = Image.new(
        "RGB",
        (geometry.canvas_width, geometry.canvas_height),
        color=fill_rgb,
    )
    canvas.paste(resized, (geometry.offset_x, geometry.offset_y))
    return canvas, geometry


def transform_fixation_points(
    points_xy: Any,
    geometry: LetterboxGeometry,
    *,
    clip: bool = False,
) -> np.ndarray:
    """Apply the exact image letterbox affine to Nx2 fixation coordinates."""
    points = np.asarray(points_xy, dtype=np.float64)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Fixation points must be an Nx2 x/y array")
    result = points.copy()
    result[:, 0] = result[:, 0] * geometry.scale_x + geometry.offset_x
    result[:, 1] = result[:, 1] * geometry.scale_y + geometry.offset_y
    if clip:
        result[:, 0] = np.clip(result[:, 0], 0, geometry.canvas_width - 1)
        result[:, 1] = np.clip(result[:, 1], 0, geometry.canvas_height - 1)
    return result.astype(np.float32, copy=False)


def letterbox_spatial_map(
    spatial_map: Any,
    geometry: LetterboxGeometry,
    *,
    normalize: bool = False,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
) -> np.ndarray:
    """Apply the same discrete geometry to a scalar spatial map."""
    values = np.asarray(spatial_map, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Spatial map must be two-dimensional")
    if values.shape != (geometry.original_height, geometry.original_width):
        raise ValueError(
            "Spatial map shape does not match the letterbox source geometry"
        )
    source = Image.fromarray(values, mode="F")
    resized = source.resize(
        (geometry.resized_width, geometry.resized_height),
        resample=resample,
    )
    canvas = np.zeros(
        (geometry.canvas_height, geometry.canvas_width),
        dtype=np.float32,
    )
    canvas[
        geometry.offset_y : geometry.offset_y + geometry.resized_height,
        geometry.offset_x : geometry.offset_x + geometry.resized_width,
    ] = np.asarray(resized, dtype=np.float32)
    if normalize:
        total = float(np.sum(canvas))
        if total > 0.0:
            canvas /= total
    return canvas


def transform_resize_crop_points(
    points_xy: Any,
    geometry: ResizeCropGeometry,
    *,
    clip: bool = False,
) -> np.ndarray:
    """Apply an exact checkpoint-native resize/crop affine to fixation points."""

    points = np.asarray(points_xy, dtype=np.float64)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Fixation points must be an Nx2 x/y array")
    result = points.copy()
    result[:, 0] = result[:, 0] * geometry.scale_x - geometry.crop_x
    result[:, 1] = result[:, 1] * geometry.scale_y - geometry.crop_y
    if clip:
        result[:, 0] = np.clip(result[:, 0], 0, geometry.canvas_width - 1)
        result[:, 1] = np.clip(result[:, 1], 0, geometry.canvas_height - 1)
    return result.astype(np.float32, copy=False)


def resize_crop_spatial_map(
    spatial_map: Any,
    geometry: ResizeCropGeometry,
    *,
    normalize: bool = False,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
) -> np.ndarray:
    """Apply the same native resize/center-crop geometry to a scalar map."""

    values = np.asarray(spatial_map, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Spatial map must be two-dimensional")
    if values.shape != (geometry.original_height, geometry.original_width):
        raise ValueError(
            "Spatial map shape does not match the resize/crop source geometry"
        )
    resized = Image.fromarray(values, mode="F").resize(
        (geometry.resized_width, geometry.resized_height),
        resample=resample,
    )
    array = np.asarray(resized, dtype=np.float32)
    canvas = array[
        geometry.crop_y : geometry.crop_y + geometry.canvas_height,
        geometry.crop_x : geometry.crop_x + geometry.canvas_width,
    ].copy()
    if canvas.shape != (geometry.canvas_height, geometry.canvas_width):
        raise ValueError("Resize/crop geometry produced an incomplete canvas")
    if normalize:
        total = float(np.sum(canvas))
        if total > 0.0:
            canvas /= total
    return canvas


def spatial_tensor_to_nchw(
    tensor: Any,
    *,
    topology: str,
    remove_prefix_tokens: int = 0,
    target_shape: tuple[int, int] = (14, 14),
) -> Any:
    """Canonicalize a spatial tensor to patch-only NCHW and a fixed grid.

    This utility uses torch tensors because exported model features are torch
    tensors.  It performs no model execution and is deterministic.
    """
    torch = _require_torch()
    values = tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(tensor)
    layout = str(topology).lower()
    if layout == "nchw":
        if values.ndim != 4:
            raise ValueError("NCHW features must have four dimensions")
        result = values
    elif layout == "nhwc" or layout == "bhwc":
        if values.ndim != 4:
            raise ValueError("NHWC features must have four dimensions")
        result = values.permute(0, 3, 1, 2)
    elif layout in {"bnc", "adaptive_bnc", "bnc_unrolled"}:
        if values.ndim != 3:
            raise ValueError("BNC features must have three dimensions")
        if remove_prefix_tokens < 0 or remove_prefix_tokens >= values.shape[1]:
            raise ValueError("Invalid special-token prefix count")
        tokens = values[:, int(remove_prefix_tokens) :, :]
        side = int(round(float(tokens.shape[1]) ** 0.5))
        if side * side != int(tokens.shape[1]):
            raise ValueError(
                "Patch-token count is not square after special-token removal; "
                "adaptive or hierarchical tensors require source-faithful reconstruction"
            )
        result = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], side, side)
    else:
        raise ValueError(f"Unsupported spatial tensor topology: {topology}")
    desired = (int(target_shape[0]), int(target_shape[1]))
    if tuple(result.shape[-2:]) != desired:
        result = torch.nn.functional.interpolate(
            result.float(),
            size=desired,
            mode="bilinear",
            align_corners=False,
        )
    return result.contiguous()


def preprocess_image_for_model(
    image: Any,
    config: dict[str, Any] | None = None,
    device: str | None = None,
) -> Any:
    """Convert a PIL/NumPy/tensor image to a normalized BxCxHxW torch tensor."""
    torch = _require_torch()
    preprocessing = dict((config or {}).get("preprocessing", {}))
    target_size = _parse_input_size(preprocessing.get("input_size", [224, 224]))
    resolved_device = resolve_device(device or (config or {}).get("device", "auto"))

    tensor = _image_to_tensor(image, torch)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 4:
        raise ValueError(f"Expected image tensor with 3 or 4 dimensions, got {tensor.shape}")

    tensor = tensor.to(device=resolved_device, dtype=torch.float32)
    if target_size is not None and tuple(tensor.shape[-2:]) != target_size:
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

    mean = _parse_normalization_values(preprocessing.get("mean", "imagenet"), IMAGENET_MEAN)
    std = _parse_normalization_values(preprocessing.get("std", "imagenet"), IMAGENET_STD)
    if mean is not None and std is not None:
        mean_tensor = torch.as_tensor(mean, dtype=tensor.dtype, device=tensor.device).view(1, -1, 1, 1)
        std_tensor = torch.as_tensor(std, dtype=tensor.dtype, device=tensor.device).view(1, -1, 1, 1)
        tensor = (tensor - mean_tensor) / std_tensor.clamp_min(1e-8)

    return tensor


def _image_to_tensor(image: Any, torch: Any) -> Any:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(np.moveaxis(array, -1, 0))

    if isinstance(image, torch.Tensor):
        tensor = image.detach().clone()
        if not torch.is_floating_point(tensor):
            tensor = tensor.float()
        if tensor.max().detach().item() > 1.0:
            tensor = tensor / 255.0
        return _ensure_channel_first(tensor, torch)

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=2)
    if array.ndim == 3 and array.shape[-1] == 3:
        array = np.moveaxis(array, -1, 0)
    elif array.ndim == 3 and array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    elif array.ndim == 3 and array.shape[0] != 3:
        raise ValueError(f"Expected HxWxC or CxHxW image array, got {array.shape}")

    tensor = torch.as_tensor(array, dtype=torch.float32)
    if float(np.nanmax(array)) > 1.0:
        tensor = tensor / 255.0
    return tensor


def _ensure_channel_first(tensor: Any, torch: Any) -> Any:
    if tensor.ndim == 3:
        if tensor.shape[0] == 1:
            return tensor.repeat(3, 1, 1)
        if tensor.shape[0] == 3:
            return tensor
        if tensor.shape[-1] == 1:
            return tensor.permute(2, 0, 1).repeat(3, 1, 1)
        if tensor.shape[-1] == 3:
            return tensor.permute(2, 0, 1)
    if tensor.ndim == 4:
        if tensor.shape[1] == 1:
            return tensor.repeat(1, 3, 1, 1)
        if tensor.shape[1] == 3:
            return tensor
        if tensor.shape[-1] == 1:
            return tensor.permute(0, 3, 1, 2).repeat(1, 3, 1, 1)
        if tensor.shape[-1] == 3:
            return tensor.permute(0, 3, 1, 2)
    raise ValueError(f"Expected image tensor in CHW/HWC/BCHW/BHWC format, got {tuple(tensor.shape)}")


def _parse_input_size(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        return (value, value)
    if len(value) != 2:
        raise ValueError("preprocessing.input_size must be an int or length-2 sequence")
    height, width = value
    return (int(height), int(width))


def _parse_normalization_values(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float] | None:
    if value is None or value == "none":
        return None
    if value == "imagenet":
        return default
    if len(value) != 3:
        raise ValueError("preprocessing mean/std values must have three channels")
    return tuple(float(channel) for channel in value)


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for model preprocessing. Install model extras with "
            '`pip install -e ".[models]"` or `uv pip install -e ".[models]"`.'
        ) from exc
    return torch
