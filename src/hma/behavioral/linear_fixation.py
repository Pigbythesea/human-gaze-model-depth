"""Spatially local linear fixation-density probe used by Paper 1 v1.

The probe is deliberately nested around an image-independent spatial prior:

    p(y | image, group) = softmax(log q_train(y | group) + w_group.T phi(y))

PCA reduces channels at each spatial location and never flattens or mixes
locations.  Consequently ``w == 0`` is exactly the prior, making held-out
information gain a direct test of linearly accessible image information.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

from hma.preprocessing import (
    compute_letterbox_geometry,
    compute_resize_crop_geometry,
    transform_fixation_points,
    transform_resize_crop_points,
)


EPS = 1.0e-12


@dataclass(frozen=True)
class FixationObservation:
    dataset: str
    image_id: str
    image_path: str
    source_split: str
    outer_role: str
    subject_id: str
    trial_id: str
    target_category: str
    task_regime: str
    target_status: str
    points_xy: np.ndarray
    durations: np.ndarray
    width: int
    height: int
    correct: bool | None


@dataclass
class FixationSample:
    image_id: str
    image_path: str
    outer_role: str
    group: str
    target_category: str
    target_status: str
    counts: np.ndarray
    observer_counts: dict[str, np.ndarray]

    @property
    def fixation_count(self) -> float:
        return float(self.counts.sum())


@dataclass(frozen=True)
class SpatialPCA:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray
    explained_variance: np.ndarray
    sampled_image_ids: tuple[str, ...]
    sampled_flat_locations: tuple[int, ...]
    fit_roles: tuple[str, ...]
    seed: int
    backend: str

    @property
    def channel_count(self) -> int:
        return int(self.mean.shape[0])

    @property
    def component_count(self) -> int:
        return int(self.components.shape[0])


@dataclass(frozen=True)
class PriorModel:
    groups: tuple[str, ...]
    densities: np.ndarray
    sigma: float
    uniform_floor: float
    fit_roles: tuple[str, ...]
    validation_bits_per_fixation: float


@dataclass(frozen=True)
class ReadoutFit:
    weights: np.ndarray
    alpha: float
    blur_sigma: float
    prior_only: bool
    converged: bool
    iterations: int
    final_loss: float


def load_observations_csv(path: str | Path) -> list[FixationObservation]:
    """Read one observer-preserving behavioral v1 manifest."""
    source = Path(path).expanduser().resolve()
    rows: list[FixationObservation] = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            points = np.asarray(json.loads(record["fixation_points"]), dtype=np.float32)
            points = (
                points.reshape(-1, 2)
                if points.size
                else np.zeros((0, 2), dtype=np.float32)
            )
            durations = np.asarray(
                json.loads(record["fixation_durations"]), dtype=np.float32
            ).reshape(-1)
            if len(points) != len(durations):
                raise ValueError(f"Fixation/duration mismatch in {record['trial_id']}")
            rows.append(
                FixationObservation(
                    dataset=str(record["dataset"]),
                    image_id=str(record["image_id"]),
                    image_path=str(record["image_path"]),
                    source_split=str(record["source_split"]),
                    outer_role=str(record["outer_role"]),
                    subject_id=str(record["subject_id"]),
                    trial_id=str(record["trial_id"]),
                    target_category=str(record["target_category"]),
                    task_regime=str(record["task_regime"]),
                    target_status=str(record["target_status"]),
                    points_xy=points,
                    durations=durations,
                    width=int(record["width"]),
                    height=int(record["height"]),
                    correct=_optional_bool(record.get("correct")),
                )
            )
    if not rows:
        raise ValueError(f"No fixation observations found in {source}")
    return rows


def prepare_fixation_samples(
    observations: Sequence[FixationObservation],
    *,
    geometry_spec: dict[str, Any],
    target_size: tuple[int, int],
    horizon: str,
    correct_only: bool = True,
    exclude_initial_center: bool = True,
) -> list[FixationSample]:
    """Aggregate observer trials without discarding observer identity."""
    if horizon not in {"full", "first9"}:
        raise ValueError("horizon must be 'full' or 'first9'")
    combined: dict[tuple[str, str], dict[str, Any]] = {}
    for observation in observations:
        if correct_only and observation.correct is False:
            continue
        points = observation.points_xy
        if exclude_initial_center:
            points = points[1:]
        if horizon == "first9":
            points = points[:9]
        transformed = transform_points_to_target(
            points,
            source_shape=(observation.height, observation.width),
            geometry_spec=geometry_spec,
            target_size=target_size,
        )
        if len(transformed) == 0:
            continue
        group = observation_group(observation)
        key = (observation.image_id, group)
        target = combined.setdefault(
            key,
            {
                "image_id": observation.image_id,
                "image_path": observation.image_path,
                "outer_role": observation.outer_role,
                "group": group,
                "target_category": observation.target_category,
                "target_status": observation.target_status,
                "observer_counts": defaultdict(
                    lambda: np.zeros(target_size, dtype=np.float32)
                ),
            },
        )
        if target["outer_role"] != observation.outer_role:
            raise ValueError(f"Image {observation.image_id} crosses outer roles")
        target["observer_counts"][observation.subject_id] += points_to_count_map(
            transformed, target_size
        )
    samples = []
    for key in sorted(combined):
        record = combined[key]
        observer_counts = {
            subject: np.asarray(counts, dtype=np.float32)
            for subject, counts in sorted(record["observer_counts"].items())
        }
        counts = np.sum(list(observer_counts.values()), axis=0)
        samples.append(
            FixationSample(
                image_id=record["image_id"],
                image_path=record["image_path"],
                outer_role=record["outer_role"],
                group=record["group"],
                target_category=record["target_category"],
                target_status=record["target_status"],
                counts=np.asarray(counts, dtype=np.float32),
                observer_counts=observer_counts,
            )
        )
    if not samples:
        raise ValueError("No valid fixation samples remained after preparation")
    return samples


def observation_group(observation: FixationObservation) -> str:
    if observation.task_regime == "freeview":
        return "freeview"
    if not observation.target_category or observation.target_status not in {
        "target_present",
        "target_absent",
    }:
        raise ValueError(
            "Search observations require target category and present/absent status"
        )
    return f"{observation.target_status}::{observation.target_category}"


def transform_points_to_target(
    points_xy: np.ndarray,
    *,
    source_shape: tuple[int, int],
    geometry_spec: dict[str, Any],
    target_size: tuple[int, int],
) -> np.ndarray:
    """Apply the same image geometry as the representation adapter."""
    points = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    if points.size == 0:
        return points
    mode = str(geometry_spec.get("mode", "isotropic_mean_colour_letterbox"))
    canvas_value = geometry_spec.get("canvas", target_size)
    canvas = (int(canvas_value[0]), int(canvas_value[1]))
    if mode == "isotropic_mean_colour_letterbox":
        geometry = compute_letterbox_geometry(source_shape, canvas)
        transformed = transform_fixation_points(points, geometry, clip=False)
    elif mode in {"direct_resize_no_crop", "resize_short_side_center_crop"}:
        geometry = compute_resize_crop_geometry(
            source_shape,
            canvas,
            resize_short_side=(
                int(geometry_spec["resize_short_side"])
                if mode == "resize_short_side_center_crop"
                else None
            ),
            direct_resize=mode == "direct_resize_no_crop",
        )
        transformed = transform_resize_crop_points(points, geometry, clip=False)
    else:
        raise ValueError(f"Unsupported image geometry mode: {mode}")
    transformed = np.asarray(transformed, dtype=np.float32).reshape(-1, 2)
    transformed[:, 0] *= target_size[1] / float(canvas[1])
    transformed[:, 1] *= target_size[0] / float(canvas[0])
    valid = (
        (transformed[:, 0] >= 0)
        & (transformed[:, 0] < target_size[1])
        & (transformed[:, 1] >= 0)
        & (transformed[:, 1] < target_size[0])
    )
    return transformed[valid]


def points_to_count_map(
    points_xy: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    height, width = target_size
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    counts = np.zeros((height, width), dtype=np.float32)
    if not len(points):
        return counts
    x = np.floor(points[:, 0]).astype(np.int64)
    y = np.floor(points[:, 1]).astype(np.int64)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    np.add.at(counts, (y[valid], x[valid]), 1.0)
    return counts


def fit_spatial_prior(
    samples: Sequence[FixationSample],
    *,
    fit_roles: Sequence[str],
    validation_role: str | None,
    sigma_grid: Sequence[float],
    uniform_floor_grid: Sequence[float],
) -> PriorModel:
    """Select and fit group-specific, strictly positive fixation priors."""
    groups = tuple(sorted({sample.group for sample in samples}))
    group_index = {group: index for index, group in enumerate(groups)}
    fit = [sample for sample in samples if sample.outer_role in set(fit_roles)]
    validation = (
        [sample for sample in samples if sample.outer_role == validation_role]
        if validation_role
        else []
    )
    if not fit:
        raise ValueError(f"No samples available for prior fit roles {fit_roles}")
    raw = np.zeros((len(groups), *fit[0].counts.shape), dtype=np.float64)
    for sample in fit:
        raw[group_index[sample.group]] += sample.counts
    best: tuple[float, float, float, np.ndarray] | None = None
    for sigma in sigma_grid:
        for floor in uniform_floor_grid:
            density = smooth_group_counts(raw, sigma=float(sigma), uniform_floor=float(floor))
            score = mean_information_log_probability(
                validation or fit,
                density,
                group_index,
            )
            candidate = (score, -float(sigma), -float(floor), density)
            if best is None or candidate[:3] > best[:3]:
                best = candidate
    assert best is not None
    return PriorModel(
        groups=groups,
        densities=np.asarray(best[3], dtype=np.float64),
        sigma=float(-best[1]),
        uniform_floor=float(-best[2]),
        fit_roles=tuple(str(role) for role in fit_roles),
        validation_bits_per_fixation=float(best[0]),
    )


def smooth_group_counts(
    raw_counts: np.ndarray, *, sigma: float, uniform_floor: float
) -> np.ndarray:
    if not 0.0 <= uniform_floor < 1.0:
        raise ValueError("uniform_floor must be in [0, 1)")
    outputs = []
    global_counts = raw_counts.sum(axis=0)
    for group_counts in raw_counts:
        counts = group_counts if group_counts.sum() > 0 else global_counts
        blurred = gaussian_filter(counts.astype(np.float64), sigma=float(sigma), mode="nearest")
        total = float(blurred.sum())
        if total <= 0:
            blurred = np.ones_like(blurred)
            total = float(blurred.size)
        probability = blurred / total
        probability = (
            (1.0 - uniform_floor) * probability
            + uniform_floor / float(probability.size)
        )
        probability /= probability.sum()
        outputs.append(probability)
    return np.stack(outputs, axis=0)


def fit_spatial_channel_pca(
    features: np.ndarray,
    image_ids: Sequence[str],
    *,
    train_image_ids: set[str],
    max_components: int,
    max_samples: int,
    locations_per_image: int,
    seed: int,
    device: str = "cuda",
    fit_roles: Sequence[str] = ("train",),
) -> SpatialPCA:
    """Fit PCA to training image-location vectors only."""
    array = ensure_nchw(features)
    if len(array) != len(image_ids):
        raise ValueError("Feature/image ID count mismatch")
    indices = [index for index, key in enumerate(image_ids) if key in train_image_ids]
    if not indices:
        raise ValueError("No representation rows match the training image IDs")
    channels, height, width = map(int, array.shape[1:])
    positions = seeded_normalized_positions(
        height=height,
        width=width,
        count=min(locations_per_image, height * width),
        seed=seed,
    )
    max_images = max(1, max_samples // max(1, len(positions)))
    selected_indices = seeded_image_subset(indices, image_ids, max_images, seed)
    vectors = np.empty(
        (len(selected_indices) * len(positions), channels), dtype=np.float32
    )
    cursor = 0
    for index in selected_indices:
        image = np.asarray(array[index], dtype=np.float32)
        for flat_position in positions:
            y, x = divmod(flat_position, width)
            vectors[cursor] = image[:, y, x]
            cursor += 1
    vectors = vectors[:cursor]
    finite = np.isfinite(vectors).all(axis=1)
    vectors = vectors[finite]
    if len(vectors) < 2:
        raise ValueError("PCA requires at least two finite local feature vectors")
    mean = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = vectors.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1.0e-8] = 1.0
    standardized = (vectors - mean) / scale
    realized = min(int(max_components), channels, len(standardized) - 1)
    if realized < 1:
        raise ValueError("No PCA components can be realized")
    components, variances, backend = _torch_pca(
        standardized,
        components=realized,
        seed=seed,
        device=device,
    )
    return SpatialPCA(
        mean=mean,
        scale=scale,
        components=components,
        explained_variance=variances,
        sampled_image_ids=tuple(str(image_ids[index]) for index in selected_indices),
        sampled_flat_locations=tuple(int(value) for value in positions),
        fit_roles=tuple(str(role) for role in fit_roles),
        seed=int(seed),
        backend=backend,
    )


def _torch_pca(
    standardized: np.ndarray,
    *,
    components: int,
    seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    import torch

    selected_device = torch.device(
        device if device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    torch.manual_seed(int(seed))
    tensor = torch.as_tensor(standardized, dtype=torch.float32, device=selected_device)
    q = min(int(components) + 8, min(tensor.shape))
    _, singular, right = torch.pca_lowrank(
        tensor,
        q=q,
        center=False,
        niter=4,
    )
    components_out = right[:, :components].T.contiguous().cpu().numpy()
    variances = (
        singular[:components].square() / max(1, tensor.shape[0] - 1)
    ).cpu().numpy()
    return (
        components_out.astype(np.float32),
        variances.astype(np.float32),
        f"torch.pca_lowrank:{selected_device.type}",
    )


def seeded_normalized_positions(
    *, height: int, width: int, count: int, seed: int
) -> list[int]:
    if count >= height * width:
        return list(range(height * width))
    rng = np.random.default_rng(int(seed))
    normalized = rng.random((count, 2))
    y = np.minimum((normalized[:, 0] * height).astype(int), height - 1)
    x = np.minimum((normalized[:, 1] * width).astype(int), width - 1)
    positions = list(dict.fromkeys((y * width + x).tolist()))
    cursor = 0
    while len(positions) < count:
        if cursor not in positions:
            positions.append(cursor)
        cursor += 1
    return sorted(positions)


def seeded_image_subset(
    indices: Sequence[int],
    image_ids: Sequence[str],
    maximum: int,
    seed: int,
) -> list[int]:
    ranked = sorted(
        indices,
        key=lambda index: hashlib.sha256(
            f"{seed}:{image_ids[index]}".encode("utf-8")
        ).digest(),
    )
    return ranked[:maximum]


def transform_features_to_pca_cache(
    features: np.ndarray,
    pca: SpatialPCA,
    *,
    output_path: str | Path,
    batch_size: int = 32,
) -> np.memmap:
    """Materialize the maximum nested PCA rank once per layer."""
    source = ensure_nchw(features)
    if source.shape[1] != pca.channel_count:
        raise ValueError("PCA channel count does not match feature tensor")
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shape = (
        int(source.shape[0]),
        pca.component_count,
        int(source.shape[2]),
        int(source.shape[3]),
    )
    cache = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.float32, shape=shape
    )
    for start in range(0, len(source), int(batch_size)):
        stop = min(len(source), start + int(batch_size))
        batch = np.asarray(source[start:stop], dtype=np.float32)
        standardized = (batch - pca.mean[None, :, None, None]) / pca.scale[
            None, :, None, None
        ]
        cache[start:stop] = np.einsum(
            "kc,nchw->nkhw",
            pca.components,
            standardized,
            optimize=True,
        )
    cache.flush()
    return np.load(destination, mmap_mode="r+")


def standardized_full_feature_cache(
    features: np.ndarray,
    pca: SpatialPCA,
    *,
    output_path: str | Path,
    batch_size: int = 32,
) -> np.memmap:
    """Materialize the declared full-channel sensitivity without PCA rotation."""
    source = ensure_nchw(features)
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.float32, shape=source.shape
    )
    for start in range(0, len(source), int(batch_size)):
        stop = min(len(source), start + int(batch_size))
        batch = np.asarray(source[start:stop], dtype=np.float32)
        cache[start:stop] = (batch - pca.mean[None, :, None, None]) / pca.scale[
            None, :, None, None
        ]
    cache.flush()
    return np.load(destination, mmap_mode="r+")


def fit_readout(
    features: np.ndarray,
    feature_image_ids: Sequence[str],
    samples: Sequence[FixationSample],
    prior: PriorModel,
    *,
    fit_roles: Sequence[str],
    alpha: float,
    blur_sigma: float,
    device: str = "cuda",
    batch_size: int = 64,
    max_iter: int = 75,
    tolerance: float = 1.0e-7,
) -> ReadoutFit:
    """Fit the convex group-conditioned local channel readout."""
    import torch

    array = ensure_nchw(features)
    image_index = unique_image_index(feature_image_ids)
    group_index = {group: index for index, group in enumerate(prior.groups)}
    fit_samples = [
        sample
        for sample in samples
        if sample.outer_role in set(fit_roles)
        and sample.group in group_index
        and sample.image_id in image_index
    ]
    if not fit_samples:
        raise ValueError(f"No samples available for readout roles {fit_roles}")
    selected_device = torch.device(
        device if device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    weights = torch.zeros(
        (len(prior.groups), int(array.shape[1])),
        dtype=torch.float64,
        device=selected_device,
        requires_grad=True,
    )
    optimizer = torch.optim.LBFGS(
        [weights],
        lr=1.0,
        max_iter=int(max_iter),
        tolerance_grad=float(tolerance),
        tolerance_change=float(tolerance),
        history_size=20,
        line_search_fn="strong_wolfe",
    )
    log_prior = torch.as_tensor(
        np.log(np.clip(prior.densities, EPS, None)),
        dtype=torch.float64,
        device=selected_device,
    )
    total_fit_fixations = max(
        1.0, float(sum(sample.fixation_count for sample in fit_samples))
    )
    state = {"calls": 0, "loss": math.nan}

    def closure() -> Any:
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), dtype=torch.float64, device=selected_device)
        for feature_batch, count_batch, groups in readout_batches(
            array,
            image_index,
            fit_samples,
            group_index,
            batch_size=batch_size,
        ):
            x = torch.as_tensor(feature_batch, dtype=torch.float64, device=selected_device)
            counts = torch.as_tensor(count_batch, dtype=torch.float64, device=selected_device)
            group_tensor = torch.as_tensor(groups, dtype=torch.long, device=selected_device)
            selected_weights = weights[group_tensor]
            low_logits = torch.einsum("bchw,bc->bhw", x, selected_weights)
            logits = resize_and_blur_logits(
                low_logits,
                target_size=tuple(int(value) for value in counts.shape[-2:]),
                sigma=float(blur_sigma),
            )
            combined_logits = log_prior[group_tensor] + logits
            log_density = torch.log_softmax(
                combined_logits.flatten(start_dim=1), dim=1
            ).reshape_as(combined_logits)
            batch_loss = -(counts * log_density).sum() / total_fit_fixations
            batch_loss.backward()
            total_loss = total_loss + batch_loss.detach()
        penalty = float(alpha) * weights.square().sum()
        penalty.backward()
        total_loss = total_loss + penalty.detach()
        state["calls"] += 1
        state["loss"] = float(total_loss.cpu())
        return total_loss

    optimizer.step(closure)
    result = weights.detach().cpu().numpy()
    return ReadoutFit(
        weights=result,
        alpha=float(alpha),
        blur_sigma=float(blur_sigma),
        prior_only=False,
        converged=bool(np.isfinite(state["loss"])),
        iterations=int(state["calls"]),
        final_loss=float(state["loss"]),
    )


def exact_prior_readout(
    *, groups: int, channels: int, alpha: float = math.inf, blur_sigma: float = 0.0
) -> ReadoutFit:
    return ReadoutFit(
        weights=np.zeros((groups, channels), dtype=np.float64),
        alpha=float(alpha),
        blur_sigma=float(blur_sigma),
        prior_only=True,
        converged=True,
        iterations=0,
        final_loss=math.nan,
    )


def select_readout_hyperparameters(
    features: np.ndarray,
    feature_image_ids: Sequence[str],
    samples: Sequence[FixationSample],
    prior: PriorModel,
    *,
    alpha_grid: Sequence[float],
    blur_grid: Sequence[float],
    device: str,
    batch_size: int,
    max_iter: int,
    tolerance: float,
) -> tuple[ReadoutFit, list[dict[str, Any]]]:
    """Select readout settings on inner validation IG, including exact prior."""
    rows: list[dict[str, Any]] = [
        {
            "candidate": "prior_only",
            "alpha": "inf",
            "blur_sigma": 0.0,
            "validation_ig_bits_per_fixation": 0.0,
            "selected": False,
        }
    ]
    fits: list[tuple[ReadoutFit, float]] = []
    for blur_sigma in blur_grid:
        for alpha in alpha_grid:
            fit = fit_readout(
                features,
                feature_image_ids,
                samples,
                prior,
                fit_roles=("train",),
                alpha=float(alpha),
                blur_sigma=float(blur_sigma),
                device=device,
                batch_size=batch_size,
                max_iter=max_iter,
                tolerance=tolerance,
            )
            metrics, _ = evaluate_readout(
                features,
                feature_image_ids,
                samples,
                prior,
                fit,
                roles=("validation",),
            )
            score = float(metrics["information_gain_bits_per_fixation"])
            fits.append((fit, score))
            rows.append(
                {
                    "candidate": "linear_readout",
                    "alpha": float(alpha),
                    "blur_sigma": float(blur_sigma),
                    "validation_ig_bits_per_fixation": score,
                    "selected": False,
                }
            )
    if not fits or max(score for _, score in fits) <= 0.0:
        selected = exact_prior_readout(
            groups=len(prior.groups), channels=int(ensure_nchw(features).shape[1])
        )
        rows[0]["selected"] = True
        return selected, rows
    selected, _ = max(
        fits,
        key=lambda item: (
            item[1],
            -item[0].alpha,
            -item[0].blur_sigma,
        ),
    )
    for row in rows:
        if (
            row["candidate"] == "linear_readout"
            and float(row["alpha"]) == selected.alpha
            and float(row["blur_sigma"]) == selected.blur_sigma
        ):
            row["selected"] = True
            break
    return selected, rows


def evaluate_readout(
    features: np.ndarray,
    feature_image_ids: Sequence[str],
    samples: Sequence[FixationSample],
    prior: PriorModel,
    readout: ReadoutFit,
    *,
    roles: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate point likelihood, map metrics, gold standard, and fEIG."""
    array = ensure_nchw(features)
    image_index = unique_image_index(feature_image_ids)
    group_index = {group: index for index, group in enumerate(prior.groups)}
    rows: list[dict[str, Any]] = []
    for sample in samples:
        if (
            sample.outer_role not in set(roles)
            or sample.image_id not in image_index
            or sample.group not in group_index
        ):
            continue
        group = group_index[sample.group]
        prior_map = prior.densities[group]
        feature = np.asarray(array[image_index[sample.image_id]], dtype=np.float64)
        low = np.einsum("chw,c->hw", feature, readout.weights[group], optimize=True)
        residual = resize_and_blur_numpy(
            low,
            target_size=sample.counts.shape,
            sigma=readout.blur_sigma,
        )
        prediction = normalized_exp(np.log(np.clip(prior_map, EPS, None)) + residual)
        row = per_image_metrics(sample, prediction, prior_map)
        gold_ig = leave_one_observer_out_gold_ig(
            sample,
            prior_map,
            sigma=prior.sigma,
            uniform_floor=prior.uniform_floor,
        )
        row["gold_information_gain_bits_per_fixation"] = gold_ig
        row["fraction_explainable_information_gain"] = (
            row["information_gain_bits_per_fixation"] / gold_ig
            if gold_ig > 0
            else math.nan
        )
        rows.append(row)
    if not rows:
        raise ValueError(f"No samples available for evaluation roles {roles}")
    total_fixations = sum(float(row["fixation_count"]) for row in rows)
    aggregate = {
        "images": len(rows),
        "fixations": int(total_fixations),
        "information_gain_bits_per_fixation": weighted_mean(
            rows, "information_gain_bits_per_fixation", "fixation_count"
        ),
        "equal_image_information_gain_bits": float(
            np.mean([row["information_gain_bits_per_fixation"] for row in rows])
        ),
        "model_log_likelihood_bits_per_fixation": weighted_mean(
            rows, "model_log_likelihood_bits_per_fixation", "fixation_count"
        ),
        "prior_log_likelihood_bits_per_fixation": weighted_mean(
            rows, "prior_log_likelihood_bits_per_fixation", "fixation_count"
        ),
        "gold_information_gain_bits_per_fixation": weighted_mean(
            rows, "gold_information_gain_bits_per_fixation", "fixation_count"
        ),
        "nss": finite_mean([row["nss"] for row in rows]),
        "cc": finite_mean([row["cc"] for row in rows]),
        "sim": finite_mean([row["sim"] for row in rows]),
        "kl": finite_mean([row["kl"] for row in rows]),
    }
    gold = float(aggregate["gold_information_gain_bits_per_fixation"])
    aggregate["fraction_explainable_information_gain"] = (
        float(aggregate["information_gain_bits_per_fixation"]) / gold
        if gold > 0
        else math.nan
    )
    return aggregate, rows


def predict_density(
    feature: np.ndarray,
    *,
    prior_density: np.ndarray,
    weights: np.ndarray,
    blur_sigma: float,
) -> np.ndarray:
    low = np.einsum(
        "chw,c->hw",
        np.asarray(feature, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
        optimize=True,
    )
    residual = resize_and_blur_numpy(
        low, target_size=prior_density.shape, sigma=blur_sigma
    )
    return normalized_exp(np.log(np.clip(prior_density, EPS, None)) + residual)


def per_image_metrics(
    sample: FixationSample, prediction: np.ndarray, prior: np.ndarray
) -> dict[str, Any]:
    counts = np.asarray(sample.counts, dtype=np.float64)
    count = float(counts.sum())
    model_ll = float((counts * np.log2(np.clip(prediction, EPS, None))).sum() / count)
    prior_ll = float((counts * np.log2(np.clip(prior, EPS, None))).sum() / count)
    empirical = gaussian_filter(counts, sigma=1.5, mode="nearest")
    empirical /= max(float(empirical.sum()), EPS)
    centered_prediction = prediction - prediction.mean()
    std = float(prediction.std())
    nss_value = (
        float(
            (
                counts
                * ((prediction - prediction.mean()) / max(std, EPS))
            ).sum()
            / count
        )
        if std > 0
        else 0.0
    )
    cc_denominator = float(
        np.sqrt((centered_prediction**2).sum() * ((empirical - empirical.mean()) ** 2).sum())
    )
    return {
        "dataset": "",
        "image_id": sample.image_id,
        "outer_role": sample.outer_role,
        "group": sample.group,
        "target_category": sample.target_category,
        "target_status": sample.target_status,
        "fixation_count": int(count),
        "observer_count": len(sample.observer_counts),
        "information_gain_bits_per_fixation": model_ll - prior_ll,
        "model_log_likelihood_bits_per_fixation": model_ll,
        "prior_log_likelihood_bits_per_fixation": prior_ll,
        "nss": nss_value,
        "cc": (
            float(
                (
                    centered_prediction
                    * (empirical - empirical.mean())
                ).sum()
                / cc_denominator
            )
            if cc_denominator > 0
            else math.nan
        ),
        "sim": float(np.minimum(prediction, empirical).sum()),
        "kl": float(
            (
                empirical
                * np.log(
                    np.clip(empirical, EPS, None)
                    / np.clip(prediction, EPS, None)
                )
            ).sum()
        ),
    }


def leave_one_observer_out_gold_ig(
    sample: FixationSample,
    prior: np.ndarray,
    *,
    sigma: float,
    uniform_floor: float = 1.0e-5,
) -> float:
    if len(sample.observer_counts) < 2:
        return math.nan
    total_bits = 0.0
    total_fixations = 0.0
    total_counts = np.sum(list(sample.observer_counts.values()), axis=0)
    for counts in sample.observer_counts.values():
        remaining = total_counts - counts
        density = gaussian_filter(remaining.astype(np.float64), sigma=sigma, mode="nearest")
        if density.sum() <= 0:
            continue
        density /= density.sum()
        density = (
            (1.0 - uniform_floor) * density + uniform_floor / float(density.size)
        )
        n = float(counts.sum())
        total_bits += float(
            (
                counts
                * np.log2(
                    np.clip(density, EPS, None) / np.clip(prior, EPS, None)
                )
            ).sum()
        )
        total_fixations += n
    return total_bits / total_fixations if total_fixations > 0 else math.nan


def bootstrap_image_interval(
    rows: Sequence[dict[str, Any]],
    *,
    value_key: str,
    replicates: int,
    seed: int,
    stratify_key: str | None = None,
) -> dict[str, float]:
    """Paired image bootstrap; optionally equalize target/category strata."""
    if not rows:
        raise ValueError("Cannot bootstrap an empty row set")
    rng = np.random.default_rng(int(seed))
    if stratify_key:
        strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            strata[str(row[stratify_key])].append(row)
        values = []
        for _ in range(int(replicates)):
            stratum_means = []
            for members in strata.values():
                selection = rng.integers(0, len(members), len(members))
                stratum_means.append(
                    float(np.mean([float(members[index][value_key]) for index in selection]))
                )
            values.append(float(np.mean(stratum_means)))
    else:
        values = []
        for _ in range(int(replicates)):
            selection = rng.integers(0, len(rows), len(rows))
            values.append(float(np.mean([float(rows[index][value_key]) for index in selection])))
    return {
        "bootstrap_ci_low": float(np.quantile(values, 0.025)),
        "bootstrap_ci_high": float(np.quantile(values, 0.975)),
        "bootstrap_replicates": int(replicates),
    }


def readout_batches(
    features: np.ndarray,
    image_index: dict[str, int],
    samples: Sequence[FixationSample],
    group_index: dict[str, int],
    *,
    batch_size: int,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    for start in range(0, len(samples), int(batch_size)):
        batch = samples[start : start + int(batch_size)]
        yield (
            np.stack(
                [np.asarray(features[image_index[sample.image_id]]) for sample in batch],
                axis=0,
            ),
            np.stack([sample.counts for sample in batch], axis=0),
            np.asarray([group_index[sample.group] for sample in batch], dtype=np.int64),
        )


def resize_and_blur_logits(
    logits: Any, *, target_size: tuple[int, int], sigma: float
) -> Any:
    import torch
    import torch.nn.functional as functional

    values = functional.interpolate(
        logits[:, None],
        size=target_size,
        mode="bilinear",
        align_corners=False,
    )
    if sigma > 0:
        kernel = gaussian_kernel_2d(sigma, device=values.device, dtype=values.dtype)
        radius = kernel.shape[-1] // 2
        values = functional.conv2d(values, kernel, padding=radius)
    return values[:, 0]


def gaussian_kernel_2d(sigma: float, *, device: Any, dtype: Any) -> Any:
    import torch

    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    axis = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel_1d = torch.exp(-0.5 * (axis / float(sigma)).square())
    kernel_1d /= kernel_1d.sum()
    return (kernel_1d[:, None] * kernel_1d[None, :])[None, None]


def resize_and_blur_numpy(
    values: np.ndarray, *, target_size: tuple[int, int], sigma: float
) -> np.ndarray:
    import torch

    source = torch.as_tensor(values[None], dtype=torch.float64)
    output = resize_and_blur_logits(source, target_size=target_size, sigma=sigma)
    return output[0].numpy()


def assert_exact_prior_nesting(
    prior: PriorModel, *, channels: int, atol: float = 1.0e-12
) -> None:
    zero = exact_prior_readout(groups=len(prior.groups), channels=channels)
    dummy = np.zeros((channels, 14, 14), dtype=np.float64)
    for index in range(len(prior.groups)):
        prediction = predict_density(
            dummy,
            prior_density=prior.densities[index],
            weights=zero.weights[index],
            blur_sigma=zero.blur_sigma,
        )
        if not np.allclose(prediction, prior.densities[index], atol=atol, rtol=0):
            raise AssertionError("Zero readout does not return the prior exactly")


def ensure_nchw(features: np.ndarray) -> np.ndarray:
    array = np.asarray(features) if not isinstance(features, np.memmap) else features
    if array.ndim != 4:
        raise ValueError(f"Spatial features must be rank-4, found {array.shape}")
    # Publication artifacts are NCHW.  Permit NHWC only when unambiguous.
    if array.shape[1] <= 32 and array.shape[-1] > 32:
        array = np.moveaxis(array, -1, 1)
    return array


def unique_image_index(image_ids: Sequence[str]) -> dict[str, int]:
    output: dict[str, int] = {}
    for index, key in enumerate(image_ids):
        value = str(key)
        if value in output:
            raise ValueError(f"Representation artifact repeats image ID {value}")
        output[value] = index
    return output


def mean_information_log_probability(
    samples: Sequence[FixationSample],
    densities: np.ndarray,
    group_index: dict[str, int],
) -> float:
    total = 0.0
    count = 0.0
    for sample in samples:
        if sample.group not in group_index:
            continue
        density = densities[group_index[sample.group]]
        total += float((sample.counts * np.log2(np.clip(density, EPS, None))).sum())
        count += sample.fixation_count
    return total / count if count > 0 else -math.inf


def normalized_exp(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - np.max(values)
    probability = np.exp(values)
    probability /= probability.sum()
    return probability


def weighted_mean(
    rows: Sequence[dict[str, Any]], value_key: str, weight_key: str
) -> float:
    values = np.asarray([float(row[value_key]) for row in rows], dtype=np.float64)
    weights = np.asarray([float(row[weight_key]) for row in rows], dtype=np.float64)
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return (
        float(np.sum(values[finite] * weights[finite]) / np.sum(weights[finite]))
        if finite.any()
        else math.nan
    )


def finite_mean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    return float(array[finite].mean()) if finite.any() else math.nan


def _optional_bool(value: Any) -> bool | None:
    if value is None or str(value).strip() == "":
        return None
    return bool(int(float(str(value))))


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")
