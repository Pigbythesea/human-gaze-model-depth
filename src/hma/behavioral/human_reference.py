"""Calibrated leave-one-observer-out fixation-density reference.

The image-independent spatial prior and the inter-observer reference solve
different estimation problems.  This module therefore selects the human KDE
bandwidth and uniform mixture directly from held-out observers on validation
images, instead of borrowing parameters selected for the spatial prior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar

from hma.behavioral.linear_fixation import FixationSample, PriorModel


EPS = 1.0e-300


@dataclass(frozen=True)
class HumanKDEFit:
    sigma_pixels: float
    uniform_mixture: float
    validation_log_likelihood_bits_per_fixation: float
    validation_information_gain_bits_per_fixation: float
    calibration_images: int
    calibration_fixations: int
    optimization_trace: tuple[dict[str, float], ...]


def observer_stack(sample: FixationSample) -> np.ndarray:
    """Return observer count maps with deterministic observer ordering."""

    if len(sample.observer_counts) < 2:
        raise ValueError(
            f"Human reference requires at least two observers for {sample.image_id}"
        )
    return np.stack(
        [
            np.asarray(sample.observer_counts[key], dtype=np.float64)
            for key in sorted(sample.observer_counts)
        ],
        axis=0,
    )


def heldout_density_values(
    samples: Sequence[FixationSample],
    *,
    sigma_pixels: float,
    boundary_mode: str = "constant",
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate each other-observer KDE at occupied held-out pixels.

    The returned arrays contain the unregularized KDE probability and held-out
    fixation multiplicity for every occupied observer/pixel cell.
    """

    if sigma_pixels <= 0:
        raise ValueError("Human KDE bandwidth must be positive")
    density_values: list[np.ndarray] = []
    count_values: list[np.ndarray] = []
    for sample in samples:
        stack = observer_stack(sample)
        blurred = gaussian_filter(
            stack,
            sigma=(0.0, float(sigma_pixels), float(sigma_pixels)),
            mode=boundary_mode,
        )
        remaining = blurred.sum(axis=0, keepdims=True) - blurred
        totals = remaining.sum(axis=(1, 2), keepdims=True)
        if np.any(totals <= 0):
            raise ValueError(f"Empty other-observer KDE for {sample.image_id}")
        remaining /= totals
        for index, counts in enumerate(stack):
            occupied = counts > 0
            if occupied.any():
                density_values.append(remaining[index][occupied])
                count_values.append(counts[occupied])
    if not density_values:
        raise ValueError("No held-out observer fixations were available")
    return np.concatenate(density_values), np.concatenate(count_values)


def mixture_log_likelihood_bits(
    density_values: np.ndarray,
    count_values: np.ndarray,
    *,
    uniform_mixture: float,
    pixel_count: int,
) -> float:
    """Fixation-weighted log likelihood for KDE/uniform mixture values."""

    mixture = float(uniform_mixture)
    if not 0.0 <= mixture <= 1.0:
        raise ValueError("Uniform mixture must be in [0, 1]")
    probability = (1.0 - mixture) * np.asarray(
        density_values, dtype=np.float64
    ) + mixture / float(pixel_count)
    weights = np.asarray(count_values, dtype=np.float64)
    return float(
        np.sum(weights * np.log2(np.clip(probability, EPS, None)))
        / np.sum(weights)
    )


def optimize_uniform_mixture(
    density_values: np.ndarray,
    count_values: np.ndarray,
    *,
    pixel_count: int,
    lower: float,
    upper: float,
    tolerance: float,
    maxiter: int,
) -> tuple[float, float]:
    """Find the validation-likelihood maximizing uniform mixture."""

    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("Invalid uniform-mixture bounds")

    def objective(value: float) -> float:
        return -mixture_log_likelihood_bits(
            density_values,
            count_values,
            uniform_mixture=float(value),
            pixel_count=pixel_count,
        )

    result = minimize_scalar(
        objective,
        bounds=(float(lower), float(upper)),
        method="bounded",
        options={"xatol": float(tolerance), "maxiter": int(maxiter)},
    )
    candidates = [
        (float(result.x), -float(result.fun)),
        (
            float(lower),
            mixture_log_likelihood_bits(
                density_values,
                count_values,
                uniform_mixture=float(lower),
                pixel_count=pixel_count,
            ),
        ),
        (
            float(upper),
            mixture_log_likelihood_bits(
                density_values,
                count_values,
                uniform_mixture=float(upper),
                pixel_count=pixel_count,
            ),
        ),
    ]
    mixture, score = max(candidates, key=lambda item: (item[1], -item[0]))
    return mixture, score


def prior_log_likelihood_bits(
    samples: Sequence[FixationSample], prior: PriorModel
) -> float:
    """Fixation-weighted prior log likelihood for a sample collection."""

    group_index = {group: index for index, group in enumerate(prior.groups)}
    total_bits = 0.0
    total_fixations = 0.0
    for sample in samples:
        density = prior.densities[group_index[sample.group]]
        counts = np.asarray(sample.counts, dtype=np.float64)
        total_bits += float(
            np.sum(counts * np.log2(np.clip(density, EPS, None)))
        )
        total_fixations += float(counts.sum())
    if total_fixations <= 0:
        raise ValueError("Cannot score a prior without fixations")
    return total_bits / total_fixations


def calibrate_human_kde(
    samples: Sequence[FixationSample],
    prior: PriorModel,
    *,
    calibration_role: str,
    boundary_mode: str,
    bandwidth_min: float,
    bandwidth_max: float,
    bandwidth_coarse_points: int,
    bandwidth_log_tolerance: float,
    bandwidth_refine_maxiter: int,
    uniform_mixture_min: float,
    uniform_mixture_max: float,
    uniform_mixture_tolerance: float,
    uniform_mixture_maxiter: int,
    minimum_observers: int = 2,
) -> HumanKDEFit:
    """Calibrate KDE bandwidth and mixture without using test fixations."""

    if int(minimum_observers) < 2:
        raise ValueError("A leave-one-observer-out reference requires at least two observers")
    calibration = [
        sample
        for sample in samples
        if sample.outer_role == calibration_role
        and len(sample.observer_counts) >= int(minimum_observers)
    ]
    if not calibration:
        raise ValueError(f"No samples have calibration role {calibration_role}")
    if bandwidth_min <= 0 or bandwidth_max <= bandwidth_min:
        raise ValueError("Invalid bandwidth bounds")
    if bandwidth_coarse_points < 3:
        raise ValueError("At least three coarse bandwidth points are required")
    pixel_count = int(np.prod(calibration[0].counts.shape))
    trace: list[dict[str, float]] = []
    cache: dict[float, tuple[float, float]] = {}

    def evaluate_log_sigma(log_sigma: float) -> tuple[float, float]:
        sigma = float(np.exp(log_sigma))
        key = round(sigma, 12)
        if key not in cache:
            values, counts = heldout_density_values(
                calibration,
                sigma_pixels=sigma,
                boundary_mode=boundary_mode,
            )
            mixture, score = optimize_uniform_mixture(
                values,
                counts,
                pixel_count=pixel_count,
                lower=uniform_mixture_min,
                upper=uniform_mixture_max,
                tolerance=uniform_mixture_tolerance,
                maxiter=uniform_mixture_maxiter,
            )
            cache[key] = (mixture, score)
            trace.append(
                {
                    "sigma_pixels": sigma,
                    "uniform_mixture": mixture,
                    "validation_log_likelihood_bits_per_fixation": score,
                }
            )
        return cache[key]

    log_grid = np.linspace(
        math.log(float(bandwidth_min)),
        math.log(float(bandwidth_max)),
        int(bandwidth_coarse_points),
    )
    coarse_scores = []
    for log_sigma in log_grid:
        mixture, score = evaluate_log_sigma(float(log_sigma))
        coarse_scores.append((score, mixture, float(log_sigma)))
    best_index = int(np.argmax([item[0] for item in coarse_scores]))
    lower_index = max(0, best_index - 1)
    upper_index = min(len(log_grid) - 1, best_index + 1)
    if lower_index != upper_index:
        result = minimize_scalar(
            lambda value: -evaluate_log_sigma(float(value))[1],
            bounds=(float(log_grid[lower_index]), float(log_grid[upper_index])),
            method="bounded",
            options={
                "xatol": float(bandwidth_log_tolerance),
                "maxiter": int(bandwidth_refine_maxiter),
            },
        )
        evaluate_log_sigma(float(result.x))

    best = max(
        trace,
        key=lambda row: (
            row["validation_log_likelihood_bits_per_fixation"],
            -row["sigma_pixels"],
            -row["uniform_mixture"],
        ),
    )
    prior_ll = prior_log_likelihood_bits(calibration, prior)
    return HumanKDEFit(
        sigma_pixels=float(best["sigma_pixels"]),
        uniform_mixture=float(best["uniform_mixture"]),
        validation_log_likelihood_bits_per_fixation=float(
            best["validation_log_likelihood_bits_per_fixation"]
        ),
        validation_information_gain_bits_per_fixation=float(
            best["validation_log_likelihood_bits_per_fixation"] - prior_ll
        ),
        calibration_images=len(calibration),
        calibration_fixations=int(sum(sample.counts.sum() for sample in calibration)),
        optimization_trace=tuple(trace),
    )


def score_human_reference(
    samples: Sequence[FixationSample],
    prior: PriorModel,
    fit: HumanKDEFit,
    *,
    roles: Sequence[str],
    boundary_mode: str,
    minimum_observers: int = 2,
) -> list[dict[str, Any]]:
    """Return results where inter-observer prediction is estimable.

    Samples with fewer than ``minimum_observers`` are omitted because no
    other-observer density exists for a held-out observer. Callers must report
    that coverage explicitly rather than interpreting the omission as a score.
    """

    if int(minimum_observers) < 2:
        raise ValueError("A leave-one-observer-out reference requires at least two observers")
    role_set = set(roles)
    group_index = {group: index for index, group in enumerate(prior.groups)}
    rows: list[dict[str, Any]] = []
    for sample in samples:
        if sample.outer_role not in role_set or len(sample.observer_counts) < int(
            minimum_observers
        ):
            continue
        stack = observer_stack(sample)
        blurred = gaussian_filter(
            stack,
            sigma=(0.0, fit.sigma_pixels, fit.sigma_pixels),
            mode=boundary_mode,
        )
        remaining = blurred.sum(axis=0, keepdims=True) - blurred
        totals = remaining.sum(axis=(1, 2), keepdims=True)
        if np.any(totals <= 0):
            raise ValueError(f"Empty other-observer KDE for {sample.image_id}")
        remaining /= totals
        total_bits = 0.0
        total_fixations = 0.0
        for index, counts in enumerate(stack):
            density = (
                (1.0 - fit.uniform_mixture) * remaining[index]
                + fit.uniform_mixture / float(remaining[index].size)
            )
            total_bits += float(
                np.sum(counts * np.log2(np.clip(density, EPS, None)))
            )
            total_fixations += float(counts.sum())
        prior_density = prior.densities[group_index[sample.group]]
        prior_bits = float(
            np.sum(
                np.asarray(sample.counts, dtype=np.float64)
                * np.log2(np.clip(prior_density, EPS, None))
            )
        )
        rows.append(
            {
                "image_id": sample.image_id,
                "outer_role": sample.outer_role,
                "group": sample.group,
                "target_category": sample.target_category,
                "target_status": sample.target_status,
                "fixation_count": int(total_fixations),
                "observer_count": len(sample.observer_counts),
                "human_log_likelihood_bits_per_fixation": total_bits
                / total_fixations,
                "prior_log_likelihood_bits_per_fixation": prior_bits
                / total_fixations,
                "human_information_gain_bits_per_fixation": (
                    total_bits - prior_bits
                )
                / total_fixations,
            }
        )
    if not rows:
        raise ValueError(f"No samples available for roles {roles}")
    return rows


def weighted_mean(
    rows: Sequence[Mapping[str, Any]], value_key: str, weight_key: str = "fixation_count"
) -> float:
    values = np.asarray([float(row[value_key]) for row in rows], dtype=np.float64)
    weights = np.asarray([float(row[weight_key]) for row in rows], dtype=np.float64)
    return float(np.sum(values * weights) / np.sum(weights))
