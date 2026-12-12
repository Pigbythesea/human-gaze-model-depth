from __future__ import annotations

import numpy as np

from hma.behavioral.human_reference import (
    calibrate_human_kde,
    heldout_density_values,
    mixture_log_likelihood_bits,
    score_human_reference,
)
from hma.behavioral.linear_fixation import FixationSample, PriorModel


def sample(
    image_id: str,
    role: str,
    observer_points: list[tuple[int, int]],
    *,
    shape: tuple[int, int] = (12, 12),
) -> FixationSample:
    observer_counts = {}
    for index, (y, x) in enumerate(observer_points):
        counts = np.zeros(shape, dtype=np.float32)
        counts[y, x] = 1.0
        observer_counts[str(index)] = counts
    return FixationSample(
        image_id=image_id,
        image_path=f"{image_id}.jpg",
        outer_role=role,
        group="freeview",
        target_category="",
        target_status="freeview",
        counts=np.sum(list(observer_counts.values()), axis=0),
        observer_counts=observer_counts,
    )


def prior(shape: tuple[int, int] = (12, 12)) -> PriorModel:
    density = np.ones(shape, dtype=np.float64)
    density /= density.sum()
    return PriorModel(
        groups=("freeview",),
        densities=density[None],
        sigma=9.0,
        uniform_floor=0.2,
        fit_roles=("train",),
        validation_bits_per_fixation=0.0,
    )


def test_heldout_density_uses_other_observers_only() -> None:
    current = sample("a", "validation", [(5, 5), (5, 5), (1, 1)])
    values, counts = heldout_density_values([current], sigma_pixels=1.0)
    assert values.shape == counts.shape
    assert int(counts.sum()) == 3
    assert np.all(np.isfinite(values))
    assert np.all(values >= 0)


def test_uniform_mixture_changes_sparse_kde_likelihood() -> None:
    density = np.asarray([0.0, 0.5], dtype=np.float64)
    counts = np.asarray([1.0, 1.0], dtype=np.float64)
    without = mixture_log_likelihood_bits(
        density, counts, uniform_mixture=0.0, pixel_count=144
    )
    with_mixture = mixture_log_likelihood_bits(
        density, counts, uniform_mixture=0.01, pixel_count=144
    )
    assert with_mixture > without


def test_calibration_does_not_borrow_spatial_prior_parameters() -> None:
    samples = [
        sample("v1", "validation", [(5, 5), (5, 5), (6, 5)]),
        sample("v2", "validation", [(3, 8), (3, 8), (4, 8)]),
        sample("t1", "test", [(1, 1), (10, 10), (6, 6)]),
    ]
    fit = calibrate_human_kde(
        samples,
        prior(),
        calibration_role="validation",
        boundary_mode="constant",
        bandwidth_min=0.4,
        bandwidth_max=3.0,
        bandwidth_coarse_points=5,
        bandwidth_log_tolerance=1e-3,
        bandwidth_refine_maxiter=12,
        uniform_mixture_min=0.0,
        uniform_mixture_max=0.25,
        uniform_mixture_tolerance=1e-6,
        uniform_mixture_maxiter=24,
    )
    assert 0.4 <= fit.sigma_pixels <= 3.0
    assert 0.0 <= fit.uniform_mixture <= 0.25
    assert fit.sigma_pixels != prior().sigma
    assert fit.uniform_mixture != prior().uniform_floor
    assert fit.calibration_images == 2


def test_test_samples_do_not_affect_validation_selection() -> None:
    validation = [
        sample("v1", "validation", [(5, 5), (5, 5), (6, 5)]),
        sample("v2", "validation", [(3, 8), (3, 8), (4, 8)]),
    ]
    test_a = sample("t", "test", [(1, 1), (1, 1), (1, 1)])
    test_b = sample("t", "test", [(1, 1), (10, 10), (6, 6)])
    kwargs = dict(
        calibration_role="validation",
        boundary_mode="constant",
        bandwidth_min=0.4,
        bandwidth_max=3.0,
        bandwidth_coarse_points=5,
        bandwidth_log_tolerance=1e-3,
        bandwidth_refine_maxiter=12,
        uniform_mixture_min=0.0,
        uniform_mixture_max=0.25,
        uniform_mixture_tolerance=1e-6,
        uniform_mixture_maxiter=24,
    )
    first = calibrate_human_kde(validation + [test_a], prior(), **kwargs)
    second = calibrate_human_kde(validation + [test_b], prior(), **kwargs)
    assert first.sigma_pixels == second.sigma_pixels
    assert first.uniform_mixture == second.uniform_mixture


def test_score_returns_finite_information_gain() -> None:
    validation = sample("v", "validation", [(5, 5), (5, 5), (6, 5)])
    test = sample("t", "test", [(4, 4), (4, 4), (5, 4)])
    fit = calibrate_human_kde(
        [validation, test],
        prior(),
        calibration_role="validation",
        boundary_mode="constant",
        bandwidth_min=0.4,
        bandwidth_max=3.0,
        bandwidth_coarse_points=5,
        bandwidth_log_tolerance=1e-3,
        bandwidth_refine_maxiter=12,
        uniform_mixture_min=0.0,
        uniform_mixture_max=0.25,
        uniform_mixture_tolerance=1e-6,
        uniform_mixture_maxiter=24,
    )
    rows = score_human_reference(
        [validation, test], prior(), fit, roles=("test",), boundary_mode="constant"
    )
    assert len(rows) == 1
    assert np.isfinite(rows[0]["human_information_gain_bits_per_fixation"])


def test_single_observer_samples_are_excluded_from_human_coverage() -> None:
    validation = sample("v", "validation", [(5, 5), (5, 5), (6, 5)])
    eligible_test = sample("t_eligible", "test", [(4, 4), (4, 4)])
    ineligible_test = sample("t_ineligible", "test", [(4, 4)])
    fit = calibrate_human_kde(
        [validation, eligible_test, ineligible_test],
        prior(),
        calibration_role="validation",
        boundary_mode="constant",
        bandwidth_min=0.4,
        bandwidth_max=3.0,
        bandwidth_coarse_points=5,
        bandwidth_log_tolerance=1e-3,
        bandwidth_refine_maxiter=12,
        uniform_mixture_min=0.0,
        uniform_mixture_max=0.25,
        uniform_mixture_tolerance=1e-6,
        uniform_mixture_maxiter=24,
    )
    rows = score_human_reference(
        [validation, eligible_test, ineligible_test],
        prior(),
        fit,
        roles=("test",),
        boundary_mode="constant",
    )
    assert [row["image_id"] for row in rows] == ["t_eligible"]
