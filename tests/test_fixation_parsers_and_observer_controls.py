import numpy as np
import pytest

from hma.datasets.fixation_parsers import (
    load_cat2000_observer_fixations,
    load_salicon_observer_fixations,
)
scipy_io = pytest.importorskip("scipy.io")


def test_load_salicon_observer_fixations_reads_gaze_fixations(tmp_path):
    path = tmp_path / "salicon_fixations.mat"
    gaze = np.empty((2,), dtype=object)
    gaze[0] = {"fixations": np.asarray([[1, 2], [3, 4]], dtype=np.uint16)}
    gaze[1] = {"fixations": np.asarray([[5, 6]], dtype=np.uint16)}
    scipy_io.savemat(path, {"gaze": gaze})

    observers = load_salicon_observer_fixations(path)

    assert len(observers) == 2
    assert np.allclose(observers[0], [[1, 2], [3, 4]])
    assert np.allclose(observers[1], [[5, 6]])


def test_load_cat2000_observer_fixations_reads_fixlocs_mask(tmp_path):
    path = tmp_path / "cat_fixlocs.mat"
    fix_locs = np.zeros((4, 5), dtype=np.uint8)
    fix_locs[1, 2] = 1
    fix_locs[3, 4] = 1
    scipy_io.savemat(path, {"fixLocs": fix_locs})

    observers = load_cat2000_observer_fixations(path)

    assert len(observers) == 1
    assert np.allclose(observers[0], [[2, 1], [4, 3]])
