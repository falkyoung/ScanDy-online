"""The two performance changes inside the model are bit-identical to the code they replace."""

import numpy as np
import pytest
from scandy.utils.functions import gaussian_2d
from scipy.ndimage import center_of_mass

from scandy_online import ObjectRegistry, PARAMS_OLL, StreamingObjectModel


def test_separable_gaussian_matches_scandy():
    W, H, sig = 960, 540, 13.72 / 0.06
    model = StreamingObjectModel(W, H, params=PARAMS_OLL)
    rng = np.random.default_rng(1)
    for x, y in zip(rng.integers(-50, W + 50, 100), rng.integers(-50, H + 50, 100)):
        np.testing.assert_array_equal(model._gaze_gaussian(x, y, sig), gaussian_2d(x, y, W, H, sig))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_registry_matches_center_of_mass(seed):
    rng = np.random.default_rng(seed)
    label = np.zeros((90, 160), np.uint8)
    for obj_id in (3, 7, 12):  # non-consecutive external IDs
        y, x = rng.integers(0, 70), rng.integers(0, 130)
        label[y:y + rng.integers(5, 20), x:x + rng.integers(5, 30)] = obj_id
    reg = ObjectRegistry()
    reg.update(0, label)
    reg.update(1, label)  # second frame gives a shift
    for obj in reg.objects[1:]:
        ext = reg.ext_ids[obj.id]
        mask = label == ext
        np.testing.assert_array_equal(obj.object_maps[1], mask)
        assert obj.pxsize[-1] == mask.sum()
        cy, cx = center_of_mass(mask)
        assert np.array_equal(obj._last_position, np.array([cx, cy], dtype=int))
