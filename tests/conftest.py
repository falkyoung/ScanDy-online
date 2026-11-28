"""Synthetic test data: moving rectangles as objects, smooth random saliency."""

import numpy as np
import pytest

W, H, N = 240, 135, 90  # small frames; PX_TO_DVA scaled so the viewing geometry matches 960 px @ 0.06
PX_TO_DVA = 0.06 * 960 / W
FPS = 30


@pytest.fixture(scope="session")
def synthetic():
    rng = np.random.default_rng(0)
    masks = np.zeros((N, H, W), np.uint8)
    # three objects, IDs in order of first appearance (required for offline == streaming)
    objects = [(1, 0, 20, 30, 40, 1.2), (2, 15, 140, 60, 30, -0.8), (3, 40, 60, 90, 25, 1.5)]
    for obj_id, first, x0, y0, size, vx in objects:
        for f in range(first, N):
            x = int(x0 + vx * (f - first)) % (W - size)
            masks[f, y0:y0 + size, x:x + size] = obj_id
    sal = rng.random((N, H, W)).astype(np.float32)
    k = np.exp(-0.5 * (np.arange(-15, 16) / 5.0) ** 2)
    k /= k.sum()
    for axis in (1, 2):  # smooth along y and x
        sal = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), axis, sal)
    sal = (sal - sal.min()) / (sal.max() - sal.min())
    sal = np.clip(sal + 0.4 * (masks > 0), 0, 1).astype(np.float16).astype(np.float32)
    return masks, sal
