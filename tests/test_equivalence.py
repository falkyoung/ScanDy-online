"""
Core claim: ScanDy offline (``ObjectModel.sgl_vid_run``) and the streaming model (``step()`` with
k = 1) produce exactly the same scanpath from the same masks, feature maps and seed.
"""

import numpy as np
import pandas as pd
import pytest
from scandy.models.ObjectModel import ObjectModel
from scandy.utils.dataclass import Dataset

from scandy_online import PARAMS_OLL, StreamingObjectModel

from .conftest import FPS, PX_TO_DVA, H, W

VIDEO = "synthetic"
SEEDS = [1, 7, 42]


@pytest.fixture(scope="module")
def offline_dataset(tmp_path_factory, synthetic):
    """Minimal ScanDy dataset on disk."""
    masks, sal = synthetic
    root = tmp_path_factory.mktemp("scandy_data")
    for sub in ("polished_segmentation", "featuremaps/online", "featuremaps/molin"):
        (root / sub).mkdir(parents=True)  # ObjectModel checks that the default "molin" folder exists
    np.save(root / "polished_segmentation" / f"{VIDEO}.npy", masks)
    np.save(root / "featuremaps" / "online" / f"{VIDEO}.npy", sal)
    pd.DataFrame(columns=["video"]).to_csv(root / "gt_empty.csv", index=False)
    return Dataset({"PATH": f"{root}/", "FPS": FPS, "PX_TO_DVA": PX_TO_DVA, "FRAMES_ALL_VIDS": len(masks),
                    "gt_foveation_df": "gt_empty.csv", "used_videos": [VIDEO]})


def run_offline(dataset, seed):
    """A fresh model per seed: running several seeds in one ObjectModel changes the last frame."""
    model = ObjectModel(dataset)
    model.params["featuretype"] = "online"
    model.params["sglrun_return"] = False
    model.params.update(PARAMS_OLL)
    model.params["rs"] = seed
    model.load_videodata(VIDEO)
    return model.sgl_vid_run(VIDEO)


def run_stream(synthetic, seed, fast_gaussian=True):
    masks, sal = synthetic
    model = StreamingObjectModel(W, H, fps=FPS, px_to_dva=PX_TO_DVA, params=PARAMS_OLL, fast_gaussian=fast_gaussian)
    model.start(seed=seed)
    for f in range(len(masks) - 1):  # offline loops over n - 1 frames
        model.step(masks[f], sal[f])
    return model.finish(n_frames=len(masks))


@pytest.fixture(scope="module")
def offline(offline_dataset):
    return {seed: run_offline(offline_dataset, seed) for seed in SEEDS}


@pytest.mark.parametrize("seed", SEEDS)
def test_reference_is_not_trivial(offline, seed):
    assert len(offline[seed]["f_sac"]) > 0, "no saccades, the comparison would be empty"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fast_gaussian", [True, False])
def test_stream_equals_offline(offline, synthetic, seed, fast_gaussian):
    ref, res = offline[seed], run_stream(synthetic, seed, fast_gaussian)
    np.testing.assert_array_equal(res["gaze"], ref["gaze"])
    np.testing.assert_array_equal(res["f_sac"], ref["f_sac"])
    pd.testing.assert_frame_equal(res["dfov"], ref["dfov"], check_dtype=False, check_exact=False, rtol=1e-12)


def test_dropped_frames_run(synthetic):
    """Real-time mode: steps with k > 1 cover the same video time and keep the model running."""
    masks, sal = synthetic
    model = StreamingObjectModel(W, H, fps=FPS, px_to_dva=PX_TO_DVA, params=PARAMS_OLL)
    model.start(seed=3)
    f = 0
    for k in [1, 3, 2, 1, 4] * 10:
        if f + k >= len(masks):
            break
        f += k
        model.step(masks[f], sal[f], elapsed_frames=k)
    res = model.finish()
    assert res["gaze_frames"][-1] <= f + 1 and len(res["dfov"]) >= 1
