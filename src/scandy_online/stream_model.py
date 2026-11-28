"""
ScanDy's object-based model, running frame by frame on a stream.

ScanDy's ``Model.sgl_vid_run`` loops over all frames of a preloaded video. Here, that loop is
split into ``start(seed)``, ``step(label_map, feature_map, elapsed_frames)`` and
``finish(n_frames)``. The five modules (``update_features`` ... ``update_gaze``) are ScanDy's;
the bookkeeping in ``step()``/``finish()`` follows ``sgl_vid_run``. With the same masks,
feature maps and seed, the scanpath is identical to offline ScanDy (see ``tests/``).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from neurolib.utils.collections import dotdict
from scandy.models.ObjectModel import ObjectModel
from scandy.utils.functions import anisotropic_centerbias

from .registry import CurrentFrame, ObjectRegistry

DFOV_COLUMNS = ["nfov", "frame_start", "frame_end", "duration_ms", "x_start", "y_start",
                "x_end", "y_end", "sac_amp_dva", "sac_dur"]

#: Parameter set O_ll from the ScanDy examples (Roth et al., 2023).
PARAMS_OLL = {"ddm_thres": 1.873, "ddm_sig": 0.241, "att_dva": 13.72, "ior_decay": 198.9, "ior_inobj": 0.76}


def default_params(cfg):
    """Like ``ObjectModel.load_default_modelparams``, without checks for dataset files."""
    par = dotdict({})
    par.rs = None
    par.startpos = np.array([cfg.VID_SIZE_X // 2, cfg.VID_SIZE_Y // 2])
    par.ior_decay = 1.0 * cfg.FPS
    par.ior_inobj = 0.5
    par.att_dva = 6.0
    par.ddm_thres = 0.3
    par.ddm_sig = 0.01
    par.drift_sig = cfg.DVA_TO_PX / 8.0
    par.use_flow = False
    par.use_objects = True
    par.use_objectfiles = True
    par.centerbias = "anisotropic_default"
    par.featuretype = "online"
    par.sglrun_return = False
    return par


class StreamingObjectModel(ObjectModel):
    """ScanDy's ``ObjectModel`` with a ``start()`` / ``step()`` / ``finish()`` API.

    :param width, height: frame size in pixels (label and feature maps must match)
    :param fps: frame rate of the source
    :param px_to_dva: degrees of visual angle per pixel (viewing geometry)
    :param params: ScanDy model parameters, e.g. :data:`PARAMS_OLL`
    :param fast_gaussian: compute module II's Gaussian from two 1D vectors (bit-identical, ~16x faster)
    """

    name = "obj_stream"
    description = "ScanDy object-based model, frame by frame on a stream."

    def __init__(self, width, height, fps=30, px_to_dva=0.06, params=None, fast_gaussian=True):
        cfg = SimpleNamespace(FPS=fps, PX_TO_DVA=px_to_dva, DVA_TO_PX=1.0 / px_to_dva,
                              VID_SIZE_X=width, VID_SIZE_Y=height)  # replaces ScanDy's Dataset
        par = default_params(cfg)
        if params:
            par.update(params)
        super().__init__(Dataset=cfg, params=par)
        self._centerbias = (anisotropic_centerbias(width, height)
                            if par["centerbias"] == "anisotropic_default" else 1.0)
        self.fast_gaussian = fast_gaussian
        self._px_x = np.arange(0, width)  # pixel coordinates as in uf.gaussian_2d
        self._px_y = np.arange(0, height)

    # --- module II with a separable Gaussian -------------------------------------------------

    def _gaze_gaussian(self, x0, y0, sig):
        """Bit-identical to ``scandy.utils.functions.gaussian_2d(x0, y0, W, H, sig)`` without a grid.

        ``((X - x0) / sig)**2`` only depends on the column and ``((Y - y0) / sig)**2`` only on the
        row. Both terms are computed as 1D vectors and expanded to the image by broadcasting, so
        every pixel value results from the same floating-point operations.
        """
        a = ((self._px_x - x0) / sig) ** 2
        b = ((self._px_y - y0) / sig) ** 2
        return np.exp(-0.5 * (a[None, :] + b[:, None]))

    def update_sensitivity(self):
        """Module II as in ScanDy's ``ObjectModel.update_sensitivity``, with :meth:`_gaze_gaussian`."""
        if not self.fast_gaussian:
            return super().update_sensitivity()
        for obj in self.video_data["object_list"]:
            obj.update_foveation(self._current_frame, self._gaze_loc)
        gaze_gaussian = self._gaze_gaussian(self._gaze_loc[0], self._gaze_loc[1],
                                            self.params["att_dva"] * self.Dataset.DVA_TO_PX)
        for obj in self.video_data["object_list"][1:]:
            if obj.foveated:
                gaze_gaussian[obj.object_maps[self._current_frame]] = 1.0
        self._sens_map = gaze_gaussian
        if self.params["sglrun_return"]:
            self._all_sens.append(self._sens_map.copy())

    # --- streaming loop ----------------------------------------------------------------------

    def start(self, seed=None):
        """Reset the model. ``seed=None`` or ``0`` sets no seed (as in ScanDy)."""
        self.params["rs"] = seed
        self.registry = ObjectRegistry()
        self.video_data = dotdict({"object_list": self.registry.objects, "feature_maps": CurrentFrame()})
        if seed:
            np.random.seed(seed)
        self.reinit_for_sgl_run()
        # as in sgl_vid_run before the loop
        self._gaze_loc = self.params["startpos"].copy()
        self._scanpath.append(self._gaze_loc.copy())
        self._t = 0.0
        self._nfov = 0
        self._dfov_list = []
        self._fov_start_f = 0
        self._fov_start_t = 0.0
        self._ongoing_sacdur = 0.0
        self._prev_sacdur = 0.0
        self._prev_sacamp = np.nan
        self._fov_start_loc = self._gaze_loc.copy()
        self._frame_dt = self._dt  # duration of one video frame in ms
        self._step_idx = -1  # model steps (= processed frames)
        self._frame = -1  # index of the last processed video frame
        self._gaze_frames = [0]  # video frame from which each scanpath entry is valid

    def _grow_object_arrays(self):
        n = len(self.registry)
        if len(self._decision_objs) < n:
            pad = n - len(self._decision_objs)
            self._decision_objs = np.concatenate([self._decision_objs, np.zeros(pad)])
            self._ior_objs = np.concatenate([self._ior_objs, np.zeros(pad)])

    def step(self, label_map, feature_map, elapsed_frames=1):
        """One iteration of ScanDy's ``sgl_vid_run`` loop.

        :param label_map: object IDs (H x W, 0 = background), consistent over frames
        :param feature_map: saliency in [0, 1] without center bias (H x W)
        :param elapsed_frames: video frames since the last step (k). ``k = 1`` is identical to
            offline ScanDy; ``k > 1`` covers k frames of video time (real time with dropped frames):
            evidence noise, IOR decay and gaze drift are scaled as if k single steps had happened.
        :return: (gaze position (x, y), whether a saccade was triggered)
        """
        k = int(elapsed_frames)
        assert k >= 1
        self._step_idx += 1
        self._frame += k
        f = self._frame
        self._current_frame = self._step_idx
        self.registry.update(self._step_idx, label_map)
        self._grow_object_arrays()
        self.video_data["feature_maps"].frame = self._step_idx
        self.video_data["feature_maps"].data = feature_map * self._centerbias

        self._dt = k * self._frame_dt
        self._cur_fov_frac = np.clip((self._cur_waiting_time + self._dt - self._ongoing_sacdur) / self._dt, 0.0, 1.0)
        if self._cur_fov_frac == 0.0:
            self._cur_waiting_time += self._dt
        else:
            self._cur_waiting_time = 0
            self._ongoing_sacdur = 0.0

        if k > 1:  # the modules compute one frame; per-frame quantities are scaled for k frames
            base = {key: self.params[key] for key in ("ddm_sig", "ior_decay", "drift_sig")}
            fov_part_ms = self._cur_fov_frac * self._dt
            self._cur_fov_frac *= k
            self.params["ddm_sig"] = base["ddm_sig"] / np.sqrt(k)
            self.params["ior_decay"] = base["ior_decay"] / k
            self.params["drift_sig"] = base["drift_sig"] * np.sqrt(k)

        self.update_features()
        self.update_sensitivity()
        self.update_ior()
        self.update_decision()
        self.update_gaze()

        if k > 1:
            self.params.update(base)
            if self._new_target is not None:  # saccade not before the end of the previous one
                self._cur_waiting_time = min(self._cur_waiting_time, fov_part_ms)

        self._t += self._dt
        saccade = self._new_target is not None
        if saccade:
            fov_dur = self._t - self._fov_start_t - self._cur_waiting_time
            self._dfov_list.append([self._nfov, self._fov_start_f, f, fov_dur,
                                    self._fov_start_loc[0], self._fov_start_loc[1],
                                    self._prev_gaze_loc[0], self._prev_gaze_loc[1],
                                    self._prev_sacamp, self._prev_sacdur])
            self._fov_start_loc = self._gaze_loc.copy()
            self._prev_sacamp = np.linalg.norm(self._gaze_loc - self._prev_gaze_loc) * self.Dataset.PX_TO_DVA
            self._ongoing_sacdur = self.calc_sac_dur(self._prev_sacamp)
            self._prev_sacdur = self._ongoing_sacdur.copy()
            self._fov_start_t = self._fov_start_t + fov_dur + self._prev_sacdur
            self._fov_start_f = int(self._fov_start_t // self._frame_dt)
            self._f_sac.append(f)
            self._nfov += 1

        self._scanpath.append(self._gaze_loc.copy())
        self._gaze_frames.append(f + 1)
        return self._gaze_loc.copy(), saccade

    @property
    def gaze(self):
        """Current gaze position (x, y) in pixels."""
        return self._gaze_loc.copy()

    def finish(self, n_frames=None):
        """Close the last foveation, as at the end of ``sgl_vid_run``.

        :return: dict with ``gaze`` (scanpath), ``gaze_frames`` (video frame from which each
            entry is valid), ``f_sac`` (saccade frames) and ``dfov`` (foveation table)
        """
        if n_frames is None:
            n_frames = self._frame + 2
        if self._fov_start_f < n_frames:
            self._dfov_list.append([self._nfov, self._fov_start_f, n_frames - 1,
                                    self._t - self._fov_start_t + self._frame_dt,
                                    self._fov_start_loc[0], self._fov_start_loc[1],
                                    self._gaze_loc[0], self._gaze_loc[1],
                                    self._prev_sacamp, self._prev_sacdur])
        valid = [i for i, gf in enumerate(self._gaze_frames) if gf < n_frames]
        return {
            "gaze": np.asarray(self._scanpath)[valid],
            "gaze_frames": np.asarray(self._gaze_frames)[valid],
            "f_sac": np.asarray(self._f_sac),
            "dfov": pd.DataFrame(self._dfov_list, columns=DFOV_COLUMNS),
        }
