"""
Online saliency: replaces ScanDy's precomputed feature maps with a map computed per frame.

Static part: spectral residual (Hou & Zhang, 2007).
Motion part: dense optical flow (Farnebäck, 2003) between the previous and the current frame,
with the median flow subtracted as an estimate of camera motion.
Only the previous frame is needed, so it works on a live stream.
"""

import cv2
import numpy as np


class OnlineSaliency:
    """Spectral residual (static) + Farnebäck flow (motion) -> feature map in [0, 1].

    :param size: output size (w, h)
    :param flow_width: width at which the optical flow is computed
    :param work_width: width at which both parts are combined, smoothed and clipped; upscaled
        to ``size`` once at the end (``None`` = full resolution). 480 gives practically the
        same map (r = 1.000) at ~25 % less time.
    """

    def __init__(self, size=(960, 540), flow_width=320, sr_width=64, w_static=0.4, w_motion=0.6,
                 motion_max=4.0, subtract_ego=True, blur_sigma=8, work_width=None):
        self.size = size
        w, h = size
        self.work_size = (work_width, int(round(work_width * h / w))) if work_width and work_width < w else size
        self.flow_width = flow_width
        self.sr_width = sr_width
        self.w_static = w_static
        self.w_motion = w_motion
        self.motion_max = motion_max
        self.subtract_ego = subtract_ego
        self.blur_sigma = blur_sigma
        self.prev_small = None

    @staticmethod
    def _normalize(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

    def _spectral_residual(self, gray):
        h = int(round(self.sr_width * gray.shape[0] / gray.shape[1]))
        small = cv2.resize(gray, (self.sr_width, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        f = np.fft.fft2(small)
        log_amp = np.log(np.abs(f) + 1e-8)
        residual = log_amp - cv2.blur(log_amp, (3, 3))
        sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(f)))) ** 2
        sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 2.5)
        return self._normalize(cv2.resize(sal, self.work_size, interpolation=cv2.INTER_LINEAR))

    def _motion(self, prev_small, gray_small, elapsed_frames):
        flow = cv2.calcOpticalFlowFarneback(prev_small, gray_small, None, pyr_scale=0.5, levels=3,
                                            winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        if self.subtract_ego:
            flow -= np.median(flow.reshape(-1, 2), axis=0)
        mag = np.linalg.norm(flow, axis=2) * (self.size[0] / self.flow_width)
        mag = cv2.resize(mag, self.work_size, interpolation=cv2.INTER_LINEAR)
        return np.clip(mag / (self.motion_max * elapsed_frames), 0, 1)  # motion per frame

    def __call__(self, frame, elapsed_frames=1):
        frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow_h = int(round(self.flow_width * self.size[1] / self.size[0]))
        gray_small = cv2.resize(gray, (self.flow_width, flow_h), interpolation=cv2.INTER_AREA)

        static = self._spectral_residual(gray)
        motion = (np.zeros_like(static) if self.prev_small is None
                  else self._motion(self.prev_small, gray_small, elapsed_frames))
        self.prev_small = gray_small

        sal = (self.w_static * static + self.w_motion * motion) / (self.w_static + self.w_motion)
        sigma = self.blur_sigma * self.work_size[0] / self.size[0]  # same smoothing in image pixels
        sal = np.clip(cv2.GaussianBlur(sal, (0, 0), sigma), 0, 1)
        if self.work_size != self.size:
            sal = cv2.resize(sal, self.size, interpolation=cv2.INTER_LINEAR)
        return sal.astype(np.float16).astype(np.float32)  # float16 precision like ScanDy's stored maps
