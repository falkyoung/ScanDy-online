"""
Frame sources.

Both sources return ``read_latest(after_index) -> (index, frame, times)`` and
``(None, None, None)`` at the end of the stream. ``times`` holds (ns):

- ``t_due``: when a real camera would deliver the frame (original frame rate of a file;
  equals ``t_read`` for webcams and in stream mode)
- ``t_read``: right before reading/decoding
- ``t_cap``: frame decoded (and downscaled if ``prescale`` is set)

``prescale=(w, h)`` downscales each frame right after decoding, once, in the reading thread
instead of several times later (YOLO, saliency, display). Helpful for inputs >= 1080p.

SequentialReader    every frame in order (stream mode, no frames dropped)
LatestFrameGrabber  own thread reads at the source frame rate; processing always gets the
                    newest frame, older frames are dropped (real-time mode)
"""

import threading
import time

import cv2

from .perf import now


def _open(source):
    cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")
    return cap


def _read(cap, prescale):
    t_read = now()
    ok, frame = cap.read()
    if ok and prescale and frame.shape[1::-1] != tuple(prescale):
        frame = cv2.resize(frame, prescale, interpolation=cv2.INTER_AREA)
    return ok, frame, t_read, now()


class SequentialReader:
    """Reads every frame in order."""

    def __init__(self, source, fps=None, prescale=None):
        self.cap = _open(source)
        self.fps = fps or self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.prescale = prescale
        self.n_captured = 0

    def start(self):
        return self

    def read_latest(self, after_index):
        ok, frame, t_read, t_cap = _read(self.cap, self.prescale)
        if not ok:
            return None, None, None
        self.n_captured += 1
        return self.n_captured - 1, frame, {"t_due": t_read, "t_read": t_read, "t_cap": t_cap}

    def stop(self):
        self.cap.release()


class LatestFrameGrabber:
    """Reads in its own thread at the source frame rate and keeps only the newest frame."""

    def __init__(self, source, fps=None, prescale=None):
        self.is_camera = isinstance(source, int)
        self.cap = _open(source)
        self.fps = fps or self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.prescale = prescale
        self._cond = threading.Condition()
        self._frame = None
        self._index = -1
        self._times = None
        self.n_captured = 0
        self._done = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        t0 = now()
        i = 0
        while not self._done:
            t_due = t0 + int(i * 1e9 / self.fps)
            if not self.is_camera:  # play video files at their original rate to simulate a camera
                wait = (t_due - now()) / 1e9
                if wait > 0:
                    time.sleep(wait)
            ok, frame, t_read, t_cap = _read(self.cap, self.prescale)
            times = {"t_due": t_read if self.is_camera else t_due, "t_read": t_read, "t_cap": t_cap}
            with self._cond:
                if not ok:
                    self._done = True
                    self._cond.notify_all()
                    break
                self._frame, self._index, self._times = frame, i, times
                self.n_captured = i + 1
                self._cond.notify_all()
            i += 1
        self.cap.release()

    def read_latest(self, after_index):
        with self._cond:
            while self._index <= after_index and not self._done:
                self._cond.wait()
            if self._index <= after_index:
                return None, None, None
            return self._index, self._frame, self._times

    def stop(self):
        with self._cond:
            self._done = True
            self._cond.notify_all()
