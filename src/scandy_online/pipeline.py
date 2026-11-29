"""
Perception (source, YOLO, saliency) and gaze model as producer and consumer.

All pipelines yield the same sequence of :class:`Percept` objects; the main loop iterates over
them and runs ScanDy + output:

SequentialPipeline    perception in the main thread; ScanDy waits for YOLO and vice versa
ThreadedPipeline      perception in its own thread computes frame n+1 while ScanDy computes
                      frame n (parallel as long as OpenVINO/OpenCV release the GIL)
MultiprocessPipeline  perception in its own process (no GIL); frame, label map and feature map
                      are passed via ``multiprocessing.shared_memory`` instead of pickling

With ``parallel=True``, YOLO and saliency additionally run at the same time in two threads.
"""

import multiprocessing as mp
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import shared_memory

import cv2
import numpy as np

from .capture import LatestFrameGrabber, SequentialReader
from .perf import now
from .saliency import OnlineSaliency
from .segmentation import OnlineSegmenter


@dataclass
class Percept:
    """Perception result for one processed video frame."""

    idx: int  #: video frame index
    k: int  #: video frames since the previous percept (1 in stream mode)
    frame: np.ndarray  #: BGR frame, resized to the working size
    label: np.ndarray  #: uint8 label map (0 = background)
    fmap: np.ndarray  #: float32 feature map in [0, 1]
    times: dict = field(default_factory=dict)  #: timestamps in ns (t_due ... t_seg)


def open_source(source, mode, fps=None, prescale=None):
    """``mode="realtime"``: newest frame only; ``mode="stream"``: every frame."""
    if mode not in ("realtime", "stream"):
        raise ValueError(f"mode must be 'realtime' or 'stream', not {mode!r}")
    cls = LatestFrameGrabber if mode == "realtime" else SequentialReader
    return cls(source, fps=fps, prescale=prescale)


class Perception:
    """YOLO + saliency for one frame; remembers the last processed frame (for k).

    ``parallel=True``: saliency runs in its own thread while YOLO runs in the calling thread.
    Both only need the raw frame. Saliency is stateful (previous frame for the flow), so its
    result is always awaited before the next frame.
    """

    def __init__(self, model_path, size, parallel=True, ov_threads=6, sal_work_width=480,
                 sal_flow_width=320, tracker="tracktrack.yaml", device="cpu"):
        self.size = size
        self.segmenter = OnlineSegmenter(model_path, size, ov_threads=ov_threads, tracker=tracker, device=device)
        self.saliency = OnlineSaliency(size, flow_width=sal_flow_width, work_width=sal_work_width)
        self.last_idx = -1
        self._pool = ThreadPoolExecutor(max_workers=1) if parallel else None

    def _saliency(self, raw, k):
        t0 = now()
        fmap = self.saliency(raw, elapsed_frames=k)
        return fmap, t0, now()

    def __call__(self, idx, raw, cap_times):
        t_pick = now()
        k = idx - self.last_idx
        self.last_idx = idx
        if self._pool:
            sal = self._pool.submit(self._saliency, raw, k)
            label = self.segmenter(raw)
            t_yolo = now()
            fmap, t_sal0, t_sal1 = sal.result()
        else:
            label = self.segmenter(raw)
            t_yolo = now()
            fmap, t_sal0, t_sal1 = self._saliency(raw, k)
        t_seg = now()
        frame = cv2.resize(raw, self.size)
        return Percept(idx, k, frame, label, fmap,
                       dict(**cap_times, t_pick=t_pick, t_yolo=t_yolo, t_sal0=t_sal0, t_sal1=t_sal1, t_seg=t_seg))

    def info(self):
        return self.segmenter.info()


def _percepts(source, perception, stop):
    """Fetch frames from the source and run perception until the source ends."""
    last = -1
    while not stop.is_set():
        idx, raw, cap_times = source.read_latest(after_index=last)
        if idx is None:
            return
        last = idx
        yield perception(idx, raw, cap_times)


class SequentialPipeline:
    """Perception and model in one thread, one after the other.

    :param source: video file path or webcam index
    :param mode: ``"realtime"`` or ``"stream"``
    :param model_path: OpenVINO model folder
    :param size: working size (w, h)
    :param prescale: downscale right after decoding (see :mod:`scandy_online.capture`)
    :param perception_opts: keyword arguments for :class:`Perception`
    """

    def __init__(self, source, mode, model_path, size, fps=None, prescale=False, **perception_opts):
        self.perception = Perception(model_path, size, **perception_opts)
        self.source = open_source(source, mode, fps, size if prescale else None)
        self.fps = self.source.fps
        self.n_captured, self.info = 0, {}
        self._stop = threading.Event()

    def __iter__(self):
        self.source.start()
        yield from _percepts(self.source, self.perception, self._stop)

    def stop(self):
        self._stop.set()
        self.source.stop()
        self.n_captured = self.source.n_captured
        self.info = self.perception.info()


class ThreadedPipeline(SequentialPipeline):
    """Like :class:`SequentialPipeline`, but perception runs in its own thread."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # maxsize=1: at most one finished percept waits while the next one is computed;
        # in stream mode no frame is lost.
        self._queue = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            for p in _percepts(self.source, self.perception, self._stop):
                self._put(p)
        finally:
            self._put(None)

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def __iter__(self):
        self.source.start()
        self._thread.start()
        while (p := self._queue.get()) is not None:
            yield p

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        super().stop()


# --- multiprocessing ---------------------------------------------------------------------

N_SLOTS = 3  # percepts in flight: one being used, one waiting, one being written


def _slot_layout(size):
    w, h = size
    return {"frame": ((h, w, 3), np.uint8), "label": ((h, w), np.uint8), "fmap": ((h, w), np.float32)}


def _views(shms, layout):
    """NumPy arrays directly on the shared-memory blocks (no copy)."""
    return [{name: np.ndarray(shape, dtype, buffer=shm.buf)
             for (name, (shape, dtype)), shm in zip(layout.items(), slot)} for slot in shms]


def _worker(source, mode, model_path, size, fps, prescale, perception_opts, shm_names, free, ready, stop):
    """Child process: own source and perception, writes percepts into free slots."""
    layout = _slot_layout(size)
    shms = [[shared_memory.SharedMemory(name=n) for n in slot] for slot in shm_names]
    views = _views(shms, layout)
    perception = Perception(model_path, size, **perception_opts)
    src = open_source(source, mode, fps, size if prescale else None)
    ready.put(("start", {"fps": src.fps}))
    src.start()
    try:
        for p in _percepts(src, perception, stop):
            slot = free.get()
            if slot is None:
                break
            v = views[slot]
            v["frame"][:] = p.frame
            v["label"][:] = p.label
            v["fmap"][:] = p.fmap
            ready.put(("percept", (slot, p.idx, p.k, p.times)))
    finally:
        src.stop()
        ready.put(("end", {"n_captured": src.n_captured, **perception.info()}))
        for slot in shms:
            for shm in slot:
                shm.close()


class MultiprocessPipeline:
    """Perception in a separate process; data exchanged via shared memory. Same arguments as
    :class:`SequentialPipeline`. Scripts using it need an ``if __name__ == "__main__":`` guard."""

    def __init__(self, source, mode, model_path, size, fps=None, prescale=False, **perception_opts):
        ctx = mp.get_context("spawn")  # fresh process, no inherited OpenVINO/thread state
        layout = _slot_layout(size)
        self._shms = [[shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * np.dtype(dt).itemsize)
                       for shape, dt in layout.values()] for _ in range(N_SLOTS)]
        self._views = _views(self._shms, layout)
        self._free, self._ready, self._stop = ctx.Queue(), ctx.Queue(), ctx.Event()
        for s in range(N_SLOTS):
            self._free.put(s)
        names = [[shm.name for shm in slot] for slot in self._shms]
        self._proc = ctx.Process(target=_worker, daemon=True,
                                 args=(source, mode, model_path, size, fps, prescale, perception_opts,
                                       names, self._free, self._ready, self._stop))
        self._proc.start()
        _, msg = self._ready.get()  # waits until the model is loaded and the source is open
        self.fps = msg["fps"]
        self.n_captured, self.info, self._ended = 0, {}, False

    def __iter__(self):
        held = None  # slot of the last yielded percept, freed when the next one is requested
        while True:
            kind, msg = self._ready.get()
            if held is not None:
                self._free.put(held)
                held = None
            if kind == "end":
                self._end(msg)
                return
            slot, idx, k, times = msg
            held = slot
            v = self._views[slot]
            yield Percept(idx, k, v["frame"], v["label"], v["fmap"], times)

    def _end(self, msg):
        self.n_captured = msg.pop("n_captured")
        self.info = msg
        self._ended = True

    def stop(self):
        self._stop.set()
        self._free.put(None)  # in case the worker waits for a free slot
        if not self._ended:  # drain remaining messages so the worker does not block
            try:
                while True:
                    kind, msg = self._ready.get(timeout=2)
                    if kind == "end":
                        self._end(msg)
                        break
            except queue.Empty:
                pass
        self._proc.join(timeout=5)
        if self._proc.is_alive():
            self._proc.terminate()
        for slot in self._shms:
            for shm in slot:
                shm.close()
                shm.unlink()


PIPELINES = {"sequential": SequentialPipeline, "threading": ThreadedPipeline,
             "multiprocessing": MultiprocessPipeline}
