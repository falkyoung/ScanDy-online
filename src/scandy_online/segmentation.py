"""Frame-wise object segmentation with YOLO + tracking, producing a label map with stable IDs."""

from pathlib import Path

import cv2
import numpy as np


def resolve_device(device):
    """``"cpu"`` stays; ``"gpu"`` means the first CUDA GPU (``"cuda:0"``); ``"cuda:1"`` etc. are passed on.

    Raises a clear error if a GPU is requested but PyTorch cannot see a CUDA device.
    """
    device = str(device).lower()
    if device == "cpu":
        return "cpu"
    if device == "gpu":
        device = "cuda:0"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"GPU mode ({device}) needs an NVIDIA GPU and a CUDA build of PyTorch, but "
                           "torch.cuda.is_available() is False. Use device='cpu' (OpenVINO) instead.")
    return device


#: COCO classes used as objects, as in the ScanDy paper: people, vehicles, animals.
COCO_OBJECT_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]


class OnlineSegmenter:
    """YOLO segmentation + tracking -> label map (H x W, uint8) with IDs that stay stable over frames.

    :param model_path: OpenVINO model folder for CPU mode, PyTorch weights (``.pt``) for GPU mode
        (see :func:`scandy_online.models.default_model`)
    :param size: output size (w, h) of the label map
    :param device: ``"cpu"`` (OpenVINO) or ``"gpu"`` / ``"cuda:N"`` (PyTorch on an NVIDIA GPU)
    :param ov_threads: number of OpenVINO inference threads (``None`` = OpenVINO default; CPU mode only)
    :param tracker: Ultralytics tracker config (default ``tracktrack.yaml``; e.g. ``botsort.yaml``,
        ``bytetrack.yaml`` or a path to a custom yaml)
    """

    def __init__(self, model_path, size, conf=0.25, device="cpu", classes=COCO_OBJECT_CLASSES,
                 ov_threads=None, tracker="tracktrack.yaml"):
        from ultralytics import YOLO

        self.device = resolve_device(device)
        self.model_path = Path(model_path)
        if self.device != "cpu" and self.model_path.suffix != ".pt":
            raise ValueError(f"GPU mode needs PyTorch weights (.pt), got {self.model_path}")
        self.model = YOLO(str(model_path), task="segment")
        self.size = size
        self.conf = conf
        self.classes = list(classes)
        self.ov_threads = ov_threads
        self.tracker = str(tracker)
        self.id_map = {}  # tracker ID -> consecutive ID 1..255

    def __call__(self, frame):
        h, w = frame.shape[:2]
        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf,
                             device=self.device, classes=self.classes, verbose=False)[0]
        # thread limit only for the OpenVINO export (CPU mode), not for PyTorch weights
        if self.ov_threads and self.model_path.suffix != ".pt" and not getattr(self, "_ov_applied", False):
            self._limit_ov_threads()
        label = np.zeros((h, w), dtype=np.uint8)
        if r.masks is not None and r.boxes.id is not None:
            polys = r.masks.xy
            keys = r.boxes.id.int().tolist()
            areas = [cv2.contourArea(p.astype(np.float32)) if len(p) else 0 for p in polys]
            for idx in np.argsort(areas)[::-1]:  # large first, small objects end up on top
                if len(polys[idx]) < 3:
                    continue
                if keys[idx] not in self.id_map:
                    self.id_map[keys[idx]] = min(len(self.id_map) + 1, 255)
                cv2.fillPoly(label, [polys[idx].astype(np.int32)], int(self.id_map[keys[idx]]))
        if (w, h) != self.size:
            label = cv2.resize(label, self.size, interpolation=cv2.INTER_NEAREST)
        return label

    def _limit_ov_threads(self):
        """Recompile the OpenVINO model with ``INFERENCE_NUM_THREADS``.

        Ultralytics compiles the model on the first call without a thread limit; the first frame
        therefore still runs with the OpenVINO default. YOLO itself stays a black box.
        """
        import openvino as ov

        backend = self.model.predictor.model.backend
        core = ov.Core()
        xml = next(self.model_path.glob("*.xml"))
        config = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": int(self.ov_threads)}
        backend.ov_compiled_model = core.compile_model(core.read_model(xml), "CPU", config)
        self._ov_applied = True

    def info(self):
        """Backend details for run metadata."""
        pred = self.model.predictor
        if not pred:
            return {}
        out = {"imgsz": list(pred.imgsz), "backend": pred.model.format, "device": self.device,
               "tracker": self.tracker}
        if out["backend"] == "openvino":
            out["ov_threads"] = pred.model.backend.ov_compiled_model.get_property("INFERENCE_NUM_THREADS")
        return out
