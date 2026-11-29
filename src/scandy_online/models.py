"""Provides the YOLO segmentation model: downloaded (and for CPU mode exported to OpenVINO) on first use."""

import os
import shutil
from pathlib import Path

DEFAULT_MODEL = "yolo26n-seg"


def cache_dir():
    """``$SCANDY_ONLINE_CACHE`` or ``~/.cache/scandy_online``."""
    return Path(os.environ.get("SCANDY_ONLINE_CACHE", Path.home() / ".cache" / "scandy_online"))


def default_weights(name=DEFAULT_MODEL):
    """Return the PyTorch weights ``<cache>/<name>.pt``; downloaded once if missing (used in GPU mode)."""
    weights = cache_dir() / f"{name}.pt"
    if not weights.exists():
        from ultralytics import YOLO

        weights.parent.mkdir(parents=True, exist_ok=True)
        YOLO(str(weights))  # Ultralytics downloads known model names to this path
    return weights


def default_model(name=DEFAULT_MODEL, imgsz=640, device="cpu"):
    """Model for the given device, prepared once if missing.

    :param name: Ultralytics segmentation model, e.g. ``yolo26n-seg`` (fast) or ``yolo26s-seg``
    :param device: ``"cpu"``: OpenVINO export ``<cache>/<name>_openvino_model``;
        ``"gpu"`` / ``"cuda:N"``: PyTorch weights ``<cache>/<name>.pt``
    """
    if str(device).lower() != "cpu":
        return default_weights(name)
    folder = cache_dir() / f"{name}_openvino_model"
    if folder.exists() and any(folder.glob("*.xml")):
        return folder
    from ultralytics import YOLO

    folder.parent.mkdir(parents=True, exist_ok=True)
    print(f"[scandy-online] Preparing {name} (download + OpenVINO export, only once) ...")
    model = YOLO(str(default_weights(name)))
    exported = Path(model.export(format="openvino", imgsz=imgsz))
    if exported.resolve() != folder.resolve():
        shutil.move(str(exported), str(folder))
    return folder
