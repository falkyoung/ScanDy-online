"""Provides the YOLO segmentation model: downloaded and exported to OpenVINO on first use."""

import os
import shutil
from pathlib import Path

DEFAULT_MODEL = "yolo26n-seg"


def cache_dir():
    """``$SCANDY_ONLINE_CACHE`` or ``~/.cache/scandy_online``."""
    return Path(os.environ.get("SCANDY_ONLINE_CACHE", Path.home() / ".cache" / "scandy_online"))


def default_model(name=DEFAULT_MODEL, imgsz=640):
    """Return the OpenVINO folder of ``name``; download the PyTorch weights and export once if missing.

    :param name: Ultralytics segmentation model, e.g. ``yolo26n-seg`` (fast) or ``yolo26s-seg``
    :return: path to ``<cache>/<name>_openvino_model``
    """
    folder = cache_dir() / f"{name}_openvino_model"
    if folder.exists() and any(folder.glob("*.xml")):
        return folder
    from ultralytics import YOLO

    folder.parent.mkdir(parents=True, exist_ok=True)
    weights = cache_dir() / f"{name}.pt"
    print(f"[scandy-online] Preparing {name} (download + OpenVINO export, only once) ...")
    model = YOLO(str(weights))  # Ultralytics downloads known model names to this path
    exported = Path(model.export(format="openvino", imgsz=imgsz))
    if exported.resolve() != folder.resolve():
        shutil.move(str(exported), str(folder))
    return folder
