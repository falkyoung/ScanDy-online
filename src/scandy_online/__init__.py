"""ScanDy-online: ScanDy's object-based scanpath model, live on a video stream."""

__version__ = "0.1.0"

from .capture import LatestFrameGrabber, SequentialReader
from .models import default_model, default_weights
from .perf import PerfLog, now
from .pipeline import PIPELINES, MultiprocessPipeline, Percept, Perception, SequentialPipeline, ThreadedPipeline
from .registry import ObjectRegistry
from .saliency import OnlineSaliency
from .segmentation import OnlineSegmenter
from .stream_model import PARAMS_OLL, StreamingObjectModel
from .viz import draw_gaze, draw_saliency, draw_segmentation

__all__ = [
    "__version__", "StreamingObjectModel", "PARAMS_OLL", "ObjectRegistry", "OnlineSegmenter", "OnlineSaliency",
    "Perception", "Percept", "PIPELINES", "SequentialPipeline", "ThreadedPipeline", "MultiprocessPipeline",
    "SequentialReader", "LatestFrameGrabber", "default_model", "default_weights", "PerfLog", "now",
    "draw_gaze", "draw_saliency", "draw_segmentation",
]
