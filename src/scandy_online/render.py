"""
Render a recorded run (``scandy-online --record run.npz``) after the fact.

- :func:`render_video`: the input video with the simulated gaze (optionally with overlays)
- :func:`render_side_by_side`: three versions next to each other:
  gaze only | gaze + segmentation | gaze + saliency

All versions show the same run and therefore the same scanpath. As in the live output, every
processed frame is written k times, so the video plays at the original frame rate. Output is
H.264 (plays in browsers and notebooks) if ``ffmpeg`` is available, otherwise MPEG-4.
"""

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .viz import draw_gaze, draw_saliency, draw_segmentation

VERSIONS = ("ScanDy", "ScanDy + segmentation", "ScanDy + saliency")


def _label(img, text):
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _recorded_frames(video, record):
    """Yield (frame, label map, feature map, gaze, previous gaze, k) per processed frame, at working size."""
    rec = np.load(record)
    size = tuple(int(v) for v in rec["size"])
    cap = cv2.VideoCapture(str(video))
    pos, frame, prev_gaze = -1, None, None
    try:
        for idx, k, gaze, label, fmap in zip(rec["idx"], rec["k"], rec["gaze"], rec["label"], rec["fmap"]):
            while pos < idx:  # advance the source to the processed frame
                ok, frame = cap.read()
                pos += 1
            yield (cv2.resize(frame, size), cv2.resize(label, size, interpolation=cv2.INTER_NEAREST),
                   cv2.resize(fmap.astype(np.float32), size, interpolation=cv2.INTER_LINEAR), gaze, prev_gaze, int(k))
            prev_gaze = gaze
    finally:
        cap.release()


def _write(out_path, fps, frame_size, rows):
    """Write (image, repeat) pairs; re-encode to H.264 with ffmpeg if available."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    raw = out_path.with_suffix(".tmp.mp4") if ffmpeg else out_path
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    for img, k in rows:
        for _ in range(k):
            writer.write(img)
    writer.release()
    if ffmpeg:
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", "23", "-preset", "veryfast", str(out_path)], check=True)
        raw.unlink()
    return out_path


def render_video(video, record, out_path, segmentation=False, saliency=False):
    """The input video with ScanDy-online's simulated gaze (dot; dotted line at saccades).

    :param video: the source video of the recorded run
    :param record: ``.npz`` written with ``--record``
    :param segmentation, saliency: also overlay object masks / the saliency map
    :return: path of the written video
    """
    fps = float(np.load(record)["fps"])
    size = tuple(int(v) for v in np.load(record)["size"])

    def rows():
        for base, label, fmap, gaze, prev_gaze, k in _recorded_frames(video, record):
            img = base
            if saliency:
                img = draw_saliency(img, fmap)
            if segmentation:
                img = draw_segmentation(img, label)
            yield draw_gaze(img, gaze, prev_gaze), k

    return _write(out_path, fps, size, rows())


def render_side_by_side(video, record, out_path, tile_width=640):
    """Three versions of a recorded run next to each other: gaze | + segmentation | + saliency.

    :param video: the source video of the recorded run
    :param record: ``.npz`` written with ``--record``
    :return: path of the written video
    """
    rec = np.load(record)
    size, fps = tuple(int(v) for v in rec["size"]), float(rec["fps"])
    tile = (tile_width, int(round(tile_width * size[1] / size[0])))

    def rows():
        for base, label, fmap, gaze, prev_gaze, k in _recorded_frames(video, record):
            views = [base.copy(), draw_segmentation(base.copy(), label), draw_saliency(base.copy(), fmap)]
            yield np.hstack([_label(cv2.resize(draw_gaze(v, gaze, prev_gaze), tile), name)
                             for v, name in zip(views, VERSIONS)]), k

    return _write(out_path, fps, (3 * tile[0], tile[1]), rows())
