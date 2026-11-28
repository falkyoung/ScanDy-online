"""Gaze visualization in the style of ScanDy's ``video_output_gif`` (OpenCV instead of matplotlib)."""

import cv2
import numpy as np

#: matplotlib tab10 in BGR
GAZE_COLORS = [(180, 119, 31), (14, 127, 255), (44, 160, 44), (40, 39, 214), (189, 103, 148),
               (75, 86, 140), (194, 119, 227), (127, 127, 127), (34, 189, 188), (207, 190, 23)]
DOT_RADIUS = 11  # matches scatter s=150
DOT_ALPHA = 0.8
SAC_DOT = 12  # squares of the saccade line (linewidth=7, ls=":")
SAC_STEP = 20


def draw_saccade(img, p0, p1, color):
    """Dotted line of squares from ``p0`` to ``p1``; skipped for small drifts within a foveation."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    dist = np.linalg.norm(p1 - p0)
    if dist < DOT_RADIUS:
        return
    half = SAC_DOT // 2
    for t in np.arange(0, dist, SAC_STEP):
        x, y = (p0 + (p1 - p0) * t / dist).astype(int)
        cv2.rectangle(img, (x - half, y - half), (x + half, y + half), color, -1)


def draw_gaze(frame, gaze, prev_gaze=None, color_idx=0):
    """Semi-transparent gaze dot; if ``prev_gaze`` differs (saccade), also the dotted saccade line."""
    color = GAZE_COLORS[color_idx % len(GAZE_COLORS)]
    x, y = int(gaze[0]), int(gaze[1])
    overlay = frame.copy()
    cv2.circle(overlay, (x, y), DOT_RADIUS, color, -1, cv2.LINE_AA)
    frame = cv2.addWeighted(overlay, DOT_ALPHA, frame, 1 - DOT_ALPHA, 0)
    if prev_gaze is not None:
        draw_saccade(frame, prev_gaze, gaze, color)
    return frame


def draw_saliency(frame, feature_map, alpha=0.5):
    """Overlay the feature map as a heat map (stretched to 0..1 per frame)."""
    fmap = np.asarray(feature_map, dtype=np.float32)
    lo, hi = fmap.min(), fmap.max()
    norm = (fmap - lo) / (hi - lo) if hi > lo else np.zeros_like(fmap)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, 1 - alpha, heat, alpha, 0)


def _object_color(obj_id):
    """Fixed, well distinguishable color per object ID (BGR)."""
    hue = int((obj_id * 47) % 180)
    hsv = np.uint8([[[hue, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_segmentation(frame, label_map, alpha=0.4):
    """Overlay object masks in color, with outline and ID."""
    out = frame.copy()
    overlay = frame.copy()
    for obj_id in np.unique(label_map):
        if obj_id == 0:
            continue
        mask = (label_map == obj_id).astype(np.uint8)
        color = _object_color(int(obj_id))
        overlay[mask > 0] = color
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 2)
        ys, xs = np.nonzero(mask)
        cv2.putText(out, str(int(obj_id)), (int(xs.mean()), int(ys.mean())),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    blended = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    edges = np.any(out != frame, axis=2)  # keep outlines and IDs sharp on top of the blend
    blended[edges] = out[edges]
    return blended
