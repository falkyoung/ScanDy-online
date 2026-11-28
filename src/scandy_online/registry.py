"""
Incremental object registry, the streaming replacement for ScanDy's ``ObjectFile`` setup.

ScanDy builds one ``ObjectFile`` per object from the masks of the *whole* video. Here,
objects are created as soon as they appear in the stream and filled frame by frame. The
methods of ScanDy's ``ObjectFile`` (``update_foveation``, ``update_ior``,
``update_evidence``) are inherited unchanged.
"""

import numpy as np
from scandy.models.objectfile import ObjectFile


class CurrentFrame:
    """Holds only the current frame but can be indexed like ScanDy's full-video arrays.

    ``x[frame]`` and ``x[frame, y, x]`` work as in ScanDy; asking for any other frame raises,
    so ScanDy's modules run unchanged on streaming data.
    """

    def __init__(self, frame=-1, data=None):
        self.frame = frame
        self.data = data

    def __getitem__(self, key):
        if isinstance(key, tuple):
            self._check(key[0])
            return self.data[key[1:]]
        self._check(key)
        return self.data

    def _check(self, f):
        if f != self.frame:
            raise IndexError(f"Frame {f} requested, only frame {self.frame} is available")


class StreamObjectFile(ObjectFile):
    """ScanDy ``ObjectFile`` that is filled frame by frame (``ObjectFile.__init__`` is skipped on purpose)."""

    def __init__(self, obj_id, first_frame):
        self.id = obj_id
        self.ground = obj_id == 0
        self.name = "Ground" if self.ground else f"Object {obj_id}"
        self.object_maps = CurrentFrame()
        self.foveated = False
        self.decision_variable = 0
        self._ior_tempmem = 0
        self.ior = 0
        # before its first appearance, as in ScanDy: not visible, size 0
        self.appears_in = [False] * first_frame
        self.pxsize = [0] * first_frame
        self.shift = [0] * first_frame
        self._last_position = np.array([0, 0], dtype=int)

    def add_frame(self, frame, mask, pxsize, centroid):
        """``pxsize`` and ``centroid`` (x, y) are precomputed by :meth:`ObjectRegistry.update`."""
        appears = pxsize > 0
        self.object_maps.frame = frame
        self.object_maps.data = mask
        self.appears_in.append(appears)
        self.pxsize.append(pxsize)
        if not self.ground:
            # as ObjectFile._get_position: centroid truncated to int, (0, 0) if not visible
            position = np.array(centroid if appears else (0, 0), dtype=int)
            self.shift.append(0 if frame == 0 else position - self._last_position)
            self._last_position = position


class ObjectRegistry:
    """
    New label IDs get internal IDs 1, 2, 3, ... in order of their first appearance.

    All per-object statistics come from a few ``np.bincount`` passes over the label map
    instead of several passes over each object's mask:

    - area of every ID: one ``bincount`` over the image (replaces ``np.unique``,
      ``mask.any()`` and ``mask.sum()`` per object)
    - centroids: ``bincount`` weighted with pixel coordinates, over object pixels only
      (replaces ``scipy.ndimage.center_of_mass`` per object; bit-identical, see tests)
    - one boolean mask per object (``label_map == id``), still needed by ScanDy's modules
    """

    def __init__(self):
        self.objects = [StreamObjectFile(0, first_frame=0)]  # index = internal ID
        self.id_map = {}  # external ID -> internal ID
        self.ext_ids = [0]  # internal ID -> external ID
        self.frame = -1

    def update(self, frame, label_map):
        assert frame == self.frame + 1, f"Frames must be consecutive ({self.frame} -> {frame})"
        self.frame = frame
        width = label_map.shape[1]
        flat = label_map.ravel()

        counts = np.bincount(flat)  # area per external ID
        for ext_id in np.flatnonzero(counts[1:]) + 1:  # ascending, like np.unique
            if ext_id not in self.id_map:
                self.id_map[ext_id] = len(self.objects)
                self.ext_ids.append(ext_id)
                self.objects.append(StreamObjectFile(len(self.objects), first_frame=frame))

        idx = np.flatnonzero(flat)  # object pixels only
        ids = flat[idx]
        x, y = idx % width, idx // width
        # sums of integer coordinates are exact in float64, so the division is
        # bit-identical to scipy.ndimage.center_of_mass
        sum_x = np.bincount(ids, weights=x, minlength=len(counts))
        sum_y = np.bincount(ids, weights=y, minlength=len(counts))

        for obj, ext_id in zip(self.objects, self.ext_ids):
            px = int(counts[ext_id]) if ext_id < len(counts) else 0
            centroid = (sum_x[ext_id] / px, sum_y[ext_id] / px) if px and ext_id else None
            obj.add_frame(frame, label_map == ext_id, px, centroid)

    def __len__(self):
        return len(self.objects)
