"""Centrelines from pixels: thinning, longest path, width.

Needed whenever the input is raster rather than an annotation: a multilabel
NPZ, a label image, a stack of per-instance pages. Each instance is already
separated in those formats, so this module never has to *group* anything --
that is PLECTA's job and stays there. All it does is turn one instance's pixels
into an ordered polyline and a width.

Deterministic and dependency-light: Zhang-Suen thinning in numpy, a
double-sweep longest path over the 8-connected skeleton, and the Euclidean
distance transform (scipy) for the width.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

# Instances smaller than this are debris, not filaments: too few pixels to
# thin at all, or a centreline too short to have a direction.
MIN_SKELETON_PX = 6
MIN_LENGTH_PX = 6.0


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning to an 8-connected one-pixel skeleton.

    Vectorised: each pass evaluates the two sub-iteration conditions over the
    whole image at once, so cost is (image size x number of passes) and the
    number of passes is set by the stroke's half-width, not by its length.
    """
    image = np.ascontiguousarray(mask, dtype=np.uint8).copy()
    while True:
        removed = False
        for sub_iteration in (0, 1):
            padded = np.pad(image, 1)
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = sum(((ring[k] == 0) & (ring[k + 1] == 1)).astype(np.uint8)
                              for k in range(8))
            common = ((image == 1) & (neighbours >= 2) & (neighbours <= 6)
                      & (transitions == 1))
            if sub_iteration == 0:
                condition = common & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                condition = common & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if condition.any():
                image[condition] = 0
                removed = True
        if not removed:
            return image.astype(bool)


_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _adjacency(points: List[Tuple[int, int]]) -> Dict[int, List[int]]:
    index = {point: k for k, point in enumerate(points)}
    adjacency: Dict[int, List[int]] = {k: [] for k in range(len(points))}
    for k, (row, col) in enumerate(points):
        for dr, dc in _OFFSETS:
            other = index.get((row + dr, col + dc))
            if other is not None:
                adjacency[k].append(other)
    return adjacency


def _farthest(start: int, adjacency: Dict[int, List[int]]) -> Tuple[int, Dict[int, int]]:
    parent = {start: -1}
    order = [start]
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for other in adjacency[node]:
            if other not in parent:
                parent[other] = node
                order.append(other)
                queue.append(other)
    return order[-1], parent


def longest_path(skeleton: np.ndarray) -> np.ndarray:
    """The skeleton's diameter path, as ordered (row, col) pixels.

    Two breadth-first sweeps: the farthest pixel from an arbitrary start, then
    the farthest from that one. On a tree that is exactly the diameter; on a
    skeleton with a small loop it is the longest simple walk the sweep finds,
    which is the right answer for a filament either way.
    """
    rows, cols = np.nonzero(skeleton)
    if not len(rows):
        return np.zeros((0, 2), dtype=np.int64)
    points = list(zip(rows.tolist(), cols.tolist()))
    adjacency = _adjacency(points)
    # start from the lowest-index pixel so the result cannot depend on
    # traversal accidents
    end_a, _parent = _farthest(0, adjacency)
    end_b, parent = _farthest(end_a, adjacency)
    walk = []
    node = end_b
    while node != -1:
        walk.append(points[node])
        node = parent[node]
    return np.asarray(walk, dtype=np.int64)


def _smooth_and_resample(path_xy: np.ndarray, step: float = 2.0,
                         window: int = 5) -> np.ndarray:
    """Box-smooth the staircase out of a pixel walk, then resample uniformly."""
    if len(path_xy) < 3:
        return path_xy.astype(np.float64)
    window = min(window if window % 2 else window + 1, len(path_xy) - (1 - len(path_xy) % 2))
    if window >= 3:
        kernel = np.ones(window) / window
        padded = np.pad(path_xy.astype(np.float64), ((window // 2, window // 2), (0, 0)),
                        mode="edge")
        smoothed = np.stack([np.convolve(padded[:, 0], kernel, mode="valid"),
                             np.convolve(padded[:, 1], kernel, mode="valid")], axis=1)
    else:
        smoothed = path_xy.astype(np.float64)
    seg = np.diff(smoothed, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    total = float(s[-1])
    if total < step:
        return smoothed
    t = np.linspace(0.0, total, max(2, int(round(total / step)) + 1))
    return np.stack([np.interp(t, s, smoothed[:, 0]),
                     np.interp(t, s, smoothed[:, 1])], axis=1)


def centreline_from_mask(mask: np.ndarray, origin: Tuple[int, int] = (0, 0)
                         ) -> Optional[Tuple[np.ndarray, float]]:
    """One instance's pixels -> (ordered [x, y] polyline, width in px).

    `origin` is the (row, col) of the mask's top-left in the full image, so
    callers can work on tight crops. Width is the median local diameter along
    the centreline, from the distance transform — a filament's own thickness,
    unaffected by however long it is.
    """
    from scipy.ndimage import distance_transform_edt

    if mask.sum() < MIN_SKELETON_PX:
        return None
    padded = np.pad(mask.astype(bool), 1)
    distance = distance_transform_edt(padded)
    skeleton = skeletonize(padded)
    if not skeleton.any():
        return None
    walk = longest_path(skeleton)
    if len(walk) < 2:
        return None
    # The distance transform measures to the nearest BACKGROUND pixel centre,
    # which sits half a pixel beyond the silhouette edge; without the half-pixel
    # correction every filament reads about one pixel too thick.
    widths = 2.0 * np.maximum(0.5, distance[walk[:, 0], walk[:, 1]] - 0.5)
    # padding shifted everything by one pixel; undo that with the crop origin
    path_xy = np.stack([walk[:, 1] - 1 + origin[1],
                        walk[:, 0] - 1 + origin[0]], axis=1).astype(np.float64)
    points = _smooth_and_resample(path_xy)
    if len(points) < 2:
        return None
    length = float(np.hypot(*np.diff(points, axis=0).T).sum())
    if length < MIN_LENGTH_PX:
        return None
    return points, float(np.median(widths))


def centrelines_from_pages(pages, shape: Tuple[int, int]
                           ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], int]:
    """`pages` is an iterable of (instance id, boolean mask of the full image).

    Returns (centrelines, widths, n_skipped). Instances too small to thin are
    skipped and counted, never silently dropped.
    """
    centrelines: Dict[int, np.ndarray] = {}
    widths: Dict[int, float] = {}
    skipped = 0
    for key, mask in pages:
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if not len(rows) or not len(cols):
            skipped += 1
            continue
        crop = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        found = centreline_from_mask(crop, origin=(int(rows[0]), int(cols[0])))
        if found is None:
            skipped += 1
            continue
        points, width = found
        centrelines[int(key)] = points
        widths[int(key)] = max(1.0, width)
    del shape
    return centrelines, widths, skipped


def pages_from_multilabel_npz(path) -> Tuple[List[Tuple[int, np.ndarray]], Tuple[int, int]]:
    """Sparse overlapping layers: `ids`, `indptr`, `indices`, `shape`.

    This is PLECTA's own prediction format and the ImageAnnotator's export.
    Instances overlap at crossings — a shared pixel is written into every
    filament that runs through it — which is exactly why each page is thinned
    separately rather than the union being thinned once.
    """
    with np.load(path) as archive:
        missing = {"ids", "indptr", "indices", "shape"} - set(archive.files)
        if missing:
            raise ValueError(f"{path} is not a multilabel NPZ (missing {sorted(missing)})")
        ids = archive["ids"]
        indptr = archive["indptr"]
        indices = archive["indices"]
        shape = tuple(int(v) for v in archive["shape"])
    pages = []
    for slot, key in enumerate(ids):
        flat = indices[indptr[slot]:indptr[slot + 1]]
        canvas = np.zeros(shape[0] * shape[1], dtype=bool)
        canvas[flat] = True
        pages.append((int(key), canvas.reshape(shape)))
    return pages, shape


def pages_from_label_array(labels: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """One page per non-zero label value. Labels cannot overlap by construction."""
    values = np.unique(labels)
    return [(int(value), labels == value) for value in values if value != 0]
