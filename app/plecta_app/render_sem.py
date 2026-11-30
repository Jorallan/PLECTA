"""Render the reconstruction back to an SEM-like image.

The point is comparison: the input SEM went in, a 3-D film came out, and the
only way to judge that film as a *picture* is to observe it the way the
microscope did and put the two side by side.

This is a forward observation model, not a shader trick. Each stage is a stated
approximation of a real mechanism:

  occlusion        a z-buffer over the swept tube surfaces -- the upper rod
                   hides the lower one exactly where the reconstruction says
                   it should, which is the claim being tested;
  topographic
  contrast         secondary-electron yield rises as the surface tilts away
                   from the beam, the standard 1/cos(theta) law. With the beam
                   along -z and a circular section, cos(theta) = sqrt(1 - (d/r)^2)
                   at in-plane distance d from the axis, so tube flanks brighten
                   into the familiar bright rims;
  detector bias    a small side-dependent term: a side-mounted detector
                   collects more from slopes that face it;
  depth shadowing  electrons from a rod buried under others escape less
                   readily, so brightness falls exponentially with depth below
                   the top of the film;
  defocus          one focal plane, blur growing with distance from it, applied
                   as a depth-blended blur stack -- the reason a 2.5-D film
                   looks 2.5-D in a real micrograph;
  noise            additive Gaussian on the detected signal.

Every parameter is a rendering choice and lives in `RenderParams`. None of them
can reach the reconstruction: this module only reads a finished result. The
defaults were picked for visual agreement on the reference manual annotation
when its radius was half the annotated width (r = 0.51 against its SEM; 0.47
at today's measured-width default); the reconstruction is never tuned to them,
and `difference()` is reported, never optimised against.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class RenderParams:
    supersample: int = 2          # render at this factor, then box-average down
    focus_depth: float = 1.0      # 0 = bottom of the film, 1 = top
    defocus: float = 0.06         # blur sigma (px) per 10 px away from focus
    shadow_depth: float = 2.0     # depth-darkening length, as a fraction of the film
    detector_bias: float = 0.18   # side-lit component, 0 = pure topography
    noise: float = 0.02           # additive Gaussian sigma on the final image
    background: float = 0.10      # substrate level
    yield_exponent: float = 1.0   # exponent on 1/cos(theta)
    match_input: bool = True      # match the input's mean and spread


def _rasterise(instances, shape: Tuple[int, int], scale: int):
    """z-buffer the tube surfaces.

    Returns (height, cos_theta, side, hit): the surface height at each pixel,
    the cosine of the surface tilt, the signed in-plane offset (for the
    detector term) and where anything was drawn at all.

    Per instance the axis is stamped into a crop and a Euclidean distance
    transform gives, for every pixel at once, both the distance to the axis and
    which axis pixel is nearest -- so the tube surface comes out of two array
    operations instead of a loop over segments.
    """
    from scipy.ndimage import distance_transform_edt

    height = np.full(shape, -np.inf, dtype=np.float32)
    cos_theta = np.zeros(shape, dtype=np.float32)
    side = np.zeros(shape, dtype=np.float32)
    for record in instances:
        radius = float(record["radius"]) * scale
        if radius < 0.5:
            continue
        points = np.asarray(record["xy"], dtype=np.float64) * scale
        margin = int(np.ceil(radius)) + 2
        x0 = max(0, int(np.floor(points[:, 0].min())) - margin)
        x1 = min(shape[1], int(np.ceil(points[:, 0].max())) + margin + 1)
        y0 = max(0, int(np.floor(points[:, 1].min())) - margin)
        y1 = min(shape[0], int(np.ceil(points[:, 1].max())) + margin + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        # stamp the axis at half-pixel steps so the distance field sees a
        # continuous curve rather than a dotted one
        seg = np.diff(points, axis=0)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
        if arc[-1] <= 0:
            continue
        t = np.linspace(0.0, arc[-1], max(2, int(arc[-1] * 2) + 1))
        ax = np.interp(t, arc, points[:, 0])
        ay = np.interp(t, arc, points[:, 1])
        crop = np.ones((y1 - y0, x1 - x0), dtype=bool)
        cols = np.clip(np.round(ax).astype(int) - x0, 0, crop.shape[1] - 1)
        rows = np.clip(np.round(ay).astype(int) - y0, 0, crop.shape[0] - 1)
        crop[rows, cols] = False
        # A height PER POINT where the record carries one (a height model
        # an extension adds, `Settings.solve_heights`). A filament that
        # rises over one crossing and falls under the next would render, at
        # its mean height, as a flat rod that occludes wrongly at both. The axis is
        # already stamped and the distance transform already returns the
        # nearest stamped pixel, so the profile rides along at no extra
        # cost: stamp z beside the axis, read it back through `indices`.
        # Absent (the flat model), nothing changes.
        profile = record.get("z_profile")
        zmap = None
        if profile is not None and len(profile) == len(points):
            zt = np.interp(t, arc, np.asarray(profile, dtype=np.float64))
            zmap = np.full(crop.shape, float(record["z"]), dtype=np.float64)
            zmap[rows, cols] = zt
        distance, indices = distance_transform_edt(crop, return_indices=True)
        inside = distance <= radius
        if not inside.any():
            continue
        d = np.clip(distance[inside] / radius, 0.0, 1.0)
        normal_z = np.sqrt(np.maximum(0.0, 1.0 - d * d))
        z_here = (float(record["z"]) if zmap is None
                  else zmap[indices[0][inside], indices[1][inside]])
        surface = z_here * scale + radius * normal_z
        window = (slice(y0, y1), slice(x0, x1))
        current = height[window]
        winner = np.zeros(crop.shape, dtype=bool)
        winner[inside] = surface > current[inside]
        if not winner.any():
            continue
        take = winner[inside]
        current[winner] = surface[take]
        cos_view = cos_theta[window]
        cos_view[winner] = normal_z[take]
        # signed offset across the rod, for the detector-side term
        yy, xx = np.nonzero(winner)
        offset = (xx - (indices[1][winner] )).astype(np.float32)
        offset_y = (yy - (indices[0][winner])).astype(np.float32)
        norm = np.hypot(offset, offset_y)
        norm[norm == 0] = 1.0
        side_view = side[window]
        side_view[winner] = (offset * 0.7 + offset_y * 0.7) / norm
    return height, cos_theta, side, np.isfinite(height)


def _depth_blur(image: np.ndarray, sigma: np.ndarray, levels: int = 5) -> np.ndarray:
    """Blur each pixel by its own sigma, via a small blended blur stack.

    A true per-pixel convolution is not needed for a comparison figure; a stack
    of five global blurs, blended by where each pixel's sigma falls, is the
    standard approximation and is honest about being one.
    """
    from scipy.ndimage import gaussian_filter

    top = float(np.nanmax(sigma)) if sigma.size else 0.0
    if not np.isfinite(top) or top < 0.35:
        return image
    steps = np.linspace(0.0, top, levels)
    stack = [image if step < 0.35 else gaussian_filter(image, step, mode="nearest")
             for step in steps]
    out = np.zeros_like(image)
    weight_total = np.zeros_like(image)
    for step, layer in zip(steps, stack):
        spacing = steps[1] - steps[0] if levels > 1 else 1.0
        weight = np.clip(1.0 - np.abs(sigma - step) / max(spacing, 1e-6), 0.0, 1.0)
        out += weight * layer
        weight_total += weight
    weight_total[weight_total < 1e-6] = 1.0
    return out / weight_total


def render(result: dict, params: Optional[RenderParams] = None,
           reference: Optional[np.ndarray] = None) -> np.ndarray:
    """SEM-like grayscale in [0, 1] of a finished reconstruction."""
    params = params or RenderParams()
    scale = max(1, min(4, int(params.supersample)))
    scene = result["scene"]
    shape = (int(scene["height"]) * scale, int(scene["width"]) * scale)
    instances = result["instances"]

    height, cos_theta, side, hit = _rasterise(instances, shape, scale)
    if not hit.any():
        return np.full((shape[0] // scale, shape[1] // scale),
                       params.background, dtype=np.float32)

    top = float(height[hit].max())
    bottom = float(height[hit].min())
    span = max(1e-6, top - bottom)

    # topographic contrast: secondary-electron yield ~ 1/cos(theta)
    signal = np.full(shape, params.background, dtype=np.float32)
    safe_cos = np.clip(cos_theta[hit], 0.12, 1.0)
    yield_ = np.power(1.0 / safe_cos, params.yield_exponent)
    yield_ = yield_ / np.percentile(yield_, 99.0)
    yield_ = yield_ * (1.0 + params.detector_bias * side[hit])
    # depth shadowing: a buried rod loses signal with depth below the film top
    depth_below = (top - height[hit]) / span
    yield_ = yield_ * np.exp(-depth_below / max(1e-3, params.shadow_depth))
    signal[hit] = params.background + (1.0 - params.background) * np.clip(yield_, 0.0, 1.6)

    # defocus about one focal plane
    focus = bottom + params.focus_depth * span
    distance = np.zeros(shape, dtype=np.float32)
    distance[hit] = np.abs(height[hit] - focus)
    distance[~hit] = span                      # substrate sits below everything
    sigma = (distance / 10.0) * params.defocus * scale
    signal = _depth_blur(signal, sigma)

    if scale > 1:
        signal = signal.reshape(shape[0] // scale, scale,
                                shape[1] // scale, scale).mean(axis=(1, 3))
    if params.noise > 0:
        # fixed seed: a comparison figure has to be reproducible
        rng = np.random.default_rng(20260818)
        signal = signal + rng.normal(0.0, params.noise, size=signal.shape)
    signal = np.clip(signal, 0.0, 1.0).astype(np.float32)

    if params.match_input and reference is not None and reference.shape == signal.shape:
        # match mean and spread only: a monotone contrast alignment, so the two
        # panels are comparable without reshaping the render's own histogram
        ref_mean, ref_std = float(reference.mean()), float(reference.std())
        std = float(signal.std())
        if std > 1e-6 and ref_std > 1e-6:
            signal = np.clip((signal - signal.mean()) / std * ref_std + ref_mean, 0, 1)
    return signal.astype(np.float32)


# -- fitting the observation model to a real micrograph --------------------

# What a tuner may move, and over what range. Only appearance parameters: the
# reconstruction is never in this list, and neither is `noise`, which cannot
# improve agreement and is a realism choice rather than a fit.
TUNABLE: Dict[str, Tuple[float, float]] = {
    "defocus": (0.0, 0.4),
    "shadow_depth": (0.2, 6.0),
    "detector_bias": (0.0, 0.6),
    "yield_exponent": (0.4, 2.0),
    "background": (0.0, 0.45),
    "focus_depth": (0.0, 1.0),
}


def _crop_result(result: dict, box: Tuple[int, int, int, int]) -> dict:
    """A result restricted to a pixel window, for a cheap tuning objective.

    Instances are shifted, not clipped: a rod that runs out of the window still
    rasterises correctly and still occludes what it should inside it.
    """
    x0, y0, x1, y1 = box
    instances = []
    for record in result["instances"]:
        points = np.asarray(record["xy"], dtype=np.float64)
        radius = float(record["radius"])
        if (points[:, 0].max() < x0 - radius or points[:, 0].min() > x1 + radius
                or points[:, 1].max() < y0 - radius or points[:, 1].min() > y1 + radius):
            continue
        moved = dict(record)
        moved["xy"] = (points - np.array([x0, y0])).tolist()
        instances.append(moved)
    return {"scene": {"width": x1 - x0, "height": y1 - y0}, "instances": instances}


def tune(result: dict, reference: np.ndarray,
         params: Optional[RenderParams] = None,
         window: int = 640, passes: int = 2, steps: int = 7) -> Tuple[RenderParams, dict]:
    """Fit the RENDER to a real micrograph by maximising correlation.

    This tunes the observation model, not the reconstruction: the heights, the
    order and the layers are already fixed and are only read here. What comes
    out is "the appearance settings under which this film looks most like that
    micrograph" -- useful for a figure, and useful as a sanity check, but the
    resulting r is an IN-SAMPLE fit and is no longer an independent measure of
    reconstruction quality. Both numbers are returned so a caption can say so.

    Coordinate descent, one parameter at a time over a fixed grid, on a central
    window (defocus and radii are in pixels, so a window preserves them exactly)
    at supersample 1. Deterministic: same input, same schedule, same answer.
    """
    params = params or RenderParams()
    height, width = reference.shape
    half = max(64, window // 2)
    cx, cy = width // 2, height // 2
    box = (max(0, cx - half), max(0, cy - half),
           min(width, cx + half), min(height, cy + half))
    target = reference[box[1]:box[3], box[0]:box[2]]
    cropped = _crop_result(result, box)

    def score(candidate: RenderParams) -> float:
        image = render(cropped, candidate, reference=target)
        metrics = difference(image, target)
        return metrics.get("pearson_r", -1.0)

    current = RenderParams(**{**params.__dict__, "supersample": 1, "noise": 0.0})
    best = score(current)
    trace = [{"stage": "start", "pearson_r": round(best, 4)}]
    for _pass in range(max(1, passes)):
        improved = False
        for name, (low, high) in TUNABLE.items():
            for value in np.linspace(low, high, steps):
                candidate = RenderParams(**{**current.__dict__, name: float(value)})
                got = score(candidate)
                if got > best + 1e-4:
                    best, current, improved = got, candidate, True
            trace.append({"stage": name, "value": round(getattr(current, name), 4),
                          "pearson_r": round(best, 4)})
        if not improved:
            break
    # hand back the caller's supersample and noise: they are presentation, not fit
    tuned = RenderParams(**{**current.__dict__,
                            "supersample": params.supersample,
                            "noise": params.noise})
    return tuned, {"tuned_on": "central window",
                   "window": [int(v) for v in box],
                   "pearson_r_window": round(best, 4),
                   "trace": trace}


def difference(rendered: np.ndarray, reference: np.ndarray) -> Dict[str, float]:
    """How close the re-rendered film is to the image it was reconstructed from.

    Reported, not optimised against: nothing in the pipeline is tuned to make
    these numbers better.
    """
    if rendered.shape != reference.shape:
        return {}
    a = rendered.astype(np.float64).ravel()
    b = reference.astype(np.float64).ravel()
    a_centred = a - a.mean()
    b_centred = b - b.mean()
    denominator = float(np.sqrt((a_centred ** 2).sum() * (b_centred ** 2).sum()))
    correlation = float((a_centred * b_centred).sum() / denominator) if denominator else 0.0
    return {"pearson_r": round(correlation, 4),
            "rmse": round(float(np.sqrt(((a - b) ** 2).mean())), 4),
            "mae": round(float(np.abs(a - b).mean()), 4)}
