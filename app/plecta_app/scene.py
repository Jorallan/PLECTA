"""Scene input: whatever form the instances arrive in, plus an optional image.

The app is geometry-only, so what it needs is separated 2-D instances. Five
ways in, decided by looking at the file rather than by asking the user to
declare it:

| input | what happens |
|---|---|
| `*_centerlines.json` | annotated polylines and widths, used as they are |
| multilabel `.npz` (`ids`/`indptr`/`indices`/`shape`) | one page per instance, each thinned to a centreline |
| label image (integer TIFF/PNG, >2 values) | one page per label value |
| multi-page TIFF | one page per frame |
| binary mask | grouped into instances by PLECTA, then thinned |

Pages may overlap — in a multilabel NPZ a crossing pixel belongs to every
filament through it — so each page is thinned on its own rather than the union
being thinned once.

A registered grayscale is optional and can be given explicitly (a mask and its
SEM are often separate files). Without one every crossing abstains; the
geometry still solves and the report says so.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import centerlines as cl
from . import depth as D
from . import units

# Suffixes of derived rasters that are never the registered grayscale.
_DERIVED = ("_labels", "_blobs", "_overlay", "_instances_color", "_overlap",
            "_multilabel", "_mask", "_skeleton", "_pred", "_render")
_IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
_MASK_NAMES = ("mask_w1.png", "mask_w2.png", "mask.png")


@dataclass
class Scene:
    """One loaded scene: centrelines in [x, y] pixels, plus what they came from."""

    name: str
    path: Path
    centrelines: Dict[int, np.ndarray]
    widths: Dict[int, float] = field(default_factory=dict)
    shape_rc: tuple = (0, 0)
    image_path: Optional[Path] = None
    source_kind: str = "annotation"
    pixel_size: Optional["units.PixelSize"] = None
    notes: List[str] = field(default_factory=list)

    @property
    def n_points(self) -> int:
        return int(sum(len(p) for p in self.centrelines.values()))

    def summary(self) -> dict:
        return {"name": self.name,
                "path": str(self.path),
                "source_kind": self.source_kind,
                "n_instances": len(self.centrelines),
                "n_points": self.n_points,
                "height": int(self.shape_rc[0]),
                "width": int(self.shape_rc[1]),
                "has_image": self.image_path is not None,
                "image_path": str(self.image_path) if self.image_path else None,
                "has_widths": bool(self.widths),
                "pixel_size_nm": (round(self.pixel_size.nm_per_px, 6)
                                  if self.pixel_size else 0.0),
                "pixel_size_source": (self.pixel_size.source
                                      if self.pixel_size else None),
                "pixel_size_measured": (bool(self.pixel_size.measured)
                                        if self.pixel_size else False),
                "notes": list(self.notes)}


# -- raster helpers --------------------------------------------------------


def read_gray(path: Path) -> np.ndarray:
    """Registered grayscale in [0, 1], first page only, as float32."""
    from PIL import Image

    with Image.open(path) as handle:
        handle.seek(0)
        array = np.asarray(handle.convert("F"), dtype=np.float32)
    finite = array[np.isfinite(array)]
    if finite.size:
        low, high = float(finite.min()), float(finite.max())
        if high > low:
            array = (array - low) / (high - low)
    return np.clip(np.nan_to_num(array), 0.0, 1.0)


def _read_frames(path: Path) -> List[np.ndarray]:
    """Every frame of an image file, unscaled, as integer or float arrays."""
    from PIL import Image, ImageSequence

    with Image.open(path) as handle:
        return [np.asarray(frame) for frame in ImageSequence.Iterator(handle)]


def _pick_grayscale(folder: Path, stem_hint: str = "") -> Optional[Path]:
    """The registered grayscale next to an input, if one is recognisable."""
    try:
        candidates = [p for p in sorted(folder.iterdir())
                      if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
                      and not any(tag in p.stem for tag in _DERIVED)]
    except OSError:
        return None
    if not candidates:
        return None
    for preferred in ("_original", "sem"):
        hit = [p for p in candidates
               if p.stem.endswith(preferred) or p.stem.lower() == preferred]
        if hit:
            return hit[0]
    if stem_hint:
        same = [p for p in candidates if p.stem.startswith(stem_hint)]
        if same:
            return same[0]
    return candidates[0]


# -- loaders ---------------------------------------------------------------


def _load_annotation(json_path: Path) -> Scene:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records = payload.get("filaments")
    if not isinstance(records, list):
        raise ValueError(f"{json_path.name} has no 'filaments' list")
    centrelines: Dict[int, np.ndarray] = {}
    widths: Dict[int, float] = {}
    skipped = 0
    for record in records:
        points = np.asarray(record.get("centerline_xy", []), dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2:
            skipped += 1
            continue
        key = int(record["id"])
        centrelines[key] = points
        width = record.get("width_px", payload.get("default_width_px"))
        if width:
            widths[key] = float(width)
    shape = tuple(int(v) for v in payload.get("image_shape_rc", (0, 0)))
    stem = (json_path.stem[:-len("_centerlines")]
            if json_path.stem.endswith("_centerlines") else json_path.stem)
    scene = Scene(name=json_path.parent.name, path=json_path,
                  centrelines=centrelines, widths=widths,
                  shape_rc=shape if len(shape) == 2 else (0, 0),
                  image_path=_pick_grayscale(json_path.parent, stem),
                  source_kind="annotation")
    if skipped:
        scene.notes.append(f"{skipped} annotated filament(s) had fewer than two "
                           "centreline points and were skipped")
    if not centrelines:
        raise ValueError(f"{json_path.name} contains no usable centrelines")
    return scene


def _scene_from_pages(pages, shape, path: Path, kind: str) -> Scene:
    centrelines, widths, skipped = cl.centrelines_from_pages(pages, shape)
    if not centrelines:
        raise ValueError(f"{path.name}: no instance could be thinned to a centreline")
    scene = Scene(name=path.parent.name or path.stem, path=path,
                  centrelines=centrelines, widths=widths,
                  shape_rc=tuple(int(v) for v in shape),
                  image_path=_pick_grayscale(path.parent, path.stem.split("_")[0]),
                  source_kind=kind)
    scene.notes.append(f"{len(centrelines)} centreline(s) thinned from pixels; "
                       "widths measured by distance transform")
    if skipped:
        scene.notes.append(f"{skipped} page(s) were too small to thin and were skipped")
    return scene


def _load_multilabel_npz(path: Path) -> Scene:
    pages, shape = cl.pages_from_multilabel_npz(path)
    return _scene_from_pages(pages, shape, path, "multilabel_npz")


def _load_raster(path: Path) -> Scene:
    """A label image, a stack of instance pages, or a binary mask."""
    frames = _read_frames(path)
    if not frames:
        raise ValueError(f"{path.name} has no image data")
    shape = frames[0].shape[:2]
    if len(frames) > 1:
        pages = [(index + 1, np.asarray(frame)[..., 0].astype(bool)
                  if np.asarray(frame).ndim > 2 else np.asarray(frame).astype(bool))
                 for index, frame in enumerate(frames)]
        return _scene_from_pages(pages, shape, path, "instance_pages")
    frame = frames[0]
    if frame.ndim > 2:
        frame = frame[..., 0]
    values = np.unique(frame)
    if values.size > 2 and np.issubdtype(frame.dtype, np.integer):
        return _scene_from_pages(cl.pages_from_label_array(frame), shape, path,
                                 "label_image")
    return _load_mask(path, frame.astype(bool))


#: Path to a `plecta-tune` configuration applied when this module groups a
#: binary mask, or "" for the frozen release parameters. Set by the engine
#: before loading (see `pipeline.Engine.load_scene`) rather than threaded
#: through every loader, because only ONE of the loaders groups anything.
#: Writes are serialised by the server's lock.
GROUPING_CONFIG: str = ""


def set_grouping_config(path: str = "") -> None:
    """Choose the grouping configuration used for binary-mask inputs."""
    global GROUPING_CONFIG
    GROUPING_CONFIG = str(path or "")


def _import_plecta():
    """The PLECTA package, from an install or from a checkout on this machine.

    Grouping is PLECTA's and stays PLECTA's; this app only needs to be able to
    reach it. The search itself is `depth.plecta_checkouts`, shared with the
    physics import -- the probe differs (`predict.py` rather than `depth.py`,
    because grouping is the heavier import) but the places to look do not.
    """
    try:
        import plecta  # noqa: F401
        return True, None
    except ImportError:
        pass
    for source in D.plecta_checkouts("predict.py"):
        try:
            import plecta  # noqa: F401
            return True, source
        except ImportError:
            continue
    return False, None


def _load_mask(path: Path, mask: Optional[np.ndarray] = None) -> Scene:
    available, source = _import_plecta()
    if not available:
        raise RuntimeError(
            "Grouping a binary mask into instances needs the PLECTA package. "
            + D.NOT_FOUND + " Or use an input whose instances are already "
            "separated (a multilabel NPZ, a label image, or a centrelines "
            "JSON).")
    from plecta.depth import centrelines_from_chains
    from plecta.graph import read_mask
    from plecta.predict import load_params, predict

    binary = read_mask(path) if mask is None else np.asarray(mask, dtype=bool)
    params = load_params()
    tuned_note = ""
    if GROUPING_CONFIG:
        # A domain configuration from `plecta-tune`, applied on top of the
        # frozen release values. PLECTA's own files are not modified.
        from plecta.tune import apply_config

        params = apply_config(params, GROUPING_CONFIG)
        tuned_note = Path(GROUPING_CONFIG).name
    _masks, graph, matching, chains = predict(binary, params,
                                              return_internals=True)
    grouped = centrelines_from_chains(graph, matching, chains)
    if not grouped:
        raise ValueError(f"{path.name}: PLECTA found no filament instances")
    scene = Scene(name=path.parent.name or path.stem, path=path,
                  centrelines={int(k): np.asarray(v, dtype=np.float64)
                               for k, v in grouped.items()},
                  widths={},
                  shape_rc=tuple(int(v) for v in binary.shape),
                  image_path=_pick_grayscale(path.parent, path.stem.split("_")[0]),
                  source_kind="plecta_grouping")
    scene.notes.append("instances grouped from the binary mask by PLECTA"
                       + (f" ({source})" if source else ""))
    if tuned_note:
        scene.notes.append(f"grouping used the tuned configuration {tuned_note}"
                           " — not the frozen release parameters")
    scene.notes.append("no annotated widths: the radius is measured off the "
                       "image, or set a fixed one")
    return scene


# -- entry points ----------------------------------------------------------


def discover(path: str | Path) -> Path:
    """Resolve a user-supplied path to the concrete file the loader reads."""
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"no such path: {target}")
    if target.is_file():
        return target
    for pattern in ("*_centerlines.json", "*_multilabel.npz"):
        hits = sorted(target.glob(pattern))
        if hits:
            return hits[0]
    for name in _MASK_NAMES:
        if (target / name).is_file():
            return target / name
    nested = sorted(target.glob("*/*_centerlines.json"))
    if nested:
        return nested[0]
    raise FileNotFoundError(
        f"{target} holds no centrelines JSON, multilabel NPZ or "
        f"{' / '.join(_MASK_NAMES)}. Pick the file itself if it is named "
        "something else.")


def load(path: str | Path, image_path: str | Path | None = None) -> Scene:
    """Load a scene; `image_path` overrides the grayscale that was found."""
    target = discover(path)
    suffix = target.suffix.lower()
    if suffix == ".json":
        scene = _load_annotation(target)
    elif suffix == ".npz":
        scene = _load_multilabel_npz(target)
    elif suffix in _IMAGE_SUFFIXES:
        scene = _load_raster(target)
    else:
        raise ValueError(f"unsupported scene input: {target.name}")

    if image_path:
        explicit = Path(image_path).expanduser()
        if not explicit.is_file():
            raise FileNotFoundError(f"no such image: {explicit}")
        scene.image_path = explicit
        scene.notes.append(f"grayscale supplied explicitly: {explicit.name}")
    if scene.shape_rc == (0, 0) and scene.centrelines:
        stacked = np.concatenate(list(scene.centrelines.values()))
        scene.shape_rc = (int(np.ceil(stacked[:, 1].max())) + 1,
                          int(np.ceil(stacked[:, 0].max())) + 1)
        scene.notes.append("image size inferred from the centreline extent")
    # A physical scale is looked for on the image the instances came from, and
    # then on the instance file itself; it is display-only either way.
    for candidate in (scene.image_path, scene.path):
        found = units.detect_pixel_size(candidate, scene.shape_rc[1])
        if found:
            scene.pixel_size = found
            scene.notes.append(found.note())
            break
    if scene.image_path is None:
        scene.notes.append("no registered grayscale found: over/under evidence is "
                           "unavailable and every crossing will abstain")
    elif scene.image_path.is_file():
        from PIL import Image

        with Image.open(scene.image_path) as handle:
            size = (handle.height, handle.width)
        if scene.shape_rc != (0, 0) and size != scene.shape_rc:
            scene.notes.append(
                f"the grayscale is {size[1]}x{size[0]} but the instances are "
                f"{scene.shape_rc[1]}x{scene.shape_rc[0]}: evidence would be "
                "sampled at the wrong place, so it is disabled")
            scene.image_path = None
    return scene
