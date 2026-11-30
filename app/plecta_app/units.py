"""Pixel size: where it can be read from, and how lengths are shown.

Every coordinate in this app is in **pixels**, always. A physical scale is a
display and export concern only -- nothing in the reconstruction reads it, so a
wrong or missing scale can change how a number is written down but never what
the geometry is. That is the whole reason it lives in its own small module.

Detection, best evidence first:

  1. **FEI / Thermo Fisher** TIFF tag 34682: an INI blob whose `[Scan]`
     section carries `PixelWidth` in metres. This is the microscope's own
     value.
  2. **Zeiss** TIFF tag 34118 (`CZ_SEM`): `ap_image_pixel_size` with its unit.
  3. **TIFF resolution** tags, when `ResolutionUnit` is inch or centimetre --
     a real scale, unlike the bare `XResolution = 1` that image tools write.
  4. **ImageJ** `ImageDescription` (`unit=`, `spacing=`).
  5. **The file name**, as a last resort and clearly marked as a guess: a
     figure like `1.66_um` in an SEM file name is conventionally the horizontal
     field width, so pixel size = that width / image width. On the reference
     dataset this gives 1.0807 nm against a true 1.07917 nm -- 0.14 % out, good
     enough to propose and never good enough to assert.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

NM_PER = {"px": 1.0, "nm": 1.0, "um": 1000.0, "µm": 1000.0, "micron": 1000.0,
          "mm": 1e6, "cm": 1e7, "m": 1e9, "inch": 25.4e6}
UNIT_LABEL = {"px": "px", "nm": "nm", "um": "µm"}


@dataclass(frozen=True)
class PixelSize:
    nm_per_px: float
    source: str
    measured: bool          # False => a guess the user should check

    def note(self) -> str:
        confidence = "read from" if self.measured else "GUESSED from"
        return (f"pixel size {self.nm_per_px:.4g} nm {confidence} {self.source}"
                + ("" if self.measured else " — verify before quoting it"))


def _fei(tags) -> Optional[PixelSize]:
    blob = tags.get(34682)
    if not blob:
        return None
    text = blob if isinstance(blob, str) else bytes(blob).decode("latin-1", "replace")
    section = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line.strip("[]").lower()
        elif section == "scan" and line.lower().startswith("pixelwidth="):
            try:                                   # the value is in metres
                metres = float(line.split("=", 1)[1])
            except ValueError:
                return None
            if metres > 0:
                return PixelSize(metres * 1e9, "FEI/Thermo TIFF metadata", True)
    return None


def _zeiss(tags) -> Optional[PixelSize]:
    blob = tags.get(34118)
    if not blob:
        return None
    text = blob if isinstance(blob, str) else bytes(blob).decode("latin-1", "replace")
    match = re.search(r"ap_image_pixel_size[^=]*=\s*([0-9.eE+-]+)\s*(nm|µm|um|pm|mm)?",
                      text, re.IGNORECASE)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    unit = (match.group(2) or "nm").lower()
    factor = {"pm": 1e-3, "nm": 1.0, "um": 1e3, "µm": 1e3, "mm": 1e6}.get(unit, 1.0)
    return PixelSize(value * factor, "Zeiss TIFF metadata", True) if value > 0 else None


def _tiff_resolution(tags) -> Optional[PixelSize]:
    unit = tags.get(296)
    xres = tags.get(282)
    if not unit or unit == 1 or not xres:       # unit 1 == "no absolute scale"
        return None
    try:
        pixels_per_unit = float(xres)
    except (TypeError, ValueError):
        return None
    if pixels_per_unit <= 0:
        return None
    per_unit_nm = 25.4e6 if unit == 2 else 1e7  # inch or centimetre
    return PixelSize(per_unit_nm / pixels_per_unit, "TIFF resolution tags", True)


def _imagej(tags) -> Optional[PixelSize]:
    description = tags.get(270)
    if not description or "ImageJ" not in str(description):
        return None
    text = str(description)
    unit = re.search(r"unit=([A-Za-zµ]+)", text)
    spacing = re.search(r"spacing=([0-9.eE+-]+)", text)
    if not unit:
        return None
    factor = NM_PER.get(unit.group(1).lower())
    if not factor or factor == 1.0 and unit.group(1).lower() == "px":
        return None
    value = float(spacing.group(1)) if spacing else 1.0
    return PixelSize(value * factor, "ImageJ metadata", True) if value > 0 else None


def _from_name(path: Path, image_width: int) -> Optional[PixelSize]:
    """`…_1.66_um_…` in an SEM file name is conventionally the field width."""
    if image_width <= 0:
        return None
    # NOT \b after the unit: these file names run on into "_manual_original",
    # and an underscore is a word character, so \b never matches there.
    match = re.search(r"(\d+(?:[.p]\d+)?)\s*_?(um|µm|micron|nm)(?![A-Za-z])",
                      path.stem, re.IGNORECASE)
    if not match:
        return None
    try:
        value = float(match.group(1).replace("p", "."))
    except ValueError:
        return None
    factor = NM_PER.get(match.group(2).lower().replace("µm", "um"))
    if not factor or value <= 0:
        return None
    return PixelSize(value * factor / image_width,
                     f"the file name ({match.group(0)} taken as field width)",
                     False)


def detect_pixel_size(path: Optional[Path], image_width: int = 0
                      ) -> Optional[PixelSize]:
    """Best available pixel size for an image, or None."""
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    try:
        from PIL import Image

        with Image.open(path) as handle:
            tags = dict(getattr(handle, "tag_v2", {}) or {})
            width = handle.width
    except Exception:                       # an unreadable header is not fatal
        tags, width = {}, image_width
    for reader in (_fei, _zeiss, _tiff_resolution, _imagej):
        try:
            found = reader(tags)
        except Exception:
            found = None
        if found and found.nm_per_px > 0:
            return found
    return _from_name(path, width or image_width)


def convert(value_px: float, nm_per_px: float, unit: str) -> float:
    """A pixel length in the requested unit. `unit == "px"` is the identity."""
    if unit == "px" or not nm_per_px:
        return value_px
    return value_px * nm_per_px / NM_PER.get(unit, 1.0)


def label(unit: str) -> str:
    return UNIT_LABEL.get(unit, unit)
