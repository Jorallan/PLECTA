"""The two file formats PLECTA has no reason to know about.

The swept tube and the PLY and OBJ writers are PLECTA's, so `server.py` calls
`depth.scene_tubes`, `depth.write_ply` and `depth.write_obj` directly: a mesh
exported from the app and one exported by `python -m plecta.depth --tubes` are
the same mesh by construction, and a wrapper that only forwarded its arguments
made that harder to see, not easier.

What is here is the app's own two: a CSV of the 3-D centrelines carrying its
physical units alongside the pixel columns, and the full result document the
UI and the exports share.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def export_centerlines_csv(path: Path, result: dict) -> Path:
    """3-D centrelines, one row per point: the geometry without the mesh.

    Pixel columns are always written, because pixels are what was solved. When
    a pixel size is known the physical columns are added ALONGSIDE them rather
    than replacing them, so a wrong scale can never destroy the measurement.
    """
    from . import units

    scale = result.get("scale") or {}
    nm_per_px = float(scale.get("nm_per_px") or 0.0)
    unit = scale.get("unit") or "px"
    physical = bool(nm_per_px) and unit != "px"
    columns = "instance_id,layer,level,radius_px,point_index,x_px,y_px,z_px"
    if physical:
        columns += f",radius_{unit},x_{unit},y_{unit},z_{unit}"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        if physical:
            handle.write(f"# pixel size {nm_per_px} nm ({scale.get('source')}); "
                         f"physical columns in {units.label(unit)}\n")
        handle.write(columns + "\n")
        for record in result["instances"]:
            iid, layer, radius, z = (record["id"], record["layer"],
                                     record["radius"], record["z"])
            level = record.get("level", layer)
            for index, (x, y) in enumerate(record["xy"]):
                row = f"{iid},{layer},{level},{radius},{index},{x},{y},{z}"
                if physical:
                    row += "".join(
                        f",{round(units.convert(value, nm_per_px, unit), 6)}"
                        for value in (radius, x, y, z))
                handle.write(row + "\n")
    return path


def export_result_json(path: Path, result: dict) -> Path:
    """The full result, minus nothing: instances, crossings and the report."""
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path
