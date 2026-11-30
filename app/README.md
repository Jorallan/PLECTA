# PLECTA App

The graphical app of [PLECTA](../README.md), kept in the `app/` folder of the
PLECTA repository (it was the separate PLECTA_APP repository until it moved
here). It is not part of the `plecta-filaments` package.

A local browser app for depth reconstruction of filament images. Give it 2-D
filament centrelines and, ideally, the grayscale image they were traced on. At
every projected crossing it decides which filament is on top, imposes one
consistent vertical order, infers the fewest layers that order needs, and gives
each filament a metric height so that no two tubes interpenetrate. It shows the
film in three linked views and exports it.

The physics is [PLECTA](https://github.com/Jorallan/PLECTA)'s and is imported,
not copied: `plecta.depth` for crossings, evidence, ordering and heights, and
`plecta.image.measurement` for the filament width. Each crossing gets a signed
evidence score `s`: `sign(s)` says which filament is on top, `|s|` is the weight
the ordering gives it, and `|s| < 0.40` abstains. The `p` in the export is a
monotone relabelling of `s`, not a probability.

## Requirements and install

* Python 3.10 or newer (developed and tested on Windows).
* `numpy`, `scipy`, `Pillow`; `networkx`, `scikit-image` and `PyYAML` only to
  group a raw binary mask (all in `requirements.txt`).
* PLECTA itself, which this app is the `app/` folder of. It is found as an
  installed package, through the `PLECTA_SOURCE` environment variable, or as
  the checkout this folder sits in, so no extra step is needed after cloning.

From the PLECTA repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r app\requirements.txt
cd app
```

## Run

```powershell
python run.py                                  # serves http://127.0.0.1:8770
python run.py --scene "C:\path\to\scene"       # headless: print the report as JSON
```

(in `app\`; `run.py` also finds the repository's own `.venv` by itself.)

Double-clicking `Start PLECTA App.bat` does the same: it finds a Python and
starts `run.py`. If that Python lacks numpy, scipy or Pillow, or has a broken
LAPACK, `run.py` looks for one that works (this folder's or the repository's `.venv` first) and
relaunches there. Options: `--host`, `--port` (default 8770, or the `PORT`
environment variable), `--no-browser`, `--no-relaunch`.

## Inputs

Point **Instances** at one of these (`File…` and `Folder…` open a native
dialog):

| input | what happens |
|---|---|
| `*_centerlines.json` | annotated polylines and widths, used as they are |
| multilabel `.npz` | one page per instance, each thinned to a centreline |
| label image (integer TIFF/PNG) | one page per label value |
| multi-page TIFF | one page per frame |
| binary mask | grouped into instances by PLECTA (needs the optional extras), then thinned |
| a folder | searched for one of the above |

The grayscale is found beside the input, or set under **Grayscale image**; one
of the wrong size is refused. The default radius and all over/under evidence
come from it. Without it, pick another radius source; every crossing then
abstains and the vertical order is a tie-break, not a measurement.

## Example

Two crossing filaments, the vertical one brighter and on top:

```python
import json
from pathlib import Path
import numpy as np
from PIL import Image

folder = Path("demo"); folder.mkdir(exist_ok=True)
yy, xx = np.mgrid[0:200, 0:200]
image = np.full((200, 200), 20, np.uint8)
image[abs(yy - 100) <= 5] = 140          # horizontal filament, underneath
image[abs(xx - 100) <= 5] = 240          # vertical filament, on top
Image.fromarray(image).save(folder / "demo_original.png")
json.dump({"image_shape_rc": [200, 200], "default_width_px": 10.0, "filaments": [
    {"id": 1, "centerline_xy": [[20, 100], [180, 100]], "width_px": 10.0},
    {"id": 2, "centerline_xy": [[100, 20], [100, 180]], "width_px": 10.0}]},
    open(folder / "demo_centerlines.json", "w"))
```

`python run.py --scene demo` reports 2 filaments, 1 crossing decided, 2 layers
and no clearance violations. `python run.py`, then **Instances** → `Folder…` →
`demo`, shows the same film in the browser.

## The knobs that matter

There are fourteen parameters in all; each is described beside its control in
the UI, which is generated from `plecta_app/settings.py`. These decide the
result:

| knob | default | what it does |
|---|---|---|
| **Filament radius** | measured from the image | the FWHM across each filament, taken as the diameter; or half the annotated width; or one fixed radius. Sets the clearance `r_i + r_j`, the grazing test and the tube size, never the evidence |
| **Over/under solver** | hybrid | `hybrid` is what PLECTA ships and re-orders a whole component; `exact` reverses only relations on a real contradiction cycle, keeps more evidence and builds a deeper stack |
| **Height model** | flat | one height per filament. The bending height model is part of PLECTA-DEM, which adds it to this app |
| **Clear grazing overlaps too** | off | off is PLECTA's constraint set, crossings only, and the gate reports what interpenetrates; on also clears pairs that overlap without crossing |
| **Stacking of undecided pairs** | compact | how abstained pairs are placed: `compact` shares levels where filaments do not overlap and keeps the thinner film; `id_based` is PLECTA's instance-id rule |
| **Abstention threshold** | 0.40 | how large the score must be, either sign, before a side is claimed |
| **Pixel size** / **Show lengths in** | from metadata or file name | display and export only; the geometry is solved in pixels |

## What you see

* **projection**: the image with instances and crossings (white decided, amber
  abstained, red ring flipped by the global order).
* **depth**: the film as swept tubes in WebGL. Left-drag orbits, middle-drag
  pans, right-drag dollies, the wheel zooms to the cursor, `1`/`3`/`7` snap to
  front, side and top, `5` toggles orthographic, `R` resets. Colour by stack
  level, K layer, height, instance or greyscale.
* **re-rendered SEM**: the film observed the way the microscope saw the
  sample, with Pearson r, RMSE and MAE against the input. **tune to input**
  fits only the appearance model and keeps the untuned score beside the tuned
  one, since only the untuned score is an independent check.

Hovering reads a crossing while crossing markers are drawn and a whole filament
when they are not; a click pins it, `Esc` releases it, and a pick in one view
lights up in the other. The report gives two depth counts: `K`, the layers the
decided over/unders force, and `stack levels`, the depth the solved film has.
With no evidence K is 1 while the film is still several levels deep.

**Parameter sets** save the parameters and a copy of PLECTA's tuned grouping
YAML into `plecta_presets/` inside the dataset folder, never a path to the
data.

## Outputs

`Export` writes, into the folder chosen in the app or by default `exports/` in this folder:

* `*_depth.json`: instances, crossings with their scores, the full report;
* `*_centerlines3d.csv`: one row per point;
* `*_tubes.ply` and `*_tubes.obj`: the tube meshes;
* `*_resem.png`: the re-rendered SEM.

## Tests

```powershell
python -m pytest -q app\tests            # from the repository root: about 130 tests, ~15 s
python -m pytest -q                      # PLECTA's own tests and the app's together
python -m unittest discover -s tests -t .   # from app\: the app suite without pytest
```

Tests that need the private reference annotation skip when it is absent; set
`PLECTA_APP_SCENE` to point them at a copy.

## Layout

```text
run.py              entry point (app/run.py); finds an interpreter that works
plecta_app/
  depth.py          adapter over PLECTA, and where PLECTA is found
  scene.py          every input format, and what it decided
  centerlines.py    thinning, longest path and width, for raster inputs
  units.py          pixel size: where it is read from, how lengths are shown
  pipeline.py       the cached stages and the result document
  settings.py       every parameter; the UI is generated from it
  reference.py      what every reported number means
  render_sem.py     the forward model: reconstruction to SEM-like image
  tubes.py          the CSV and JSON writers (PLY and OBJ are PLECTA's)
  presets.py        named parameter sets, saved inside the dataset folder
  grouping_tune.py  PLECTA's grouping tuner as a background job
  server.py         loopback HTTP API, native file dialogs, static hosting
web/                vanilla ES modules, no build step
tests/              unittest suite, incl. the PLECTA interface contract
```

## Place in the SEM-to-DEM pipeline

```
CNT SEM -> PLECTA -> PLECTA app -> PLECTA-DEM -> CNT DEM (waLBerla)
```

* **CNT SEM** ([Jorallan/CNT_SEM](https://github.com/Jorallan/CNT_SEM):
  CycleGAN, UNet, synthetic SEM, annotation tooling) supplies real or synthetic
  SEM images and segmentations, which become the masks PLECTA reads.
* **PLECTA** ([Jorallan/PLECTA](https://github.com/Jorallan/PLECTA)) turns a
  mask into filament instances and supplies the depth physics.
* **PLECTA app** (this folder) is the local web UI around PLECTA: inspect,
  adjust and export the depth reconstruction.
* **PLECTA-DEM** takes the reconstruction, with the bending height model, and
  builds DEM film geometry. Its own app runs on this one.
* **CNT DEM** (separate repository, built on waLBerla) simulates the film.

## Citation and licence

Author: Oday Allan, University of Twente. Please cite PLECTA
(<https://doi.org/10.5281/zenodo.22687992>; see the repository's `CITATION.cff`).

Licence: MIT (see the repository's [LICENSE](../LICENSE)).
