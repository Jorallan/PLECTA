# PLECTA

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22687992.svg)](https://doi.org/10.5281/zenodo.22687992)

PLECTA, after the Latin *plecta*, a braid, reconstructs overlapping strand
instances from a thin binary mask. It skeletonizes the mask, decomposes it into
arms and junctions, and alternates exact crossing matching with gated gap
matching as chain geometry is refined. Crossing pixels may belong to several
output instances. Grouping is deterministic and mask-only: it does not read the
greyscale image, ground truth, or a clean reference mask.

Optional later stages measure widths from a registered greyscale image and
infer a 2.5-D stacking order at the crossings (see below). They never change
the grouping.

## Requirements and install

Python 3.10 or newer. Dependencies (installed automatically; minimum versions
from `pyproject.toml`): numpy >= 1.24, scipy >= 1.10, scikit-image >= 0.21,
networkx >= 3.0, pyyaml >= 6.0. The greyscale stage's figures also need
matplotlib >= 3.7 (the `image` extra), and the tests need pytest >= 7 (the
`test` extra). The versions the evidence was produced under are in
[`evidence/environment.json`](evidence/environment.json). The graphical app
additionally needs Pillow (see below).

```powershell
python -m pip install .              # core: the `plecta` command
python -m pip install ".[image]"     # plus the greyscale stage (matplotlib)
python -m pip install ".[test]"      # plus pytest
```

## Run

`plecta`, `plecta-image` and `plecta-tune` are commands, not files in the
repository. `pip install .` (or `pip install -e .` for an editable install)
creates them from `[project.scripts]` in `pyproject.toml`; each one calls a
`main()` function in the package:

| Command | Runs | Without installing (from the repository root) |
| --- | --- | --- |
| `plecta` | `plecta/predict.py`, `main()` | `python -m plecta.predict ...` or `python -m plecta ...` |
| `plecta-image` | `plecta/image/predict.py`, `main()` | `python -m plecta.image.predict ...` |
| `plecta-tune` | `plecta/tune.py`, `main()` | `python -m plecta.tune ...` |
| (no command) | `plecta/depth.py`, `main()` | `python -m plecta.depth ...` |

`python -m plecta` runs `plecta/__main__.py`, which calls the same
`plecta.predict.main`. Without installing, the dependencies must be present in
the Python environment (`python -m pip install numpy scipy scikit-image
networkx pyyaml`). Every command takes `--help`.

```powershell
plecta --mask path\to\mask.png --out pred_multilabel.npz
python -m plecta.predict --mask path\to\mask.png --out pred_multilabel.npz   # the same, not installed
```

For a directory of scene folders, each holding one mask (`mask_w1.png` by
default; `--mask-name` changes it):

```powershell
plecta --scenes path\to\scenes --out predictions
```

`plecta --help` lists every
option: `--set KEY=VALUE ...` overrides a `grouping_2d` parameter for one run,
`--quiet` silences the per-scene lines, and `--params tuned.yaml` applies a
configuration tuned on your own images with `plecta-tune`:

```powershell
plecta-tune --scenes folder_a folder_b --out tuned.yaml    # --budget, --seed, --workers, --tile-grid, --domain, --force
plecta --mask mask.png --out pred.npz --params tuned.yaml
```

Each scene folder given to `plecta-tune` holds a mask and its overlap-aware
ground truth (`--mask-name` and `--gt-name` override the file discovery).

**Input.** A binary image, filament pixels non-zero, about one to a few pixels
wide (a thin axis mask or a thin segmentation).

**Output.** With `--mask`, the file named by `--out`. With `--scenes`, a folder
`<out>/<parent>__<scene>/pred_multilabel.npz` per scene plus
`<out>/params_used.json`. Each NPZ is sparse multilabel with the arrays `shape`
(height, width),
`ids`, `indptr` and `indices`. Instance `ids[k]` owns the flat pixel indices
`indices[indptr[k]:indptr[k+1]]`. Instances may overlap: a crossing pixel is
written into every instance that runs through it.

### Example

Two crossing lines in a 200 x 200 mask give two instances:

```python
import numpy as np
from skimage.draw import line
from skimage.io import imsave

mask = np.zeros((200, 200), np.uint8)
for r0, c0, r1, c1 in [(20, 20, 180, 180), (20, 180, 180, 20)]:
    rr, cc = line(r0, c0, r1, c1)
    mask[rr, cc] = 255
imsave("mask.png", mask, check_contrast=False)
```

```powershell
plecta --mask mask.png --out pred_multilabel.npz
```

```python
import numpy as np
d = np.load("pred_multilabel.npz")
labels = np.zeros(tuple(d["shape"]), int)
for k, i in enumerate(d["ids"]):
    labels.flat[d["indices"][d["indptr"][k]:d["indptr"][k + 1]]] = i
```

## Greyscale characterization (optional)

```powershell
plecta-image --scene <dir> --out <dir>
```

Measures each instance against a registered greyscale image (width and
brightness) after grouping. The scene folder holds the mask (`mask_w1.png`) and
`sem.png` by default (`--mask-name`, `--sem-name`). It writes
`pred_multilabel.npz`, `bundle_widths.csv`, `characterization_meta.json` and,
unless `--no-figures`, `overlay.png` and `widths.png`. `--refine` renders
smooth ribbons.
Developed and validated on SEM; nothing in the stage is specific to that
modality. See [`plecta/image/README.md`](plecta/image/README.md).

## Depth stage (optional, 2.5-D)

```powershell
python -m plecta.depth --scene path\to\scene --out path\to\out --tubes
```

The scene folder holds the registered greyscale image (`sem.png`, `--sem-name`)
and the mask (`mask_w2.png` by default here, unlike the other commands;
`--mask-name` overrides it). It infers which
instance is on top at each projected crossing, a globally consistent vertical
order, a minimal number of layers and one depth per instance, and sweeps
circular 3-D tubes (PLY/OBJ). Each instance is planar (one depth along its
length) and no two instances interpenetrate. It writes `pred_depth.json` (and
`tubes.ply` / `tubes.obj` with `--tubes`). It runs after grouping and cannot
change it. **Validated on synthetic scenes only.** Useful flags:
`--no-image-evidence`, `--clear-grazing`, `--grazing-evidence`,
`--fixed-radius PX`, `--undecided-order {compact,id_based}`, `--no-metric-z`
and `--set KEY=VALUE` for any `depth_3d` parameter. (`--oracle` and
`--oracle-radii` read ground-truth centrelines from a `gt_depth.json` that this
repository does not define; ignore them.) The over/under evidence and its
limitations are described in [`METHOD.md`](METHOD.md).

## Graphical app (optional)

`app/` holds a local browser app around `plecta.depth` and `plecta.image`: it
shows the reconstructed film in linked 2-D and 3-D views and exports it. It is
not part of the installed package. Start it with

```powershell
python app\run.py     # http://127.0.0.1:8770, or double-click "app\Start PLECTA App.bat"
```

It needs numpy, scipy and Pillow; see [`app/README.md`](app/README.md).

## Tests

```powershell
python -m pip install ".[test]"
python -m pytest -q
```

This runs the tests of the package (`tests/`) and of the graphical app
(`app/tests/`); `python -m pytest -q tests` runs the package alone.

Tests that need external evaluation scenes skip when those scenes are absent.
The joint-mode tests read them from `PLECTA_REAL_SCENE` (a directory
containing `mask.png`) and `PLECTA_SYNTH_ROOT` (a tree containing
`mask_w2.png`); these and the scoring tests otherwise look in an
`.local/evaluation/data/` folder inside the repository, which is not shipped.

## Repository layout

```text
README.md  METHOD.md  CODE_GUIDE.md  LICENSE  CITATION.cff  pyproject.toml
plecta/            the installed package (module-by-module: CODE_GUIDE.md)
  graph.py geometry.py linking.py predict.py   the 2-D grouping and `plecta` command
  depth.py                                     optional 2.5-D stage
  image/                                       optional greyscale stage, `plecta-image`
  parameters.yaml params.json parameters.py    configuration and its frozen record
  score.py tune.py                             metric and domain tuning, `plecta-tune`
  joint.py                                     rejected experiment, kept as a record
app/               optional local browser app (not packaged; app/README.md)
tests/             package tests (run with pytest)
tools/             make_parameters_yaml.py, prints a configuration scaffold
evidence/          machine-readable benchmark records and provenance
```

## Where to look

| If you want | Read |
|:--|:--|
| The algorithm, described | [`METHOD.md`](METHOD.md) |
| Source modules and architecture | [`plecta/README.md`](plecta/README.md) |
| Module-by-module map, data flow, key functions with line numbers | [`CODE_GUIDE.md`](CODE_GUIDE.md) |
| Every tunable of every stage | [`plecta/parameters.yaml`](plecta/parameters.yaml) |
| The frozen published configuration | [`plecta/params.json`](plecta/params.json) |
| Benchmark aggregates, seed manifest, release parity | [`evidence/`](evidence/) |
| How the evaluation split was drawn | [`evidence/README.md`](evidence/README.md#evaluation-split) |
| Prints a configuration scaffold for comparison | [`tools/`](tools/) |

`parameters.yaml` is the whole tunable surface and what the executable reads.
`params.json` is the frozen record of its `grouping_2d` section; its SHA-256 is
the hash anchor for `evidence/`.

The fixed method is evaluated with common-fragment pairwise F1 on held-out
scenes drawn from seeds disjoint from every development scene. That tests
sampling robustness, not transfer to a new distribution: the held-out scenes
are independent draws from the same generator. Evaluation data and exploratory
scripts are not part of this repository.

## Place in the SEM-to-DEM pipeline

PLECTA is the first stage of a pipeline from microscope images to mesoscopic
simulation of carbon-nanotube (CNT) films:

```
CNT SEM -> PLECTA -> PLECTA app -> PLECTA-DEM -> CNT DEM (waLBerla)
```

- **CNT SEM** (github.com/Jorallan/CNT_SEM: CycleGAN, UNet, synthetic SEM
  generation, annotation tooling) supplies real or synthetic SEM images and
  their segmentations, which become the masks PLECTA reads.
- **PLECTA** (this repository) turns a mask into filament instances, with
  optional widths and crossing order.
- **PLECTA app** (`app/` in this repository) is a local browser UI around
  `plecta.depth` and `plecta.image`, for inspecting and exporting the
  reconstruction.
- **PLECTA-DEM** takes the reconstruction (including the bending height
  model, which is not part of PLECTA) and builds DEM film geometry.
- **CNT DEM** (separate repository, built on waLBerla) simulates the film.

## Citing PLECTA

If PLECTA or the method in [`METHOD.md`](METHOD.md) contributes to work you
publish, please cite it. GitHub reads [`CITATION.cff`](CITATION.cff) and offers
a **Cite this repository** button. In BibTeX:

```bibtex
@software{allan_plecta_2026,
  author    = {Allan, Oday},
  title     = {{PLECTA}: overlap-aware reconstruction of filament instances
               from binary axis masks},
  year      = {2026},
  version   = {0.1.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22687992},
  url       = {https://doi.org/10.5281/zenodo.22687992}
}
```

The DOI is the concept DOI and always resolves to the newest version; each
release also has its own version DOI on its Zenodo record, which is the one to
cite where the exact version matters.

## Licence

[MIT](LICENSE): free to use, modify and redistribute, provided the copyright
notice and licence text travel with any copy or substantial portion of the code.
