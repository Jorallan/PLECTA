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

Python 3.10 or newer. Dependencies (installed automatically): numpy, scipy,
scikit-image, networkx, pyyaml. The greyscale stage also needs matplotlib.

```powershell
python -m pip install .              # core: the `plecta` command
python -m pip install ".[image]"     # plus the greyscale stage (matplotlib)
python -m pip install ".[test]"      # plus pytest
```

## Run

```powershell
plecta --mask path\to\mask.png --out pred_multilabel.npz
```

For a directory of scene folders, each holding one mask (`mask_w1.png` by
default; `--mask-name` changes it):

```powershell
plecta --scenes path\to\scenes --out predictions
```

Without installing, run the same entry point from the repository root:
`python -m plecta.predict --mask ... --out ...`. `plecta --help` lists every
option, including `--params tuned.yaml` for a configuration tuned on your own
images (see `plecta-tune`).

**Input.** A binary image, filament pixels non-zero, about one to a few pixels
wide (a thin axis mask or a thin segmentation).

**Output.** A sparse multilabel NPZ with the arrays `shape` (height, width),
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
brightness) after grouping. The scene folder holds the mask and `sem.png` by
default (`--mask-name`, `--sem-name`). `--refine` renders smooth ribbons.
Developed and validated on SEM; nothing in the stage is specific to that
modality. See [`plecta/image/README.md`](plecta/image/README.md).

## Depth stage (optional, 2.5-D)

```powershell
python -m plecta.depth --scene path\to\scene --out path\to\out --tubes
```

Given a registered greyscale image as well as the mask, this infers which
instance is on top at each projected crossing, a globally consistent vertical
order, a minimal number of layers and one depth per instance, and sweeps
circular 3-D tubes (PLY/OBJ). Each instance is planar (one depth along its
length) and no two instances interpenetrate. It runs after grouping and cannot
change it. **Validated on synthetic scenes only.** Useful flags:
`--no-image-evidence`, `--clear-grazing`, `--grazing-evidence`,
`--fixed-radius`, `--undecided-order`. The over/under evidence and its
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

## Where to look

| If you want | Read |
|:--|:--|
| The algorithm, described | [`METHOD.md`](METHOD.md) |
| Source modules and architecture | [`plecta/README.md`](plecta/README.md) |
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
