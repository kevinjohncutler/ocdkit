# ocdkit

A toolkit for array manipulation, GPU dispatch, image I/O, spatial operations, morphology, plotting, and viewing and editing cell labels in the browser.

## Install

ocdkit needs Python 3.11 or newer. The core package includes everything in the module table below:

```bash
pip install ocdkit
```

Three extras add the parts that need more packages:

```bash
pip install "ocdkit[viewer]"           # the browser viewer, and the tile server behind live figures
pip install "ocdkit[viewer,desktop]"   # + the viewer in a desktop window
pip install "ocdkit[gpu]"              # + WebGPU rendering from Python (ocdkit.wgpu)
```

PyTorch is a core dependency. For a CUDA build that matches your driver, install `torch` from
[pytorch.org](https://pytorch.org/get-started/locally/) first.

Zeiss `.czi` files are read by `aicspylibczi`, or by `czifile` where that has no prebuilt files (Python
3.14 and later, and ARM computers with Linux or Windows). Both are installed as needed, except for
Python 3.11 on such an ARM computer: there, `pip install aicspylibczi` compiles the reader.

## Viewer

`ocdkit-viewer` opens images in the browser, segments them with a plugin, and lets you edit the cell
labels by hand with a brush, a fill tool, and an eraser.

```bash
ocdkit-viewer serve               # then open http://127.0.0.1:8765
ocdkit-viewer serve --sample 3d   # start with a small 3D stack
ocdkit-viewer desktop             # a desktop window instead (needs the desktop extra)
ocdkit-viewer plugins             # list the segmentation plugins it found
```

`serve` listens on 127.0.0.1, so only your computer can open the page. To open it from other
devices, add `--host 0.0.0.0`. The viewer has no login, so everyone on your network can then use it.
The 3D view needs a browser with WebGPU.

A threshold plugin is built in. To add your own segmentation tool, follow the
[plugin guide](https://github.com/kevinjohncutler/ocdkit/blob/main/docs/plugin-authoring.md).

## Modules

| Module | What's in it |
|---|---|
| `ocdkit.array` | `rescale`, `safe_divide`, `is_integer`, `get_module`, `unique_nonzero`, `find_boundaries`, `skeletonize`, `kernel_setup`, `get_neighbors`, `get_neigh_inds`, `masks_to_affinity`, `get_contour`, `boundary_to_masks` |
| `ocdkit.utils` | `resolve_device`, `empty_cache`, `torch_GPU`, `torch_CPU` |
| `ocdkit.io` | `imread`, `imwrite`, `getname`, `check_dir` |
| `ocdkit.measure` | `crop_bbox`, `bbox_to_slice`, `make_square`, `diameters`, `average_precision` |
| `ocdkit.segmentation` | `compute_masks`, `follow_flows`, `masks_to_flows`, `affinity_to_masks` (flow and distance fields to labels and back, in any dimension, on the processor or a GPU) |
| `ocdkit.noise` | `simplex_noise`, `simplex_noise_batched`, `simplex_tables` (OpenSimplex on any torch device, faster on CUDA when Triton is installed) |
| `ocdkit.plot` | `figure`, `image_grid`, `split_list`, `colorize`, `rgb_flow`, `vector_contours`, `apply_ncolor`, `color_swatches`, `recolor_label`, `add_label_background` |

## Quick start

```python
import numpy as np
from ocdkit.array import rescale
from ocdkit.plot import image_grid
from ocdkit.utils import resolve_device

device = resolve_device()  # CUDA, then MPS, then CPU

images = [rescale(np.random.rand(64, 64)) for _ in range(4)]
fig = image_grid(images)
```

## Command line

```bash
ocdkit paths              # where ocdkit keeps its settings, data, caches, and logs
ocdkit migrate omnipose   # move an app's old ~/.omnipose folder to the standard place for user data
```

Both `ocdkit` and `ocdkit-viewer` print their version with `--version`.

## Performance tips

### Pin numba's JIT cache to local disk

If your project source lives on a network filesystem (SMB / NFS), set
`NUMBA_CACHE_DIR` to a local-disk location. By default numba writes its
JIT cache to `__pycache__` next to the source file, which on a
NAS-mounted tree means dozens of small SMB ops per fresh subprocess:
several seconds of overhead on every cold import.

ocdkit auto-applies `$HOME/.cache/numba` as the default if you haven't
set it (see `src/ocdkit/__init__.py`), but for shells, test runners, and
non-ocdkit code, set it explicitly:

```bash
# Linux / macOS: add to ~/.zshrc, ~/.bashrc, or ~/.profile
export NUMBA_CACHE_DIR="$HOME/.cache/numba"
```

```powershell
# Windows: add to $PROFILE
[Environment]::SetEnvironmentVariable('NUMBA_CACHE_DIR', "$env:USERPROFILE\.cache\numba", 'User')
```

Compiled artifacts are machine-local anyway (CPU- and Python-version
specific), so they don't belong on shared NAS regardless of perf.

## License

BSD-3-Clause
