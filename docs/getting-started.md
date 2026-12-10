# Getting Started

## Requirements

- Python ≥ 3.10
- NumPy ≥ 1.24
- PySide6 ≥ 6.5 (for the GUI)

## Installation

```bash
# Full app with Qt UI
pip install -e ".[dev]"

# Optional: Open3D display decimation and RANSAC backend
pip install -e ".[dev,open3d]"

# Optional: CuPy GPU acceleration (NVIDIA + CUDA 12.x)
pip install -e ".[dev,gpu]"
```

## Verify installation

```bash
cloudet version                   # print version
cloudet /path/to/project   # launch the GUI
```

## Running the full test suite

Run from the checkout whose code you want to test. Set `TEST_WORK` to an empty scratch
directory on the external disk. On macOS, use an APFS volume for this directory.

```bash
mkdir -p "$TEST_WORK"/{tmp,cache,config,mpl}
export QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export TMPDIR="$TEST_WORK/tmp" XDG_CACHE_HOME="$TEST_WORK/cache"
export XDG_CONFIG_HOME="$TEST_WORK/config" MPLCONFIGDIR="$TEST_WORK/mpl"

nice -n 15 python -B -m pytest -n 4 -m "not rendering" \
  --basetemp="$TEST_WORK/parallel" -o "cache_dir=$TEST_WORK/cache/pytest"
nice -n 15 python -B -m pytest -p no:xdist -m rendering \
  --basetemp="$TEST_WORK/rendering" -o "cache_dir=$TEST_WORK/cache/pytest"
```

The offscreen smoke test drives the application's tabs, dialogs, and controls
(`tests/test_newgui_touch.py`). It does not show a window on the display. Continuous integration runs the
suite on macOS and Windows. Mark tests that open a native 3D window with
`pytest.mark.rendering`. These tests run in one process with no xdist worker.
Run benchmarks separately from the suite.

A script that builds the window (a screenshot, a benchmark) runs the same way:
`QT_QPA_PLATFORM=offscreen python script.py`; grab the window with `win.grab()` and each VTK view with
`view.screenshot(...)` (at the widget's size times `devicePixelRatioF()`; let Qt process its events
after a render first — pyvistaqt renders late — or the image comes out blank).

Which screenshots where:

- **Offscreen** (any time, nothing on the screen): what is shown — numbers, judgements, the 3D views —
  and before/after comparisons of a change (both taken offscreen).
- **A real window** (`QT_QPA_PLATFORM=cocoa`): how the screen is laid out on a Mac — whether columns fit
  at 1240×700, whether a row of controls wraps. Qt's offscreen platform draws widgets with its own style
  and fonts at 1×, so sizes and layout differ from macOS. Take these once, at the end of a change to the
  layout, and tell the person working on the Mac first: the window is shown while it runs.

Offscreen never hands VTK a native window, so three paths run only in a real window: VTK drawing into
Qt's widget (its window id), ⤢ (Review's zoomed view swapped with the main view: the VTK widgets change
parents, and their native windows may be made again) and drawing at a Retina screen's 2× pixels. When a
change touches the VTK views (`mount_render_view`, `set_swapped`, resizing), check those in the same real-window
session: both views draw, ⤢ there and back, the window resized.

## GPU setup (optional)

3D rendering already uses the GPU via VTK/OpenGL.
Optional **CuPy** accelerates fitting, residual u–v maps, and display voxel downsampling.

```bash
pip install -e ".[dev,gpu]"
pip install "cupy-cuda12x[ctk]"  # if GPU probe fails (missing CUDA headers on WSL)
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name'])"
```

In Settings → **Compute backend**: `auto` (CuPy when available), `numpy`, or `cupy`.

CuPy is not required — Mac and CPU-only machines use NumPy.
Clouds under ~50k points stay on CPU even in `auto` mode.
Set `CLOUDET_COMPUTE_BACKEND=numpy` to force CPU.
