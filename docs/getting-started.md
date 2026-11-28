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
pytest                              # run the test suite
cloudet --version                   # print version
cloudet --cloud /path/to/scan.ply   # launch the GUI
```

`pytest` includes real-window scenarios (`tests/test_app_window_e2e.py`): the whole window (every
dock, the VTK views, the dialogs) is built and driven with Qt's `offscreen` platform, VTK drawing off
screen (`cloudet.ui.qt_helpers.make_vtk_view`). Nothing is shown on any screen, so they run while you work
and on machines without a display; `CLOUDET_GUI_E2E=0` skips them. A scenario is any public function of
`tmp` in `tests/app_scenarios.py`: the suite finds and runs them all. A GitHub Actions workflow
(`.github/workflows/tests.yml`) runs the unit tests and the scenarios on Windows and macOS for pushes to
`main` and for pull requests.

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
change touches the VTK views (`make_vtk_view`, `set_swapped`, resizing), check those in the same real-window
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
