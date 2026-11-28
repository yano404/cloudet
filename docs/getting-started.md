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
and on machines without a display; `CLOUDET_GUI_E2E=0` skips them. A GitHub Actions workflow
(`.github/workflows/tests.yml`) runs the unit tests on Windows and macOS for pushes to `main` and for pull
requests.

A script that builds the window (a screenshot, a benchmark) runs the same way:
`QT_QPA_PLATFORM=offscreen python script.py`; grab the window with `win.grab()` and each VTK view with
`view.screenshot(...)`. Qt's offscreen platform draws widgets with its own fonts and style, not macOS's:
for judging how the screen looks on a Mac, take the screenshot with `QT_QPA_PLATFORM=cocoa` (its window
is shown while it runs).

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
