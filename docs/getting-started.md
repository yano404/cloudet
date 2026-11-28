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

`pytest` includes real-window scenarios (`tests/test_app_window_e2e.py`) on
macOS (`QT_QPA_PLATFORM=cocoa`) or Linux with a display; `CLOUDET_GUI_E2E=0`
skips them.

### Real windows without taking your focus (macOS)

The real-window scenarios open dozens of windows. They run with
`CLOUDET_BACKGROUND=1` (set by the test itself), so you can keep working in
another application meanwhile: Qt does not turn the Python process into a
foreground application, its activation policy is *accessory*, every
top-level window is shown without activating, and NSApplication's activation
calls do nothing (a modal dialog asks Cocoa to activate the process, which
succeeds when the terminal that launched it is the active application; see
`cloudet/ui/background.py`; `CLOUDET_BACKGROUND_LOG=1` reports each blocked call).
VTK still renders and windows can still be grabbed.

- Everyday runs (while editing): `CLOUDET_GUI_E2E=0 python -m pytest tests -q`.
- The real-window scenarios once, at a checkpoint (before a commit):
  `python -m pytest tests/test_app_window_e2e.py -q`.
- A screenshot script, or the app itself, without taking the focus:
  `CLOUDET_BACKGROUND=1 QT_QPA_PLATFORM=cocoa python script.py` (the script
  calls `prepare_background()` before making its `QApplication` and
  `keep_in_background(app)` right after, as `tests/app_scenarios.py` does).
- To check that nothing took the focus, watch the frontmost application
  meanwhile: `lsappinfo info -only name "$(lsappinfo front)"`. A GitHub Actions workflow (`.github/workflows/tests.yml`) runs
the unit tests on Windows and macOS for pushes to `main` and for pull
requests; the real-window scenarios run locally only.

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
