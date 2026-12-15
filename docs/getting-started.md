# Getting Started

## Install

Use Python 3.10 or later. From the checkout, install Cloudet with the tools needed for overlap computation and plots.

```bash
python -m pip install -e '.[open3d]'
cloudet version
```

The application installs Qt and its 3D viewer. Open3D supplies ICP for **Compute overlaps**. SciPy is used by fitting and registration, and Matplotlib is used for the CLI's Review plots. For development, also install the `dev` extra. For building this guide, install the `docs` extra.

## Create a project

Run `cloudet` and choose **New Project**. Select an empty folder to store the project records. In **Mark**, open **Add scans** in the **Browser** and select PLY files or a folder of PLY files. Review the scan IDs before accepting. Cloudet stores references to the clouds, so keep them available when you move the project.

You can also open a named project or add a scan at launch.

```bash
cloudet project
cloudet project --cloud clouds/scan_1.ply
```

**Project › Open Project…** opens a project you created earlier. For file locations, fitting and the next steps, see the [GUI workflow](guide/gui.md).

If an earlier project needs conversion, close its window and run `cloudet migrate project --dry-run`. For old Mark groups the preview shows how they map to planes. With current Mark records it lists the proposed changes to records and history. Run `cloudet migrate project` to convert the Mark planes, project records and operation history while keeping the originals.

## GPU setup (optional)

The 3D viewer uses VTK/OpenGL. On a computer with an NVIDIA GPU and CUDA 12.x, the `gpu` extra adds CuPy for some fitting, residual maps and display downsampling.

```bash
python -m pip install -e '.[open3d,gpu]'
```

Choose a compute backend in Mark's **Settings**. `auto` uses the CPU when GPU computation is unavailable. To force NumPy, set `CLOUDET_COMPUTE_BACKEND=numpy` before starting Cloudet.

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
(`tests/gui/flows/test_workspace_actions.py`). It does not show a window on the display. Continuous integration runs the
suite on macOS and Windows. Mark tests that open a native 3D window with
`pytest.mark.rendering`. These tests run in one process with no xdist worker.
Run benchmarks separately from the suite.

Use this mode for test screenshots. The operating system's fonts, styles and native renderer can differ in a real window.
