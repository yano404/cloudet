<p align="center">
  <img src="docs/assets/cloudet-wordmark.svg" alt="cloudet" width="420">
</p>

# cloudet

English | [日本語](README.ja.md)

Tool for measuring positions and relative geometry from 3D point clouds.

## Design

- **Default extraction: one click = one connected physical face = one group = one plane equation.**
  Growth starts at the click seed and expands in-plane; extent is set by connectivity (not by a radius cutoff).
  The seed normal is assumed noisy: accumulate → refit → re-accumulate until convergence
  (full-face recovery from a ~20° tilted seed has been verified).
  Separating nearby parallel faces is an exception mode (GUI “Extract multiple planes (p0, p1, …)”).
- **Also supported:** planar circles (marker holes via Residuals UV → **Fit circle on selection**; optional Fix Φ).
  Circles stay on the supporting Groups plane. Details: [Measure guide](docs/guide/measure.md).
- The compute core (`cloudet/`) depends only on NumPy, is fully decoupled from the GUI, and is covered by unit tests.
- RANSAC is used only to select points; the final plane is always an orthogonal least-squares fit (`robust_fit_plane`: fit → strict reselection → iterate to convergence). Circle fits use a diameter-based (`diameter_mm`) API.
- Statistics are reported for both inliers (truncated) and all points, together with a truncation-robust `mad_sigma`.
- Randomness is seeded for reproducibility.
- Units are mm; planes use Hesse normal form `n·x + d = 0` (`|n|=1`, with a defined sign convention).

## Usage

```bash
pip install -e ".[dev]"       # full app (includes Qt UI)
pip install -e ".[dev,open3d]"  # optional: Open3D display decimation and RANSAC backend
pip install -e ".[dev,gpu]"   # optional: CuPy GPU for Fit / residual QC / display voxel

# Launch the app (pick / Fit / residual QC / save are all in the GUI)
cloudet /path/to/project
cloudet ~/surveys/proj1 --cloud /path/to/scan.ply

# Construct and measure geometry from object faces
cloudet measure build ~/surveys/proj1 --recipe recipe.json

# Export the active measured dimensions as JSON
cloudet measure export ~/surveys/proj1 dimensions.json

# Convert text point clouds (x,y,z per line) to double-precision PLY
cloudet convert scan_1.txt scan_2.txt -o ply/
```

The `[gpu]` extra installs `cupy-cuda12x[ctk]` (CUDA headers for kernel compile). If CuPy is installed without headers, cloudet falls back to NumPy automatically in `auto` mode.

See [Running the full test suite](docs/getting-started.md#running-the-full-test-suite).

### GPU (optional, NVIDIA + CUDA 12.x)

3D **rendering** already uses the GPU via VTK/OpenGL. Optional **CuPy** accelerates Fit, residual u–v maps, and display voxel downsampling on large clouds.

```bat
pip install -e ".[dev,gpu]"
pip install "cupy-cuda12x[ctk]"   # if GPU probe fails: missing CUDA headers (often on WSL)
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name'])"
cloudet C:\path\to\project
```

In Settings → **Compute backend**: `auto` (CuPy when available), `numpy`, or `cupy`.  
**Display downsampling method** `auto` uses CuPy when installed, else NumPy (as fast as Open3D here, without its import time); choose `open3d` explicitly to use it.

CuPy is not required: Mac and CPU-only machines keep using NumPy. Clouds under ~50k points stay on CPU even in `auto` mode. Set `CLOUDET_COMPUTE_BACKEND=numpy` to force CPU.

Project layout:

```text
<project>/
  manifest.json
  settings.json
  scans.json       # multi-scan projects: the point clouds (see docs/guide/registration.md)
  registration/    # markers.json (marker observations); transforms.json (planned)
  groups/
    group_000.json                # the group; names its files below
    group_000_s3.ply              # points (s3: the generation, new on each save)
    group_000_s3_indices.npy      # indices into the source cloud
    group_000_s3_p0_indices.npy   # inliers used to fit p0 (optional)
    group_000_s3_cir0_indices.npy # circle inliers (optional)
    ...
  vtk.log          # when using the GUI
```

Qt UI: set the output folder under PROJECT / Load the cloud under SOURCE /
`P` pick / overlap only `>` farther and `<` nearer /
`M` append toggle / `F` fit active / `V` show only active / `Ctrl+S` save groups /
rename in the tree, toggle visibility, and see per-plane and per-circle quality in the tree.
After Fit, the right dock shows Residuals: plane **u–v** map and a signed-residual histogram.
Cmd/Ctrl+drag for rectangle selection (handles for adjustment). Zoom / pan supported.
On a plane map: **Fit circle on selection** (optional Fix Φ) appends `cir0`, `cir1`, ….
Refit selection fits an extra plane on those points and adds it as p1, p2, … on the same group (original plane kept).
Reduction → **Import from Groups** brings in planes and circle centers (→ points).
Clear refit removes only the extra plane fit. Selecting a plane or circle switches the display.
The Groups tab mirrors depth controls with navigator buttons.
More detail: [GUI guide](docs/guide/gui.md), [Measure guide](docs/guide/measure.md).
VTK’s own errors and warnings go to `<project_dir>/vtk.log` instead of the terminal
(`CLOUDET_VTK_LOG=0` restores PyVista’s default; any other value is used as the log path).

## Measure

Assign sources to object faces in Register and select a solution. In Measure you
can fit those faces, inspect differences between sources, construct geometry,
and export dimensions with their uncertainty. See the [Measure guide](docs/guide/measure.md)
for the commands and [sample recipes](examples/recipes/) for binding object face IDs.

## Roadmap

1. [done] Core
2. [done] GUI picker (Fit / residual QC / save)
3. [done] Constructive geometry reduction (recipe → geometry.json; CLI + GUI)
4. [done] Planar circle fit (Groups + Reduction import; Fix Φ / `diameter_mm`)
5. [todo] Richer recipe editor; rigid-body pose helpers
