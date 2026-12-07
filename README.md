<p align="center">
  <img src="docs/assets/cloudet-wordmark.svg" alt="cloudet" width="420">
</p>

# cloudet

English | [日本語](README.ja.md)

Tool for reducing detector positions and relative geometry from 3D point clouds (e.g. FARO Quantum-S), aimed at nuclear-physics detector surveys.

## Design

- **Default extraction: one click = one connected physical face = one group = one plane equation.**
  Growth starts at the click seed and expands in-plane; extent is set by connectivity (not by a radius cutoff).
  The seed normal is assumed noisy: accumulate → refit → re-accumulate until convergence
  (full-face recovery from a ~20° tilted seed has been verified).
  Separating nearby parallel faces is an exception mode (GUI “Extract multiple planes (p0, p1, …)”).
- **Also supported:** cylinders (ducts / pipes; Fit kind = `cylinder`, 3-point circumference seed)
  and planar circles (marker holes via Residuals UV → **Fit circle on selection**; optional Fix Φ).
  Circles stay on the supporting Groups plane. Details: [Geometry reduction guide](docs/guide/reduction.md).
- The compute core (`cloudet/`) depends only on NumPy, is fully decoupled from the GUI, and is covered by unit tests.
- RANSAC is used only to select points; the final plane is always an orthogonal least-squares fit (`robust_fit_plane`: fit → strict reselection → iterate to convergence). Cylinder / circle fits follow the same diameter-based (`diameter_mm`) API.
- Statistics are reported for both inliers (truncated) and all points, together with a truncation-robust `mad_sigma`.
- Randomness is seeded for reproducibility.
- Units are mm; planes use Hesse normal form `n·x + d = 0` (`|n|=1`, with a defined sign convention).

## Usage

```bash
pip install -e ".[dev]"       # full app (includes Qt UI)
pip install -e ".[dev,open3d]"  # optional: Open3D display decimation and RANSAC backend
pip install -e ".[dev,gpu]"   # optional: CuPy GPU for Fit / residual QC / display voxel
pytest -n 4

# Launch the app (pick / Fit / residual QC / save are all in the GUI)
cloudet --cloud /path/to/scan.ply
cloudet ~/surveys/proj1 --cloud /path/to/scan.ply

# Constructive geometry reduction (saved fits + recipe → analysis parameters)
cloudet reduce ~/surveys/proj1 --recipe recipe.json -o geometry.json

# Convert text point clouds (x,y,z per line) to double-precision PLY
cloudet convert scan_1.txt scan_2.txt -o ply/
```

The `[gpu]` extra installs `cupy-cuda12x[ctk]` (CUDA headers for kernel compile). If CuPy is installed without headers, cloudet falls back to NumPy automatically in `auto` mode.

Run the original window scenarios with `pytest -n 4 -m old_window`, or the entire suite with `pytest -n 4 -m ''`.

### GPU (optional, NVIDIA + CUDA 12.x)

3D **rendering** already uses the GPU via VTK/OpenGL. Optional **CuPy** accelerates Fit, residual u–v maps, and display voxel downsampling on large clouds.

```bat
pip install -e ".[dev,gpu]"
pip install "cupy-cuda12x[ctk]"   # if GPU probe fails: missing CUDA headers (often on WSL)
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name'])"
cloudet --cloud C:\path\to\scan.ply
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
    group_000_s3_cyl0_indices.npy # cylinder inliers (optional)
    group_000_s3_cir0_indices.npy # circle inliers (optional)
    ...
  vtk.log          # when using the GUI
```

Qt UI: set the output folder under PROJECT / Load the cloud under SOURCE /
`P` pick / overlap only `>` farther and `<` nearer /
`M` append toggle / `F` fit active / `V` show only active / `Ctrl+S` save groups /
rename in the tree, toggle visibility, and see per-plane / cylinder / circle quality in the tree.
Fit kind **plane** (default) or **cylinder** (3-point seed on the circumference; Esc clears).
After Fit, the right dock shows Residuals: plane **u–v** map or cylinder **s–z** map, plus a signed-residual histogram (µm or mm-scale for ducts).
Cmd/Ctrl+drag for rectangle selection (handles for adjustment). Zoom / pan supported.
On a plane map: **Fit circle on selection** (optional Fix Φ) appends `cir0`, `cir1`, ….
Refit selection fits an extra plane on those points and adds it as p1, p2, … on the same group (original plane kept).
Reduction → **Import from Groups** brings in planes, cylinder axes (→ lines), and circle centers (→ points).
Clear refit removes only the extra plane fit. Selecting a plane / cylinder / circle switches the display.
The Groups tab mirrors depth controls with navigator buttons.
More detail: [GUI guide](docs/guide/gui.md), [reduction guide](docs/guide/reduction.md).
VTK’s own errors and warnings go to `<project_dir>/vtk.log` instead of the terminal
(`CLOUDET_VTK_LOG=0` restores PyVista’s default; any other value is used as the log path).

## Geometry reduction

After Fit + save, faces live in `groups/group_*.json`
(`fit.planes[].normal` + `d`, and optionally `fit.cylinders[]` /
`fit.circles[]` with `diameter_mm`). Analysis parameters (virtual axes, beam-on-target
points, drawing offsets) are derived with a declarative recipe — no point cloud
required at this stage. Full recipe / cylinder–circle bind notes:
[docs/guide/reduction.md](docs/guide/reduction.md).
Sample recipes (tracker planes, marker circles, duct ∩ wall):
[examples/recipes/](examples/recipes/).

```bash
cloudet reduce <project> --recipe recipe.json -o geometry.json
cloudet migrate <project> [--dry-run]
```

Offset sign convention: positive `distance_mm` moves the plane along its
Hesse unit normal (same sign convention as Fit). Use a negative distance
for the opposite side (e.g. “inward” relative to an outward-facing normal).

Example recipe (tracker walls → beam axis ∩ target):

```json
{
  "version": 2,
  "units": "mm",
  "faces": {
    "tracker_left":  { "from": "group", "name": "G0" },
    "tracker_front": { "from": "group", "name": "G1" },
    "target":        { "from": "group", "name": "G2" }
  },
  "construct": [
    { "id": "left_in",  "op": "offset", "plane": "tracker_left",  "distance_mm": 12.0 },
    { "id": "front_in", "op": "offset", "plane": "tracker_front", "distance_mm": 12.0 },
    { "id": "beam_axis", "op": "intersect_planes", "plane_a": "left_in", "plane_b": "front_in" },
    { "id": "beam_on_target", "op": "intersect_line_plane", "line": "beam_axis", "plane": "target" }
  ],
  "export": ["beam_axis", "beam_on_target"],
  "frame": { "axis": "beam_axis", "origin": "beam_on_target", "flip_z": false }
}
```

Legacy v1 recipes (`of`, `a`/`b`, …) and plane `abcd` still load; saves and
`cloudet migrate` write the current keys only.

Supported construct ops: `offset`, `intersect_planes`, `intersect_three_planes`,
`intersect_line_plane`, `intersect_normal_plane` (source-plane normal ∩ dest plane), `line_from_point_normal`
(axis through a point along a plane normal), `line_from_two_points`,
`midpoint_line_planes` (midpoint of the segment cut by two planes),
`plane_from_plane_point`, `plane_from_line_point`, `plane_from_two_lines`,
`rotate_plane_about_line`, `rotate_point_about_line`, `rotate_line_about_line`
(rigid rotation about any axis; angle in degrees, right-hand rule).

#### `geometry.json` (export output)

`geometry.json` is the **executed** recipe plus computed entity records (not the
point cloud). Top-level `planes` / `lines` / `points` are always in **survey**
coordinates. Each record includes provenance (`scanned` | `offset` | `intersection`
| `constructed`) and parameters (`normal`/`d`, `point`/`direction`, `xyz`, …;
entity parent refs use `parents`).

| Key | Contents |
|-----|----------|
| `recipe` | `{ "sha256", "echo" }` — full recipe copy for reproducibility |
| `export` | ids marked for analysis (metadata; all entities are still listed) |
| `frame` | optional Align Z pose (`axis`, `origin`, `flip_z`, optional `yaw_*`) |
| `aligned` | optional `{ planes, lines, points }` in the aligned frame |
| `measures` | optional pinned measurements with recomputed `value` / `unit` |

**Aligned export:** `cloudet reduce` adds `aligned` + `frame` when the recipe
has `frame`. In the GUI, check **Also write aligned-frame coordinates** and
set FRAME **axis** and **origin** (Align Z is not required for export).
The GUI also writes a sibling `geometry_recipe.json` for replay.

#### `geometry_summary.json` (slim companion)

Export also writes a sibling **`geometry_summary.json`** next to `geometry.json`
(CLI and GUI). It keeps only entity **names** and coordinates — no recipe echo,
provenance, or parents — preferring the **aligned** frame when present,
otherwise survey. Only ids listed in recipe `export` are included (when that
list is non-empty). Example:

```json
{
  "units": "mm",
  "frame": "aligned",
  "planes": {},
  "lines": {
    "beam_axis": { "point": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, 1.0] }
  },
  "points": {
    "beam_on_target": { "xyz": [0.0, 0.0, 0.0] }
  }
}
```

#### Aligned triad operands (`aligned.origin` / axes / planes)

When `recipe.frame` sets `axis` and `origin`, construct steps may reference
virtual ids that follow the view triad (not stored in `_store`, not exported as
their own `geometry.json` rows):

| id | kind | geometry |
|----|------|----------|
| `aligned.origin` | point | FRAME origin |
| `aligned.x` / `aligned.y` / `aligned.z` | line | through the origin along +X / +Y / +Z |
| `aligned.yz` / `aligned.zx` / `aligned.xy` | plane | through the origin, normals +X / +Y / +Z |

They appear in GUI combos of the matching kind once FRAME axis and origin are
chosen. They must **not** be used as FRAME axis / origin / yaw. Example:

```json
{
  "frame": { "axis": "beam_axis", "origin": "beam_on_target", "flip_z": false },
  "construct": [
    {
      "id": "tilted",
      "op": "rotate_plane_about_line",
      "plane": "target",
      "line": "aligned.x",
      "angle_deg": 90.0
    },
    {
      "id": "above_xy",
      "op": "offset",
      "plane": "aligned.xy",
      "distance_mm": 10.0
    }
  ]
}
```

Output `geometry.json` lists planes / lines / points with provenance.

Optional top-level `frame` is Align Z metadata only (`axis` line id, `origin`
point id, `flip_z`, and optionally `yaw_line` or `yaw_plane` with `yaw_to`
(`x`, `-x`, `y`, or `-y`). The line direction or plane normal is projected
into the XY plane after the axis maps to +Z. It is not a construct step and
does not change survey coordinates. `cloudet reduce` still writes survey numbers at the top level;
when `frame` is present it also writes an `aligned` copy plus the pose.
The GUI restores those picks when the project (and groups) open / on Load recipe; it does **not**
apply Align Z until you press the button.

### Interactive reduction (GUI)

In the app, the right-hand docks are tabbed (**Residuals** / **Reduction** / **Measure**).

Open **Reduction** to construct geometry:

1. Choose an **operation** — only that step’s inputs appear (plane / axis pickers, offset slider, …).
   **Import from Groups** brings in planes, cylinder axes, and circle centers
2. For **Offset**: pick a plane, drag the distance slider for a green live preview, then Apply
3. For intersections: pick the required planes/axes, then Apply.
   **Normal ∩ plane → point** shoots the source overlay's normal at another plane.
4. Toggle visibility in Entities; **Save recipe…** / **Export geometry…** for analysis
5. **FRAME** (display only): pick Axis (line) and Origin (point), then **Align Z**.
   The view uses the smallest rotation that maps the axis to `(0, 0, 1)` with
   the origin at `(0, 0, 0)`. Optional **XY**: map a **line** or **plane
   normal** (horizontal component only) onto ±X or ±Y. Omit XY for the smallest
   rotation only. **Survey** returns the view to survey coordinates. Groups, recipe constructs, and Fit stay in survey;
   picking still uses the original cloud. Once axis and origin are set, the
   **aligned origin**, **X/Y/Z axes**, and **YZ/ZX/XY planes** appear in the
   matching operand combos and as italic rows at the bottom of Entities
   (visibility only; rename/delete stay off). In 3D the axes are RGB arrows
   from the FRAME origin (+X red, +Y green, +Z blue); the origin is a sphere;
   the planes are RGB-tinted patches (YZ red, ZX green, XY blue).
6. With **Also write aligned-frame coordinates** checked and FRAME **axis** and
   **origin** set, **Export geometry…** adds an `aligned` copy plus `frame` under
   survey numbers (Align Z is not required for export). `cloudet reduce` uses the
   same rule when the recipe has `frame`. Load recipe restores FRAME combos from
   `recipe.frame`; press Align Z when you want the 3D view aligned.

Open **Measure** to read distances and angles from those entities:

- Kinds: Distance (point - point / point - plane / point - line) and
  Angle (plane - plane / line - line / line - plane).
- Distances are unsigned (mm).
- Line–plane angle is 0° if the line is parallel to the plane.
- **Add measurement** pins the row into `recipe.measures` and `geometry.json`
  (values are recomputed). Distance measures draw a teal segment in the 3D view.

## Roadmap

1. [done] Core
2. [done] GUI picker (Fit / residual QC / save)
3. [done] Constructive geometry reduction (recipe → geometry.json; CLI + GUI)
4. [done] Cylinder and circle fit (Groups + Reduction import; Fix Φ / `diameter_mm`)
5. [todo] Richer recipe editor; detector rigid-body pose helpers
