# GUI Workflow

## Launching

```bash
cloudet --cloud /path/to/scan.ply
cloudet ~/surveys/proj1 --cloud /path/to/scan.ply
```

## Project layout

```text
<project>/
  manifest.json
  settings.json
  groups/
    group_000.ply / .json / _indices.npy
    group_000_p0_indices.npy   # inliers used to fit p0 (optional)
    group_000_cyl0_indices.npy # cylinder inliers (optional)
    group_000_cir0_indices.npy # circle inliers (optional)
    ...
  vtk.log          # VTK warnings (when using the GUI)
```

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `P` | Pick (start region extraction) |
| `>` / `<` | Overlap only: farther / nearer |
| `M` | Append toggle |
| `F` | Fit active group |
| `V` | Show only active group |
| `Ctrl+S` | Save groups |
| `Cmd/Ctrl+drag` | Rectangle selection |

## Workflow

1. Set the output folder under **PROJECT**
2. Load the point cloud under **SOURCE**
3. **Pick** faces on the 3D view — each click seeds a connected planar region
4. **Fit** to compute the plane equation
5. Inspect the residual u–v map and histogram in the **Residuals** tab
6. **Save** groups to the project folder
7. Proceed to **Reduction** to derive geometry (see [Geometry Reduction](reduction.md))

## Multi-scan projects

A project folder that contains `scans.json` (see [Registration inputs](registration.md))
opens as a multi-scan project:

```text
<project>/
  scans.json                 the scans and their point clouds
  registration/markers.json  marker observations (stickers are exported here)
  settings.json              settings shared by all scans
  scans/<scan_id>/           one ordinary project per scan (manifest.json, groups/, cache/)
```

- **PROJECT → Scan** switches scans. If the open scan's groups differ from
  the saved ones you are asked to save, discard, or cancel. The chosen scan's
  cloud (path from `scans.json`) and saved groups are loaded; only one cloud is
  in memory. The first visit of a scan builds its display / pick caches
  (a few seconds for 16 M points); later visits reuse them.
- **SOURCE** Open / Load are disabled: the cloud comes from `scans.json`.
- **Import…** copies an existing single-scan project (groups, manifest, cache)
  into `scans/<scan_id>/`. The project must have been made on the same cloud
  (same point count) and the scan must not have groups yet.
- The **Markers** dock lists the circles of all scans (from the saved group
  files; the open scan from memory): name, position, height, centre σ,
  warnings, and the sticker name it would be exported as with the number of
  scans that see it. **Export to markers.json…** writes the circular features
  of diameter Φ (without warnings unless *include warned*) as class `sticker`
  observations with the given σ, after showing the stickers and warnings
  (same name used twice in a scan, same name more than 3 mm apart, …). Cones
  are kept; stickers of every scan are replaced; the previous file is kept as
  `markers.json.bak`. Automatic names (S001, …) are per scan and are matched
  across scans by position (3 mm); names you type are matched by name.

A folder without `scans.json` opens as a single-scan project, as before.

## Residual QC

After Fit, the right dock shows:

- **u–v residual map** (pyqtgraph) with signed residuals in µm
- **Histogram** of signed residuals

Use `Cmd/Ctrl+drag` for rectangle selection to refit a subset.
Refit adds extra planes (p1, p2, …) on the same group.
Import them into Reduction as `G6_p1`. Cylinder axes and circle centers
import the same way (`G6_cyl0`, `G6_cir0`).

## VTK logging

VTK errors go to `<project_dir>/vtk.log` instead of the terminal.

- `CLOUDET_VTK_LOG=0` restores PyVista's default
- Any other value is used as the log path
