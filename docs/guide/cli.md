# CLI Reference

Exported JSON has a `cloudet.export.*` format, a version, units, a creation time and inputs, with the previous payload under `body`.

## Commands

### Launch GUI

```bash
cloudet [project_dir] --cloud /path/to/scan.ply
```

| Argument | Description |
|----------|-------------|
| `project_dir` | Optional project directory (default: current directory) |
| `--cloud PATH` | Path to PLY point cloud file |

### Register the scans of a multi-scan project

```bash
cloudet register <project_dir> [--force] [--adjust-only]
```

Runs ICP between every overlapping pair of enabled scans, then the joint
adjustment with the markers in `registration/markers.json`. ICP results are
cached in `registration/edges/` and reused while the clouds and the ICP
settings are unchanged; the thinned clouds are cached in `scans/<id>/cache/`.
Writes `registration/transforms.json` (per-scan 4×4 transforms, edges used,
residuals, per-scan uncertainty) and `registration/covariance.npz`. A sticker's
residual is also split along its normal and in its face (`residual_normal_mm`,
`residual_tangent_mm`, with the σ it was weighted with); `normalized` is the
residual over those σ. An adjustment kept for comparison sits next to it as
`transforms_<name>.json` / `covariance_<name>.npz`
(`run.save_registration(root, result, name=...)`); only `transforms.json`
places the scans.

Settings come from `registration` in `settings.json` (defaults below). The
first five change the ICP result; the rest only the adjustment.

| Key | Default | Meaning |
|-----|---------|---------|
| `voxel_mm` | 2.0 | Thinning of each scan before ICP |
| `overlap_mm` | 3.0 | ICP correspondence radius (also the overlap test) |
| `min_overlap_points` | 3000 | Pairs with fewer overlapping points are not tried |
| `block_mm` | 100 | Block size of the correlated-residual edge information |
| `max_iterations` | 60 | ICP iterations |
| `icp_shared_sigma_mm` | 0.05 | Error shared by a whole overlap (0 = none) |
| `min_blocks`, `min_inliers` | 10, 3000 | Edges with fewer are not used |
| `variance_components` | true | Re-weight markers / edges by variance component estimation |
| `sticker_sigma_normal_mm`, `sticker_sigma_tangent_mm` | 0.10, 0.21 | A-priori sticker noise along the face normal and in the face (the one source of it; `markers.json` does not keep it for stickers); VCE starts from them |
| `hold_sticker_normal`, `hold_sticker_tangent` | false, false | VCE leaves that part of the sticker noise as given (both: also stickers without a normal). An older `hold_sticker_sigma` is read as both |
| `use_photogrammetry` | true | Adjust with the matched photogrammetry points (`registration/photogrammetry.json` + `photogrammetry_matches.json`) |
| `photogrammetry_sigma_mm` | 0.2 | Photogrammetry noise per coordinate for points without a sigma of their own |
| `photogrammetry_fixed_scale` | false | Hold the photogrammetry scale at 1 (otherwise estimated) |
| `hold_photogrammetry` | false | VCE leaves the photogrammetry noise as given |
| `photogrammetry_match_mm` | 2.0 | Matching: a point and a sticker farther apart are not paired |
| `photogrammetry_units` | mm | Units of an imported CSV's coordinates (mm, cm, m, um, in) |

| Argument | Description |
|----------|-------------|
| `project_dir` | Multi-scan project directory (`scans.json`) |
| `--force` | Recompute every ICP edge |
| `--adjust-only` | Adjust with the cached edges only |
| `--report FILE` | Write a report of the saved registration to `FILE` (text, every list in full) and `FILE` with `.json`: circles not exported (why, how far a rim fit moved, whether fitting by hand fixes it), variance factors and sticker σ, scan pose 1σ, edges' χ²/dof, residuals of stickers seen by 2+ scans, leave one sticker out, sticker-only pair poses against cones + edges. Alone it computes nothing: it says so (and the date of the saved `transforms.json`) and warns when the saved ICP edges no longer match the clouds or the ICP settings, with the command that computes them again; with `--adjust-only` / `--force`, after the run (`--adjust-only` warns about stale edges too) |
| `--[no-]hold-sticker-normal`, `--[no-]hold-sticker-tangent` | Hold (or estimate) that part of the sticker noise for this run |
| `--sticker-sigma-normal MM`, `--sticker-sigma-tangent MM` | A-priori sticker noise for this run |
| `--exclude-edge SCAN-SCAN` | Leave this ICP overlap out of this run only (repeatable; with `--adjust-only` or `--force`). The overlaps recorded as left out are left out anyway |

The sticker options override `settings.json` for one run only; the values used
are recorded under `params` in `transforms.json`.

### Overlaps left out by a decision

```bash
cloudet edge-exclusions <project_dir> list
cloudet edge-exclusions <project_dir> add scan_13-scan_12 --reason "flat targets only: no surface fixes the pose" [--date 2026-11-28]
cloudet edge-exclusions <project_dir> remove scan_13-scan_12
```

An overlap ICP computed well can still be one the adjustment should not use.
The decision is kept in `registration/excluded_edges.json` with its reason
(required) and date. Adjust, Check and `cloudet register` leave those pairs
out (the edge's note says `excluded <date>: <reason>`); the ICP cache
`registration/edges/` is not touched, so computing the ICP again keeps them
out. Changes apply at the next Adjust. Each adjustment saves the pairs it left
out (recorded and `--exclude-edge` ones) as `excluded_edges` in
`transforms.json`, and Check re-adjusts with those. `list` also says when the
adjustment in use still uses a recorded pair, or left out one not recorded.
Every re-adjustment of the project (Check, the report's leave-one-out, the
faces' re-adjustments, `photogrammetry compare-centres`) takes the pairs the
adjustment in use left out (the record when there is none yet). A pair taken
back (*Use again*, `remove`) is kept under `removed` with the day; keys added
by hand to the file are kept. `add` warns when no ICP edge of the pair is
computed. In the GUI: Registration dock › ICP edges, *Leave out…* (asks why)
and *Use again*; a pair left out reads `excluded` in Used, with the reason in
Note; `*` marks a pair the adjustment in use used, or left out, otherwise than
the next Adjust will (Note says how; press Adjust).

### Photogrammetry

```bash
cloudet photogrammetry <project_dir> import points.csv [--units m]
cloudet photogrammetry <project_dir> match [--pair S012=P7 S040=P19 S101=P3]
cloudet photogrammetry <project_dir> compare-centres [--json FILE]
```

`import` reads a CSV / TSV (`name, x, y, z`, optionally `sigma_mm` or
`sx, sy, sz`, `use`, `note`; coordinates in `--units`, default the setting
`photogrammetry_units`) into `registration/photogrammetry.json`. `match`
pairs the points with the stickers of the last registration (Adjust first)
from their layout alone, or from 3 or more pairs given by hand, and writes
`registration/photogrammetry_matches.json`; it prints the pairs' RMS and
maximum, the scale and the warnings. `cloudet register` then adjusts with
the matched points (see [Registration → Photogrammetry](registration.md#photogrammetry)).

`compare-centres` (read only) compares each matched sticker's two centres,
the rim fit's (`xyz`) and Detect's independent one (`xyz_detect`), with the
photogrammetry points: RMS along the normal and in the face, per scan (a
rigid fit to each scan's stickers, each point left out of its own fit with
4+) and in the common frame of a cones + edges registration (adjusted there
without stickers or photogrammetry, so it favours neither centre), with each
scan's mean residual against its pose 1σ. `--json` writes every residual
(see [Registration → Which centre](registration.md#which-centre-photogrammetry-decides)).

### Evaluate pairs of faces

```bash
cloudet evaluate-faces <project_dir> [--phase measure|register] [--limit-um 100] [--json faces.json]
```

Every pair of fitted faces (the planes of the Measure groups, or of the
Register groups with `--phase register`): the signed distance of a point of
face A to face B along B's normal and its 1σ from the saved registration,
evaluated at A's centre and four corners (the largest is reported). The 1σ
is split into the **scan connection** (the pose covariance with its cross
blocks; zero for two faces of one scan), the **plane fit** (per face
`long_sigma_mm`², a surface error that does not shrink with the number of
points, plus σ_point²/N) and, when the registration uses photogrammetry,
the **photogrammetry**'s share (what a perfect photogrammetry would remove
from the scan connection). The worst pairs are printed with the term that
dominates; `--json` writes every face and pair. Read only.

```bash
cloudet evaluate-faces <project_dir> --estimate-delta [--max-angle-deg 1] [--max-gap-mm 2] [--grid 3] [--json delta.json]
```

`--estimate-delta` measures the surface error from the faces instead of
taking `long_sigma_mm`:

* **faces seen by 2+ scans**: two faces of different scans are the same face
  when their normals are within `--max-angle-deg`, they are within
  `--max-gap-mm` along the normal and each one's centre lies in the other's
  extent. A pair's gap g has E[g²] = v0 + (1 + cos²)·σ_surface², v0 the pose and
  point-noise variance; σ_surface² is the weighted moment estimate of what is left,
  with its 1σ (optimistic: pairs sharing a scan share its pose error). The
  faces where two scans overlap are what their ICP edge aligned, so g and v0
  come from the adjustment redone without the edge between the pair's two
  scans (a pair whose scans that leaves unlinked is left out, said). When v0
  is much larger than surface error, surface error is poorly determined there and the output says
  so. Normals have either sign: keep `--max-gap-mm` below the thickness of a
  plate seen from both sides.
* **faces seen by one scan**: the face cut into `--grid` × `--grid` regions
  of its extent; each region's mean offset from the face's own fitted plane
  along the normal. Their scatter (K − 3 degrees of freedom) less the point
  noise σ²/N of each region is σ_surface² at the region scale, pooled over the faces;
  every face's regions are also pooled as a cross-check of the first way.
  A face whose inlier indices are missing is not used here (its group's
  points could hold other faces).

Read only; set `long_sigma_mm` from it when it is well determined.

### Batch reduction

```bash
cloudet reduce <project_dir> --recipe recipe.json [-o geometry.json]
cloudet reduce <multi-scan project> --recipe recipe.json [--phase measure|register] [-o geometry.json]
cloudet reduce <multi-scan project> --suggest-faces [--phase ...]
cloudet reduce <multi-scan project> --check geometry.json
```

| Argument | Description |
|----------|-------------|
| `project_dir` | Project directory containing saved groups |
| `--recipe PATH` | Recipe JSON file |
| `-o PATH` | Output geometry.json path (default: `geometry.json` in project dir) |

Also writes a sibling `geometry_summary.json` (slim names + coordinates;
aligned frame when available).

### Migrate on-disk JSON

```bash
cloudet migrate <project_dir> [--recipe FILE] [--geometry FILE] [--dry-run]
```

Rewrites legacy schema keys to the current form:

- group `fit.planes[]`: `abcd` → `normal` + `d`
- recipe construct/measures: v1 operand keys → v2 (`plane`, `plane_a`, …)
- geometry entity records: `abcd` / provenance `of` → `normal`/`d` / `parents`

Always scans `<project>/groups/group_*.json`. Without `--recipe` / `--geometry`,
also migrates `geometry_recipe.json` / `recipe.json` / `geometry.json` under the
project when present. A multi-scan project (`scans.json`) also migrates every
scan folder (`scans/<id>/`, `measure/<id>/`) and a `registration/markers.json`
of version 1 or 2 (its stickers have no silver-dot point: they are kept as not
used until the next sticker export; reading such a file says to migrate it).
`--dry-run` lists files that would change without writing.

| Argument | Description |
|----------|-------------|
| `project_dir` | Project directory |
| `--recipe PATH` | Optional recipe JSON path |
| `--geometry PATH` | Optional geometry.json path |
| `--dry-run` | Report only |

### Convert text point clouds to PLY

```bash
cloudet convert <input> [<input> ...] [-o OUT] [--delimiter D] [--chunk-rows N] [--force]
```

Converts text point clouds (`x,y,z` per line, e.g. FARO / PolyWorks exports) to
double-precision `binary_little_endian` PLY — the same layout as Open3D-written
files, so coordinates are preserved exactly (float32 would only resolve ~0.1 mm
at ~2 m from the origin). Input is streamed in chunks, so file size is not
limited by memory. Output is written to `<name>.ply.part` and renamed on
success; an interrupted run never leaves a file that looks valid. The tool also
checks free disk space first (double-precision PLY is 24 bytes per point).

Blank lines and `#` comments are skipped, CRLF/LF both work, and columns beyond
the first three are ignored. Non-numeric or non-finite coordinates are an error.
Existing outputs are skipped unless `--force` is given; a failure on one file
does not stop the others (exit status 1 if any failed).

| Argument | Description |
|----------|-------------|
| `INPUT` | One or more text point cloud files |
| `-o PATH` | Output `.ply` file (single input) or output directory (created if missing). Default: next to each input, with a `.ply` suffix |
| `--delimiter` | `auto` (default; sniffed from the first data line), `comma`, `semicolon`, `tab`, `space` |
| `--chunk-rows N` | Rows parsed per chunk (default 4000000) |
| `--force` | Overwrite existing outputs |

```bash
cloudet convert scan_1.txt scan_2.txt -o ply/
```

### Prepare scan caches

```bash
cloudet cache <project> [--scan ID ...] [--force]
```

Writes the display points and the pick index of every enabled scan of a
multi-scan project into `scans/<id>/cache/`, where the app looks for them.
The first switch to a scan then only loads them instead of decimating the
cloud and building the index (seconds per scan for tens of millions of
points). Caches that are up to date (same PLY path, size, modification time,
point count and display / pick settings) are kept unless `--force`; changing
`view.display_*` or `detection.local_radius_mm` in `settings.json` needs a
new run.

```bash
cloudet cache ~/survey/project            # all scans
cloudet cache ~/survey/project --scan scan_3
```

### Version

```bash
cloudet version
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CLOUDET_COMPUTE_BACKEND` | `auto` | Force compute backend: `auto`, `numpy`, or `cupy` |
| `CLOUDET_VTK_LOG` | `<project>/vtk.log` | VTK log path; set to `0` to use PyVista default |


### Reduce across scans

A recipe face may name the scan it is fitted in (`"scan": "scan_1a", "name": "G0", "plane_index": 0`) or
several observations of one physical face (`"scans": [{"scan": …, "name": …}, …]`, merged by GLS with the
registration's pose covariance). Such a recipe is **version 3** (older cloudet refuses it; single-scan
recipes stay version 2). `cloudet reduce` runs it on the multi-scan project's root: faces are read from
the Measure groups (`--phase register` for Register's), moved into the registered frame, and every plane,
line, point and measure gets a 1σ split into scan connection, plane fit and the photogrammetry share
(`sigma` in geometry.json, which keeps its other keys; survey and, with a frame, aligned coordinates).

- Plane fit: each face's offset error σ_surface² + σ²/N along its normal and its tilt error, from the face cut into
  regions of `block_mm` (their measured scatter with 6+ regions, else surface error per region); at most
  `--max-tilt-regions` (default 9, as 3 × 3) regions count as independent, so a large face's tilt error
  does not shrink with its size.
- Photogrammetry share: from `registration/covariance_perfect_photogrammetry.npz`, written by an
  adjustment that uses photogrammetry (the posterior conditioned on the photogrammetry's sticker layout);
  not given when it is missing or of another adjustment. `cloudet evaluate-faces` reads the same file for its photogrammetry
  column.
- Refused: a merge whose observations disagree (normals > 2° or offsets beyond their χ²), a face whose sign
  convention flips between frames, a scan neither fixed nor in covariance.npz, registration files of
  different adjustments.
- Warned (`uncertainty.warnings`): faces in an accepted ICP overlap (their surface error is in the edge too;
  the 1σ may be optimistic).
- `--suggest-faces` lists faces of two scans that look like one face; `--check` says whether a geometry.json
  is still up to date (registration, groups used). In the GUI: the Reduction dock's ACROSS SCANS card.
