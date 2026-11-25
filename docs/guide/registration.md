# Registration inputs

When a survey is made of several scans (for example one per arm position),
cloudet needs to know which point cloud files belong to the project and which
markers (cones / targets) each scan measured. Two small JSON files describe
that. **The app writes them for you** (open several point clouds; import the
marker table); this page documents the format for the CLI, for review in git,
and for the occasional hand edit.

```text
<project>/
  scans.json                  # the point clouds (input)
  registration/
    markers.json              # marker observations (input)
    transforms.json           # per-scan transforms (output)
    transforms_<name>.json    # an adjustment kept for comparison (optional)
    photogrammetry.json       # photogrammetry points of the stickers (optional input)
    photogrammetry_matches.json  # which point is which sticker, the similarity (from Match)
```

Coordinates are millimetres everywhere. Every scan keeps the coordinates of the
file it was exported in; registration never edits the point clouds, it only
produces transforms that map each scan into one common frame.

## `scans.json`

```json
{
  "version": 2,
  "units": "mm",
  "scans": [
    {"id": "scan_1", "cloud": "ply/scan_1.ply", "label": "Position 1", "fixed": true},
    {"id": "scan_2", "cloud": "ply/scan_2.ply"},
    {"id": "scan_16", "cloud": "ply/scan_16.ply", "enabled": false}
  ]
}
```

| Field | Meaning |
|-------|---------|
| `id` | Short stable name, unique in the project; letters, digits, `_`, `.`, `-`. Other files refer to scans by it, so the file name can change without breaking them. |
| `cloud` | Point cloud path, relative to the project folder, written with `/` (a `\` typed on Windows is read as a separator too). Keep the clouds next to the project (`../ply/...`) and move them together: the project then opens on any machine. An absolute path (`/...`, `C:/...`, `\\server\...`) is accepted and never joined to the project. |
| `label` | Free text, e.g. the position name in the survey software. |
| `fixed` | This scan defines the reference frame and is never moved. Several scans may be `fixed`; they are treated as already sharing one frame. At least one enabled scan must be `fixed`. |
| `enabled` | `false` leaves the scan out of registration and display (default `true`). |
| `n_points` | Optional point count. |

Defaults are not written, so the file stays short. When scans are added from
file names, ids are taken from a trailing number if every name has a distinct
one (`..._scan_12.ply` becomes `scan_12`), otherwise from the file stem; the
first scan is marked `fixed`.

### A project on a shared disk (exFAT, network share)

The files the operating systems leave in folders are never read, copied or
counted: macOS's `._<name>` (AppleDouble, written beside every file on exFAT)
and `.DS_Store`, Windows's `Thumbs.db` / `desktop.ini`. So `._scan_5.ply` is
not offered as a scan when scans are added from a folder, and saving groups
does not carry the old folder's `._*` files over.

The caches (`scans/<id>/cache/`, `registration/edges/`) know a cloud by its
content (its size and a hash of the whole file), not by where it is: a
project moved or copied with its clouds, to another disk or machine, keeps
its display points, pick indexes and ICP edges, and a change of any point
makes them stale. Hashing a cloud reads it once (about 1 s per 0.4 GB on an
SSD); the hash is remembered in `scans/<id>/cache/cloud_identity.json` with
the file's path, size and modification time, and read again only when one of
them changes (after a move: once). A hash taken within 2 s of the file's modification time is
not trusted and taken again later (a cloud rewritten with the same size within the file system's time
resolution keeps its modification time; exFAT's is 2 s). Caches written by earlier versions (by
absolute path and modification time) still count while their clouds have not
moved; moved, they cannot be checked and are computed again. The saved ICP
edges are stale also when a run was cancelled before every pair was
computed: `cloudet register --report` and `--adjust-only` say so.

## `registration/markers.json`

```json
{
  "version": 3,
  "units": "mm",
  "sigma_mm": 0.03,
  "observations": [
    {"scan": "scan_1", "marker": "T4", "xyz": [-1107.102, 102.288, 76.871]},
    {"scan": "scan_2", "marker": "T4", "xyz": [-1107.086, 102.274, 76.874]},
    {"scan": "scan_2", "marker": "T13", "xyz": [-1797.047, 130.511, -202.805],
     "use": false, "note": "cone not seated"},
    {"scan": "scan_2", "marker": "S001", "xyz": [-1650.2, 98.4, 12.41], "class": "sticker",
     "sigma_mm": 0.1, "note": "G0/cir0", "face_xyz": [-1650.2, 98.4, 12.2],
     "normal": [0.0, 0.0, 1.0], "offset_mm": 0.21, "offset_n": 812, "offset_sigma_mm": 0.002,
     "fit_sigma_mm": 0.004}
  ]
}
```

One observation is "scan `scan` measured marker `marker` at `xyz`".
**`xyz` is in the same frame as that scan's point cloud file**, so a
correction applied to a scan moves its cloud and its marker observations
together. The position of a marker itself is not stored: it is estimated.
Markers measured by several scans are what tie those scans together.

| Field | Meaning |
|-------|---------|
| `scan`, `marker`, `xyz` | Required. |
| `use` | `false` keeps the row but leaves it out (default `true`). |
| `sigma_mm` | Measurement noise per coordinate for this row; the top-level `sigma_mm` is the default. Omitted everywhere: estimated from the data. |
| `note` | Free text. |
| `class` | Marker kind: `cone` (default) or `sticker` (photogrammetry target fitted in the points). Each class has its own noise level in the adjustment. |
| `face_xyz`, `normal`, `offset_mm` | Stickers: the silver dot's centre on the local face, that face's unit normal and the dot's height above it (h_dot). `xyz = face_xyz + offset_mm * normal`: a sticker where it does not hold is refused on writing and read as `use: false` with a note. |
| `offset_n`, `offset_sigma_mm` | Stickers: the number of dot points h_dot is the median of, and its bootstrap scatter. |
| `fit_sigma_mm` | Stickers: statistical scatter of the circle centre (for spotting bad fits; not a weight). |
| `sigma_n_mm`, `sigma_t_mm` | Rows of other classes with a `normal`: noise along it and across it. Stickers do not keep them: their noise is `sticker_sigma_normal_mm` / `sticker_sigma_tangent_mm` of the settings, applied at Adjust (0.10 / 0.21 mm, estimated from 27 stickers seen by several scans with cones and edges); values an older export wrote are dropped on reading. The adjustment weights the observation with the covariance σn² n nᵀ + σt² (I − n nᵀ) instead of `sigma_mm`, with a variance class each (`markers:sticker:normal`, `markers:sticker:tangent`), estimated by default; *Hold sticker σn* / *σt* keep either as given. |

### Where a sticker is (version 3)

A sticker's `xyz` is the point photogrammetry measures: the **centre of the
silver dot in the middle of the sticker, on its top surface** (photogrammetry
does not correct for the target's thickness):

```text
xyz = face_xyz + h_dot * normal
```

* **Local face**: a plane fitted (from the median height, outliers beyond
  3 MAD dropped) to the
  points of the ring 1.3–2.1 R around the sticker, not the group's plane:
  the group's plane can be tilted against the face at the sticker, which
  moved centres along the normal by up to 0.26 mm on the survey scans.
  `normal` is its normal.
* **`face_xyz`**: the centre fitted from the rim, carried along the circle's
  normal onto the local face. The silver dot and the rim are taken as
  concentric; the residuals against photogrammetry coordinates check that.
* **h_dot** (`offset_mm`): the median height above the local face of the
  points within 3 mm of `face_xyz` (the silver dot), measured for each
  observation: stickers can lift, curl or sit on a bent face, and
  photogrammetry sees the actual dot. The silver dot reflects strongly, so
  its points are dense and its height is accurate; scan-line banding moves
  in-plane centres, hardly the median height.

**One method for every centre: the rim fit.** The in-face centre is always
the rim fit's: a circle of the known diameter, on the locked face plane,
fitted to the points within 1.5 mm of its radius and re-centred until it
stops moving (the *finish*, `cloudet.core.circle.rim_fit_finish`). Each
round refines the current circle, with no random sampling, so the finish
settles on one centre and finishing it again moves nothing (a RANSAC each
round cycled between centres up to 1 mm apart on 22 of 215 survey circles);
one that has not settled after 20 rounds is a failure, said with why. Only
where it starts differs:

* **Fit marker** on a selection of the rim: from the circle fitted to the
  selection;
* **Fit marker** from a click near the centre: from rings around the click
  (6 → 3 → 1.5 mm half-width, each re-centred), since a click can be 2 mm off;
* **Detect on face** only finds the stickers: each accepted candidate is
  finished from Detect's centre (within ~0.3 mm; reason `rim_detect`;
  Detect's side of the face is kept for the heights). No wide band: on a
  dense flat face a wide band lets the circle slide millimetres. One that
  still moves more than `rim_max_move_mm` (`markers` in `settings.json`,
  1 mm) has not held to that sticker's edge: it is not stored and the status
  says to fit it by hand.

Rim fits made before the finish get it from **Measure marker points**
(`rim_finish` records how far it moved them); one it would move more than
1 mm is left as it was, not exported, and its Status says to fit it again.

Detect's step classification and the rim fit differ by 0.1–0.3 mm on the
same sticker (as much as a sticker's noise, and neither agrees better
across scans on the survey project), and photogrammetry must see one
definition of the point, so the two are not mixed: Detect only finds the
stickers, and each one it stores is a rim fit started at its centre
(`rim_refit` records how far the rim fit moved from it; a candidate whose rim
fit fails is not stored).

#### Which centre: photogrammetry decides

Which of the two is the point photogrammetry measures is not known from
the laser points alone (on scan_1b–scan_5 the sticker-only pose agrees with
cones + edges better with Detect's centres, within that registration's
1σ), so both are kept: every rim fit's rim check saves Detect's centre
(`rim_check.detect_center`, Detect's step classification started at the
rim centre: the same fit Detect makes, for hand fits too), and the export
writes the sticker point with it as `xyz_detect` (the face point moved in
the face by the difference of the centres; not used by the adjustment;
left out when Detect's centre is more than 1 mm from the rim fit's, the rim
fit's own limit: then Detect held to another edge).
`cloudet register --report` lists their in-face distance per scan (the
median and the length of the mean vector, the part common to a scan), and
`cloudet photogrammetry <project> compare-centres` compares both with the
matched photogrammetry points, along the normal and in the face (see the
[CLI](cli.md#photogrammetry)). Circles stored before the rim check kept
Detect's centre have no `xyz_detect` until **Measure marker points** and an
export.

The height of the black print (`normal_offset_mm` in the group files, shown
as *print h* in the Markers table) reads high (median about 0.3 mm against
an estimated 0.2 mm mechanical thickness): it is kept as a quality value and
not used for `xyz`.

Nothing stands in for a point that cannot be measured: a sticker without
points in the ring or on the dot gives no `xyz` and is not exported (the
Markers table and the export say why). Fewer than 30 dot points, a ring that
covers less than half of the sticker or a face around it that is not flat
(rms over 0.2 mm) are warned. The ring (1.3–2.1 R) and the dot radius (3 mm)
are parameters of the measurement (`cloudet.core.circle.marker_dot`) and are
saved with each circle. The scatter of single observations is handled in the
adjustment as the observation σ; a sticker seen by several scans is averaged.

Rim fits also carry checks beyond their own residuals (`rim_check`), shown
as warnings in the Markers table and listed before export (the export is not
stopped):

* an independent centre, Detect's step classification started at the rim
  centre on the same points: more than 0.3 mm from the rim centre is warned
  (the in-face position of a sticker shifts 0.2–0.4 mm between scans with
  how the laser sees its step edge, so less is no sign of a bad fit); its
  mismatch and coverages are the rim fit's quality values;
* the scan lines over the sticker, from the points' order in the cloud file:
  line step, line spacing, and the widest gap across the lines within R of
  the centre (over 0.8 mm is warned: the position across the lines is poorly
  measured);
* the share of the ring dropped from the local face (over 10 % is warned: a
  step or another part next to the sticker).

Circles fitted before this was measured have no marker point and are not
exported until **Measure marker points** (Markers dock) has measured them in
their scan and the scan is saved. Files of versions 1 and 2 held the face or
the black print's top: there is no silver-dot point to convert them to. Such
a file with stickers is refused on reading until `cloudet migrate <project>`
converts it: its stickers are kept as `use: false` with a note (cones as they
are) until the next sticker export replaces them. A version 3 sticker without
`face_xyz` / `normal` / `offset_mm` is read as `use: false` with a note too.

### Sticker noise and variance components

A sticker is weighted anisotropically: along its face normal and in its
face, by the covariance σn² n nᵀ + σt² (I − n nᵀ). σn and σt are the settings
`sticker_sigma_normal_mm` / `sticker_sigma_tangent_mm` (default 0.10 / 0.21
mm), applied at Adjust to every sticker (markers.json does not keep them for
stickers). They are the starting point of variance component estimation:
the two parts are variance classes of their own (`markers:sticker:normal`,
`markers:sticker:tangent`), estimated by default; `hold_sticker_normal` /
`hold_sticker_tangent` (Registration dock, or `cloudet register
--hold-sticker-normal`) keep either as given. On the survey project
(206 sticker observations, 25 stickers seen by several scans, with cones and
ICP edges) they come out at 0.10 mm and 0.20 mm. The in-face noise is the
larger: how the laser sees the sticker's step edge shifts its in-face
position by 0.2–0.4 mm between scans. Each observation's residual (along
the normal and in the face) is in `transforms.json`; `cloudet register
--report` summarises them, with leave-one-out residuals.

### Entering, importing from CSV or a pasted table

In the GUI, **Enter markers…** in the Markers dock edits the hand-entered
(non-sticker) observations as a table (see the GUI guide). Observations can be
imported there from a CSV / TSV file or from text copied out of a
spreadsheet. Columns are `scan, marker, x, y, z` and optionally `use`,
`sigma_mm`, `note`, `class`:

```text
scan,marker,x,y,z
scan_1,T4,-1107.102,102.288,76.871
scan_2,T4,-1107.086,102.274,76.874
```

* Comma, tab, semicolon or whitespace separated; blank lines and `#` comments
  are skipped; UTF-8 (with or without BOM) and Shift-JIS files are read.
* A header row (at least three known column names such as `scan`, `marker`,
  `x`, `y`, `z`) lets the columns come in any order; `target`, `cone`,
  `position` and `station` are accepted for `marker` / `scan`. Without a
  header the columns are `scan, marker, x, y, z, use, sigma_mm, note, class`
  in that order (the first five required; an empty cell takes the default).
* No value is dropped silently: a header column with an unknown name, or a
  value in a column no header names (or past `class` without a header), is
  an error.
* An error names the offending row.

## Checks

Loading never silently repairs anything. `check_scans` and `check_markers`
return a list of findings (`error`, `warning`, `info`) for the app to show:

| Code | Severity | Meaning |
|------|----------|---------|
| `no_scans`, `no_enabled_scans`, `no_observations` | error | Nothing to register. |
| `fixed_disabled` | error | A scan is both reference and disabled. |
| `no_fixed_scan` | error | No enabled scan is marked `fixed`; the reference frame is undefined. |
| `duplicate_cloud` | error | Two scans use the same file. |
| `missing_cloud` | error / warning | File not found (warning if the scan is disabled). |
| `unknown_scan` | error | An observation names a scan not in `scans.json`. |
| `duplicate_observation` | error | A scan has two used observations of one marker. |
| `scan_without_markers`, `few_markers` | warning | A scan has no / fewer than 3 markers; it can only be tied to the others through point-cloud overlap. |
| `weak_link`, `collinear_link` | warning | Two scans share fewer than 3 markers, or markers on a line: their relative position is not determined by markers alone. |
| `marker_disagreement` | warning | Two scans' coordinates for one marker differ by more than 1 mm: a mislabelled marker, scan id or coordinate frame. |
| `disconnected` | warning | Markers alone do not connect all enabled scans. |
| `single_scan_markers` | info | Markers measured by one scan only add no constraint. |

```python
from cloudet.registration import load_markers, load_scans, check_scans, check_markers

scans, markers = load_scans("proj"), load_markers("proj")
issues = check_scans(scans, "proj") + check_markers(markers, scans)
```

## Photogrammetry

Photogrammetry measures the centre of each sticker's silver dot (no target
thickness correction), the point a sticker's `xyz` is. Its frame (origin,
axes, scale) and its point names have nothing in common with the scans'.

`registration/photogrammetry.json`:

```json
{
  "version": 1,
  "units": "mm",
  "sigma_mm": 0.2,
  "points": [
    {"name": "P7", "xyz": [1203.551, -88.120, 455.902]},
    {"name": "P8", "xyz": [1190.003, 12.871, 455.611], "sigma_mm": 0.15},
    {"name": "CODE3", "xyz": [0.0, 0.0, 0.0], "covariance": [[0.04, 0, 0], [0, 0.04, 0], [0, 0, 0.09]],
     "use": false, "note": "coded target"}
  ]
}
```

`units` may be `mm`, `cm`, `m`, `um` or `in` (coordinates are read in mm);
sigmas and covariances are mm / mm². A point without either gets the file's
`sigma_mm`, else `photogrammetry_sigma_mm` of the settings.

Import the points from a CSV / TSV (`name, x, y, z`, optionally `sigma_mm`
or `sx, sy, sz`, `use`, `note`): **Import CSV…** in the Registration dock or
`cloudet photogrammetry <project> import points.csv --units m`.

**Matching.** The stickers are taken in the common frame of the last
adjustment (one point per sticker: its observations moved by their scans'
transforms and averaged), so Adjust first. Distances between points do not
change with rotation and translation and change uniformly with scale, so
triangles of near points (each point with pairs of its 7 nearest) whose
side ratios agree, within what 0.2 mm per point on each side allows, give
similarity hypotheses; the one that brings most points within
`photogrammetry_match_mm` (2 mm) wins (RANSAC), is refitted on all of them,
and every point is paired one-to-one with the nearest sticker within that
distance. **Match** (dock) or `cloudet photogrammetry <project> match` does
this; **Match from pairs…** or `match --pair S012=P7 S040=P19 S101=P3`
starts from 3 or more pairs given by hand (not in a line) and matches the
rest from their similarity. Points on both sides with no partner (coded
targets, scale bars, stickers photogrammetry did not see) are listed, and
warned are: pairs near the limit, points just beyond it, and a second
overlay nearly as good as the best (a symmetric layout, e.g. a grid: check
the pairs or give pairs by hand). With the scale held
(`photogrammetry_fixed_scale`) only triangles of equal size match.

`registration/photogrammetry_matches.json` (written by Match) holds the
similarity photogrammetry → common frame, the pairs (`photo`, `marker`,
`photo_xyz`: where the point was when matched, `distance_mm`, and `fixed` /
`excluded`), the points and stickers left unmatched and the warnings. Set
`"fixed": true` or `"excluded": true` by hand: matching again keeps fixed
pairs (a fixed pair whose point or sticker is gone is kept and warned, not
dropped) and leaves excluded ones out; excluding a fixed pair and using it
again leaves it fixed. A file that pairs a point or a sticker twice is
never written. A pair refers to its point by name *and* position: after a
re-import that renumbered or moved points, or a sticker renamed or no
longer used, Adjust refuses and lists those pairs — Match again.

In the adjustment each matched point is an observation `s R p + t = X_m` of
its sticker's position; the similarity (7 unknowns, 6 with the scale held)
is estimated with the scans and the stickers, and the photogrammetry is a
variance class of its own (`photogrammetry`). The points are weighted by the
inverse of one covariance matrix over all of them: independent points now,
correlated photogrammetry errors (a smooth component with a correlation
length) can be added to that matrix later. `transforms.json` gets the
similarity, its 1σ (rotation, translation at the photogrammetry centroid,
scale) and each point's residual along the sticker's normal and in its face.

