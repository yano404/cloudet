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
    transforms.json           # per-scan transforms (output, planned)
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
| `cloud` | Point cloud path, relative to the project folder (absolute accepted). |
| `label` | Free text, e.g. the position name in the survey software. |
| `fixed` | This scan defines the reference frame and is never moved. Several scans may be `fixed`; they are treated as already sharing one frame. At least one enabled scan must be `fixed`. |
| `enabled` | `false` leaves the scan out of registration and display (default `true`). |
| `n_points` | Optional point count. |

Defaults are not written, so the file stays short. When scans are added from
file names, ids are taken from a trailing number if every name has a distinct
one (`..._scan_12.ply` becomes `scan_12`), otherwise from the file stem; the
first scan is marked `fixed`.

## `registration/markers.json`

```json
{
  "version": 1,
  "units": "mm",
  "sigma_mm": 0.03,
  "observations": [
    {"scan": "scan_1", "marker": "T4", "xyz": [-1107.102, 102.288, 76.871]},
    {"scan": "scan_2", "marker": "T4", "xyz": [-1107.086, 102.274, 76.874]},
    {"scan": "scan_2", "marker": "T13", "xyz": [-1797.047, 130.511, -202.805],
     "use": false, "note": "cone not seated"}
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
| `normal`, `offset_mm` | Stickers: the sticker's height `offset_mm` along `normal`. |

A sticker's `xyz` is the **centre of its top (printed) surface**, the point
photogrammetry measures. The circle fitted in Cloudet lies on the face the
sticker is stuck on; the export moves it by the measured height
(`xyz - offset_mm * normal` is the face point). The height is the median of
the points inside 0.7 R minus that of the face ring at 1.1–1.5 R; when the
print returned no points inside, the band just inside the rim is used
instead, from 0.1 R outside the hole's edge (points at the edge read
shallow) to 0.93 R. The Markers table and the export warn about such
heights: on the survey stickers with points inside, the band agrees with
the inside to 0.03 mm for 90 %, 0.17 mm at worst (only one sticker with a
hole was there to check the margin on). A circle without a measured height is not exported (the Markers
table says so). Files of version 1 held
the face point; they are moved to the surface when read. A sticker without
`offset_mm` / `normal` (of any version) has no surface point: it is always read
as `use: false`, whatever the file says, with a note, until the next sticker
export replaces it.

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
