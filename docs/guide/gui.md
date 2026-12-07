# GUI Workflow

## Launching

```bash
cloudet ~/surveys/proj1                          # new or existing project
cloudet ~/surveys/proj1 --cloud /path/to/scan.ply  # open (or add) this scan
```

A new (empty) project folder is a multi-scan project; add the point clouds
with **PROJECT → Add scans** (see [Multi-scan projects](#multi-scan-projects)).

## Project layout

```text
<project>/
  manifest.json
  settings.json
  groups/
    group_000.json                # the group; names its files below
    group_000_s3.ply              # points (s3: the generation, new on each save)
    group_000_s3_indices.npy      # indices into the source cloud
    group_000_s3_p0_indices.npy   # inliers used to fit p0 (optional)
    group_000_s3_cyl0_indices.npy # cylinder inliers (optional)
    group_000_s3_cir0_indices.npy # circle inliers (optional)
    ...
  vtk.log          # VTK warnings (when using the GUI)
```

Saving writes only the groups that changed, each under a new generation;
`group_000.json` is switched to the new files last, so a save that stops (an
error, a crash, a disk pulled out) leaves every group as it was or as saved,
never mixed. What a stopped save leaves behind is cleared by the next save of
that scan. Projects written before generations (`group_000.ply`,
`group_000_indices.npy`) are read as they are; a group gets the new names when
it is next saved.

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `P` | Pick (start region extraction) |
| `>` / `<` | Overlap only: farther / nearer |
| `M` | Append toggle |
| `F` | Fit active group |
| `V` | Show only active group |
| `Ctrl+S` | Save groups |
| `Ctrl+1`…`4` | Workspace Mark / Register / Measure / Reduce |
| `Cmd/Ctrl+drag` | Rectangle selection |

## Workflow

1. Open or create the project folder under **PROJECT** (**Browse…**)
2. **Add scans**, then open a scan in the **PROJECT** scan list (double-click)
3. **Pick** faces on the 3D view — each click seeds a connected planar region
4. **Fit** to compute the plane equation
5. Inspect the residual u–v map and histogram in the **Face** dock
6. **Save** groups to the project folder
7. Proceed to **Reduce** to derive geometry (see [Geometry Reduction](reduction.md))

## Workspaces (Mark / Register / Measure / Reduce)

The top **Workspace** bar (dropdown + coloured label + toolbar, shortcuts
`Ctrl+1`…`Ctrl+4`) chooses the current job. Folder layout is unchanged;
Mark and Register both edit `scans/<id>/` (UI split only).

| Workspace | Data | Right docks (skeleton) |
|-----------|------|------------------------|
| **Mark** | `scans/<id>/`, export to `registration/markers.json` | Face, Markers |
| **Register** | `registration/` (edges, adjust) | Registration |
| **Measure** | `measure/<id>/`, `measure/faces.json` | Residuals, Review, Reduction, Dimensions (tabs) |
| **Reduce** | `reduction/` | Reduction |

The left **Browser** is one tree: **scan → group → plane / circle** (same
geometry / quality columns as before). Double-click a scan to open it; groups
of the open scan hang under that row. Pick / Fit / Save stay below the tree.
**PROJECT** / **SOURCE** cards are hidden (open a project from the **Project**
menu). Per-workspace dock layouts are remembered (`QMainWindow` saveState).
Toolbar buttons are placeholders until the next migration step. Every project
offers the four workspaces; a project of one scan has nothing to register.

## Multi-scan projects

Every project is a multi-scan project, also with a single scan. A folder
opens as one when it contains `scans.json` (see [Registration inputs](registration.md))
or is new (no `manifest.json` or saved groups):

```text
<project>/
  scans.json                 the scans and their point clouds
  registration/markers.json  marker observations (stickers are exported here)
  registration/edges/, transforms.json, covariance.npz   from `cloudet register`
  settings.json              settings shared by all scans
  scans/<scan_id>/           Mark / Register groups (manifest.json, groups/, cache/)
  measure/<scan_id>/         Measure groups (manifest.json, groups/; cache = scans/<id>/cache/)
```

- Switching Mark↔Measure (or Register↔Measure) asks about unsaved groups, then
  reloads that scan's groups from the other folder. Display and pick caches
  always live in `scans/<id>/cache/`. In Measure, overlays sit where the last
  adjustment put them; picking and fitting stay on the open scan's exported
  coordinates.
- **PROJECT → Add scans** (also in the **Project** menu) adds PLY files, or
  all PLY files of a folder. The clouds are referenced where they are
  (`scans.json` holds paths relative to the project folder), not copied.
  Ids come from the file names (`…_scan_12.ply` → `scan_12`) and can be
  edited in the dialog; the first scan of a project is the fixed one. When
  no scan is open, the first added scan is opened.
- Opening a multi-scan project opens the fixed scan: its groups and its
  point cloud (the scan shown as open in the Browser is). If its cloud is not
  found (a disk not mounted) or cannot be read, only its groups are opened and
  the status line says why; **Open** loads the cloud later. Markers of every
  scan appear in the Markers dock. Double-click a scan in the Browser (or
  **Open** in the legacy list) to open another scan with its point cloud.
  There is no Load All: groups are restored whenever a project or scan is opened.
- The legacy **PROJECT** scan list (Groups dock) still lists scans; the open
  scan is bold. Switching keeps the unsaved groups of every scan, including the
  selected group / face / circle, hidden groups and the Reduction steps (only one
  cloud is in memory).
  **Save All** writes every dirty scan in the data phase, reading the clouds of
  closed scans as needed; closing or changing workspace asks if any are still
  dirty. The first visit
  of a scan that loads the PLY builds its display / pick caches; later visits
  reuse them. `cloudet cache <project>` builds them for every scan ahead of
  time (see the CLI guide), so even the first switch only loads them. The pick
  index and the coloured points of large groups are prepared in the
  background: the scan can be viewed and used while they finish (a pick waits
  for the index if it is not ready yet).
- Check a scan in the list to show its cloud with the open scan (view only;
  picking stays on the open scan). In Mark/Register, **markers are always drawn**
  for the open scan and for checked scans: sticker rings from groups, and cone
  centres from `registration/markers.json`. **Names** toggles the labels. A
  scan's display points come from its own display cache (`scans/<id>/cache/`);
  the first time a scan is shown without having been opened, its cloud is read
  once and decimated.
- The **SOURCE** card is hidden: the cloud comes from `scans.json`, and the
  open scan's file and point counts are shown under the project name.
- **Project → Import single-scan project into a scan…** copies an older
  single-scan project (groups, manifest, cache) into `scans/<scan_id>/`. The
  project must have been made on the same cloud (same point count) and the
  scan must not have groups yet.
- Above the **Markers** table a line gives the counts (circles, exported stickers, cones, …, warnings); **Warnings (n)…** shows the export's warnings in full (each row's *Status* has its own).
- The **Markers** dock lists every marker in one table (to look at; values
  are not edited there), with its class (*Class* shows one class or all):
  the marker circles of all scans (Fit marker, Detect; other circles are not
  markers) as stickers (from the saved group files; the open scan from
  memory: name, marker point (empty when it could not be measured; *Status*
  says why), silver-dot height and point count,
  print height, centre σ, warnings, the sticker name it would be exported
  as), and the other observations of `markers.json` (cones, …: scan, name,
  position, use, note; the sticker columns stay empty). *Scans* is the
  number of scans whose used observations have that name. With a saved
  adjustment, its residuals are shown: for stickers along the face normal
  and in the face, for every marker the 3-D one (the residual of an
  isotropic class such as cones). Double-click a sticker to open its scan
  with the circle selected, another marker to open **Enter markers…** at
  its row. **Export markers…** writes the circular features
  of diameter Φ (without warnings unless *include warned*) as class `sticker`
  observations with the given σ, together with the hand-entered markers
  (cones, …) as the table has them, after a short confirmation (counts; the
  warnings that change the export, e.g. same name used twice in a scan, same
  name more than 3 mm apart, circles not exported). Stickers of every scan
  are replaced; the previous file is kept as `markers.json.bak`. A sticker observation set not used in `markers.json`
  (`"use": false`, why in its note) stays not used while its circle gives the
  same point; once the circle is measured again or removed, that is dropped
  and said. Automatic names (S001, …) are per scan and are matched
  across scans by position (3 mm); names you type are matched by name.
  The name a sticker got in `markers.json` stays with it from one export to
  the next (a circle at the same point of the same scan, within 3 mm, keeps
  it), and a name once written is not given to another sticker, because
  photogrammetry pairs refer to it.
  The position is the top of the sticker's silver dot, as photogrammetry
  measures it: the local face around the sticker plus the dot's height (see
  [Registration → Where a sticker is](registration.md#where-a-sticker-is-version-3)).
  Rim fits and Detect measure it when they store a circle; **Measure marker
  points** measures it for every sticker of the open scan (circles made
  before it have none and are not exported; save the scan to keep it).
- **Enter markers…** (Markers dock) edits the observations measured outside
  the point clouds, e.g. contact-probe cones: one row per scan and marker
  (use, scan, marker, x, y, z in **that scan's point cloud frame**; optional
  σ, class, note). *Use* is a check box; the scan is picked from the
  project's scans (a new row takes the scan of the row above) and the class
  from the classes in use (`cone` by default; a new one can be typed); a
  pasted scan the project does not have shows in red. Type rows, paste rows copied from a spreadsheet (Paste or
  Cmd/Ctrl+V), or read a CSV / TSV file. OK checks the rows (unknown scan,
  a scan observing one marker twice, class `sticker`: refused; scans that
  disagree on a marker by more than 1 mm: asked) and puts them in the
  Markers table (and the 3D view); **Export markers…** writes them to
  `markers.json` with the stickers. Until then they are "not exported yet"
  (said above the table): Adjust does not use them, and closing the project
  asks to export or discard them.
- The **Registration** dock (tab next to Markers) registers the scans, as
  `cloudet register` does (settings and files: see
  [CLI → register](cli.md#register-the-scans-of-a-multi-scan-project)).
  **Compute edges** runs ICP between every overlapping pair in the
  background (minutes; **Cancel** keeps the finished pairs; unchanged pairs
  are reused). **Adjust** solves the scan poses from `markers.json` and the
  used edges. Settings marked `*` change the ICP edges; the others (surface error,
  acceptance, variance components, sticker σn / σt, *Hold sticker σn / σt*) only the adjustment, and
  the edge table's *Used* column follows them immediately. Settings are saved
  to `settings.json` when either runs. The scan table shows the last
  adjustment: links from the fixed scan, displacement, and 1σ of translation
  and rotation at the scan's center. Sticker σn / σt are the a-priori sticker
  noise along the face normal and in the face, from which variance components
  start; hold a part while few stickers are seen by several scans.
- **PHOTOGRAMMETRY** (Registration dock) brings photogrammetry of the
  stickers into the adjustment. **Import CSV…** reads the points (name, x,
  y, z, optionally sigma_mm or sx, sy, sz, use, note; coordinates in *CSV
  units*) into `registration/photogrammetry.json`. Its frame and names have
  nothing in common with the scans', so **Match** finds which point is which
  sticker from the layout alone, in the last adjustment's frame (Adjust
  first): triangles of near points with matching side ratios, the
  similarity that brings most points within *Match within* (RANSAC), then
  one-to-one pairs. **Match from pairs…** starts from 3 or more pairs typed
  by hand. The summary gives the pairs' RMS and maximum, the points and
  stickers left unmatched, pairs near the limit and a second overlay nearly
  as good (a symmetric layout). The table lists the pairs (double-click:
  exclude / use again; saved in `registration/photogrammetry_matches.json`;
  pairs given by hand are fixed: kept through every matching). Import
  clears no matches, but pairs whose point changed stop Adjust until you
  Match again. **Adjust**
  then uses them (*Use photogrammetry*), with the similarity of the
  photogrammetry frame unknown (*Hold photo scale* holds its scale at 1)
  and the photogrammetry as a variance class of its own (*Photo σ*, *Hold
  photo σ*); the table shows each point's residual along the sticker's
  normal and in its face.
- **Registered** (scan list) draws the checked scans where the last
  registration puts them relative to the open scan; off, as exported.

A folder of the older single-scan layout (`manifest.json` or saved groups,
no `scans.json`) is not read: the window says so, and its `groups/` stay where
they are. **Add scans** there asks first (it makes the folder a multi-scan
project); `--cloud` does not add a scan to it. To keep its groups, make a
multi-scan project and use **Project → Import single-scan project into a scan…**.

## Measure: groups over the scans

Measure treats the registered scans as one cloud and keeps the single-scan
Browser (one pick row, then the Groups tab and the Scans tab). Scans are added in
Mark (**Add scans** at the top of its Browser).

- The pick row: Mode **New** / **Append** (key M), **Only active** (key V) and
  `<` depth `>` (the face pick's surfaces on the view ray).
- **P** picks a face on every shown scan: a group `G0`, `G1`, … (one past the
  highest G number in use). **M** then **P** adds a pick to the selected group;
  `<` / `>` replace the last pick (also after Save All).
- The **GROUPS** tree has the columns name, geometry, points, quality. A
  group's children are its planes: **p0** is its scans' planes (and its
  photogrammetry plane, when it has stickers) merged by GLS; **p1, p2, …** come
  from a rectangle on the Residuals map. After **Fit** a plane row shows n, d
  (registered frame), its 1σ, the χ² verdict (PASS / WARN) and ⚠ for a
  suspicious pick (pointer for the reason).
- Buttons (two rows): Fit, Fit All, Merge (two or more selected groups made
  one), Delete / Load All (read the saved groups again), Clear (empty the tree;
  the project keeps the groups), From stickers…, Save All. Every change —
  picks, merges, renames (double-click), deletions, scans left out, new planes,
  surface error and LLP — waits for **Save All** (`*` marks it). **Fit** works before Save
  All: it uses the changes as they are (the quality says "not saved").
- The **FIT** card (under the buttons) holds what Fit uses for the selected
  group, saved or not: its scans with checks (uncheck one to leave its pick out
  of that group; `excluded_scans` in `measure/faces.json`, its group file
  kept), surface error and the LLP use, and the stickers of the selected plane. Greyed,
  with the reason, when no group is selected or the group is marked deleted.
- **Colour** (the tabs' corner): *planes* (default) draws every group's planes
  in their colours (the plane rows' swatches) over grey clouds; *scans* draws
  each scan in its Scans-tab colour and the selected group in red.
- **Residuals** (right, first tab; Review is the next tab): the u–v map and
  histogram of the selected plane, shown as soon as it is fitted (F), over
  the group's points of every scan in it; `Cmd/Ctrl+drag` refits the rectangle
  as the next plane (each scan's plane `k` of the group; listed under `planes`
  in `measure/faces.json`, with the group's stickers inside the rectangle).
- The steps import a group's planes as `G6_p0`, `BOX_U_p1`, … (group_plane).
- Names whose planes are all Register's (Mark's) are not shown in Measure.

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
