# GUI workflow

## Open a project and add scans

Run `cloudet`, then choose **New Project** or **Open Project**. You can change projects from the **File** menu. A project can hold one scan or many.

1. In **Mark**, choose **Add scans** in the **Browser**. Select **Add PLY files…** or **Add all PLY files in a folder…**.
2. Review the scan IDs and confirm. The first scan is fixed by default. Cloudet references the PLY files where they are, so keep those files accessible.
3. Double-click a scan in the **Browser** to open it. If its cloud is unavailable, saved planes can still be listed. Picking requires the cloud.

## Mark surfaces and stickers

1. Point at a surface in the 3D view and press **P** to pick a connected region. Use **Fit** if it was not fitted automatically.
2. Inspect the signed residual map and histogram in **Face**. To replace the active fit with one over a selected region, choose **Fit plane in region**. Use **Undo** to restore the preceding fit.
3. For a sticker, use **Fit marker** and click near its centre in the map, or use **Detect on face** to search the fitted surface. **Measure marker points** in **Markers** measures the dot positions used in the export. Check the warnings before exporting.
4. Use **Save All** to write edited planes. **Export markers…** writes sticker observations for registration. If saving or exporting fails, read the status and retry before using the results in Register.

**Fit** also responds to **F**. Use **M** to toggle merging new points into the active plane, **V** to show only that plane, and **Ctrl+S** to save. The **Browser** controls which scans are shown. Picking in Mark acts on the open scan.

## Register scans and assign sources

1. In **Positions**, group scans taken at the same device position. Select **All positions** to inspect the project in 3D. Use **Compute overlaps** if ICP is part of the adjustment.
2. Use **Observations** to import cones and photogrammetry. For matching photogrammetry to stickers, first adjust using the observations already linked. Save that result and select its radio button in **Solutions**, then use **Objects › Match to stickers**.
3. Run **Pre-check**, then **Adjust**. Inspect the network fit and observations that disagree. To inspect a local surface gap, select an overlap in **Positions**, then choose one of its surfaces for **Review**.
4. Use **Save solution…** to keep the result or check it with **Check**. In **Solutions**, select the radio button beside a result to put it in use for Measure. Select two solutions to enable **Compare the two**.
5. In **Objects**, choose the destination face and right-click an unlinked plane in 3D to **Link Mark plane**. For photogrammetry points, right-click the selected points and choose **Move points to…**. See [Assign observations to faces](registration.md#assign-observations-to-faces) for creating faces and using name rules.

## Measure and export

Check **Measure uses** at the top of the window before collecting points. For multiple device positions, select the saved adjustment you want in **Register › Solutions**.

1. **Faces** — use **Find faces from photogrammetry** to locate scan regions from assigned points. To add a region manually, select a face in **Objects**, check the destination beside **P adds to this face**, then point at the surface in 3D and press **P**.
2. **Inspect** — choose a face under **to look at**. Check its residuals and compare the sources in **Review**. Use **Looks right** to accept a finding after review. When the checks are complete, choose **Go to Build**.
3. **Build** — choose a tool in **Construct**, then select its inputs in 3D or the **Browser**. Read the values under **Dimensions**. Check the **export** column for the rows you want and choose **Export geometry…**.

The [Measure guide](measure.md) covers refitting a region, reviewing an earlier operation and exporting the current result.

## Display and performance

Open **Cloudet › Settings…** (⌘,) to change the display sampling, point sizes, memory budget or compute device for this Mac. Changes apply immediately. The gear in Mark's 3D view changes point sizes for the current scan. Mark's workspace **Settings** saves the project's detection conditions, including the default step height. The **Step height** beside **Detect on face** applies only to the next detection.

## Project files

| Location | Contents |
|---|---|
| `scans.json` | Source cloud references, scan IDs and device positions |
| `settings.json` | Settings for this project |
| `scans/<id>/` | Saved Mark planes and scan caches |
| `registration/` | Observations and matching, overlap results in `edges/`, current transforms and covariance |
| `objects/` | Object and face assignments, saved solutions, Measure recipe and results |

Saved planes name their point files. Copy an entire project with its referenced clouds when moving work to another machine. Keep the clouds available at their recorded paths or preserve their relative layout. **File** and workspace commands operate on the current project, so check its name before saving.
