# GUI workflow

## Open a project and add scans

Run `cloudet`, then choose **New Project** or **Open Project**. You can change projects from the **File** menu. A project can hold one scan or many.

1. In **Mark**, choose **Add scans** in the **Browser**. Select **Add PLY files…** or **Add all PLY files in a folder…**.
2. Review the scan IDs and confirm. The first scan is fixed by default. Cloudet references the PLY files where they are, so keep those files accessible.
3. Double-click a scan in the **Browser** to open it. If its cloud is unavailable, saved planes can still be listed. Picking requires the cloud.

Use **File › Import single-scan project into a scan…** to bring saved planes from a single-scan project into a scan of an existing project. The destination scan must refer to the same cloud and have no saved planes.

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
5. In **Objects**, create or choose the object and its face. Use **Mark faces…** to assign a saved plane and **Move to face…** to assign selected photogrammetry points. **Name rules…** can fill otherwise unassigned entries.

See [Registration inputs](registration.md) for observation files and the reference frame.

## Measure and export

1. Open **Measure** and choose a face in **Objects**. Inspect its fitted values and sources. Use **Review** to compare the sources and investigate disagreement.
2. Add another scan region with **P** if needed. Set **goes to** in **NEXT PICK** to choose where the Pick is saved. See the [Measure guide](measure.md) for automatic routing and source exclusions.
3. From **Build**, use **Measure faces**, **Construct**, or **Measure** as needed. Read the values and uncertainty in **Dimensions** and use **Export…** to write the quantities you select.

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
