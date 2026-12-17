# Registration inputs

Register estimates a pose per device position. Scans taken without moving the device can share a position and a pose while remaining separate point clouds. A scan without a position keeps its own pose. The fixed scan anchors the network unless the adjustment is expressed in another reference frame, such as the photogrammetry frame. Read the frame in **Solutions**.

## Positions and overlaps

Use **Positions › New position…** to create a position and **Move to position…** to move selected scans. A name is a label; changing it keeps the position ID and its observations. **Compute overlaps** finds pairwise ICP connections. Scans at the same position do not supply a relative pose constraint. A position with cone data and no scans cannot constrain a pose.

Each ICP result has a test of the overlap and uncertainty from the matched points. Use the overlap's **Use** setting or record why a pair should be left out. Recompute the overlaps when the ICP inputs in **Settings** change. The minimum blocks and inlier points control which overlaps are proposed for use.

## Cones

In **Observations › Cones**, use **Import…** for PolyWorks marker files or **Edit table…** to enter values. A PolyWorks file for a position can have rows such as:

```text
P1-T4,120.23,-81.5,20.7
P2-T7,153.81,18.2,42.3
```

The `T` identifier is the cone name. The `P` part records the observation's origin. Choose a position and its scans in the preview; verify the suggested assignments before importing. Coordinates are in that position's exported scan frame, in millimetres. Give a physical cone the same name at every position that observes it. Coincident or collinear targets cannot determine all six pose parameters.

## Stickers

Mark exports stickers to `registration/markers.json`. It locates the centre of the silver dot by combining the rim fit, the local fitted surface and the measured dot height above that surface. If the dot cannot be measured, inspect the warning and re-measure that observation. Cone observations and the manually selected use of observations are retained when stickers are re-exported.

Sticker noise is modelled separately along the local normal and in the local plane. The starting standard deviations in `registration` settings are `sticker_sigma_normal_mm` and `sticker_sigma_tangent_mm`. The **Hold σ** controls leave selected standard deviations fixed during variance component estimation. The independence of pose information is checked by **Pre-check** before solving.

## Photogrammetry

1. Use **Observations › Photogrammetry › Read file…** to import a CSV or TSV. Supply `name`, `x`, `y`, `z`, with optional `sigma_mm` or `sx,sy,sz`, `use` and `note`. Confirm the units of the coordinates.
2. Make an initial adjustment, save it, and select its radio button in **Solutions**. Then use **Objects › Match to stickers**. Matching uses the sticker positions in the adjustment in use. Check the proposed pairs and any warnings. Manual pairs and exclusions are retained.
3. Run **Pre-check** and **Adjust** again with the inputs you intend to use. A pair refers to the name and coordinates of its point. If reimporting points invalidates pairs, update the matches before adjusting.

The photogrammetry relationship uses a similarity transform. The adjustment can estimate scale or hold it at one. Photogrammetry points assigned to faces in **Objects** can also be used as independent sources in **Measure**.

## Assign observations to faces

Use **Register › Objects** to group measurements of the same physical face across scans. Use **New object…** to create an object. Select the object and choose **New face here…** to add an empty face.

- **Mark planes** — select the destination face in the Browser, right-click an unlinked plane in 3D and choose **Link Mark plane**. To correct an assignment, use **Unlink Mark plane** before linking it to another face.
- **Photogrammetry points** — select the points in the Browser or in 3D. Right-click and choose **Move points to…** for an existing face. To make a new face from the selection, choose points from a single object and use **New face from …**.
- **Names** — configure **Name rules…** and use **Create from names…** for unassigned markers. Check the resulting objects and faces before measuring.

Matching a point to a sticker supplies a correspondence for registration. Assigning a point to a face identifies the surface to measure. After adjusting, select the saved solution in **Solutions** and continue to [Measure](measure.md).

## Inspect the result

**Pre-check** reports weak or underdetermined parts of the network. **Adjust** shows a result in the window. Use **Save solution…** to keep that result for comparison or run **Check** against its recorded inputs. In **Solutions**, select the radio button beside a saved result to make it the project’s adjustment in use. This updates the current transforms and covariance in `registration/`.

Inspect individual residuals in **Observations** and local surface differences in **Review**. A small residual is evidence of agreement for that observation and can coexist with a weak constraint in another direction. Changing an input leaves earlier solutions available with an input-change indication.

## Records

Cloudet reads and writes project records with a format name, version, units, creation time, inputs and a payload. See [data APIs](../api/data.md) for record validation and loading. Referenced PLYs are separate from these records.
