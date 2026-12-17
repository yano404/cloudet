# Measure

Check **Measure uses** before starting. For a registered project, choose a saved adjustment in **Register › Solutions**. The identifier at the top of Measure tells you which solution supplies the scan positions. With a single unadjusted scan, **none (not adjusted)** means you are working in the scan's own axes.

## 1 Faces

A face belongs to the object catalogue. It can have several sources, including regions from different scans, linked Mark planes and photogrammetry points. [Assign observations in Register](registration.md#assign-observations-to-faces) to group sources that describe the same physical surface.

- **Find faces from photogrammetry** searches registered scans for regions corresponding to assigned photogrammetry points. Check the faces it found in **Objects**.
- To add scan points manually, select the destination face in **Objects**. To create one, choose **New face**, enter its name and press Return. Confirm the name beside **P adds to this face**. Point at the surface in 3D and press **P**. The search uses the visible scans.
- If several surfaces lie along the same viewing ray, use **‹** or **›** beside **surface** to change depth. This replaces the last Pick on that ray. Check the highlighted surface before continuing.

## 2 Inspect

Select a finding under **to look at**. The face card shows position uncertainty in µm and tilt uncertainty about the two in-plane axes in µrad. Expand **Uncertainty** for details. Use **Residuals** to check where points depart from the fit and **Review** to compare contributions from different sources.

- To restrict the fit, drag a rectangle on the u–v map while holding Command on macOS or Ctrl on other platforms. **Clear region** clears the selection. **Fit plane in region** applies the fit and records the operation in the Timeline.
- To omit a contribution from this face, open its context menu in **Review** and choose **Exclude from this face** or the command naming the source. Excluding a source here only changes this face's fit. Use **Open in Register** when available to inspect the scan connection.
- Use **Looks right** to accept a finding you have reviewed. When **All measured faces checked** appears, choose **Go to Build**.

## 3 Build

Choose a tool in **Construct** and follow the prompts to select operands in 3D or the Browser. For example, choose **Offset plane**, select a plane, enter a signed distance and name the result. To measure the gap between two parallel faces, use **Distance** and select both faces. **Centre and size** uses opposing faces of an object.

The Browser lists derived geometry under **Construction** and measured quantities under **Dimensions**. Read the value and its standard uncertainty together. Hover over the uncertainty for the available breakdown.

### Review or edit an operation

| Action | Result |
|---|---|
| Select a Timeline row | Preview the state **after** that operation. For example, select the first of two region fits to see the first fit. |
| Choose **Current state** | Return to the latest result without changing the history. |
| Double-click an editable construction or choose **Edit…** | Select inputs available **before** that operation. Check which later results depend on it, then choose **Apply** or **Cancel**. |
| Use **Undo** | Reverse the last edit. Selecting an earlier row alone does not undo an edit. |

While editing an earlier construction, the Browser can still show saved results from later operations. The marked count refers to the working state at the edit point. Finish or cancel the edit and return to **Current state** before checking the final export selection.

### Export the current result

Check the **export** column for each face, construction and dimension to include. Choose **Export geometry…** and select a JSON destination. When an aligned frame is available, **Also write aligned coordinates** adds that representation. Uncertainty is reported in the survey frame.

To compare two adjustments, select each saved solution for Measure in turn and record its results using the same face assignments and recipe. Compare the quantities common to both solutions.

## Recipes and CLI

A project recipe binds aliases to its object face IDs. **Save recipe…** in the Timeline writes a portable recipe with object and face names. **Load recipe…** resolves those names in the receiving project's catalogue. Check the destination faces before reusing a recipe. Construction and measurement steps use those aliases and names of earlier results. Offsets in mm follow the plane normal. Rotations in degrees follow the right-hand rule about the specified line. Distances are unsigned. A line parallel to a plane has an angle of 0° with the plane.

An optional frame can use an axis line and an origin point. See the examples under `examples/recipes/` in the source checkout and adapt the IDs to your project.

```bash
cloudet measure faces project
cloudet measure compare project --face f0001
cloudet measure build project --recipe recipe.json
cloudet measure diff project s0001 s0002
cloudet measure export project geometry.json
```

Use `--solution` with `faces`, `compare`, `build` or `export` to select a saved adjustment. `build` uses the project's recipe when `--recipe` is omitted. The commands record results by solution under `objects/measure_results/`. `export` writes a `cloudet.export.measure` record and a companion `geometry_summary.json` with the selected values, solution and available uncertainty. Use `--aligned` to also write aligned coordinates. The uncertainty stays in the survey frame. Export uses the saved marks. Repeat `--item ID` to limit the output to specific marked quantities. See the [CLI reference](cli.md#measure) for the prerequisites of each command.
