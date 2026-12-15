# Measure

Measure uses the solution selected in **Register › Solutions**. A face can combine scan and photogrammetry sources. Its fitted geometry, uncertainty and source comparisons are tied to the solution used.

## Inspect and add a source

- In **Objects**, select a face to see its sources and fitted results. **Review** compares source position and tilt, with the uncertainty from fitting, registration and photogrammetry where available. It reports when there is insufficient information for a comparison.
- Use **Assume an error…** if you want to include an additional surface error. In **Review**, **Exclude from face** omits a photogrammetry source from that face's fit while keeping the decision visible.
- To add a Pick, choose a face under **goes to** in **NEXT PICK**, then point at the region in 3D and press **P**. Cloudet saves a Pick when it finds a destination and new points. With **automatic**, check the destination in the status line and **Objects** after the Pick. Use **New face** to create a destination, or **Mark faces…** to assign a plane already fitted in Mark.

## Construct, measure and export

1. In **Build**, use **Measure faces** to fit the assigned faces. A face without usable sources cannot supply geometry.
2. Use **Construct** for derived planes, lines or points. **Centre and size…** sets up a construction from paired faces. **Define assembly axes…** and **Use display axes** control how geometry is viewed. Survey coordinates are preserved in the data.
3. Use **Measure** in **Build** for distances and angles. **Dimensions** lists the measured values and standard uncertainties. Use **Export…**, select the rows to include, and choose a JSON destination.
4. To compare two adjustments, select each saved solution for Measure and record its results. The same face assignments and recipe can be evaluated with each solution. Compare recorded results for matching quantities.

## Recipes and CLI

A project recipe binds aliases to its object face IDs. Save recipe… records the object and face names in a portable recipe. Construction and measurement steps use those aliases and names of earlier results. Offsets in mm follow the plane normal. Rotations in degrees follow the right-hand rule about the specified line. Distances are unsigned. A line parallel to a plane has an angle of 0° with the plane.

An optional frame can use an axis line and an origin point. The source checkout has recipes under `examples/recipes/`; adapt the IDs to the faces in your project.

```bash
cloudet measure faces project
cloudet measure compare project --face f0001
cloudet measure build project --recipe recipe.json
cloudet measure diff project s0001 s0002
cloudet measure export project geometry.json
```

Use `--solution` with `faces`, `compare`, `build` or `export` to select a saved adjustment. `build` uses the project's recipe when `--recipe` is omitted. The commands record results by solution under `objects/measure_results/`. `export` writes a `cloudet.export.measure` record and a companion `geometry_summary.json` with the selected values, solution and available uncertainty. Use `--aligned` to also write aligned coordinates. The uncertainty stays in the survey frame. Export uses the saved marks. Repeat `--item ID` to limit the output to specific marked quantities. See the [CLI reference](cli.md#measure) for the prerequisites of each command.
