# Measure

Choose the solution to use in Register and assign scan or photogrammetry sources
to object faces. Measure fits the sources in the solution's frame. The source
comparison shows their differences and uncertainty. A face with no usable
sources cannot be used to construct geometry.

In Measure, use **Build** to construct planes, lines, points and a display
frame. Use **Dimensions** to compute distances and angles, and **Export…** to
write the selected quantities. Results are kept by solution. After changing
the active solution, Measure fits the same inputs again. Use the saved results
to compare quantities between solutions.

## Command line

```bash
cloudet measure faces project
cloudet measure compare project --face f0001
cloudet measure build project --recipe recipe.json
cloudet measure diff project first-solution second-solution
cloudet measure export project dimensions.json
```

Use `--solution` with `faces`, `compare`, `build` or `export` to select a saved
adjustment. `faces`, `compare` and `build` record their results under
`objects/measure_results/`. The export uses `cloudet.export.measure` and includes
the solution, frame, selected geometry and measurement values with 1σ.

## Recipes

Bind aliases to object face IDs, then refer to the aliases in constructs and
measurements. The [examples](../../examples/recipes/README.md) show an intersection
and a distance. Offsets in mm follow the plane normal. Rotations in degrees
follow the right-hand rule around the specified line. Distances are unsigned.
A line parallel to a plane has an angle of 0° with that plane.

The optional `frame` identifies an `axis` line and an `origin` point. The frame
can supply aligned axes and planes to construction and measurement steps.
Survey coordinates are preserved. The display frame can also specify a
`yaw_line` or `yaw_plane` and `yaw_to` (`x`, `-x`, `y` or `-y`).
