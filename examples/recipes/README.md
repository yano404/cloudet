# Measure recipes

Replace the `face_id` entries with the saved object face IDs in your project,
then run:

```bash
cloudet measure build <project> --recipe recipe.json
```

| Recipe | Construction |
|--------|--------------|
| [`tracker_planes.json`](tracker_planes.json) | Offset two planes, intersect them as a line, and find its intersection with a third plane. |
| [`face_baseline.json`](face_baseline.json) | Construct two corners from object faces and measure their distance. |

See the [Measure guide](../../docs/guide/measure.md).
