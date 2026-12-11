# cloudet

<p align="center">
  <img src="assets/cloudet-wordmark.svg" alt="cloudet" width="360">
</p>

Cloudet measures the positions and relative geometry of surfaces in 3D point clouds. A project may contain one scan or several. The measurement brings their surfaces and any photogrammetry points into one coordinate frame.

1. **Mark** fits planes and measures stickers in individual scans.
2. **Register** finds a shared pose for the scans of each device position and lets you review how well positions connect.
3. **Measure** combines the sources assigned to each object face, builds geometry and reports dimensions with uncertainty.

Start with [installation and project creation](getting-started.md), then follow the [GUI workflow](guide/gui.md). For scripts, see the [CLI reference](guide/cli.md). The [Measure guide](guide/measure.md) explains results, recipes and export.
