<p align="center">
  <img src="docs/assets/cloudet-wordmark.svg" alt="cloudet" width="420">
</p>

# cloudet

English | [日本語](README.ja.md)

Cloudet measures the positions and relative geometry of surfaces in 3D point clouds. It records the source of each measurement and reports its uncertainty.

## Install and open

Use Python 3.10 or later. From the checkout, install the application with Open3D for overlap computation.

```bash
python -m pip install -e '.[open3d]'
cloudet version
cloudet
```

Choose **New Project** and select an empty folder. In **Mark**, use **Add scans** to add PLY point clouds. Cloudet references the files where they are. See [Getting Started](docs/getting-started.md) for installation options and test commands.

## Measure a project

1. **Mark** — open each scan, pick and fit its planes, and measure stickers where available. Review the residuals and use **Save All**.
2. **Register** — assign scans and cone observations to device positions. Use **Compute overlaps** when using ICP, then **Pre-check** and **Adjust**. Inspect the fit and **Review**. Save a solution and select it for Measure. Use **Objects** to assign Mark planes and photogrammetry points to the faces they describe.
3. **Measure** — in **Faces**, select a destination face and press **P** over a scan surface, or use **Find faces from photogrammetry**. In **Inspect**, review the fits and their uncertainty. In **Build**, construct geometry, measure distances or angles, then mark the rows to include and choose **Export geometry…**.

The [GUI guide](docs/guide/gui.md) walks through those steps. The [Measure guide](docs/guide/measure.md) explains source comparisons, recipes and exported values.

## Command line

```bash
cloudet convert scan_1.txt scan_2.txt -o clouds/
cloudet register project --adjust-only
cloudet measure faces project
cloudet measure build project
cloudet measure export project geometry.json
```

The registration example uses saved overlaps. The measurement commands use the faces assigned in the project. For a recipe with explicit face IDs, see [sample recipes](examples/recipes/). For other commands and options, see the [CLI reference](docs/guide/cli.md).
