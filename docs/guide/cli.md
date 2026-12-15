# CLI reference

Run `cloudet COMMAND --help` for options. The examples assume a project folder named `project`.

## Open the application

```bash
cloudet
cloudet project
cloudet project --cloud clouds/scan_1.ply
```

Without arguments, Cloudet opens the project chooser. Giving a folder opens that project, creating it if missing. `--cloud FILE` adds or opens that PLY as a scan. `--pcd` is an alias.

## Prepare point clouds

```bash
cloudet convert scan_1.txt scan_2.txt -o clouds/
cloudet cache project --scan scan_1
```

`convert` streams text rows of x, y and z into double-precision PLY files. It detects comma, tab, semicolon and whitespace separators; use `--delimiter` to specify one. With one input, `-o` can name a PLY file. Existing PLYs are skipped unless you use `--force`.

`cache` prepares display points and pick indexes. Repeat `--scan` to choose multiple scans, or omit it for every scan. Use `--force` to rebuild existing caches.

## Register

```bash
cloudet register project
cloudet register project --adjust-only
cloudet register project --report registration-report.txt
```

The first command computes eligible overlaps by ICP, reusing results where possible, then adjusts the network. The second skips ICP and requires up-to-date overlaps when ICP is enabled. Use `--force` to recompute them. The report command reads a saved adjustment, writes text and a companion JSON, and can compute diagnostic comparisons without replacing the adjustment. The project stores the current poses and covariance in `registration/transforms.json` and `registration/covariance.npz`.

| Option | Effect |
|---|---|
| `--reference SCAN` or `--reference photogrammetry` | Set the reference frame for this run |
| `--no-cones`, `--no-stickers`, `--no-edges`, `--no-photogrammetry` | Leave out the corresponding observation kind |
| `--exclude-photogrammetry OBJECTS` | Leave out points assigned to a comma-separated list of object names |
| `--exclude-edge SCAN-SCAN` | With `--adjust-only` or `--force`, leave out an overlap in this run; repeat for more pairs |
| `--leave-out-undetermined` | Adjust only the parts with determined poses |
| `--sticker-sigma-normal MM`, `--sticker-sigma-tangent MM` | Override starting sticker noise |
| `--hold-sticker-normal`, `--hold-sticker-tangent` | Keep that noise fixed; the corresponding `--no-hold-…` flags let it be estimated |
| `--check` | Run leave-one-out checks against the saved adjustment and its inputs |
| `--restore-previous` | Swap the current adjustment and the one before the last Adjust |

Use the [registration guide](registration.md) to prepare observations. When the project is open in the GUI, close it before running a CLI command that writes project records.

### Leave out an overlap

```bash
cloudet edge-exclusions project list
cloudet edge-exclusions project add scan_1-scan_2 --reason "Only one shared plane"
cloudet edge-exclusions project remove scan_1-scan_2
```

The reason and date are stored with the decision. The decision applies to subsequent adjustments and leaves the computed overlap available for inspection. A saved adjustment retains the set of overlaps it used.

### Photogrammetry

```bash
cloudet photogrammetry project import points.csv --units mm
cloudet photogrammetry project match
```

Import reads named coordinates and optional uncertainties. Run an initial adjustment before matching. Use `match --pair S001=P1 S002=P2 S003=P3` with at least three suitable, non-collinear pairs to start from known correspondences. `compare-centres` requires matched sticker observations with both rim and detection estimates. It compares them against the matched points and accepts `--json FILE`.

## Measure

```bash
cloudet objects project
cloudet measure faces project
cloudet measure compare project --face f0001
cloudet measure build project --recipe recipe.json
cloudet measure diff project s0001 s0002
cloudet measure export project geometry.json
```

| Command | Prerequisite and result |
|---|---|
| `objects` | Lists the project's objects, faces and assigned sources |
| `measure faces` | Fits the assigned sources in the selected solution and reports plane uncertainty |
| `measure compare` | Compares source fits within each face; use `--face` to report just one |
| `measure build` | Fits faces, evaluates the saved or supplied recipe and records the constructed geometry and quantities |
| `measure diff` | Reads recorded results for both saved solutions and compares common quantities |
| `measure export` | Writes geometry and a companion summary. Repeat `--item ID` to limit the output to marked quantities, or add `--aligned` to include aligned coordinates |

For `faces`, `compare`, `build` and `export`, omit `--solution` to use the current adjustment, or supply the ID or name of a saved solution. After input changes, rebuild before exporting.

## Inspect saved registration and files

| Command | Purpose |
|---|---|
| `check-overlap` | Compare registered clouds in local blocks. Choose `--pair A B` or `--all-edges`, and give an output directory with `--out`. |
| `face-gap` | Evaluate a local surface gap at a registered pick. Supply `--scan`, `--at`, `--view-dir`, `--scans` and `--out` for a plot and data. |
| `evaluate-faces` | Report the relative uncertainty of saved Mark planes using the adjustment. Use `--json FILE` to save the full report. |
| `migrate` | Convert saved Mark planes, project records and operation history. Start with `cloudet migrate project --dry-run`. |
| `version` | Print the installed version. |

JSON exports have a `cloudet.export.*` format, version, units, creation time and inputs. The result is under `body`.
