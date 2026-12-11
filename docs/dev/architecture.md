# Architecture

Cloudet separates point and pose calculations, persistent project data, the three workspaces, and their presentation. A calculation can be called by the CLI or tested without a window.

| Package | Role |
|---|---|
| `cloudet.core` | Point-cloud I/O, spatial queries, geometry, fitting and coordinate transforms |
| `cloudet.data` | Project state, typed records, validated reads, transactions, file layout and caches |
| `cloudet.mark` | Picking and fitting scan features, group edits and sticker export |
| `cloudet.register` | Observations, overlaps, adjustment and diagnostic comparisons, and assignment of Mark planes or photo points |
| `cloudet.measure` | Face fitting and source comparison, geometry construction, uncertainty propagation and quantity export |
| `cloudet.gui` | Windows, workspaces, shared views and dispatch of user operations |
| `cloudet.cli` | Argument parsing and dispatch to application or project operations |

## Dependencies

Read the dependency direction from left to right as “provides services to”:

```text
core → data → mark → register → measure → gui
```

Each package can use packages to its left. Calculation and data modules do not import GUI widgets. The CLI calls the operations directly; it imports GUI code when launching a window. `tests/test_layers.py` checks these boundaries.

## State and records

The project state owns the current input view. Persistent formats and record versions are defined in `data.formats` and `data.records`. Multi-file edits use data-layer project writers so a partial publication can be recovered. File locations are defined by the data layer. Project caches may be regenerated; source point clouds and manual decisions are inputs.

An adjustment records the inputs and exclusions that produced it, including the device positions. Transforms and covariance are read as a matched pair. Measure records the solution and inputs used by each fit or construction. Consumers use the data layer to load or validate these records.

## Computation and views

- Mark identifies features in exported scan coordinates and records their support points and fitted parameters.
- Register calculates poses, pose uncertainty and observation residuals, and expresses them in a chosen reference frame. Its Review operations compare surfaces in the common frame.
- Measure uses the active or explicitly selected solution to fit object faces from their sources. A recipe constructs geometry and quantities with propagated uncertainty. A display frame can be changed independently of the saved survey frame.
- `gui.common` provides shared presentation and interaction. `gui.mark`, `gui.register` and `gui.measure` own their workspace-specific views and actions.

For API entry points, start with [Core](../api/core.md), [Data](../api/data.md), [Mark](../api/mark.md), [Register](../api/register.md) or [Measure](../api/measure.md). See [Getting Started](../getting-started.md#running-the-full-test-suite) for offscreen tests.
