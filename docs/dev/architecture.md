# Architecture

Cloudet separates point and pose calculations, persistent project data, the three workspaces, and their presentation. A calculation can be called by the CLI or tested without a window.

| Package | Role |
|---|---|
| `cloudet.core` | Point-cloud I/O, spatial queries, geometry, fitting and coordinate transforms |
| `cloudet.data` | Project state, typed records, validated reads, transactions, file layout and caches |
| `cloudet.mark` | Picking and fitting scan features, plane edits and sticker export |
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

### From Mark planes to measured quantities

- Mark records the plane and the original scan vertex numbers used by the fit. A Measure face owns its assigned Mark planes, Picks and photogrammetry points. Fit regions and exclusions limit the calculation while the assignment stays available for later edits.
- Measure's **Faces** fills available scan regions from photogrammetry and allows a Pick in the selected face. The survey reads those inputs and the chosen adjustment. **Inspect** uses the full fit support for its findings and displays residuals and source comparisons.
- Register and Measure pass a `SurfaceReview` to the same plots. Each supplies its own reference and source values. The shared section calculations use local millimetre coordinates and show heights in micrometres.
- **Build** uses the recorded face estimates to construct geometry and propagate uncertainty. The GUI and CLI publish the same geometry and quantity records.

For API entry points, start with [Core](../api/core.md), [Data](../api/data.md), [Mark](../api/mark.md), [Register](../api/register.md) or [Measure](../api/measure.md). See [Getting Started](../getting-started.md#running-the-full-test-suite) for offscreen tests.

## Window ownership

| Owner | State |
|---|---|
| Project window | One project view, the shared menus, active workspace, dock layouts, one placed viewport and one worker queue |
| Project state | Published settings, scans, active pose, unsaved adjustment, selection keys and request identities |
| Workspace | The current edit or selection, its dock contents and its presentation of the shared viewport |
| Job queue | Running workers, requests waiting for a lane, delivery guards and recent results keyed by their inputs |
| Mac preferences | Display and performance settings for this Mac, independent of project files |

A **scan** is a point cloud in its exported frame. A device **position** groups scans taken from one setup. An **adjustment** estimates poses from observations, and a saved **solution** records that adjustment and its inputs. A measured **object** has named **faces**. Each face has one or more **sources**, such as a marked plane, photo points or a set of picked scan points. A survey result records the geometry, uncertainty and construction made from those sources.

## Choosing a work boundary

| Use | When to use it |
|---|---|
| `window.guard` | A user action that reads or edits on the GUI thread. It reports refusals at the window boundary and blocks conflicting input during an edit. |
| `job_queue.submit` | A named calculation, such as Adjust or finding the faces of the selected overlap. The queue can report its progress, refuse a duplicate start or reuse a result for the same inputs. |
| `job_queue.latest` | A loader or view that owns a request lane, such as the placed viewport loading points. It holds only the newest waiting request and validates the inputs again on delivery. |
| `window.run_steps` and `WorkSequence` | An edit that waits for dependent computations or dialogs. The generator yields each worker step and resumes on the GUI thread with input ownership and revision checks. |

Named calculations use the same request-lane rules as view-owned reads. Either can begin when a selection changes.
Every worker callback receives one `JobContext`. The callback may query `cancelled()` and report counts with
`report_progress(done, total)`. A request lane checks the same input revision before showing partial and final results.


## Shared edits and selections

- Register and Measure draw a Mark plane from the same saved outline and invoke the same assignment command. The command checks the selected plane's saved version before changing its object face. Register updates the catalogue scene. Measure also refits affected results.
- The Objects scene uses the active alignment for the tree, the photograph-to-sticker lines and confirmation of a new pair. Moving photo points between faces does not depend on whether Adjust uses those points. Use and exclusion are checked when a pair is saved.
- The Pre-check diagram, Positions, Observations and Review share one overlap and face identity. The last diagram and table are disabled together while their input versions are out of date.
- The opening used by Inspect and Mark compares locally fitted planes over the points observed on either side. A Merge preview prepares each supported face once, then uses the same fit and covariance across its pairwise comparisons.
- Re-exporting stickers checks the old and new dot coordinates to retain use and exclusions. Refit can retain a name for the same physical sticker when its centre moves by less than its radius.
- A saved edit registers its guarded inverse with Edit › Undo. Inspection's face controls use the same history. An inverse checks the affected records and is removed from the history after it is saved.
- A worker that accesses project records declares `JobAccess.PROJECT_RECORDS`. These workers and the steps of a project operation run in request order. Display preparation that does not read or write those records can run independently.
