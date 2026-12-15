# Architecture

Cloudet separates point and pose calculations, persistent project data, the three workspaces, and their presentation. A calculation can be called by the CLI or tested without a window.

| Package | Role |
|---|---|
| `cloudet.core` | Point-cloud I/O, spatial queries, geometry, fitting and coordinate transforms |
| `cloudet.data` | Project state, typed records, validated reads, transactions, file layout and caches |
| `cloudet.surfaces` | Sample and combine registered face regions, match Mark surfaces to objects and propose face levels |
| `cloudet.mark` | Picking and fitting scan features, plane edits and sticker export |
| `cloudet.register` | Observations, overlaps, adjustment, and diagnostic comparisons |
| `cloudet.measure` | Face fitting and source comparison, geometry construction, uncertainty propagation and quantity export |
| `cloudet.migrate` | Explicit project format and Mark record conversion, with recovery copies |
| `cloudet.gui` | Windows, workspaces, shared views and dispatch of user operations |
| `cloudet.cli` | Argument parsing and dispatch to application or project operations |

## Dependencies

Read the dependency direction from left to right as “provides services to”:

```text
core → data → surfaces → mark, register, measure → gui, cli
                          mark → register (sticker export diagnostics)
```

Each workspace can use Core, Data and Surfaces. Register also uses Mark’s sticker calculations to diagnose export. The conversion tools use Core and Data. The GUI asks those tools for the opening notice, and regular record readers depend only on the data layer's availability check. Calculation and data modules do not import GUI widgets. The CLI calls the operations directly; it imports GUI code when launching a window. `tests/test_layers.py` checks these boundaries.

## State and records

The project state owns the current input view. Persistent formats and record versions are defined in `data.formats` and `data.records`. Multi-file edits use data-layer project writers so a partial publication can be recovered. File locations are defined by the data layer. Project caches may be regenerated; source point clouds and manual decisions are inputs.

An adjustment records the inputs and exclusions that produced it, including the device positions. Transforms and covariance are read as a matched pair. Measure records the solution and inputs used by each fit or construction. Consumers use the data layer to load or validate these records.

### Saved actions and derived records

The inputs include the scan point files, photogrammetry measurements, saved Mark planes and an adjustment. The project keeps its ordered actions in `operations.json`. Each action has a permanent identity, a kind, the identities it targets or creates, and the values needed to apply it. `project.seed` captures the initial state when the first action is saved. Explicit imported values can be recorded as project inputs. Opening a project reads its files; conversion is an explicit operation.

Use `data.operations.operation_updates.record_operation` to create an action and `publish_project_actions` to save it alongside the files it changes. Use `publish_operations` when the operation already read the history and needs to publish against that version. Both paths commit their changes under the project writer and roll back a partial update.

`data.operations.operation_replay.replay_operations` applies the effective operations in order. The object catalogue, Build recipe, photo table, sticker matches and individual observation decisions use replay to restore their state. Position edits use `register.position_history`. Cone imports, moves and decisions on individual readings use the same projection of the recorded readings. Undo checks the affected fields against the recorded result and keeps unrelated scans, assignments and readings. Saved Register calculations keep the input versions for comparison with the current project.

Build records the command, its result or target ID and the operands and values the operator chose. The command definition in `data.survey.build_commands` supplies both recipe replay and the worksheet used to edit a Timeline row. Load recipe records one complete recipe. Project conversion resolves older recipe differences to commands and refreshes survey input receipts when the recipe values are preserved.

Find records the selected faces and calculation inputs. It stores point regions and the index that gives the Timeline its face count under the result key. If the first explicit Find replaces an acquisition, the history retains that earlier result as an input so Undo can restore it. A solution's automatic Find can inherit an edited selection from another solution and become outdated when that selection changes. Result keys use the calculation kind, its values, its input versions and its calculation version. Measure uses the same fit, comparison and assembly sequence for a saved run, a Build edit and a Timeline preview. A preview reads the recorded state at the selected step without publishing it.

Edit › Undo selects the latest action. For an undoable action, it appends an Undo record referring to that action and rebuilds the affected state under the project writer. Edit, Suppress and Delete in the Measure Timeline also append records referring to an earlier action. The action keeps its identity, so dependent operations can still refer to it. Replay reports any action whose operands have become unavailable. Mark's unsaved edits stay in the shared in-memory history until Save.

## Computation and views

- Mark identifies features in exported scan coordinates and records their support points and fitted parameters.
- Register calculates poses, pose uncertainty and observation residuals, and expresses them in a chosen reference frame. Its Review operations compare surfaces in the common frame.
- Measure uses the active or explicitly selected solution to fit object faces from their sources. A recipe constructs geometry and quantities with propagated uncertainty. A display frame can be changed independently of the saved survey frame.
- `gui.common` provides shared presentation and interaction. `gui.mark`, `gui.register` and `gui.measure` own their workspace-specific views and actions.

### From Mark planes to measured quantities

- A Mark **Plane** is a fit in one exported scan and retains its original scan vertex numbers. A Measure **Face** belongs to an object and owns assignments to Mark planes, Picks and photogrammetry points. Fit regions and exclusions limit the calculation while the assignment stays available for later edits.
- Register and Measure collect face regions through `cloudet.surfaces` in the common frame. `OverlapFaceSamples` holds the sample grid and its basis for comparison, independent of the object catalogue.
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

Named calculations pass `JobOptions` with their input version, adoption checks and reporting. View-owned reads pass `RequestOptions` for their request lane. Both use the same request ordering. Either can begin when a selection changes.
Every worker callback receives one `JobContext`. The callback may query `cancelled()` and report counts with
`report_progress(done, total)`. A request lane checks the same input revision before showing partial and final results.


## Shared edits and selections

- Register and Measure draw a Mark plane from the same saved outline and invoke the same assignment command. The command checks the selected plane's saved version before changing its object face. Register updates the catalogue scene. Measure also refits affected results.
- The Objects scene uses the active alignment for the tree, the photograph-to-sticker lines and confirmation of a new pair. Moving photo points between faces does not depend on whether Adjust uses those points. Use and exclusion are checked when a pair is saved.
- The Pre-check diagram, Positions, Observations and Review share one overlap and face identity. The last diagram and table are disabled together while their input versions are out of date.
- The opening used by Inspect and Mark compares locally fitted planes over the points observed on either side. A Merge preview prepares each supported face once, then uses the same fit and covariance across its pairwise comparisons.
- Re-exporting stickers checks the old and new dot coordinates to retain use and exclusions. Refit can retain a name for the same physical sticker when its centre moves by less than its radius.
- A worker that accesses project records declares `JobAccess.PROJECT_RECORDS`. These workers and the steps of a project operation run in request order. Display preparation that does not read or write those records can run independently.

## Entry points by operation

| Operation | Start here |
|---|---|
| Mark plane tree commands and residual fit | `gui.mark.plane_tree_edits`, `gui.mark.plane_view`, `gui.mark.plane_edits` |
| Register catalogue and photo pairing | `gui.register.object_actions`, `gui.register.object_scene_edits`, `gui.register.sticker_pair_edits` |
| Adjust and Review | `gui.register.commands`, `register.adjust`, `gui.register.review_operations` |
| Measure assignments, inspection and results | `gui.measure.catalogue_loading`, `gui.measure.face_search`, `gui.measure.inspection_edits`, `gui.measure.build_operations` |
| Restoring a project edit | `gui.common.edit_history`, `gui.project_undo`, `data.operations.operation_replay` |
| Explicit conversion of earlier records | `migrate.mark_plane_conversion`, `migrate.project_formats` |
