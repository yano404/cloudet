# Developer guide: how the code is put together

For changing or extending cloudet. The rules below are checked by tests where a test is named; the rest
are conventions the code follows.

## Layers

| Package | Holds | Depends on |
|---|---|---|
| `cloudet.core` | geometry and point-cloud primitives (planes, circles, cylinders, PLY I/O, neighbours) | numpy (optional GPU backend) |
| `cloudet.fit` | picking and fitting a face on a cloud | core |
| `cloudet.project` | the project on disk: groups, manifests, caches, `layout.py` (where each scan's phases live), the edit model (`model.py`) | core, fit |
| `cloudet.registration` | scans, markers, ICP edges, the adjustment, its checks and results | core, project |
| `cloudet.reduction` | recipes and their evaluation (per scan and across scans) | core, project, registration |
| `cloudet.ui` | the Qt window | everything above |
| `cloudet.cli` | the command line | everything; the window (`cloudet.app_window`) only inside the command that opens it |

Nothing below `ui` imports Qt. A computation the GUI shows has a CLI or library entry point and is tested
without Qt. `tests/test_layers.py` checks the table (lazy imports included); its one exception, with the
reason, is `project/schema.py` reading `registration.markers` to migrate an old markers file.

Every public function and class is used by cloudet itself (`tests/test_layers.py`). A helper only the
tests need (a fixture writer, a short reader, a test double, a reference implementation the code is
checked against) lives in `tests/support.py`; a feature nothing uses any more is deleted with its tests.

## Projects

Every project is a multi-scan project (a project of one scan too). `scans.json` lists the scans;
`scans/<scan>/` holds Mark's groups (the Register phase), `measure/<scan>/` the Measure phase,
`registration/` the markers, edges and adjustments, `reduction/` the recipes and results. Folder names come
from `cloudet.project.layout`; do not build them by hand. A folder of the older single-scan layout is not
read.

## The window

`CloudetAppWindow` is a small core (shared state and services) plus panels, one per job
(`groups_panel`, `scans_panel`, `registration_panel`, `review_panel`, `reduction_panel`, `measure_panel`,
`uv_panel`, …). A panel shows and collects; what it does to the project is a GUI-free function below `ui`
where it can be (the Reduce panel's import of a group's fit is `cloudet.reduction.bind`), and drawing in
the 3D view that is more than a few actors is a helper object of its own (`ui/reduction_overlays.py`).

- **State has one owner.** The edit state (groups, entities, the active one) is the model's
  (`ProjectModel`); the window follows its notifications. Each window attribute is written by one module
  (`test_each_window_attribute_has_one_writer_module`); the open cloud only through `_set_cloud` /
  `attach_to_cloud` (`test_open_cloud_has_one_owner`).
- **Panels do not call each other's internals.** A panel uses its own attributes, the window's public
  names (`status`, `guard`, `pump`, `project_root`, `open_scan`, `registration_doc`, `view_frame`,
  `get_group`, …) and other panels' public methods (`test_panels_use_only_their_own_attributes_on_self`).
- **Changes are announced, not pushed.** `win.signals` has `project_changed`, `registration_changed`,
  `open_scan_changed`, `reduction_changed`, `edit_state_changed`. A panel connects with
  `win.signals.listen(signal, slot)`; the state's owner emits with `win.signals.notify(signal)`. A
  listener's exception comes back to the notifier, so the action that changed the state fails visibly.
- **User actions run in `win.guard(fn)`.** It shows errors, refuses an action started while another is
  pumping, and renders the 3D view once per action. Long actions call `win.pump()` to keep the window
  painted (the only `processEvents`, `test_event_loop_is_pumped_only_through_the_input_gate`).
- **Background work** runs in worker threads that are children of the window and can stop; closing the
  window stops them first (`test_every_worker_thread_is_a_worker_that_can_stop`).
- **VTK views** are made with `cloudet.ui.qt_helpers.make_vtk_view(parent)` (never `QtInteractor`
  directly): it draws off screen under Qt's offscreen platform.

## Adding an observation kind to the adjustment

The solver (`registration.adjust.adjust`) knows no kind: each kind is a class in
`registration/observations.py` that answers the solver's questions.

| Method | Answers |
|---|---|
| `linearize(sol)` → `Linear(r, cols, J, weights, units)` | residuals, Jacobian columns, weight by variance class, the rows tested together |
| `classes()` | its variance classes: `(class, count, dof)` |
| `parents()` | a sub-class's class (variance held together) |
| `sightings()`, `ties(by_marker)`, `datum_scans(by_marker)` | which scans it links (connectivity, the datum) |
| `extra_width()`, `extra_names()`, `start(o, column)`, `update(delta)` | unknowns of its own (e.g. the photogrammetry's similarity) |
| `datum_motion(o)` | the frame it holds, if any |
| `report(sol, tests, Rg, ctx)` | its result (a dataclass with `to_doc()`) |
| `prediction_test(...)` | the exact leave-one-out test (left out, adjusted again) |

Places to touch:

1. `observations.py`: the class and its builder; add it to `build(...)`.
2. `adjust.adjust()`: one keyword argument for its inputs, passed to `build`.
3. `adjust.py`: its result dataclass with `to_doc()` (or reuse one).
4. `inputs.py`: read it from the project into `AdjustmentInputs`, and its "Use" switch
   (`OBSERVATION_KINDS`, `RegistrationParams.use_*`).
5. `loo.py`: how to leave one out of the inputs (the test itself is the kind's `prediction_test`).
6. `results.save_registration`: its list in `transforms.json`.
7. `tables.py` and the Registration dock: its tab or rows.
8. `tests/test_observation_frames.py`: add the kind to `_kinds()`: the answers must not depend on the
   fixed scan, the origin or the scans' own frames.

Frames: `registration/se3.py` has the conversions (`pose_in_shifted_frames`, `adjoint_of`,
`relative_pose_residual`, `shift_information`, …). Write residuals that do not depend on the frame and let
the frame test prove it.

## Tests

- `pytest` runs everything, the real-window scenarios included, with Qt's offscreen platform: nothing
  appears on the screen (see [Getting Started](../getting-started.md) for screenshots and what only a real
  window checks).
- A real-window scenario is any public function of `tmp` in `tests/app_scenarios.py`; the suite finds it.
  Drive the window the way the user does (choose the scan with `scans_panel.ms_choose`, press buttons,
  call the panels' public actions), then assert on the model and on disk.
- Test behaviour, not layout: no pixel or widget-geometry assertions (fonts and styles differ between
  offscreen and a Mac).
- Computations get unit tests without Qt; a frame or a weight that could be taken in the wrong frame gets
  a test that changes the frame.
