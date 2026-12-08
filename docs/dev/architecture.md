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

The CLI opens `cloudet.app2.window.NewWindow` for a project. Its Register workspace coordinates the
Browser, observations, solutions, and adjustment workers. Mark uses shared controls in `cloudet.ui` through
`MarkHost`. The project model owns the editing state, and the host follows its notifications. The
calculation and persistence modules below the UI can be used from the CLI.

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

- `pytest` runs the suite offscreen, including the smoke test in `tests/test_newgui_touch.py`.
  Drive the window through its controls and check the model and files affected by the action.
- Test behaviour, not layout: no pixel or widget-geometry assertions (fonts and styles differ between
  offscreen and a Mac).
- Computations get unit tests without Qt; a frame or a weight that could be taken in the wrong frame gets
  a test that changes the frame.
