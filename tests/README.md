# Test fixtures

[Run the suite offscreen](../docs/getting-started.md#running-the-full-test-suite).
Use the smallest fixture that exercises the behavior under test. Reuse these
builders when a case needs saved project records or more than one scan.

| Fixture module | Use it for |
| --- | --- |
| [adjustment_window_testbed.py](adjustment_window_testbed.py) | A Register window with computed overlaps, Pre-check, and saved adjustments |
| [face_gap_testbed.py](face_gap_testbed.py) | Plane comparison with known geometry, offsets and input points |
| [plane_storage_testbed.py](plane_storage_testbed.py) | Inspecting complete plane records and interrupted writes |
| [mark_export_testbed.py](mark_export_testbed.py) | Editing and saving stickers in Mark |
| [mark_face_testbed.py](mark_face_testbed.py) | Selecting and rendering a fitted face in Mark |
| [mark_model_testbed.py](mark_model_testbed.py) | Testing plane edits with an in-memory repository |
| [overlap_testbed.py](overlap_testbed.py) | Known scan poses and repeatable inputs for ICP or Adjust |
| [photo_network_testbed.py](photo_network_testbed.py) | Photogrammetry observations with known camera-frame and scan poses |
| [photo_testbed.py](photo_testbed.py) | A small project with photogrammetry, reference points and shared Qt fixtures |
| [reference_testbed.py](reference_testbed.py) | Observation networks for checking diagnostics and reference frames |
| [register_testbed.py](register_testbed.py) | Register object or overlap views, or opening a project window |
| [register_view_testbed.py](register_view_testbed.py) | Opening the photogrammetry sample in Register |
| [scan_project_testbed.py](scan_project_testbed.py) | Adding, opening and editing several scans in Mark |
| [sticker_testbed.py](sticker_testbed.py) | Synthetic sticker point clouds and observations |
| [survey_testbed.py](survey_testbed.py) | Measure results with known faces, sources and placements |

[window_actions.py](window_actions.py) drives user operations and waits for
observable results. [workspace_smoke_actions.py](workspace_smoke_actions.py)
holds the operations shared by the offscreen smoke scenarios. Use a focused test
for one behavior and the smoke scenario to cover moving through the workspaces
with one project open.
