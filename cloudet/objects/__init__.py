"""The project's things as data (layout design: Mark / Register / Measure): objects → faces → sources, the
reference points (cones) and the records of runs. GUI-independent; ``cloudet objects`` shows them.

- :mod:`.names` — the photogrammetry names (Z + symbol + face direction + numbers) and the symbol table.
- :mod:`.model` — objects, faces and their sources (``objects/objects.json``); renames, moves and splits
  with where each hand-made change came from.
- :mod:`.photo` — objects and faces made from the photogrammetry names, with the stepped faces' proposals.
- :mod:`.assign` — Mark's faces given to a face by their stickers; where a Measure P goes; the union of picks.
- :mod:`.references` — the reference points (``objects/references.json``; ``cones_import.csv`` read as is).
- :mod:`.solutions` — a solution's record of its inputs' versions, and whether they changed since.
- :mod:`.legacy_view` — read-only compatibility for the old Register browser.
- :mod:`.project` — all of the above for a project folder, read only (the CLI).
"""
