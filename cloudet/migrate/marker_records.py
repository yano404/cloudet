"""Prepare older sticker observations for use after an explicit conversion."""

from cloudet.data.markers import MARKERS_VERSION, UNUSED_STICKER_NOTE


def migrate_markers_doc(doc: dict) -> dict | None:
    """``markers.json`` of version 1 or 2 as version 3 (None when it is current; ``cloudet migrate``).

    Those versions stored a sticker at the black print's height (or at the
    face): there is no silver-dot point to convert to, so each sticker is kept
    as not used, with a note, until a sticker export replaces it. Everything
    else (cones, other classes) is kept as it is.
    """
    if not isinstance(doc, dict):
        raise ValueError("markers.json: top level must be an object")
    version = int(doc.get("version", 1))
    if version >= MARKERS_VERSION:
        return None
    raw = doc.get("observations")
    if not isinstance(raw, list) or not all(isinstance(d, dict) for d in raw):
        raise ValueError("markers.json: 'observations' must be a list of objects (left as it is)")
    out = {**doc, "version": MARKERS_VERSION}
    obs = []
    for d in raw:
        if d.get("class") == "sticker" and UNUSED_STICKER_NOTE not in str(d.get("note", "")):
            note = f"version {version} sticker: not at its silver dot; {UNUSED_STICKER_NOTE}"
            old = str(d.get("note", ""))
            d = {**d, "use": False, "note": f"{note} ({old})" if old else note}
        elif d.get("class") == "sticker":
            d = {**d, "use": False}
        obs.append(d)
    out["observations"] = obs
    return out
