"""Present constructions and their export selections in the shared catalogue."""

from enum import Enum

from PySide6.QtCore import Qt

from cloudet.data.survey.centre_size_recipe import NO_OPPOSITE_FACES, NOMINAL_SIZE_NOT_CHOSEN
from cloudet.gui.common.catalogue_rows import CatalogueCells
from cloudet.gui.common.record_items import RecordCell
from cloudet.gui.project_selection import ConstructionKey, FaceKey


_SHAPES = {"plane": "▱", "line": "―", "point": "•", "centre": "•", "distance": "↔", "angle": "∠"}
_NUMERIC = Qt.AlignRight | Qt.AlignVCenter
_UNIT_SPACE = "\u202f"  # Keep a value and its unit together in the compact columns.


class BuildSection(Enum):
    """The distinct branches of the saved Build outputs."""

    CONSTRUCTION = "Construction"
    DIMENSIONS = "Dimensions"


def measurement_values(values):
    """Format the components of a measured result."""
    return " / ".join(f"{value:,.3f}".replace("-", "−") for value in values)


def standard_error_text(values, units):
    """Describe the separate standard errors in their recorded units."""
    return " / ".join(f"{value:.1f} {unit}" for value, unit in zip(values, units)) if values else "—"


def requirement_note(requirement):
    """Explain which measurement limit applies to a length."""
    basis = {"one_scan": "within one scan", "across_scans": "across scans",
             "scan_and_photogrammetry": "scan and photogrammetry"}
    scope = requirement.get("scope")
    limit = requirement.get("limit_um")
    if limit is not None:
        return f"Limit: {limit:g} µm ({basis[scope]})."
    if scope == "photogrammetry_only":
        return "No scan limit: this dimension uses photogrammetry only."
    return ""


def build_catalogue_rows(rows, choices, marked, requirements, *, retained, editable):
    """Project the saved values and the export marks into the Build tree."""
    available = {row.identity for row in choices}
    measured = tuple(CatalogueCells(FaceKey(row.face_id), (None, None, None, _export_cell(row, marked, editable)))
                     for row in choices if row.face_id is not None)
    sections = {section: [] for section in BuildSection}
    for row in rows:
        if row.kind == "centre" and not row.values:
            continue
        export = _export_cell(row, marked, editable) if row.identity in available else None
        note = requirements.get(row.identity, {})
        section = BuildSection.DIMENSIONS if row.measurement else BuildSection.CONSTRUCTION
        sections[section].append(_construction_cells(row, export, note, retained))
    headings = tuple(CatalogueCells(section, (RecordCell(section.value, selectable=False), None, None, None), tuple(children))
                     for section, children in sections.items() if children)
    return (*measured, *headings)


def centre_notices(rows):
    """Describe missing face choices separately from failed centre calculations."""
    by_reason = {}
    for row in rows:
        if row.kind == "centre" and not row.values:
            by_reason.setdefault(row.warning, []).append(row.name)
    missing_inputs, warnings = [], []
    for reason, names in by_reason.items():
        notices = missing_inputs if reason in (NO_OPPOSITE_FACES, NOMINAL_SIZE_NOT_CHOSEN) else warnings
        notices.append(f"{', '.join(names)}: {reason}")
    return " · ".join(missing_inputs), tuple(warnings)


def _export_cell(row, marked, editable):
    return RecordCell(tooltip="Include in geometry export", checked=row.identity in marked,
                      checkable=editable, alignment=Qt.AlignCenter)


def _construction_cells(row, export, requirement, retained):
    colour = Qt.gray if retained else None
    name = f"{_SHAPES[row.kind]} {row.name}"
    sources = "From: " + ", ".join(row.sources) if row.sources else ""
    value = ""
    if row.measurement:
        value = f"{measurement_values(row.values)}{_UNIT_SPACE}{row.unit}" if row.values else "—"
    components = [f"{name.replace('_', ' ')}: {standard_error_text(errors, row.sigma_units)}"
                  for name, errors in row.uncertainty.items()]
    nominal = "Nominal dimension" if row.nominal else ""
    detail = "\n".join(filter(None, (row.warning, *components, nominal, row.relative_to, requirement_note(requirement))))
    return CatalogueCells(ConstructionKey(row.identity), (
        RecordCell(name, "\n".join(filter(None, (row.name, sources, row.warning))), colour=colour),
        RecordCell(value, tooltip="\n".join(filter(None, (value, detail))), alignment=_NUMERIC, colour=colour),
        RecordCell(combined_uncertainty_text(row), tooltip=detail, alignment=_NUMERIC, colour=colour),
        export,
    ))


def combined_uncertainty_text(row):
    """Show the largest combined standard uncertainty in each unit."""
    largest_by_unit = {}
    for sigma, unit in zip(row.uncertainty.get("combined", ()), row.sigma_units):
        largest_by_unit[unit] = max(sigma, largest_by_unit.get(unit, 0.0))
    separator = f"{_UNIT_SPACE}·{_UNIT_SPACE}"
    return separator.join(f"{sigma:.{0 if unit == 'µrad' else 1}f}{_UNIT_SPACE}{unit}"
                          for unit, sigma in largest_by_unit.items())
