"""List, name and select saved registration solutions."""


from __future__ import annotations

from functools import partial

from html import escape

import numpy as np

from PySide6.QtCore import QItemSelectionModel, QModelIndex, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPalette, QTextDocument, QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QHeaderView,
    QLabel,
    QRadioButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.commands import command
from cloudet.gui.common.appearance import CAUTION_COLOUR, PROBLEM_COLOUR
from cloudet.data.files import project_writer
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.solutions import load_solutions
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.item_selection import ItemSelectionBinding
from cloudet.gui.common.record_items import RecordCell, RecordTreeModel, TreeRecord
from cloudet.gui.project_selection import SolutionKey
from cloudet.gui.register.solution_input_names import solution_input_names
from cloudet.data import solution_catalogue
from cloudet.register.solution_commands import use_in_measure
from cloudet.register.adjustment_inputs import PHOTO_REFERENCE
from cloudet.register.solution_comparison import left_out_text, uses_text

__all__ = ["SolutionsTab"]

ORANGE, GREY, RED = QColor(CAUTION_COLOUR), QColor(130, 130, 130), QColor(PROBLEM_COLOUR)
HEADERS = ("Measure", "solution", "cones", "stickers", "ICP", "photo", "cone\nshift", "frame")
NAME = 1  # the name's column
NAME_WIDTH = 100
INPUTS_MARK = Qt.UserRole + 3
_INPUT_TIPS = {"⚠": "Inputs changed since this solution was made.", "?": "Inputs were not recorded for this solution."}


class _SolutionName(QStyledItemDelegate):
    """Wrap the plain editable name and draw its optional input mark with its own colour."""

    def _document(self, option, index):
        mark = index.data(INPUTS_MARK) or ""
        selected = bool(option.state & QStyle.State_Selected)
        text_colour = option.palette.color(QPalette.HighlightedText if selected else QPalette.Text).name()
        mark_colour = (ORANGE if mark == "⚠" else GREY).name()
        prefix = f'<span style="color:{mark_colour}">{mark}</span> ' if mark else ""
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(option.font)
        wrap = QTextOption()
        wrap.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        doc.setDefaultTextOption(wrap)
        doc.setHtml(f'<span style="color:{text_colour}">{prefix}{escape(option.text)}</span>')
        doc.setTextWidth(self.parent().columnWidth(NAME) - 6)
        return doc

    def paint(self, painter, option, index):
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        doc = self._document(item, index)
        item.text = ""
        item.widget.style().drawControl(QStyle.CE_ItemViewItem, item, painter, item.widget)
        painter.save()
        painter.setClipRect(item.rect)
        painter.translate(item.rect.left() + 3, item.rect.top() + (item.rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()

    def sizeHint(self, option, index):
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        doc = self._document(item, index)
        return QSize(self.parent().columnWidth(NAME), int(np.ceil(doc.size().height())) + 4)


class SolutionsTab:
    def __init__(self, window):
        self.window = window
        self.compare_selected = command(window, "Compare the two", partial(window.guard, window.registration.compare),
                                        tip="What differs, how far each scan moved, whether what one leaves out agrees with it")
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        self.tree = QTreeView()
        tips = ("Measure uses this solution (choose another to switch).", "Double-click to rename. Select two to "
                "compare them, or one to compare it with the solution Measure uses.",
                "Uses cone observations.", "Uses sticker observations.", "Uses ICP overlaps.",
                "Uses photogrammetry observations.", "Allows cones to shift per device position.",
                "Reference frame of the solution: photogrammetry or the fixed scan.")
        self.model = RecordTreeModel(HEADERS, self.tree, header_help=tips)
        self.tree.setModel(self.model)
        self.tree_selection = ItemSelectionBinding(
            window.project_state, self.tree, key_types=SolutionKey,
            index_for=lambda key: self.solution_index(key.identity) if key is not None else QModelIndex(),
            key_for=lambda index: SolutionKey(index.data(Qt.UserRole)) if index.isValid() else None,
        )
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setMinimumSectionSize(0)
        self.tree.header().setSectionResizeMode(QHeaderView.Fixed)
        self.tree.setColumnWidth(NAME, NAME_WIDTH)
        self.tree.setItemDelegateForColumn(NAME, _SolutionName(self.tree))
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)  # the name only, by a double-click
        self.tree.doubleClicked.connect(self._edit_requested)
        self.model.edited.connect(self._name_edited)
        self.measure_group = QButtonGroup(self.tree)
        self.measure_group.setExclusive(True)
        self.radios: dict = {}
        self.tree.selectionModel().currentChanged.connect(self._selection_changed)
        self.tree.selectionModel().selectionChanged.connect(self._remember_solutions)
        lay.addWidget(self.tree, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        self.note.hide()
        lay.addWidget(self.note)
        self.solution_ids = ()
        self._reflecting = False
        self.sols = []
        self.names = {}

    def solution_index(self, identity, column=0):
        """Find the saved solution's row in Browser."""
        return self.model.index_for_branch(identity, column)

    def _edit_requested(self, index):
        if index.column() == NAME and index.flags() & Qt.ItemIsEditable:
            self.tree.edit(index)

    def _name_edited(self, identity, column, value, _role):
        if column == NAME:
            self.window.guard(partial(self._renamed, identity, value))

    def _selection_changed(self, index, _previous):
        if not self.model.presenting and not self._reflecting and index.isValid():
            self.window.guard(partial(self.selected, index))

    def _remember_solutions(self):
        if self.model.presenting or self._reflecting:
            return
        self.tree_selection.take_from_view()
        self._sync()

    def _choose_measure(self, solution, _checked=False):
        return self.window.guard(partial(self.choose_for_measure, solution))

    # ---------------------------------------------------------------- reading

    def shown(self) -> None:
        self.refresh()
        if self.window.register_panes.compare_view.pair is not None and self.window.register_panes.compare_view.isEnabled():
            self.window.register_panes.compare_view.show_arrows()

    def refresh(self, *, select: str | None = None) -> None:
        root = self.window.project_state.view.root
        try:
            self.sols = load_solutions(root)
            self.names = solution_catalogue.solution_names(root)
        except (OSError, ValueError, KeyError) as e:
            self.window.files.note_read_problem("Solutions", e)
            self.note.setText(f"the solutions cannot be read: {e}")
            self.note.show()
            return
        self.window.files.note_read_problem("Solutions", None)
        self.note.hide()
        used = solution_catalogue.measure_solution(root, self.sols)
        state = self.window.project_state
        if select is not None:  # a newly saved solution
            state.update_selection(SolutionKey, (SolutionKey(select),))
        primary = state.selection.first(SolutionKey)
        current_id = primary.identity if primary is not None else state.view.solution
        self.solution_ids = tuple(([ACTIVE_SOLUTION] if used == ACTIVE_SOLUTION else []) + [row.id for row in self.sols])
        records, selectable = self._solution_rows(root, used)
        self._remove_radios()
        self._reflecting = True
        try:
            self.model.present_branches(records)
            self._update_radios(used, selectable)
            self.used = used
            self.tree.resizeColumnToContents(0)
            for column in range(2, len(HEADERS)):
                self.tree.resizeColumnToContents(column)
            if primary is None:
                self.tree.selectionModel().setCurrentIndex(self.solution_index(current_id), QItemSelectionModel.NoUpdate)
            else:
                self.tree_selection.present_rows()
        finally:
            self._reflecting = False
        shown_id = (current_id or None) if self.solution_index(current_id).isValid() else None
        if self.window.project_state.view.solution != shown_id:
            self.window.files.select_solution(shown_id)
        self._sync()

    def _remove_radios(self):
        for identity in self.radios.keys() - set(self.solution_ids):
            radio = self.radios.pop(identity)
            self.measure_group.removeButton(radio)

    def _update_radios(self, used, selectable):
        self.measure_group.setExclusive(False)
        for identity in self.solution_ids:
            index = self.solution_index(identity)
            radio = self.tree.indexWidget(index)
            if radio is None:
                radio = QRadioButton()
                radio.setFocusPolicy(Qt.NoFocus)
                radio.clicked.connect(partial(self._choose_measure, identity))
                self.measure_group.addButton(radio)
                self.tree.setIndexWidget(index, radio)
            radio.setChecked(identity == used)
            radio.setEnabled(not self.window.files.read_only and identity in selectable)
            radio.setToolTip("Measure uses this solution (one at a time): choose another to switch"
                             if identity in selectable else "Measure needs a readable solution that has converged.")
            self.radios[identity] = radio
        self.measure_group.setExclusive(True)

    def _solution_rows(self, root, used):
        selectable = set()
        records = []
        for sid in self.solution_ids:
            doc = self.window.files.read_solution(sid, solutions=self.sols)
            if doc is None:
                name = RecordCell(solution_catalogue.solution_label(sid, self.names),
                                  "See the file warning in the status bar.", other_roles=((INPUTS_MARK, "⚠"),))
                cells = (RecordCell(), name, *(RecordCell() for _ in HEADERS[2:]))
                records.append(TreeRecord(sid, cells))
                continue
            if doc.get("converged") is not False:
                selectable.add(sid)
            sol = next((r for r in self.sols if r.id == sid), None)
            stale, changed = solution_catalogue.solution_stale(root, sol) if sol is not None else (False, [])
            stale, changed = self._position_staleness(doc, stale, changed)
            unknown = sol is None or sol.extra.get("inputs_unknown")
            mark = "⚠" if stale else "?" if unknown else ""
            params = doc.get("params") or {}
            used_kinds = doc.get("used_observations")
            if used_kinds is None:
                marks = {o.get("kind", "cone") for o in doc.get("observations", ())}
                fitted = {"cones": bool(marks - {"sticker"}), "stickers": "sticker" in marks,
                          "edges": any(e.get("used") for e in doc.get("edges", ())),
                          "photogrammetry": bool((doc.get("photogrammetry") or {}).get("points"))}
                used_kinds = {key: params.get(f"use_{key}", present) for key, present in fitted.items()}
            checks = ["✓" if used_kinds.get(k) else "" for k in ("cones", "stickers", "edges", "photogrammetry")]
            checks.append("✓" if params.get("cone_position_shifts") else "")
            ref = doc.get("reference") or {}
            frame = ("photo" if ref.get("kind") == PHOTO_REFERENCE else ref.get("scan") or
                     next((s for s, pose in (doc.get("scans") or {}).items() if pose.get("fixed")), "—"))
            holds = [label for key, label in (("hold_sticker_normal", "sticker normal"),
                    ("hold_sticker_tangent", "sticker in face"), ("hold_photogrammetry", "photogrammetry"))
                     if params.get("variance_components") and params.get(key)]
            details = (f"Uses: {uses_text(doc)}\nLeft out: {left_out_text(doc, sol)}"
                       f"\nHeld σ: {', '.join(holds) or '—'}")
            mark_tip = _INPUT_TIPS[mark] + "\n" if mark else ""
            name_tip = (f"{mark_tip}{sid or 'transforms.json'} · made "
                        f"{str((sol.created if sol else doc.get('created')) or '')[:16]} · double-click to name it"
                        f"\n{details}")
            font = QFont()
            font.setBold(sid == used)
            name = RecordCell(solution_catalogue.solution_label(sid, self.names), name_tip,
                              editable=not self.window.files.read_only, other_roles=((INPUTS_MARK, mark), (Qt.FontRole, font)))
            cells = (RecordCell(), name, *(RecordCell(check, details, alignment=Qt.AlignCenter) for check in checks),
                     RecordCell(frame, details))
            records.append(TreeRecord(sid, cells))
        return records, selectable

    def chosen(self) -> list:
        """Return the selected solutions that remain available for Compare."""
        keys = self.window.project_state.selection.of_type(SolutionKey)
        return [key.identity for key in keys if key.identity in self.solution_ids]

    def _sync(self) -> None:
        panes = self.window.register_panes
        if panes.tabs.currentWidget() is self.page:
            selected = self.chosen()
            if selected:
                focused = panes.window.project_state.selection.first(SolutionKey).identity
                self.card(focused if focused in selected else selected[0])
            else:
                panes.set_card("")
        panes.summary.sync_buttons()
        self.window.registration.sync_compare()

    # ---------------------------------------------------------------- the card

    def selected(self, index) -> None:
        """Show the adjustment of the solution row under the current focus."""
        sid = index.siblingAtColumn(0).data(Qt.UserRole)
        if self.tree.selectionModel().isSelected(index):
            keys = self.window.project_state.selection.of_type(SolutionKey)
            if SolutionKey(sid) in keys:
                self.window.project_state.update_selection(SolutionKey, keys, current=SolutionKey(sid))
        self.window.files.select_solution(sid)

    def card(self, sid) -> None:
        window = self.window
        root = window.project_state.view.root
        text = f"<b>{escape(solution_catalogue.solution_label(sid, self.names))}</b>"
        doc = window.files.read_solution(sid, solutions=self.sols)
        if doc is None:
            window.register_panes.set_card(text)
            return
        sol = next((r for r in self.sols if r.id == sid), None)
        stale, changed = solution_catalogue.solution_stale(root, sol) if sol is not None else (False, [])
        stale, changed = self._position_staleness(doc, stale, changed)
        if stale:
            text += (f"<br><span style='color:{CAUTION_COLOUR}'>Inputs changed since this solution was made: "
                     f"{escape(solution_input_names(changed))}.</span><br>"
                     "To use the current inputs, run Pre-check, then Adjust. This makes a new solution and keeps this one.")
        elif sol is None or sol.extra.get("inputs_unknown"):
            text += "<br>Inputs not recorded (made before inputs were recorded)."
        self.refresh_compare_command()
        actions = (self.compare_selected,) if self.compare_selected.isEnabled() else ()
        window.register_panes.set_card(text, actions)

    def refresh_compare_command(self):
        """Update the comparison offered for the selected, saved solutions."""
        registration = self.window.registration
        self.compare_selected.setEnabled(registration.can_compare() and not registration.busy())
        self.compare_selected.setText("Compare with in use" if len(self.chosen()) < 2 else "Compare the two")

    def _position_staleness(self, doc, stale, changed):
        if not self.window.project_state.view.scans.matches_position_bindings(doc.get("device_positions")) and "scans" not in changed:
            return True, [*changed, "device positions"]
        return stale, changed

    # ---------------------------------------------------------------- actions

    def _renamed(self, sid, value) -> None:
        self.window.files.require_editable()
        name = str(value).strip()
        root = self.window.project_state.view.root
        if name == self.names.get(sid, "") or name == solution_catalogue.solution_label(sid, self.names):
            return
        if not name:
            raise UserError("a solution's name cannot be empty (its id is shown when it has none)")
        try:
            solution_catalogue.check_solution_name(root, name, None if sid == ACTIVE_SOLUTION else sid)
            if sid == ACTIVE_SOLUTION:  # named: kept as a solution now
                sol = solution_catalogue.keep_in_use(root)
                if sol is None:
                    raise ValueError("the solution in use could not be kept")
                sid = sol.id
            solution_catalogue.rename_solution(root, sid, name)
        except (OSError, ValueError) as e:
            raise UserError(f"not renamed: {e}") from e
        finally:  # what is on the disk now, shown (a step that did happen before a failure included)
            self.names = solution_catalogue.solution_names(root)
            self.refresh()
            self.window.files.reload_registration()
        self.window.status(f"solution {sid} is called {name}", workspace="register")

    def choose_for_measure(self, sid: str) -> None:
        """A row's Measure radio chosen: that solution is used in Measure (transforms.json; the one before is kept
        in previous/ and as a solution)."""
        self.window.files.require_editable()
        if sid == getattr(self, "used", None):
            return
        root = self.window.project_state.view.root
        if sid == ACTIVE_SOLUTION:
            raise UserError("the solution in use is in use already")
        now = solution_catalogue.solution_label(self.used, self.names) if self.used is not None else "none"
        chosen = solution_catalogue.solution_label(sid, self.names)
        kept = "" if self.used is None else f' "{now}" was kept.'
        title = f'Choosing "{chosen}" for Measure …'
        self.window.status_now(title, workspace="register")
        read = self.window.files.prepare_registration_read()
        self.window.run_steps(title, self._switch_steps(root, sid, read, f'Measure now uses "{chosen}".{kept}'),
                              workspace="register")

    def _switch_steps(self, root, identity, read, message):
        try:
            registration = yield partial(_switch_registration, root, identity, read)
        except (OSError, ValueError) as error:
            self.refresh()
            self.window.status(f"Solution could not be changed: {error}", workspace="register")
            return
        self.window.files.publish_registration(registration)
        self.window.status(message, workspace="register", details="The active result is in registration/transforms.json. "
                           "The previous result is kept in Solutions and registration/previous/.")
        self.refresh()



def _switch_registration(root, identity, read):
    with project_writer(root):
        use_in_measure(root, identity)
        return read()
