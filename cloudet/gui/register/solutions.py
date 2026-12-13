"""List, name and select saved registration solutions."""


from __future__ import annotations

from functools import partial

from html import escape

import numpy as np

from PySide6.QtCore import QItemSelectionModel, QSize, Qt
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
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.appearance import CAUTION_COLOUR, PROBLEM_COLOUR
from cloudet.data.files import project_writer
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.solutions import load_solutions
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.item_selection import select_rows
from cloudet.gui.common.tree_updates import rebuild_tree
from cloudet.gui.project_selection import SolutionKey
from cloudet.data import solution_catalogue
from cloudet.register.solution_commands import use_in_measure
from cloudet.register.adjustment_inputs import PHOTO_REFERENCE
from cloudet.register.solution_comparison import left_out_text, uses_text

__all__ = ["SolutionsTab"]

ORANGE, GREY, RED = QColor(CAUTION_COLOUR), QColor(130, 130, 130), QColor(PROBLEM_COLOUR)
HEADERS = ("Measure", "solution", "cones", "stickers", "ICP", "photo", "cone\nshift", "frame")
NAME = 1  # the name's column
NAME_WIDTH = 100
INPUTS_MARK = Qt.UserRole + 1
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
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(list(HEADERS))
        for col, tip in enumerate(("Measure uses this solution (choose another to switch).", "Double-click to rename. Select two to "
                                   "compare them, or one to compare it with the solution Measure uses.",
                                   "Uses cone observations.", "Uses sticker observations.", "Uses ICP overlaps.",
                                   "Uses photogrammetry observations.", "Allows cones to shift per device position.",
                                   "Reference frame of the solution: photogrammetry or the fixed scan.")):
            self.tree.headerItem().setToolTip(col, tip)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setMinimumSectionSize(0)
        self.tree.header().setSectionResizeMode(QHeaderView.Fixed)
        self.tree.setColumnWidth(NAME, NAME_WIDTH)
        self.tree.setItemDelegateForColumn(NAME, _SolutionName(self.tree))
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)  # the name only, by a double-click
        self.tree.itemDoubleClicked.connect(self._edit_requested)
        self.tree.itemChanged.connect(self._name_edited)
        self.measure_group = QButtonGroup(self.tree)
        self.measure_group.setExclusive(True)
        self.radios: dict = {}
        self.tree.currentItemChanged.connect(self._selection_changed)
        self.tree.itemSelectionChanged.connect(lambda: self.window.guard(self._remember_solutions))
        lay.addWidget(self.tree, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        self.note.hide()
        lay.addWidget(self.note)
        self.items: dict = {}
        self.sols = []
        self.names = {}

    def _edit_requested(self, item, column):
        return self.window.guard(partial(self._edit, item, column))

    def _name_edited(self, item, column):
        return self.window.guard(partial(self._renamed, item, column))

    def _selection_changed(self, item, _previous):
        return self.window.guard(partial(self.selected, item))

    def _remember_solutions(self):
        current = self.tree.currentItem()
        primary = SolutionKey(current.data(0, Qt.UserRole)) if current is not None else None
        keys = tuple(SolutionKey(item.data(0, Qt.UserRole)) for item in self.tree.selectedItems())
        self.window.project_state.update_selection(SolutionKey, keys, current=primary)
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
        t = self.tree
        with rebuild_tree(t):
            self.items = {}
            ids = ([ACTIVE_SOLUTION] if used == ACTIVE_SOLUTION else []) + [r.id for r in self.sols]
            selectable = self._populate_rows(root, ids, used)
            for b in self.measure_group.buttons():
                self.measure_group.removeButton(b)
            self.radios = {}
            for sid, it in self.items.items():
                rb = QRadioButton()
                rb.setToolTip("Measure uses this solution (one at a time): choose another to switch")
                rb.setChecked(sid == used)
                rb.setFocusPolicy(Qt.NoFocus)  # a key never moves the choice: only a click changes the file
                rb.setEnabled(not self.window.files.read_only and sid in selectable)
                if sid not in selectable:
                    rb.setToolTip("Measure needs a readable solution that has converged.")
                rb.clicked.connect(partial(self._choose_measure, sid))
                self.measure_group.addButton(rb)
                t.setItemWidget(it, 0, rb)
                self.radios[sid] = rb
            self.used = used
            t.resizeColumnToContents(0)
            for c in range(2, len(HEADERS)):
                t.resizeColumnToContents(c)
            current = self.items.get(current_id)
            if current is not None:
                t.setCurrentItem(current, 0, QItemSelectionModel.NoUpdate)
            select_rows(t.selectionModel(), (t.indexFromItem(self.items[sid]) for sid in self.chosen()))
        shown_id = (current_id or None) if current is not None else None
        if self.window.project_state.view.solution != shown_id:
            self.window.files.select_solution(shown_id)
        self._sync()

    def _populate_rows(self, root, ids, used):
        selectable = set()
        for sid in ids:
            doc = self.window.files.read_solution(sid, solutions=self.sols)
            if doc is None:
                it = QTreeWidgetItem(["", solution_catalogue.solution_label(sid, self.names)])
                it.setData(NAME, INPUTS_MARK, "⚠")
                it.setToolTip(NAME, "See the file warning in the status bar.")
                it.setData(0, Qt.UserRole, sid)
                self.tree.addTopLevelItem(it)
                self.items[sid] = it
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
            it = QTreeWidgetItem(["", solution_catalogue.solution_label(sid, self.names), *checks, frame])
            it.setData(0, Qt.UserRole, sid)
            it.setData(NAME, Qt.UserRole, self.names.get(sid, ""))  # the name as saved (an edit refused: back to it)
            it.setData(NAME, INPUTS_MARK, mark)
            if not self.window.files.read_only:
                it.setFlags(it.flags() | Qt.ItemIsEditable)
            holds = [label for key, label in (("hold_sticker_normal", "sticker normal"),
                    ("hold_sticker_tangent", "sticker in face"), ("hold_photogrammetry", "photogrammetry"))
                     if params.get("variance_components") and params.get(key)]
            details = (f"Uses: {uses_text(doc)}\nLeft out: {left_out_text(doc, sol)}"
                       f"\nHeld σ: {', '.join(holds) or '—'}")
            mark_tip = _INPUT_TIPS[mark] + "\n" if mark else ""
            it.setToolTip(NAME, f"{mark_tip}{sid or 'transforms.json'} · made "
                                f"{str((sol.created if sol else doc.get('created')) or '')[:16]} · double-click to name it"
                                f"\n{details}")
            for col in range(2, len(HEADERS)):
                it.setToolTip(col, details)
                if col < 7:
                    it.setTextAlignment(col, Qt.AlignCenter)
            if sid == used:
                f = QFont()
                f.setBold(True)
                it.setFont(NAME, f)
            self.tree.addTopLevelItem(it)
            self.items[sid] = it
        return selectable

    def chosen(self) -> list:
        """Return the selected solutions that remain available for Compare."""
        keys = self.window.project_state.selection.of_type(SolutionKey)
        return [key.identity for key in keys if key.identity in self.items]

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

    def selected(self, item) -> None:
        sid = None if item is None else item.data(0, Qt.UserRole)
        if sid is None:
            return
        if item.isSelected():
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
                     f"{escape(', '.join(changed))}.</span><br>"
                     "To use the current inputs, run Pre-check, then Adjust. This makes a new solution and keeps this one.")
        elif sol is None or sol.extra.get("inputs_unknown"):
            text += "<br>Inputs not recorded (made before inputs were recorded)."
        buttons = []
        if window.registration.can_compare() and not window.registration.busy():
            buttons.append(("Compare with in use" if len(self.chosen()) < 2 else "Compare the two",
                            lambda: window.registration.compare(), "What differs, how far each scan moved, whether what one leaves "
                                                   "out agrees with it"))
        window.register_panes.set_card(text, buttons)

    def _position_staleness(self, doc, stale, changed):
        if not self.window.project_state.view.scans.matches_position_bindings(doc.get("device_positions")) and "scans" not in changed:
            return True, [*changed, "device positions"]
        return stale, changed

    # ---------------------------------------------------------------- actions

    def _edit(self, item, col) -> None:
        if col == NAME and item is not None:
            self.tree.editItem(item, NAME)

    def _renamed(self, item, col) -> None:
        """A name edited in its cell: saved; a name taken (or refused otherwise) is said and the cell goes back. The
        one in use without a record gets a record first (it becomes a solution, named so)."""
        self.window.files.require_editable()
        if col != NAME:
            return
        sid = item.data(0, Qt.UserRole)
        new = item.text(NAME).strip()
        before = item.data(NAME, Qt.UserRole) or ""
        root = self.window.project_state.view.root
        if new == before or new == solution_catalogue.solution_label(sid, self.names):
            return

        def back():
            self.tree.blockSignals(True)
            item.setText(NAME, solution_catalogue.solution_label(sid, self.names))
            self.tree.blockSignals(False)

        if not new:
            back()
            raise UserError("a solution's name cannot be empty (its id is shown when it has none)")
        try:
            solution_catalogue.check_solution_name(root, new, None if sid == ACTIVE_SOLUTION else sid)
            if sid == ACTIVE_SOLUTION:  # named: kept as a solution now
                sol = solution_catalogue.keep_in_use(root)
                if sol is None:
                    raise ValueError("the solution in use could not be kept")
                sid = sol.id
            solution_catalogue.rename_solution(root, sid, new)
        except (OSError, ValueError) as e:
            back()
            raise UserError(f"not renamed: {e}") from e
        finally:  # what is on the disk now, shown (a step that did happen before a failure included)
            self.names = solution_catalogue.solution_names(root)
            self.refresh()
            self.window.files.reload_registration()
        self.window.status(f"solution {sid} is called {new}", workspace="register")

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
