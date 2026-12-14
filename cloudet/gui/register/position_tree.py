"""Draw device positions, scans, overlaps, cone files and stickers in Browser."""

from collections import Counter

from PySide6.QtCore import QModelIndex, Qt
from PySide6.QtGui import QColor

from cloudet.core.text import counted
from cloudet.gui.common.appearance import CAUTION_COLOUR
from cloudet.gui.common.record_items import RecordCell, RecordTreeModel, TreeRecord
from cloudet.gui.common.scan_row import scan_dot
from cloudet.gui.project_selection import ConeFileKey, OverlapKey, PositionKey, PositionStickerKey, ScanKey
from cloudet.gui.register.observation_rows import short_scan

from .position_overview import ALL_POSITIONS
from .position_scene import position_members

ORANGE = QColor(CAUTION_COLOUR)
GREY = QColor(140, 140, 140)


def position_selection_key(data):
    """Translate a Positions row to the record or group it represents."""
    if not data:
        return None
    kind, *parts = data
    match kind:
        case "scan":
            return ScanKey(*parts)
        case "position":
            return PositionKey(*parts)
        case "all positions":
            return PositionKey(None)
        case "cone file" | "cone":
            return ConeFileKey(*parts)
        case "stickers" | "sticker":
            return PositionStickerKey(*parts)
    return None


def _position_row_key(key):
    match key:
        case ScanKey(identity):
            return "scan", identity
        case PositionKey(None):
            return ALL_POSITIONS
        case PositionKey(identity):
            return "position", identity
        case ConeFileKey(position, filename, None):
            return "cone file", position, filename
        case ConeFileKey(position, filename, marker):
            return "cone", position, filename, marker
        case PositionStickerKey(position, None):
            return "stickers", position
        case PositionStickerKey(position, name):
            return "sticker", position, name
    return None


class PositionTree:
    """Describe the records and reveal the shared position or overlap selection."""

    HEADINGS = ("position › scan · cones · stickers", "flag")

    def __init__(self, tree, colour):
        self.tree = tree
        self.colour = colour
        self.model = RecordTreeModel(self.HEADINGS, tree)
        tree.setModel(self.model)
        self.nodes = ()
        self.items = {}
        self.overlap_keys = {}
        self.scan_icons = {}

    def fill(self, scans, membership, rows, read_only, is_visible, selection):
        """Publish positions and preserve the choice when membership changes."""
        self.items = {}
        self.overlap_keys = {}
        children = self._position_children(scans, membership, rows)
        positions = [(position.id, position.name) for position in scans.positions]
        positions.append(("", "Not in a position"))
        by_position = [self._position_branch(scans, membership, position, name, tuple(children[position]),
                                             (read_only, is_visible(position))) for position, name in positions]
        records = (TreeRecord(ALL_POSITIONS, (RecordCell("All positions"), RecordCell())), *by_position)
        empty_position = ("position", "")
        existed = self.model.index_for_branch(empty_position).isValid()
        self.model.present_branches(records)
        self.nodes = tuple(branch.key for branch in _branches(records))
        if not existed:
            self.tree.expand(self.model.index_for_branch(empty_position))
        return self.reveal_position_key(selection)

    def _position_children(self, scans, membership, overlaps):
        children = {position.id: [] for position in scans.positions}
        children[""] = []
        by_scan = {scan.id: [] for scan in scans}
        for overlap in overlaps:
            for identity in overlap.pair:
                if identity in by_scan:
                    by_scan[identity].append(overlap)
        for scan in scans:
            children.get(scan.position_key, children[""]).append(self._scan_branch(scan.id, by_scan[scan.id]))
        for (position, filename), rows in membership.files.items():
            flag = f"{len(rows)}" if not position or scans.members(position) else "not used: no scan"
            key = "cone file", position, filename
            entries = []
            occurrences = Counter()
            for observation in rows:
                selection = "cone", position, filename, observation.marker
                count = occurrences[selection]
                occurrences[selection] += 1
                identity = (*selection, count) if count else selection
                entries.append(TreeRecord(identity, (RecordCell(observation.marker), RecordCell()), selection=selection))
            children.get(position, children[""]).append(TreeRecord(
                key, (RecordCell(f"cones · {filename}"), RecordCell(flag)), tuple(entries)))
        for position, siblings in children.items():
            siblings.append(_sticker_branch(position, membership))
        return children

    def _position_branch(self, scans, membership, position, name, children, permissions):
        read_only, visible = permissions
        members = position_members(scans, position)
        count = sum(len(rows) for (key, _), rows in membership.files.items() if key == position)
        member_text = counted(len(members), "scan") if members or not position else "no scan"
        stickers = counted(len(membership.stickers.get(position, {})), "sticker")
        flag = f"{member_text} · {counted(count, 'cone')} · {stickers}"
        return TreeRecord(
            ("position", position),
            (RecordCell(name, colour=ORANGE if position and not members else None,
                        editable=bool(position) and not read_only),
             RecordCell(flag, tooltip="Show this position in All positions.", checked=visible)),
            children,
        )

    def _scan_branch(self, identity, overlaps):
        colour = self.colour(identity)
        if identity not in self.scan_icons or self.scan_icons[identity][0] != colour:
            self.scan_icons[identity] = colour, scan_dot(colour)
        connections = " · ".join(row.label().replace(" ↔ ", "–") for row in overlaps)
        cells = (RecordCell(identity, decoration=self.scan_icons[identity][1]),
                 RecordCell(f"overlaps {connections}" if overlaps else "no overlap"))
        children = tuple(self._overlap_branch(identity, row) for row in overlaps)
        return TreeRecord(("scan", identity), cells, children)

    def _overlap_branch(self, scan, overlap):
        identity = "scan overlap", scan, *overlap.pair
        self.items[scan, overlap.pair] = identity
        self.overlap_keys.setdefault(frozenset(overlap.pair), identity)
        colour = None if overlap.used_next else GREY
        flag = "same position: not used" if overlap.why == "same device position (shared pose)" else overlap.flag()
        return TreeRecord(identity, (RecordCell(overlap.label(), colour=colour),
                                     RecordCell(flag, overlap.adjust_now(), colour=colour)),
                          selection=("overlap", overlap.source, overlap.target))

    def update_visibility(self, position, visible):
        """Reflect the visibility saved for a device position."""
        index = self.model.index_for_branch(("position", position), 1)
        self.model.publish_cell(index, Qt.Checked if visible else Qt.Unchecked, Qt.CheckStateRole)

    def select_overlap(self, pair):
        """Reveal and choose an overlap in the tree."""
        return self._reveal(self.overlap_keys.get(frozenset(pair)))

    def reveal_position_key(self, selection):
        """Show the selected position row, including an overlap or the overview."""
        if isinstance(selection, OverlapKey):
            return self.select_overlap(selection.pair)
        return self._reveal(_position_row_key(selection))

    def select_scan(self, scan):
        """Reveal and select a scan under its measuring position."""
        self._reveal(("scan", scan))

    def _reveal(self, key):
        index = self.model.index_for_branch(key)
        if index.isValid():
            parent = index.parent()
            while parent.isValid():
                self.tree.expand(parent)
                parent = parent.parent()
            self.tree.setCurrentIndex(index)
            self.tree.scrollTo(index)
        elif self.tree.currentIndex().isValid():
            self.tree.setCurrentIndex(QModelIndex())
        return index

    def current_pair(self):
        """Return the semantic overlap of the chosen row."""
        key = self.tree.currentIndex().siblingAtColumn(0).data(Qt.UserRole)
        return key[1:] if key and key[0] == "overlap" else None


def _branches(records):
    for branch in records:
        yield branch
        yield from _branches(branch.children)


def _sticker_branch(position, membership):
    observations = membership.stickers.get(position, {})
    entries = []
    for name in sorted(observations):
        seen = sorted({short_scan(obs.scan) for obs in observations[name]})
        pair = membership.pairs.get(name)
        label = f"{name} → {pair.photo}" if pair else f"{name} · no photogrammetry point"
        entries.append(TreeRecord(("sticker", position, name),
                                  (RecordCell(label, colour=None if pair else GREY), RecordCell(" · ".join(seen)))))
    return TreeRecord(("stickers", position),
                      (RecordCell("stickers"), RecordCell(f"{len(entries)} · {sum(name in membership.pairs for name in observations)} paired")),
                      tuple(entries))
