"""Draw device positions, scans, overlaps, cone files and stickers in Browser."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QTreeWidgetItem

from cloudet.gui.common.appearance import CAUTION_COLOUR
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.tree_updates import expand_tree_parents, rebuild_tree
from cloudet.gui.common.widgets import set_visibility_checkbox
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
    """Render position membership and restore the selected item after a refresh."""

    def __init__(self, tree, colour):
        self.tree = tree
        self.colour = colour
        self.items = {}
        self.nodes = {}
        self.overlap_items = {}

    def fill(self, scans, membership, rows, read_only, is_visible, selection):
        """Rebuild the tree and select the matching position, scan or overlap."""
        selected_key = _position_row_key(selection)
        with rebuild_tree(self.tree):
            self.items.clear()
            self.nodes.clear()
            self.overlap_items.clear()
            overview = QTreeWidgetItem(["All positions", ""])
            overview.setData(0, Qt.UserRole, ALL_POSITIONS)
            self.tree.addTopLevelItem(overview)
            self.nodes[ALL_POSITIONS] = overview
            parents = self._fill_positions(scans, membership, selected_key, read_only, is_visible)
            self._fill_scans(scans, rows, parents)
            self._fill_cones(scans, membership.files, parents)
            self._fill_stickers(membership, parents)
            return self.reveal_position_key(selection)

    def select_overlap(self, pair):
        """Reveal and choose an overlap in the tree."""
        return self._select_visible(self.overlap_items.get(frozenset(pair)))

    def reveal_position_key(self, selection):
        """Show the selected position row, including an overlap or the overview."""
        if isinstance(selection, OverlapKey):
            return self.select_overlap(selection.pair)
        return self._select_visible(self.nodes.get(_position_row_key(selection)))

    def select_scan(self, scan_id):
        """Reveal and select a scan under its measuring position."""
        self._select_visible(self.nodes.get(("scan", scan_id)))

    def _select_visible(self, item):
        if item is not None:
            expand_tree_parents(item)
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)
        return item

    def current_pair(self):
        it = self.tree.currentItem()
        d = None if it is None else it.data(0, Qt.UserRole)
        return (d[1], d[2]) if d and d[0] == "overlap" else None

    def _fill_positions(self, scans, membership, selected_key, read_only, is_visible):
        parents = {}
        for pid, name in [(p.id, p.name) for p in scans.positions] + [("", "Not in a position")]:
            members = position_members(scans, pid)
            count = sum(len(rows) for (key, _), rows in membership.files.items() if key == pid)
            flag = f"{len(members)} scans · {count} cones" if members or not pid else f"no scan · {count} cones"
            node = QTreeWidgetItem([name, flag])
            flag += f" · {len(membership.stickers.get(pid, {}))} stickers"
            node.setText(1, flag)
            node.setData(0, Qt.UserRole, ("position", pid))
            set_visibility_checkbox(node, 1, is_visible(pid))
            node.setToolTip(1, "Show this position in All positions.")
            if pid and not read_only:
                node.setFlags(node.flags() | Qt.ItemIsEditable)
            if pid and not members:
                node.setForeground(0, QBrush(ORANGE))
            self.tree.addTopLevelItem(node)
            node.setExpanded(not pid or bool(selected_key and selected_key[:2] == ("position", pid)))
            parents[pid] = node
            self.nodes["position", pid] = node
        return parents

    def _fill_scans(self, scans, rows, parents):
        for s in scans:
            mine = [r for r in rows if s.id in r.pair]
            top = QTreeWidgetItem([s.id, "overlaps " + " · ".join(r.label().replace(" ↔ ", "–") for r in mine)
                                   if mine else "no overlap"])
            top.setData(0, Qt.UserRole, ("scan", s.id))
            set_scan_dot(top, s.id, self.colour)
            self.nodes["scan", s.id] = top
            for r in mine:
                flag = "same position: not used" if r.why == "same device position (shared pose)" else r.flag()
                ch = QTreeWidgetItem([r.label(), flag])
                ch.setData(0, Qt.UserRole, ("overlap", r.source, r.target))
                ch.setToolTip(1, r.adjust_now())
                if not r.used_next:
                    for c in (0, 1):
                        ch.setForeground(c, QBrush(GREY))
                top.addChild(ch)
                self.items[(s.id, r.pair)] = ch
                self.overlap_items.setdefault(frozenset(r.pair), ch)
            parents.get(s.position_key, parents[""]).addChild(top)

    def _fill_cones(self, scans, files, parents):
        for (pid, filename), rows in files.items():
            flag = f"{len(rows)}" if not pid or scans.members(pid) else "not used: no scan"
            node = QTreeWidgetItem([f"cones · {filename}", flag])
            node.setData(0, Qt.UserRole, ("cone file", pid, filename))
            self.nodes["cone file", pid, filename] = node
            parents.get(pid, parents[""]).addChild(node)
            for obs in rows:
                child = QTreeWidgetItem([obs.marker, ""])
                child.setData(0, Qt.UserRole, ("cone", pid, filename, obs.marker))
                node.addChild(child)
                self.nodes["cone", pid, filename, obs.marker] = child

    def _fill_stickers(self, membership, parents):
        for pid, parent in parents.items():
            observations = membership.stickers.get(pid, {})
            names = sorted(observations)
            group = QTreeWidgetItem(["stickers", f"{len(names)} · {sum(n in membership.pairs for n in names)} paired"])
            parent.addChild(group)
            group.setData(0, Qt.UserRole, ("stickers", pid))
            self.nodes["stickers", pid] = group
            for name in names:
                seen = sorted({short_scan(o.scan) for o in observations[name]})
                pair = membership.pairs.get(name)
                label = f"{name} → {pair.photo}" if pair else f"{name} · no photogrammetry point"
                item = QTreeWidgetItem(group, [label, " · ".join(seen)])
                item.setData(0, Qt.UserRole, ("sticker", pid, name))
                self.nodes["sticker", pid, name] = item
                if pair is None:
                    item.setForeground(0, QBrush(GREY))
