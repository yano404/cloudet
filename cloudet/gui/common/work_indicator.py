"""Display the shared work activity at the right of the status bar."""

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

_ICON_SIZE = 16  # Logical pixels for the activity and result icons.
_RIM_INSET = 2.5  # Inset of the rim's centreline in logical pixels.
_STROKE_WIDTH = 1.5  # Use the same stroke width for the rim and its mark.
_MARK_INNER_FRACTION = 0.5  # Interior mark as a fraction of the inside diameter.
_SPINNER_FRAME_MS = 75  # Keep the animation legible without repainting the window.
_SPINNER_STEP_DEG = 30


class _WorkMark(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedSize(_ICON_SIZE, _ICON_SIZE)
        self.state = ""
        self.angle = 0
        self.timer = QTimer(self)
        self.timer.setInterval(_SPINNER_FRAME_MS)
        self.timer.timeout.connect(self._advance)

    def show_state(self, state):
        if self.state == state:
            return
        self.state = state
        if state == "running":
            self.timer.start()
        else:
            self.timer.stop()
        self.update()

    def _advance(self):
        self.angle = (self.angle + _SPINNER_STEP_DEG) % 360
        self.update()

    def paintEvent(self, event):  # noqa: N802 (Qt)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        colour = {"done": QColor("#28764c"), "failed": QColor("#b52828")}.get(self.state, self.palette().text().color())
        painter.setPen(QPen(colour, _STROKE_WIDTH, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        rim = QRectF(self.rect()).adjusted(_RIM_INSET, _RIM_INSET, -_RIM_INSET, -_RIM_INSET)
        if self.state == "running":
            painter.drawArc(rim, self.angle * 16, 270 * 16)
        elif self.state in ("done", "failed"):
            painter.drawEllipse(rim)
            self._draw_result_mark(painter, rim)

    def _draw_result_mark(self, painter, rim):
        centre = rim.center()
        half = (rim.width() - _STROKE_WIDTH) * _MARK_INNER_FRACTION / 2
        mark = QPainterPath()
        if self.state == "done":
            mark.moveTo(centre.x() - half, centre.y())
            mark.lineTo(centre.x() - half / 3, centre.y() + half)
            mark.lineTo(centre.x() + half, centre.y() - half)
        else:
            mark.moveTo(centre.x(), centre.y() - half)
            mark.lineTo(centre.x(), centre.y())
            painter.drawPoint(QPointF(centre.x(), centre.y() + half))
        painter.drawPath(mark)


class WorkIndicator(QWidget):
    """Show the current jobs, or keep the most recent outcome until work resumes."""

    def __init__(self, status_bar, activity):
        super().__init__(status_bar)
        self.activity = activity
        self.mark = _WorkMark(self)
        self.label = QLabel()
        self.label.setTextFormat(Qt.PlainText)
        self.stop_button = QPushButton("Stop")
        self.stop_button.hide()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.mark)
        layout.addWidget(self.label)
        layout.addWidget(self.stop_button)
        status_bar.addPermanentWidget(self)
        activity.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        """Draw the current state without changing the status messages on the left."""
        operations = self.activity.running
        result = self.activity.result
        if operations:
            heading = _running_title(operations)
            self._show("running", heading, _estimates(operations))
        elif result is None:
            self._show("", "")
        elif result.failure is not None:
            caption = result.failure if result.failure else f"{result.title} failed"
            self._show("failed", caption, result.detail)
        else:
            self._show("done", f"{result.title} done · {result.seconds:.1f} s")

    def _show(self, state, text, detail=""):
        width = max(self.parentWidget().width() // 2, self.fontMetrics().horizontalAdvance("Computing"))
        self.label.setText(self.fontMetrics().elidedText(text, Qt.ElideRight, width))
        self.setToolTip(f"{text}\n{detail}" if detail else text)
        self.setAccessibleName(text)
        self.mark.show_state(state)
        self.setVisible(bool(state))


def _running_title(operations):
    if len(operations) > 1:
        return f"{len(operations)} jobs: {', '.join(_operation_title(operation) for operation in operations)}"
    operation = operations[0]
    title = _operation_title(operation)
    if not operation.total and operation.progress_labels is None:
        title += "…"
    if operation.title.split(maxsplit=1)[0].endswith("ing"):
        return f"{title[0].upper()}{title[1:]}"
    return f"Computing {title}"


def _operation_title(operation):
    title = operation.title
    labels = operation.progress_labels
    if labels is not None and labels.after_count and operation.total == operation.completed:
        return f"{title}… {labels.after_count}"
    if operation.total:
        unit = f" {labels.count_unit}" if labels is not None and labels.count_unit else ""
        return f"{title}… {operation.completed} / {operation.total}{unit}"
    if labels is not None:
        caption = labels.before_count if operation.total is None else ""
        return f"{title}… {caption}".rstrip()
    return title


def _estimates(operations):
    return "\n".join(
        f"{operation.title}: about {_elapsed(operation.remaining_seconds)} remaining"
        for operation in operations if operation.remaining_seconds is not None
    )


def _elapsed(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds:02d} s" if minutes else f"{seconds} s"
