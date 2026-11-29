"""A native window, with no web server and no browser in it.

The counting has never needed either. A ``CounterWorker`` thread owns the
camera, runs detection and writes crossings; the web version simply draws
the result in a page. This draws it in a Qt window instead and takes the
frame straight from the worker -- no JPEG encode, no HTTP, no decode.

Qt rather than Tk, and not for looks. OpenCV's AVFoundation backend will
only set a capture device up while a Cocoa run loop is turning on the main
thread, and says so outright otherwise: "can not spin main run loop from
other thread". Qt builds such a loop; Tk, measured here, does not -- with
Tk a camera never opened at all, while the identical app in its web window
counted at 20fps. A spike confirmed Qt opens one from the main thread and
from a worker thread both.

Users, alerts and browsing individual crossings stay in the web version's
admin. Cameras, events, the dashboard and CSV are here.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from PySide6 import QtCore, QtGui, QtWidgets

logger = logging.getLogger(__name__)

WINDOW_TITLE = "VisitorsTracker"
REFRESH_MS = 50
STATS_EVERY = 10

STYLE = """
QWidget { background: #0f1115; color: #e8eaed; font-size: 13px; }
QTabWidget::pane { border: none; }
QTabBar::tab { background: #171a21; color: #9aa3b2; padding: 8px 16px; }
QTabBar::tab:selected { background: #0f1115; color: #e8eaed;
                        border-bottom: 2px solid #2a7399; }
QLabel#caption { color: #9aa3b2; font-size: 11px; }
QLabel#value { color: #e8eaed; font-size: 22px; font-weight: 600; }
QLabel#picture { background: #000000; }
QLineEdit, QComboBox, QListWidget, QTableWidget {
    background: #171a21; border: 1px solid #2a2f3a; border-radius: 6px;
    padding: 4px 6px; selection-background-color: #2a7399; }
QPushButton { background: #1e222b; border: 1px solid #2a2f3a;
              border-radius: 6px; padding: 6px 14px; }
QPushButton:hover { background: #252a34; }
QHeaderView::section { background: #171a21; color: #9aa3b2; border: none;
                       padding: 6px; }
"""


def caption(text):
    label = QtWidgets.QLabel(text)
    label.setObjectName("caption")
    return label


class Figure(QtWidgets.QWidget):
    """A labelled number, the thing the dashboard is mostly made of."""

    def __init__(self, title):
        super().__init__()
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 18, 0)
        box.setSpacing(0)
        box.addWidget(caption(title))
        self.value = QtWidgets.QLabel("-")
        self.value.setObjectName("value")
        box.addWidget(self.value)

    def set(self, text):
        self.value.setText(str(text))


class CameraView(QtWidgets.QWidget):
    """The picture, and the numbers that belong to it."""

    def __init__(self, camera_id, camera_name):
        super().__init__()
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.last_seq = -1
        self.ticks = 0

        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self.picture = QtWidgets.QLabel("waiting for the camera")
        self.picture.setObjectName("picture")
        self.picture.setAlignment(QtCore.Qt.AlignCenter)
        self.picture.setMinimumHeight(240)
        box.addWidget(self.picture, 1)

        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(12, 8, 12, 8)
        self.figures = {}
        for key, title in (("in", "IN"), ("out", "OUT"), ("inside", "INSIDE"),
                           ("fps", "FPS"), ("late", "LATE PICKUPS")):
            figure = Figure(title)
            self.figures[key] = figure
            bar.addWidget(figure)
        bar.addStretch(1)
        self.state = caption("")
        bar.addWidget(self.state)
        box.addLayout(bar)

    def show_frame(self, frame):
        """Put an annotated BGR array on screen, without distorting it."""
        height, width = frame.shape[:2]
        image = QtGui.QImage(frame.data, width, height, 3 * width,
                             QtGui.QImage.Format_BGR888)
        pixmap = QtGui.QPixmap.fromImage(image.copy())
        area = self.picture.size()
        if area.width() > 1 and area.height() > 1:
            pixmap = pixmap.scaled(area, QtCore.Qt.KeepAspectRatio,
                                   QtCore.Qt.SmoothTransformation)
        self.picture.setPixmap(pixmap)

    def set_numbers(self, **values):
        for key, value in values.items():
            if key in self.figures:
                self.figures[key].set(value)


DASHBOARD_COLUMNS = [
    ("date", "Date"), ("in", "In"), ("out", "Out"), ("visits", "Visits"),
    ("at_least", "At least"), ("agreement", "Agreement"),
    ("peak", "Peak inside"),
]

RANGES = [("Today", 1), ("7 days", 7), ("30 days", 30), ("90 days", 90),
          ("A year", 365)]

# What the dashboard opens on. Today, because the figure somebody wants off
# a screen is almost always the one from the day they are standing in.
DEFAULT_RANGE = "Today"


class DashboardPanel(QtWidgets.QWidget):
    """The day-by-day figures, and a way to get them out as CSV.

    Reads the same report the web version and both CSV downloads use, so
    there is one definition of what a day's figures are.
    """

    def __init__(self, say):
        super().__init__()
        self.say = say
        self.days = dict(RANGES)[DEFAULT_RANGE]
        self.rows = []

        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(14, 14, 14, 14)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(caption("Showing"))
        self.range_choice = QtWidgets.QComboBox()
        for label, _days in RANGES:
            self.range_choice.addItem(label)
        # By name, not by position: adding a range should not silently
        # change which one the dashboard opens on.
        self.range_choice.setCurrentText(DEFAULT_RANGE)
        self.range_choice.currentIndexChanged.connect(lambda _i: self.reload())
        top.addWidget(self.range_choice)
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.clicked.connect(self.reload)
        top.addWidget(refresh)
        top.addStretch(1)
        self.export_button = QtWidgets.QPushButton("Export CSV")
        self.export_button.clicked.connect(self.export)
        top.addWidget(self.export_button)
        box.addLayout(top)

        figures = QtWidgets.QHBoxLayout()
        self.figures = {}
        for key, title in (("visits", "VISITS"), ("in", "IN"), ("out", "OUT"),
                           ("agreement", "AGREEMENT")):
            figure = Figure(title)
            self.figures[key] = figure
            figures.addWidget(figure)
        figures.addStretch(1)
        box.addLayout(figures)

        detail = QtWidgets.QHBoxLayout()
        detail.addWidget(caption("Per-crossing detail, event"))
        self.event_choice = QtWidgets.QComboBox()
        detail.addWidget(self.event_choice)
        detail.addStretch(1)
        self.crossings_button = QtWidgets.QPushButton("Export crossings")
        self.crossings_button.clicked.connect(self.export_crossings)
        detail.addWidget(self.crossings_button)
        box.addLayout(detail)
        self.load_events()

        self.table = QtWidgets.QTableWidget(0, len(DASHBOARD_COLUMNS))
        self.table.setHorizontalHeaderLabels([h for _k, h in DASHBOARD_COLUMNS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.table, 1)

    def reload(self):
        from .attendance import estimate
        from .reports import daily_counts

        self.load_events()
        label = self.range_choice.currentText()
        self.days = dict(RANGES).get(label, 30)
        self.rows = daily_counts(days=self.days)

        self.table.setRowCount(len(self.rows))
        # Newest first: the day somebody asks about is usually today.
        for index, row in enumerate(reversed(self.rows)):
            cells = [row["date"], row["in"], row["out"], row["visits"],
                     row["at_least"], f"{row['agreement']:.2f}", row["peak"]]
            for column, value in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(str(value))
                if column:
                    item.setTextAlignment(QtCore.Qt.AlignRight
                                          | QtCore.Qt.AlignVCenter)
                self.table.setItem(index, column, item)

        total_in = sum(r["in"] for r in self.rows)
        total_out = sum(r["out"] for r in self.rows)
        overall = estimate(total_in, total_out)
        self.figures["visits"].set(overall["visits"])
        self.figures["in"].set(total_in)
        self.figures["out"].set(total_out)
        self.figures["agreement"].set(f"{overall['agreement']:.2f}")
        span = ("Today" if len(self.rows) == 1
                else f"{len(self.rows)} days")
        # Nothing counted is not a disagreement: 0 and 0 agree. Saying
        # otherwise put "In and out disagree" on an idle screen, which
        # reads as a fault in the counting rather than a quiet day.
        if not total_in and not total_out:
            verdict = "Nothing counted yet."
        elif overall["trustworthy"]:
            verdict = "Figures worth quoting."
        else:
            verdict = "In and out disagree; see 'Checking accuracy'."
        self.say(f"{span}. {verdict}")

    def default_filename(self):
        from .reports import resolve_range

        start, end = resolve_range(days=self.days)
        return f"visitors_{start}_{end}.csv"

    def write_csv(self, path, scope="All events"):
        """Exactly the columns and rows both web downloads produce."""
        import csv

        from .exports import DAILY_COLUMNS, daily_row

        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(DAILY_COLUMNS)
            for row in self.rows:
                writer.writerow(daily_row(scope, row))
        return len(self.rows)

    def export(self):
        """Ask where to put it, then write it."""
        if not self.rows:
            self.reload()
        chosen, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the daily figures", self.default_filename(),
            "CSV (*.csv);;All files (*)")
        if not chosen:
            self.say("Export cancelled.")
            return
        try:
            written = self.write_csv(chosen)
        except OSError as error:
            self.say(f"Could not write it: {error}", bad=True)
            return
        self.say(f"Wrote {written} day(s) to {chosen}")

    def load_events(self):
        """Keep the event filter in step with the events that exist.

        Events are added in the next tab along, so the list cannot be
        built once at startup and left.
        """
        from .exports import ALL_EVENTS
        from .models import Event

        wanted = self.event_choice.currentData()
        self.event_choice.blockSignals(True)
        self.event_choice.clear()
        self.event_choice.addItem(ALL_EVENTS, None)
        for event in Event.objects.order_by("-starts_at"):
            self.event_choice.addItem(event.name, event.pk)
        index = self.event_choice.findData(wanted)
        self.event_choice.setCurrentIndex(index if index >= 0 else 0)
        self.event_choice.blockSignals(False)

    def chosen_event(self):
        """The event the filter names, or None for all of them."""
        from .models import Event

        pk = self.event_choice.currentData()
        if pk is None:
            return None
        return Event.objects.filter(pk=pk).first()

    def crossings_filename(self, event=None):
        from .exports import crossings_filename
        from .reports import resolve_range

        start, end = resolve_range(days=self.days)
        return crossings_filename(event, start, end)

    def write_crossings(self, path, event=None):
        """Exactly the file /api/v1/crossings/ serves for the same window."""
        from .exports import crossing_queryset, write_crossings_csv

        rows, _start, _end = crossing_queryset(days=self.days, event=event)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            return write_crossings_csv(handle, rows)

    def export_crossings(self):
        """One row per crossing, with what the machine measured about it.

        The daily export says how many; this says which, and is what a
        hand count gets compared against when the totals disagree.
        """
        pk = self.event_choice.currentData()
        event = self.chosen_event()
        if pk is not None and event is None:
            self.load_events()
            self.say("That event is gone; pick another.", bad=True)
            return

        chosen, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the crossings", self.crossings_filename(event),
            "CSV (*.csv);;All files (*)")
        if not chosen:
            self.say("Export cancelled.")
            return
        try:
            written = self.write_crossings(chosen, event=event)
        except OSError as error:
            self.say(f"Could not write it: {error}", bad=True)
            return
        if not written:
            self.say(f"No crossings in that window. Wrote the header "
                     f"only to {chosen}")
            return
        self.say(f"Wrote {written} crossing(s) to {chosen}")


FIELDS = [
    ("name", "Name", "text"),
    ("source", "Source", "text"),
    ("is_active", "Counting", "bool"),
    ("line_position", "Line position (0-1)", "number"),
    ("line_orientation", "Line orientation", "choice"),
    ("invert_direction", "Swap in and out", "bool"),
    ("zoom_left", "Zoom left (0-1)", "number"),
    ("zoom_top", "Zoom top (0-1)", "number"),
    ("zoom_right", "Zoom right (0-1)", "number"),
    ("zoom_bottom", "Zoom bottom (0-1)", "number"),
]


class FormPanel(QtWidgets.QWidget):
    """Shared shape: pick a thing, edit its fields, save it."""

    fields = []

    def __init__(self, say, on_change=None):
        super().__init__()
        self.say = say
        self.on_change = on_change
        self.current_id = None
        self.widgets = {}

        self.box = QtWidgets.QVBoxLayout(self)
        self.box.setContentsMargins(14, 14, 14, 14)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(caption(self.chooser_label))
        self.chooser = QtWidgets.QComboBox()
        self.chooser.setMinimumWidth(240)
        self.chooser.activated.connect(lambda _i: self.load_selected())
        top.addWidget(self.chooser)
        add = QtWidgets.QPushButton(self.add_label)
        add.clicked.connect(self.add_new)
        top.addWidget(add)
        reload_button = QtWidgets.QPushButton("Reload")
        reload_button.clicked.connect(self.reload)
        top.addWidget(reload_button)
        top.addStretch(1)
        self.box.addLayout(top)

        self.form = QtWidgets.QFormLayout()
        self.form.setLabelAlignment(QtCore.Qt.AlignLeft)
        for field, label, kind in self.fields:
            if kind == "bool":
                widget = QtWidgets.QCheckBox()
            elif kind == "choice":
                widget = QtWidgets.QComboBox()
                widget.addItems(["horizontal", "vertical"])
            elif kind == "datetime":
                # A calendar rather than a typed date: picking a day off a
                # month is quicker than remembering the format, and the
                # widget cannot hold a date that does not exist.
                widget = QtWidgets.QDateTimeEdit()
                widget.setCalendarPopup(True)
                widget.setDisplayFormat("yyyy-MM-dd HH:mm")
                widget.setMinimumWidth(240)
            else:
                widget = QtWidgets.QLineEdit()
                widget.setMinimumWidth(320)
            self.widgets[field] = widget
            self.form.addRow(caption(label), widget)
        self.box.addLayout(self.form)

    # -- field access, so the rest reads the same whatever the widget is --

    def get(self, field):
        widget = self.widgets[field]
        if isinstance(widget, QtWidgets.QCheckBox):
            return widget.isChecked()
        if isinstance(widget, QtWidgets.QDateTimeEdit):
            # Still a string, so everything downstream reads the same
            # whether the value was picked or typed.
            return widget.dateTime().toString(QT_STAMP)
        if isinstance(widget, QtWidgets.QComboBox):
            return widget.currentText()
        return widget.text()

    def set(self, field, value):
        widget = self.widgets[field]
        if isinstance(widget, QtWidgets.QCheckBox):
            widget.setChecked(bool(value))
        elif isinstance(widget, QtWidgets.QDateTimeEdit):
            when = QtCore.QDateTime.fromString(str(value or ""), QT_STAMP)
            if not when.isValid():
                when = QtCore.QDateTime.currentDateTime()
            widget.setDateTime(when)
        elif isinstance(widget, QtWidgets.QComboBox):
            widget.setCurrentText(str(value))
        else:
            widget.setText("" if value is None else str(value))

    def selected_id(self):
        data = self.chooser.currentData()
        return None if data is None else int(data)


class CameraSettings(FormPanel):
    """Add and edit cameras."""

    fields = FIELDS
    chooser_label = "Camera"
    add_label = "Add a camera"

    def __init__(self, say, on_change=None):
        super().__init__(say, on_change)
        buttons = QtWidgets.QHBoxLayout()
        save = QtWidgets.QPushButton("Save and apply")
        save.clicked.connect(self.save)
        buttons.addWidget(save)
        undo = QtWidgets.QPushButton("Undo changes")
        undo.clicked.connect(self.load_selected)
        buttons.addWidget(undo)
        buttons.addStretch(1)
        self.box.addLayout(buttons)
        self.box.addStretch(1)

    def reload(self, select=None):
        from .models import Camera

        cameras = list(Camera.objects.order_by("pk"))
        wanted = select if select is not None else self.current_id
        self.chooser.clear()
        for camera in cameras:
            self.chooser.addItem(f"{camera.pk}: {camera.name}", camera.pk)
        if not cameras:
            self.say("No cameras yet. Add one, and give it a source: 0 for "
                     "the built-in camera, 1 for the next one, or an rtsp:// "
                     "address, or the path to a video file.")
            self.current_id = None
            return
        ids = [c.pk for c in cameras]
        self.chooser.setCurrentIndex(ids.index(wanted) if wanted in ids else 0)
        self.load_selected()

    def load_selected(self):
        from .models import Camera

        chosen = self.selected_id()
        if chosen is None:
            return
        self.current_id = chosen
        try:
            camera = Camera.objects.get(pk=chosen)
        except Camera.DoesNotExist:
            self.reload()
            self.say("That camera has gone -- something else deleted it.",
                     bad=True)
            return
        for field, _label, _kind in self.fields:
            self.set(field, getattr(camera, field))
        self.say("")

    def add_new(self):
        from .models import Camera

        camera = Camera.objects.create(name="New camera", source="0",
                                       is_active=False)
        self.reload(select=camera.pk)
        self.say("Added. Set its source and name, then save. It will not "
                 "start counting until 'Counting' is ticked.")

    def save(self):
        from django.core.exceptions import ValidationError

        from .models import Camera

        if self.current_id is None:
            self.say("Nothing to save.", bad=True)
            return
        try:
            camera = Camera.objects.get(pk=self.current_id)
        except Camera.DoesNotExist:
            self.reload()
            self.say("That camera has gone -- something else deleted it.",
                     bad=True)
            return

        for field, label, kind in self.fields:
            raw = self.get(field)
            if kind == "bool":
                setattr(camera, field, bool(raw))
            elif kind == "number":
                try:
                    setattr(camera, field, float(raw))
                except (TypeError, ValueError):
                    self.say(f"{label}: '{raw}' is not a number.", bad=True)
                    return
            else:
                setattr(camera, field, str(raw).strip())

        try:
            camera.full_clean()
        except ValidationError as error:
            self.say("; ".join(f"{field}: {' '.join(messages)}"
                               for field, messages in error.message_dict.items()),
                     bad=True)
            return

        camera.save()
        self.say(self.apply(camera))
        self.reload(select=camera.pk)
        if self.on_change:
            self.on_change()

    def apply(self, camera):
        """Restart the worker so the new settings are the ones in use."""
        from .camera import REGISTRY

        was_running = REGISTRY.get(camera.pk) is not None
        REGISTRY.stop(camera.pk)
        if not camera.is_active:
            return "Saved. This camera is not counting."
        worker = REGISTRY.start(camera)
        worker.join(timeout=1.5)
        if worker.error:
            return f"Saved, but the camera did not open: {worker.error}"
        return ("Saved and restarted with the new settings."
                if was_running else "Saved and started.")


EVENT_FIELDS = [
    ("name", "Name", "text"),
    ("starts_at", "Starts", "datetime"),
    ("ends_at", "Ends", "datetime"),
    ("capacity", "Capacity (blank for none)", "optional_int"),
    ("is_active", "Attribute crossings to it", "bool"),
    ("notes", "Notes", "text"),
]

STAMP = "%Y-%m-%d %H:%M"
# The same shape in Qt's own notation, for the calendar fields.
QT_STAMP = "yyyy-MM-dd HH:mm"


def parse_stamp(raw):
    """A local date and time from what somebody typed, or None."""
    from django.utils import timezone

    raw = (raw or "").strip()
    if not raw:
        return None
    for shape in (STAMP, "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            naive = datetime.strptime(raw, shape)
        except ValueError:
            continue
        # Typed times are local; storing them as UTC would shift an event
        # by the offset and mis-stamp every crossing in it.
        return timezone.make_aware(naive, timezone.get_current_timezone())
    return None


def show_stamp(value):
    from django.utils import timezone

    if value is None:
        return ""
    return timezone.localtime(value).strftime(STAMP)


class EventSettings(FormPanel):
    """Add and edit events, and say which one is running.

    Every crossing this app records is stamped with whichever event is
    running, so a window that cannot make one cannot set a door up at all.
    """

    fields = EVENT_FIELDS
    chooser_label = "Event"
    add_label = "Add an event"

    def __init__(self, say, on_change=None):
        super().__init__(say, on_change)
        self.cameras = []

        self.camera_list = QtWidgets.QListWidget()
        self.camera_list.setSelectionMode(
            QtWidgets.QAbstractItemView.MultiSelection)
        self.camera_list.setMaximumHeight(110)
        self.form.addRow(caption("Cameras"), self.camera_list)
        self.form.addRow(caption(""),
                         caption("Select none to count every camera."))

        buttons = QtWidgets.QHBoxLayout()
        for label, slot in (("Save", self.save),
                            ("Undo changes", self.load_selected),
                            ("Run it now", self.run_now),
                            ("End it now", self.end_now)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        buttons.addStretch(1)
        self.box.addLayout(buttons)
        self.box.addStretch(1)

    def label_for(self, event):
        from django.utils import timezone

        mark = " -- RUNNING NOW" if event.is_running(timezone.now()) else ""
        return f"{event.pk}: {event.name}{mark}"

    def reload(self, select=None):
        from .models import Camera, Event

        events = list(Event.objects.order_by("-starts_at"))
        wanted = select if select is not None else self.current_id
        self.chooser.clear()
        for event in events:
            self.chooser.addItem(self.label_for(event), event.pk)

        self.cameras = list(Camera.objects.order_by("pk"))
        self.camera_list.clear()
        for camera in self.cameras:
            self.camera_list.addItem(f"{camera.pk}: {camera.name}")

        if not events:
            self.say("No events yet. Add one: crossings are stamped with "
                     "whichever event is running when they happen.")
            self.current_id = None
            return
        ids = [e.pk for e in events]
        self.chooser.setCurrentIndex(ids.index(wanted) if wanted in ids else 0)
        self.load_selected()

    def load_selected(self):
        from .models import Event

        chosen = self.selected_id()
        if chosen is None:
            return
        self.current_id = chosen
        try:
            event = Event.objects.prefetch_related("cameras").get(pk=chosen)
        except Event.DoesNotExist:
            self.reload()
            self.say("That event has gone -- something else deleted it.",
                     bad=True)
            return

        self.set("name", event.name)
        self.set("starts_at", show_stamp(event.starts_at))
        self.set("ends_at", show_stamp(event.ends_at))
        self.set("capacity", "" if event.capacity is None else event.capacity)
        self.set("is_active", event.is_active)
        self.set("notes", event.notes or "")

        covered = {c.pk for c in event.cameras.all()}
        for index, camera in enumerate(self.cameras):
            self.camera_list.item(index).setSelected(camera.pk in covered)
        self.say("")

    def add_new(self):
        from django.utils import timezone

        from .models import Event

        now = timezone.now().replace(second=0, microsecond=0)
        event = Event.objects.create(name="New event", starts_at=now,
                                     ends_at=now + timedelta(hours=8),
                                     is_active=False)
        self.reload(select=event.pk)
        self.say("Added, starting now and running for eight hours. Set the "
                 "name and times, then tick 'Attribute crossings to it'.")

    def chosen_cameras(self):
        return [self.cameras[i.row()].pk
                for i in self.camera_list.selectedIndexes()]

    def save(self):
        from django.core.exceptions import ValidationError

        from .models import Event

        if self.current_id is None:
            self.say("Nothing to save.", bad=True)
            return
        try:
            event = Event.objects.get(pk=self.current_id)
        except Event.DoesNotExist:
            self.reload()
            self.say("That event has gone -- something else deleted it.",
                     bad=True)
            return

        event.name = self.get("name").strip()
        event.notes = self.get("notes").strip()
        event.is_active = bool(self.get("is_active"))

        for field in ("starts_at", "ends_at"):
            raw = self.get(field)
            when = parse_stamp(raw)
            if when is None:
                self.say(f"{field.replace('_', ' ')}: '{raw}' is not a date "
                         f"and time. Use 2026-11-30 09:00.", bad=True)
                return
            setattr(event, field, when)

        capacity = str(self.get("capacity")).strip()
        if capacity:
            if not capacity.isdigit():
                self.say(f"Capacity: '{capacity}' is not a whole number.",
                         bad=True)
                return
            event.capacity = int(capacity)
        else:
            event.capacity = None

        try:
            event.full_clean(exclude=["cameras"])
        except ValidationError as error:
            self.say("; ".join(f"{field}: {' '.join(messages)}"
                               for field, messages in error.message_dict.items()),
                     bad=True)
            return

        event.save()
        picked = self.chosen_cameras()
        event.cameras.set(picked)
        scope = f"{len(picked)} camera(s)" if picked else "every camera"
        self.reload(select=event.pk)
        self.say(f"Saved. Covers {scope}. "
                 + ("Running now." if event.is_running() else "Not running now."))

    def run_now(self):
        """Make this the event crossings are stamped with, from now."""
        from django.utils import timezone

        from .models import Event

        if self.current_id is None:
            return
        event = Event.objects.get(pk=self.current_id)
        now = timezone.now().replace(second=0, microsecond=0)
        event.starts_at = now
        if event.ends_at <= now:
            event.ends_at = now + timedelta(hours=8)
        event.is_active = True
        event.save()
        self.reload(select=event.pk)
        self.say("Running from now. Crossings will be stamped with it.")

    def end_now(self):
        from django.utils import timezone

        from .models import Event

        if self.current_id is None:
            return
        event = Event.objects.get(pk=self.current_id)
        event.ends_at = timezone.now().replace(second=0, microsecond=0)
        event.save()
        self.reload(select=event.pk)
        self.say("Ended. Crossings from now on are not stamped with it.")


BOARD_STYLE = """
QWidget#board { background: #000000; }
QLabel#boardClock { color: #9aa3b2; }
QLabel#boardCaption { color: #9aa3b2; letter-spacing: 4px; }
QLabel#boardInCaption { color: #6f7a8a; letter-spacing: 6px; }
QLabel#boardIn { color: #3ddc84; font-weight: 700; }
QLabel#boardOut { color: #ff8a65; font-weight: 600; }
QLabel#boardHint { color: #4a5261; font-size: 15px; }
"""

# What each piece takes of the board's height. IN is the number anybody
# looks for; OUT is there to be checked, not read across a room. Sizes are
# worked out from the height rather than fixed, so the same board fits a
# window and a wall display without anything running off the edge.
BOARD_SCALE = {"clock": 0.055, "caption": 0.040, "in": 0.46,
               "out_caption": 0.028, "out": 0.085}


class BoardPanel(QtWidgets.QWidget):
    """A wall display: the two counts and the time, nothing else.

    Meant to be thrown full screen on a second monitor, read from across a
    room. Deliberately not the dashboard -- no history, no table, nothing
    that needs reading up close.
    """

    def __init__(self):
        super().__init__()
        self.setObjectName("board")
        self.setStyleSheet(BOARD_STYLE)

        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(40, 24, 40, 24)
        box.setSpacing(0)

        self.clock = QtWidgets.QLabel("")
        self.clock.setObjectName("boardClock")
        self.clock.setAlignment(QtCore.Qt.AlignCenter)
        box.addWidget(self.clock)
        box.addStretch(1)

        # IN, as big as the board allows.
        self.in_caption = QtWidgets.QLabel("IN")
        self.in_caption.setObjectName("boardCaption")
        self.in_caption.setAlignment(QtCore.Qt.AlignCenter)
        box.addWidget(self.in_caption)

        self.numbers = {}
        value = QtWidgets.QLabel("0")
        value.setObjectName("boardIn")
        value.setAlignment(QtCore.Qt.AlignCenter)
        box.addWidget(value)
        self.numbers["in"] = value

        box.addStretch(1)

        # OUT underneath, small: a figure to check rather than read from
        # the far side of a room.
        self.out_caption = QtWidgets.QLabel("OUT")
        self.out_caption.setObjectName("boardInCaption")
        self.out_caption.setAlignment(QtCore.Qt.AlignCenter)
        box.addWidget(self.out_caption)

        out = QtWidgets.QLabel("0")
        out.setObjectName("boardOut")
        out.setAlignment(QtCore.Qt.AlignCenter)
        box.addWidget(out)
        self.numbers["out"] = out

        box.addStretch(1)
        self.hint = QtWidgets.QLabel("Press Escape to leave full screen")
        self.hint.setObjectName("boardHint")
        self.hint.setAlignment(QtCore.Qt.AlignCenter)
        self.hint.hide()
        box.addWidget(self.hint)

        # Set by the window: how to put this back in its tab afterwards.
        self.home = None
        self.fit()

    def tick(self):
        """Current time, and the counts, straight from the database."""
        from django.utils import timezone

        from .models import Camera

        now = timezone.localtime()
        self.clock.setText(now.strftime("%A %d %B %Y    %H:%M:%S"))

        total_in = total_out = 0
        try:
            for camera in Camera.objects.all():
                occupancy = camera.occupancy(now)
                total_in += occupancy["in"]
                total_out += occupancy["out"]
        except Exception:
            logger.exception("could not read the totals for the board")
            return
        self.numbers["in"].setText(str(total_in))
        self.numbers["out"].setText(str(total_out))
        self.fit()          # a longer number needs a smaller one

    def fit(self):
        """Size every piece from the board's own height.

        A board that fits a tab is tiny on a 32-inch screen, and one sized
        for the screen runs off the edge of a tab. Nothing here is a fixed
        point size for that reason.
        """
        height = max(self.height(), 180)
        available = max(self.width() - 80, 120)     # the side margins
        for label, key in ((self.clock, "clock"),
                           (self.in_caption, "caption"),
                           (self.numbers["in"], "in"),
                           (self.out_caption, "out_caption"),
                           (self.numbers["out"], "out")):
            font = label.font()
            size = max(10, int(height * BOARD_SCALE[key]))
            font.setPixelSize(size)

            # Height alone is not enough: a tall narrow window gave a
            # three-digit count a font 414px tall needing 696px of a 560px
            # window, and the number ran off both sides. Shrink until the
            # text it is actually showing fits across.
            text = label.text()
            if text:
                wide = QtGui.QFontMetrics(font).horizontalAdvance(text)
                if wide > available:
                    size = max(10, int(size * available / wide))
                    font.setPixelSize(size)
            label.setFont(font)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def keyPressEvent(self, event):
        # Not isFullScreen(): the board is a frameless window rather than
        # a full-screen one, so that flag is false even while it covers
        # the display. Being parentless is what "popped out" means here.
        if event.key() == QtCore.Qt.Key_Escape and self.parent() is None:
            self.leave_full_screen()
        else:
            super().keyPressEvent(event)

    def go_full_screen(self):
        """Pop out of the tabs and take the whole screen.

        A frameless window set to the screen's own geometry, rather than
        showFullScreen(). Measured in the packaged app on a 1728x1117
        display: showFullScreen gives 1728x1084 and leaves the menu bar
        strip showing -- a band of desktop across the top of a board meant
        to be read from the other side of a room. Adding setGeometry
        afterwards does not help; only frameless does. It works either way
        when run straight from Python, which is why this needed measuring
        in the real thing rather than in development.
        """
        self.setParent(None)
        self.setWindowTitle("VisitorsTracker")
        self.hint.show()
        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.FramelessWindowHint)
        screen = (QtGui.QGuiApplication.screenAt(self.pos())
                  or QtGui.QGuiApplication.primaryScreen())
        if screen is not None:
            self.setGeometry(screen.geometry())
        self.show()
        self.raise_()
        self.activateWindow()
        self.fit()
        self.setFocus()

    def leave_full_screen(self):
        self.hide()
        # Back to being a child widget, or the tab gets a stray window.
        self.setWindowFlags(QtCore.Qt.Widget)
        self.hint.hide()
        if self.home is not None:
            self.home()


class NativeWindow(QtWidgets.QMainWindow):
    """The window, and the timer that keeps it current."""

    def __init__(self):
        super().__init__()
        self.views: dict[int, CameraView] = {}
        self.messages = {}
        self.closing = False
        self.settings = None
        self.events = None
        self.dashboard = None
        self.board = None
        self.board_holder = None
        self.board_ticks = 0
        self.settings_holder = None

        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1100, 780)
        self.setStyleSheet(STYLE)

        body = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(body)
        box.setContentsMargins(0, 0, 0, 0)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.currentChanged.connect(self.tab_changed)
        box.addWidget(self.tabs, 1)
        self.status = caption("starting")
        self.status.setContentsMargins(12, 6, 12, 6)
        box.addWidget(self.status)
        self.setCentralWidget(body)

    def say(self, text, bad=False, panel=None):
        """Put a line in the status bar, and remember whose it was.

        One bar is shared by every panel, so without this the last one to
        speak wins -- at startup that was Settings saying "No events yet"
        over the dashboard's summary of the day.
        """
        self.status.setText(text)
        self.status.setStyleSheet("color: #ff8a65;" if bad else "")
        owner = panel if panel is not None else self.tabs.currentWidget()
        if owner is not None:
            self.messages[owner] = (text, bad)

    def tab_changed(self, index):
        """Show the message belonging to the tab now in front."""
        widget = self.tabs.widget(index)
        text, bad = self.messages.get(widget, ("", False))
        self.status.setText(text)
        self.status.setStyleSheet("color: #ff8a65;" if bad else "")

    def add_board_tab(self):
        """A wall display, and a button to throw it on a screen."""
        self.board = BoardPanel()
        self.board.home = self.take_board_back
        holder = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.board, 1)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(12, 6, 12, 10)
        full = QtWidgets.QPushButton("Full screen")
        full.clicked.connect(self.board.go_full_screen)
        bar.addStretch(1)
        bar.addWidget(full)
        box.addLayout(bar)
        self.board_holder = holder
        self.tabs.addTab(holder, "Board")
        self.board.tick()

    def take_board_back(self):
        """Return the board to its tab after full screen."""
        layout = self.board_holder.layout()
        layout.insertWidget(0, self.board, 1)
        self.tabs.setCurrentWidget(self.board_holder)

    def add_dashboard_tab(self):
        """First tab, because the totals are what gets asked for."""
        self.dashboard = DashboardPanel(
            lambda text, bad=False: self.say(text, bad, panel=self.dashboard))
        self.tabs.insertTab(0, self.dashboard, "Dashboard")
        self.dashboard.reload()

    def add_settings_tab(self):
        """Settings last, so the pictures come first."""
        holder = QtWidgets.QTabWidget()
        self.settings = CameraSettings(
            lambda text, bad=False: self.say(text, bad, panel=holder),
            on_change=self.forget_views)
        self.events = EventSettings(
            lambda text, bad=False: self.say(text, bad, panel=holder))
        holder.addTab(self.settings, "Cameras")
        holder.addTab(self.events, "Events")
        self.tabs.addTab(holder, "Settings")
        self.settings_holder = holder
        self.settings.reload()
        self.events.reload()
        self.tab_changed(self.tabs.currentIndex())

    def view_for(self, camera_id, name):
        view = self.views.get(camera_id)
        if view is None:
            view = CameraView(camera_id, name)
            self.views[camera_id] = view
            # Before Settings, after Dashboard.
            trailing = sum(1 for panel in (getattr(self, "board_holder", None),
                                           self.settings_holder)
                           if panel is not None)
            at = self.tabs.count() - trailing
            self.tabs.insertTab(at, view, name)
        return view

    def forget_views(self):
        """Drop camera tabs so they are rebuilt from what is running."""
        for camera_id, view in list(self.views.items()):
            index = self.tabs.indexOf(view)
            if index >= 0:
                self.tabs.removeTab(index)
            view.deleteLater()
            del self.views[camera_id]

    def closeEvent(self, event):
        self.closing = True
        super().closeEvent(event)


def refresh(window):
    """Pull whatever is new and draw it. Runs on the Qt thread."""
    from .camera import REGISTRY
    from .models import Camera

    if window.closing:
        return

    running = 0
    for worker in REGISTRY.workers():
        view = window.view_for(worker.camera_pk, worker.camera_name)
        frame, seq = worker.latest_frame()
        if frame is not None and seq != view.last_seq:
            view.last_seq = seq
            try:
                view.show_frame(frame)
            except Exception:      # a drawing failure must not stop counting
                logger.exception("could not draw a frame for camera %s",
                                 worker.camera_pk)
        alive = worker.is_alive()
        running += 1 if alive else 0
        view.state.setText(worker.error or
                           ("counting" if alive else "stopped"))
        view.set_numbers(fps=f"{worker.fps:.0f}",
                         late=worker.counter.late_pickups)

        # The database is read now and then: the frame needs to be smooth,
        # today's totals do not change 20 times a second.
        view.ticks += 1
        if view.ticks % STATS_EVERY == 0:
            try:
                camera = Camera.objects.get(pk=worker.camera_pk)
                occupancy = camera.occupancy()
                view.set_numbers(**{"in": occupancy["in"],
                                    "out": occupancy["out"],
                                    "inside": occupancy["inside"]})
            except Exception:
                logger.exception("could not read totals for camera %s",
                                 worker.camera_pk)

    if not window.views:
        window.say("No camera is counting. Add one under Settings.")

    # The board shows a clock, so it needs a second at most.
    window.board_ticks = getattr(window, "board_ticks", 0) + 1
    if window.board is not None and window.board_ticks % 20 == 0:
        window.board.tick()


def ask_for_the_camera():
    """Open each camera once, so macOS asks while a run loop is turning.

    OpenCV's AVFoundation backend requests authorisation the first time a
    camera is opened and will only do it with a Cocoa run loop running.
    Qt has one by the time this is called; Tk never satisfied it at all,
    which is why this window is Qt.
    """
    import cv2

    from .models import Camera

    for camera in Camera.objects.filter(is_active=True):
        source = camera.resolved_source()
        if not isinstance(source, int):
            continue                   # RTSP and files need no permission
        try:
            capture = cv2.VideoCapture(source)
            opened = capture.isOpened()
            capture.release()
            logger.info("camera %s: permission check %s", camera.pk,
                        "succeeded" if opened else "did not open the device")
        except Exception:
            logger.exception("camera %s: permission check failed", camera.pk)


def main(argv=None):
    """Run the counting and show it in a native window. No server."""
    from pathlib import Path

    import django

    from .desktop import production_defaults
    from config.paths import is_frozen, resolve_data_dir

    production_defaults()
    if is_frozen():
        from .desktop import detach_output, start_logging

        data_dir = resolve_data_dir(Path(__file__).resolve().parent.parent)
        start_logging(data_dir)
        detach_output(data_dir)

    django.setup()

    from .desktop import prepare_database, shutdown, start_cameras
    from .firstrun import ensure_admin

    prepare_database()
    ensure_admin(resolve_data_dir(Path(__file__).resolve().parent.parent))

    app = QtWidgets.QApplication(argv or [])
    window = NativeWindow()
    window.show()
    state = {"supervisor": None}

    def begin():
        ask_for_the_camera()
        state["supervisor"] = start_cameras()
        window.add_dashboard_tab()
        window.add_board_tab()
        window.add_settings_tab()
        timer = QtCore.QTimer(window)
        timer.timeout.connect(lambda: refresh(window))
        timer.start(REFRESH_MS)
        window.timer = timer

    QtCore.QTimer.singleShot(200, begin)
    try:
        app.exec()
    finally:
        window.closing = True
        shutdown(None, state["supervisor"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
