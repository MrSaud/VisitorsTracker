"""A native window, with no web server and no browser in it.

The counting has never needed either. A ``CounterWorker`` thread owns the
camera, runs detection and writes crossings; the web version simply draws
the result in a page. This draws it in a Tk window instead and takes the
frame straight from the worker -- no JPEG encode, no HTTP, no decode.

Tk is used because it is already inside the interpreter this app ships:
a native window costs nothing extra to download, where Qt would roughly
triple the disk image to show a picture and some numbers.

Configuration still lives in the web version's admin. This window counts
and shows; it does not replace the place you add a camera.
"""
from __future__ import annotations

import logging
from datetime import datetime
import queue
import threading
import tkinter as tk
from tkinter import ttk

logger = logging.getLogger(__name__)

WINDOW_TITLE = "VisitorsTracker"
REFRESH_MS = 50          # how often the window looks for a new frame
STATS_EVERY = 10         # refreshes between database reads


class CameraView(ttk.Frame):
    """The picture, and the numbers that belong to it."""

    def __init__(self, master, camera_id, camera_name):
        super().__init__(master, padding=0)
        self.camera_id = camera_id
        self.camera_name = camera_name
        self._photo = None           # Tk drops images it holds no reference to
        self._last_seq = -1
        self._ticks = 0

        self.picture = tk.Label(self, background="#000000", text="waiting for the camera",
                                foreground="#8a93a2")
        self.picture.pack(fill="both", expand=True)

        bar = ttk.Frame(self, padding=(10, 6))
        bar.pack(fill="x")
        self.numbers = {}
        for key, label in (("in", "IN"), ("out", "OUT"), ("inside", "INSIDE"),
                           ("fps", "FPS"), ("late", "LATE PICKUPS")):
            cell = ttk.Frame(bar)
            cell.pack(side="left", padx=(0, 18))
            ttk.Label(cell, text=label, style="Caption.TLabel").pack(anchor="w")
            value = ttk.Label(cell, text="-", style="Value.TLabel")
            value.pack(anchor="w")
            self.numbers[key] = value

        self.state = ttk.Label(bar, text="", style="Caption.TLabel")
        self.state.pack(side="right")

    def show_frame(self, frame):
        """Put an annotated BGR array on screen."""
        from PIL import Image, ImageTk

        height, width = frame.shape[:2]
        area_w = max(self.picture.winfo_width(), 1)
        area_h = max(self.picture.winfo_height(), 1)
        # Fit without distorting; a stretched picture misleads about where
        # the line is.
        scale = min(area_w / width, area_h / height, 1.0) if area_w > 1 else 1.0
        image = Image.fromarray(frame[:, :, ::-1])     # BGR to RGB
        if scale < 1.0:
            image = image.resize((max(1, int(width * scale)),
                                  max(1, int(height * scale))))
        self._photo = ImageTk.PhotoImage(image)
        self.picture.configure(image=self._photo, text="")

    def set_numbers(self, **values):
        for key, value in values.items():
            if key in self.numbers:
                self.numbers[key].configure(text=str(value))


class NativeWindow:
    """The window, and the loop that keeps it current."""

    def __init__(self, root):
        self.root = root
        self.views: dict[int, CameraView] = {}
        self.closing = False
        self._work = queue.Queue()
        root.title(WINDOW_TITLE)
        root.geometry("1100x760")
        root.minsize(720, 480)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._style()

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)
        # Built later, once Django is ready: they read the database.
        self.settings = None
        self.events = None
        self.dashboard = None

        self.status = ttk.Label(root, text="starting", style="Caption.TLabel",
                                padding=(10, 4))
        self.status.pack(fill="x")

    def _style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:          # a theme missing is not worth dying for
            pass
        self.root.configure(background="#0f1115")
        style.configure("TFrame", background="#0f1115")
        style.configure("TNotebook", background="#0f1115", borderwidth=0)
        style.configure("TLabel", background="#0f1115", foreground="#e8eaed")
        style.configure("Caption.TLabel", foreground="#9aa3b2", font=("", 10))
        style.configure("Value.TLabel", foreground="#e8eaed",
                        font=("", 22, "bold"))

    def view_for(self, camera_id, name):
        view = self.views.get(camera_id)
        if view is None:
            view = CameraView(self.notebook, camera_id, name)
            self.notebook.add(view, text=name)
            self.views[camera_id] = view
            self.view_for_is_before_settings()
        return view

    def add_dashboard_tab(self):
        """First tab, because the totals are what gets asked for."""
        self.dashboard = DashboardPanel(self.notebook)
        self.notebook.insert(0, self.dashboard, text="Dashboard")
        self.dashboard.message.pack_forget()
        self.dashboard.message = self.status      # share the one status line
        self.dashboard.reload()

    def add_settings_tab(self):
        """Settings goes last, so the pictures are the first thing seen.

        Cameras and Events sit side by side inside it. `self.settings`
        stays the camera panel: it is what the rest of the window and the
        tests reach for.
        """
        holder = ttk.Notebook(self.notebook)
        self.settings = SettingsPanel(holder, on_change=self.forget_views)
        self.events = EventSettings(holder)
        holder.add(self.settings, text="Cameras")
        holder.add(self.events, text="Events")
        self.notebook.add(holder, text="Settings")
        self.settings_holder = holder
        self.settings.reload()
        self.events.reload()

    def forget_views(self):
        """Drop the camera tabs so they are rebuilt from what is running.

        A camera that has just been switched off keeps a stale tab
        otherwise, showing numbers that have stopped moving.
        """
        for camera_id, view in list(self.views.items()):
            self.notebook.forget(view)
            view.destroy()
            del self.views[camera_id]

    def view_for_is_before_settings(self):
        """Keep the Settings tab at the end as cameras appear."""
        if self.settings is not None:
            self.notebook.insert("end", self.settings)

    def close(self):
        self.closing = True
        self.root.quit()


def _refresh(window):
    """Pull whatever is new and draw it. Runs on the Tk thread."""
    from .camera import REGISTRY
    from .models import Camera

    if window.closing:
        return

    running = 0
    for worker in REGISTRY.workers():
        view = window.view_for(worker.camera_pk, worker.camera_name)
        frame, seq = worker.latest_frame()
        if frame is not None and seq != view._last_seq:
            view._last_seq = seq
            try:
                view.show_frame(frame)
            except Exception:        # a drawing failure must not stop counting
                logger.exception("could not draw a frame for camera %s",
                                 worker.camera_pk)
        alive = worker.is_alive()
        running += 1 if alive else 0
        view.state.configure(
            text=worker.error or ("counting" if alive else "stopped"))
        view.set_numbers(fps=f"{worker.fps:.0f}",
                         late=worker.counter.late_pickups)

        # The database is only read now and then: the frame is what needs
        # to be smooth, and today's totals do not change 20 times a second.
        view._ticks += 1
        if view._ticks % STATS_EVERY == 0:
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
        window.status.configure(
            text="No camera is running. Add one in the admin of the web "
                 "version, or start it there, and it will appear here.")
    else:
        window.status.configure(
            text=f"{running} of {len(window.views)} camera(s) counting")

    window.root.after(REFRESH_MS, _refresh, window)


def ask_for_the_camera():
    """Get macOS to ask about the camera, from the thread it insists on.

    OpenCV's AVFoundation backend requests authorisation the first time a
    camera is opened, and AVFoundation only allows that from the main
    thread: "can not spin main run loop from other thread". The counting
    runs in worker threads, so on a build macOS has not seen before the
    request never happens and every open fails with "not authorized".

    The web version gets away with it because the webview's own event loop
    is on the main thread and the grant is usually already in place by the
    time a worker opens anything. A Tk window owns the main thread for its
    whole life, so the asking has to happen here, before the loop starts.

    Opening a device briefly is enough to trigger it. Failure is not fatal:
    the worker will retry and report, and a network camera needs no
    permission at all.
    """
    import cv2

    from .models import Camera

    for camera in Camera.objects.filter(is_active=True):
        source = camera.resolved_source()
        if not isinstance(source, int):
            continue                 # RTSP and files need no permission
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
    import django

    from .desktop import production_defaults, prepare_database, start_cameras
    from config.paths import is_frozen, resolve_data_dir
    from pathlib import Path

    production_defaults()
    if is_frozen():
        from .desktop import detach_output, start_logging

        data_dir = resolve_data_dir(Path(__file__).resolve().parent.parent)
        start_logging(data_dir)
        detach_output(data_dir)

    django.setup()
    prepare_database()

    from .firstrun import ensure_admin

    ensure_admin(resolve_data_dir(Path(__file__).resolve().parent.parent))

    root = tk.Tk()
    window = NativeWindow(root)
    state = {"supervisor": None}

    def begin():
        """Open a camera once, then let the workers have it.

        This runs on the main thread *inside* Tk's event loop, and both
        halves of that matter. AVFoundation will only set a capture device
        up from the main thread, and only while a run loop is turning on
        it -- before mainloop() starts there is no run loop, and from a
        worker thread OpenCV says so outright: "can not spin main run loop
        from other thread". The web version never hits this because the
        webview has a Cocoa loop running before any camera is touched.
        """
        ask_for_the_camera()
        state["supervisor"] = start_cameras()
        window.add_dashboard_tab()
        window.add_settings_tab()
        root.after(REFRESH_MS, _refresh, window)

    root.after(200, begin)
    try:
        root.mainloop()
    finally:
        window.closing = True
        from .desktop import shutdown

        shutdown(None, state["supervisor"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

# The fields worth changing while standing at a door with the picture in
# front of you. Events, users and exports stay in the web version's admin:
# they are occasional, and rebuilding them here would be a lot of work for
# something touched twice a year.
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


class SettingsPanel(ttk.Frame):
    """Edit a camera, and make the change take effect.

    A worker reads its camera's settings when it starts, so saving has to
    restart it or the new line sits in the database doing nothing.
    """

    def __init__(self, master, on_change=None):
        super().__init__(master, padding=14)
        self.on_change = on_change
        self.camera_id = None
        self.widgets = {}
        self.values = {}

        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 12))
        ttk.Label(top, text="Camera", style="Caption.TLabel").pack(side="left")
        self.chooser = ttk.Combobox(top, state="readonly", width=28)
        self.chooser.pack(side="left", padx=8)
        self.chooser.bind("<<ComboboxSelected>>", lambda _e: self.load_selected())
        ttk.Button(top, text="Add a camera", command=self.add_camera).pack(side="left")
        ttk.Button(top, text="Reload", command=self.reload).pack(side="left", padx=6)

        form = ttk.Frame(self)
        form.pack(fill="both", expand=True)
        for row, (field, label, kind) in enumerate(FIELDS):
            ttk.Label(form, text=label, style="Caption.TLabel").grid(
                row=row, column=0, sticky="w", pady=3, padx=(0, 10))
            if kind == "bool":
                var = tk.BooleanVar()
                widget = ttk.Checkbutton(form, variable=var)
            elif kind == "choice":
                var = tk.StringVar()
                widget = ttk.Combobox(form, textvariable=var, state="readonly",
                                      values=["horizontal", "vertical"], width=18)
            else:
                var = tk.StringVar()
                widget = ttk.Entry(form, textvariable=var, width=40)
            widget.grid(row=row, column=1, sticky="w", pady=3)
            self.widgets[field] = widget
            self.values[field] = var

        buttons = ttk.Frame(self)
        buttons.pack(fill="x", pady=(14, 0))
        ttk.Button(buttons, text="Save and apply", command=self.save).pack(side="left")
        ttk.Button(buttons, text="Undo changes", command=self.load_selected).pack(
            side="left", padx=8)

        self.message = ttk.Label(self, text="", style="Caption.TLabel",
                                 wraplength=620, justify="left")
        self.message.pack(fill="x", pady=(10, 0))

    # -- data ------------------------------------------------------------

    def cameras(self):
        from .models import Camera

        return list(Camera.objects.order_by("pk"))

    def reload(self, select=None):
        cameras = self.cameras()
        self.chooser["values"] = [f"{c.pk}: {c.name}" for c in cameras]
        if not cameras:
            self.say("No cameras yet. Add one, and give it a source: 0 for "
                     "the built-in camera, 1 for the next one, or an rtsp:// "
                     "address, or the path to a video file.")
            return
        wanted = select if select is not None else self.camera_id
        ids = [c.pk for c in cameras]
        index = ids.index(wanted) if wanted in ids else 0
        self.chooser.current(index)
        self.load_selected()

    def load_selected(self):
        from .models import Camera

        choice = self.chooser.get()
        if not choice:
            return
        self.camera_id = int(choice.split(":", 1)[0])
        try:
            camera = Camera.objects.get(pk=self.camera_id)
        except Camera.DoesNotExist:
            self.reload()
            return
        for field, _label, kind in FIELDS:
            value = getattr(camera, field)
            self.values[field].set(bool(value) if kind == "bool" else str(value))
        self.say("")

    def say(self, text, bad=False):
        self.message.configure(text=text,
                               foreground="#ff8a65" if bad else "#9aa3b2")

    # -- actions ---------------------------------------------------------

    def add_camera(self):
        from .models import Camera

        camera = Camera(name="New camera", source="0", is_active=False)
        camera.save()
        self.reload(select=camera.pk)
        self.say("Added. Set its source and name, then save. It will not "
                 "start counting until 'Counting' is ticked.")

    def save(self):
        from django.core.exceptions import ValidationError

        from .models import Camera

        if self.camera_id is None:
            self.say("Nothing to save.", bad=True)
            return
        try:
            camera = Camera.objects.get(pk=self.camera_id)
        except Camera.DoesNotExist:
            # Reload first: it rewrites the message, and the explanation
            # for why the form just emptied is worth more than the
            # empty-state text.
            self.reload()
            self.say("That camera has gone -- something else deleted it.",
                     bad=True)
            return

        for field, label, kind in FIELDS:
            raw = self.values[field].get()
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
            # The model's own rules: the zoom box must be the right way up
            # and big enough to see anything in.
            camera.full_clean()
        except ValidationError as error:
            trouble = "; ".join(
                f"{field}: {' '.join(messages)}"
                for field, messages in error.message_dict.items())
            self.say(trouble, bad=True)
            return

        camera.save()
        self.say(self.apply(camera))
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


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------

DASHBOARD_COLUMNS = [
    ("date", "Date", 110),
    ("in", "In", 60),
    ("out", "Out", 60),
    ("visits", "Visits", 70),
    ("at_least", "At least", 80),
    ("agreement", "Agreement", 90),
    ("peak", "Peak inside", 95),
]

RANGES = [("7 days", 7), ("30 days", 30), ("90 days", 90), ("A year", 365)]


class DashboardPanel(ttk.Frame):
    """The day-by-day figures, and a way to get them out as CSV.

    Reads the same report the web version and both CSV downloads use, so
    there is one definition of what a day's figures are rather than a
    second one that can drift.
    """

    def __init__(self, master):
        super().__init__(master, padding=14)
        self.days = 30
        self.rows = []

        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 10))
        ttk.Label(top, text="Showing", style="Caption.TLabel").pack(side="left")
        self.range_choice = ttk.Combobox(
            top, state="readonly", width=10,
            values=[label for label, _days in RANGES])
        self.range_choice.current(1)
        self.range_choice.pack(side="left", padx=8)
        self.range_choice.bind("<<ComboboxSelected>>", lambda _e: self.reload())
        ttk.Button(top, text="Refresh", command=self.reload).pack(side="left")
        ttk.Button(top, text="Export CSV", command=self.export).pack(side="right")

        totals = ttk.Frame(self)
        totals.pack(fill="x", pady=(0, 12))
        self.totals = {}
        for key, label in (("visits", "VISITS"), ("in", "IN"), ("out", "OUT"),
                           ("agreement", "AGREEMENT")):
            cell = ttk.Frame(totals)
            cell.pack(side="left", padx=(0, 22))
            ttk.Label(cell, text=label, style="Caption.TLabel").pack(anchor="w")
            value = ttk.Label(cell, text="-", style="Value.TLabel")
            value.pack(anchor="w")
            self.totals[key] = value

        self.table = ttk.Treeview(
            self, columns=[c[0] for c in DASHBOARD_COLUMNS],
            show="headings", height=14)
        for key, heading, width in DASHBOARD_COLUMNS:
            self.table.heading(key, text=heading)
            self.table.column(key, width=width,
                              anchor="w" if key == "date" else "e")
        bar = ttk.Scrollbar(self, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=bar.set)
        self.table.pack(side="left", fill="both", expand=True)
        bar.pack(side="left", fill="y")

        self.message = ttk.Label(master, text="")

    def say(self, text, bad=False):
        self.message.configure(text=text,
                               foreground="#ff8a65" if bad else "#9aa3b2")

    def reload(self):
        from .attendance import estimate
        from .reports import daily_counts

        label = self.range_choice.get()
        self.days = dict((name, days) for name, days in RANGES).get(label, 30)
        self.rows = daily_counts(days=self.days)

        self.table.delete(*self.table.get_children())
        # Newest first: the day somebody is asking about is usually today.
        for row in reversed(self.rows):
            self.table.insert("", "end", values=(
                row["date"], row["in"], row["out"], row["visits"],
                row["at_least"], f"{row['agreement']:.2f}", row["peak"]))

        total_in = sum(r["in"] for r in self.rows)
        total_out = sum(r["out"] for r in self.rows)
        overall = estimate(total_in, total_out)
        self.totals["visits"].configure(text=str(overall["visits"]))
        self.totals["in"].configure(text=str(total_in))
        self.totals["out"].configure(text=str(total_out))
        self.totals["agreement"].configure(text=f"{overall['agreement']:.2f}")
        self.say(f"{len(self.rows)} day(s). "
                 + ("Figures worth quoting." if overall["trustworthy"]
                    else "In and out disagree; see 'Checking accuracy'."))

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
        """Ask where to put it, then write it.

        A native window has no downloads folder and no browser to hand the
        file to, so it asks. Cancelling is a normal answer, not an error.
        """
        from tkinter import filedialog

        if not self.rows:
            self.reload()
        chosen = filedialog.asksaveasfilename(
            parent=self,
            title="Save the daily figures",
            defaultextension=".csv",
            initialfile=self.default_filename(),
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
        )
        if not chosen:
            self.say("Export cancelled.")
            return
        try:
            written = self.write_csv(chosen)
        except OSError as error:
            self.say(f"Could not write it: {error}", bad=True)
            return
        self.say(f"Wrote {written} day(s) to {chosen}")


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------

EVENT_FIELDS = [
    ("name", "Name", "text"),
    ("starts_at", "Starts (YYYY-MM-DD HH:MM)", "datetime"),
    ("ends_at", "Ends (YYYY-MM-DD HH:MM)", "datetime"),
    ("capacity", "Capacity (blank for none)", "optional_int"),
    ("is_active", "Attribute crossings to it", "bool"),
    ("notes", "Notes", "text"),
]

STAMP = "%Y-%m-%d %H:%M"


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
        # Typed times are local times; storing them as UTC would shift an
        # event by the offset and quietly mis-stamp every crossing in it.
        return timezone.make_aware(naive, timezone.get_current_timezone())
    return None


def show_stamp(value):
    from django.utils import timezone

    if value is None:
        return ""
    return timezone.localtime(value).strftime(STAMP)


class EventSettings(ttk.Frame):
    """Add and edit events, and see which one is running.

    Every crossing this app has recorded is stamped with an event, so a
    window that cannot make one cannot set the thing up at all.
    """

    def __init__(self, master):
        super().__init__(master, padding=14)
        self.event_id = None
        self.values = {}

        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 12))
        ttk.Label(top, text="Event", style="Caption.TLabel").pack(side="left")
        self.chooser = ttk.Combobox(top, state="readonly", width=34)
        self.chooser.pack(side="left", padx=8)
        self.chooser.bind("<<ComboboxSelected>>", lambda _e: self.load_selected())
        ttk.Button(top, text="Add an event", command=self.add_event).pack(side="left")
        ttk.Button(top, text="Reload", command=self.reload).pack(side="left", padx=6)

        form = ttk.Frame(self)
        form.pack(fill="x")
        for row, (field, label, kind) in enumerate(EVENT_FIELDS):
            ttk.Label(form, text=label, style="Caption.TLabel").grid(
                row=row, column=0, sticky="w", pady=3, padx=(0, 10))
            if kind == "bool":
                var = tk.BooleanVar()
                widget = ttk.Checkbutton(form, variable=var)
            else:
                var = tk.StringVar()
                widget = ttk.Entry(form, textvariable=var, width=44)
            widget.grid(row=row, column=1, sticky="w", pady=3)
            self.values[field] = var

        ttk.Label(form, text="Cameras", style="Caption.TLabel").grid(
            row=len(EVENT_FIELDS), column=0, sticky="nw", pady=(8, 3), padx=(0, 10))
        holder = ttk.Frame(form)
        holder.grid(row=len(EVENT_FIELDS), column=1, sticky="w", pady=(8, 3))
        self.camera_box = tk.Listbox(holder, selectmode="multiple", height=4,
                                     width=40, exportselection=False,
                                     background="#171a21", foreground="#e8eaed",
                                     highlightthickness=0, borderwidth=0)
        self.camera_box.pack()
        ttk.Label(holder, text="Select none to count every camera.",
                  style="Caption.TLabel").pack(anchor="w")

        buttons = ttk.Frame(self)
        buttons.pack(fill="x", pady=(14, 0))
        ttk.Button(buttons, text="Save", command=self.save).pack(side="left")
        ttk.Button(buttons, text="Undo changes",
                   command=self.load_selected).pack(side="left", padx=8)
        ttk.Button(buttons, text="Run it now", command=self.run_now).pack(side="left")
        ttk.Button(buttons, text="End it now", command=self.end_now).pack(side="left", padx=8)

        self.message = ttk.Label(self, text="", style="Caption.TLabel",
                                 wraplength=620, justify="left")
        self.message.pack(fill="x", pady=(10, 0))

    # -- data ------------------------------------------------------------

    def say(self, text, bad=False):
        self.message.configure(text=text,
                               foreground="#ff8a65" if bad else "#9aa3b2")

    def label_for(self, event):
        from django.utils import timezone

        mark = " -- RUNNING NOW" if event.is_running(timezone.now()) else ""
        return f"{event.pk}: {event.name}{mark}"

    def reload(self, select=None):
        from .models import Camera, Event

        events = list(Event.objects.order_by("-starts_at"))
        self.chooser["values"] = [self.label_for(e) for e in events]

        self.cameras = list(Camera.objects.order_by("pk"))
        self.camera_box.delete(0, "end")
        for camera in self.cameras:
            self.camera_box.insert("end", f"{camera.pk}: {camera.name}")

        if not events:
            self.say("No events yet. Add one: crossings are stamped with "
                     "whichever event is running when they happen.")
            return
        wanted = select if select is not None else self.event_id
        ids = [e.pk for e in events]
        self.chooser.current(ids.index(wanted) if wanted in ids else 0)
        self.load_selected()

    def load_selected(self):
        from .models import Event

        choice = self.chooser.get()
        if not choice:
            return
        self.event_id = int(choice.split(":", 1)[0])
        try:
            event = Event.objects.prefetch_related("cameras").get(pk=self.event_id)
        except Event.DoesNotExist:
            self.reload()
            self.say("That event has gone.", bad=True)
            return

        self.values["name"].set(event.name)
        self.values["starts_at"].set(show_stamp(event.starts_at))
        self.values["ends_at"].set(show_stamp(event.ends_at))
        self.values["capacity"].set("" if event.capacity is None
                                    else str(event.capacity))
        self.values["is_active"].set(event.is_active)
        self.values["notes"].set(event.notes or "")

        chosen = {c.pk for c in event.cameras.all()}
        self.camera_box.selection_clear(0, "end")
        for index, camera in enumerate(self.cameras):
            if camera.pk in chosen:
                self.camera_box.selection_set(index)
        self.say("")

    # -- actions ---------------------------------------------------------

    def add_event(self):
        from datetime import timedelta

        from django.utils import timezone
        from .models import Event

        now = timezone.now().replace(second=0, microsecond=0)
        event = Event.objects.create(
            name="New event", starts_at=now, ends_at=now + timedelta(hours=8),
            is_active=False)
        self.reload(select=event.pk)
        self.say("Added, starting now and running for eight hours. Set the "
                 "name and times, then tick 'Attribute crossings to it'.")

    def save(self):
        from django.core.exceptions import ValidationError

        from .models import Event

        if self.event_id is None:
            self.say("Nothing to save.", bad=True)
            return
        try:
            event = Event.objects.get(pk=self.event_id)
        except Event.DoesNotExist:
            self.reload()
            self.say("That event has gone -- something else deleted it.", bad=True)
            return

        event.name = self.values["name"].get().strip()
        event.notes = self.values["notes"].get().strip()
        event.is_active = bool(self.values["is_active"].get())

        for field in ("starts_at", "ends_at"):
            raw = self.values[field].get()
            when = parse_stamp(raw)
            if when is None:
                self.say(f"{field.replace('_', ' ')}: '{raw}' is not a date "
                         f"and time. Use 2026-11-30 09:00.", bad=True)
                return
            setattr(event, field, when)

        capacity = self.values["capacity"].get().strip()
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
        picked = [self.cameras[i].pk for i in self.camera_box.curselection()]
        event.cameras.set(picked)

        scope = (f"{len(picked)} camera(s)" if picked else "every camera")
        self.reload(select=event.pk)
        self.say(f"Saved. Covers {scope}. "
                 + ("Running now." if event.is_running() else "Not running now."))

    def run_now(self):
        """Make this the event crossings are stamped with, from this moment."""
        from datetime import timedelta

        from django.utils import timezone
        from .models import Event

        if self.event_id is None:
            return
        event = Event.objects.get(pk=self.event_id)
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

        if self.event_id is None:
            return
        event = Event.objects.get(pk=self.event_id)
        event.ends_at = timezone.now().replace(second=0, microsecond=0)
        event.save()
        self.reload(select=event.pk)
        self.say("Ended. Crossings from now on are not stamped with it.")
