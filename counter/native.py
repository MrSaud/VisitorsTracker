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
        return view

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
