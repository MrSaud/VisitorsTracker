"""Count a real doorway by hand and compare. The experiment never run.

Every accuracy figure in this project is inferred: exact on synthetic
tracks, plausible against a crowd counted by eye off a slit-scan, and
demonstrably wrong on one real camera. None of that is a measurement of
how close the app gets at a real door, because nobody has ever stood there
with a tally and compared.

    manage.py trial --camera 1
        ... walk people through ...
    press Enter, type what really happened, read the error.

Results accumulate in trials.jsonl in the data directory, so a camera can
be moved and retried and the runs compared.
"""
from __future__ import annotations

import json
import time
from datetime import timedelta

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

TRIALS_FILE = "trials.jsonl"


class Command(BaseCommand):
    help = "Run a counting trial against a hand tally, and score it."

    def add_arguments(self, parser):
        parser.add_argument("--camera", type=int, default=None,
                            help="Camera id. Required unless only one exists.")
        parser.add_argument("--seconds", type=int, default=None,
                            help="Run for this long instead of waiting for "
                                 "Enter. Useful when nobody is at the keyboard.")
        parser.add_argument("--note", default="",
                            help="What this run was, e.g. 'line at 0.65, "
                                 "singles'.")
        parser.add_argument("--true-in", type=int, default=None)
        parser.add_argument("--true-out", type=int, default=None)
        parser.add_argument("--summary", action="store_true",
                            help="Report every trial recorded so far and stop.")

    # -- helpers ---------------------------------------------------------

    def trials_path(self):
        return settings.DATA_DIR / TRIALS_FILE

    def load_trials(self):
        path = self.trials_path()
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue        # a half-written line must not stop a report
        return out

    def pick_camera(self, camera_id):
        from counter.models import Camera

        if camera_id is not None:
            try:
                return Camera.objects.get(pk=camera_id)
            except Camera.DoesNotExist:
                raise CommandError(f"No camera with id {camera_id}.")
        cameras = list(Camera.objects.all())
        if len(cameras) == 1:
            return cameras[0]
        if not cameras:
            raise CommandError("No cameras configured. Add one in the admin.")
        listing = ", ".join(f"{c.pk} ({c.name})" for c in cameras)
        raise CommandError(f"Several cameras exist; pass --camera. {listing}")

    def live_status(self, camera_id):
        """Diagnostics from the running app, if it is running."""
        import urllib.error
        import urllib.request

        try:
            with urllib.request.urlopen(
                    "http://127.0.0.1:8000/api/v1/cameras/", timeout=2) as reply:
                payload = json.load(reply)
        except (urllib.error.URLError, OSError, ValueError):
            return {}
        for camera in payload.get("cameras", []):
            if camera.get("id") == camera_id:
                return camera.get("live") or {}
        return {}

    def crossings_between(self, camera, start, end):
        from counter.models import Crossing

        rows = list(Crossing.objects.filter(
            camera=camera, occurred_at__gte=start, occurred_at__lte=end
        ).values("direction", "track_id", "confidence", "speed"))
        counted_in = sum(1 for r in rows if r["direction"] == "in")
        counted_out = sum(1 for r in rows if r["direction"] == "out")
        tracks = {r["track_id"] for r in rows}
        return {
            "in": counted_in,
            "out": counted_out,
            "crossings": len(rows),
            "distinct_tracks": len(tracks),
            # More crossings than tracks means somebody was counted twice.
            "repeats": len(rows) - len(tracks),
        }

    def score(self, counted, true_in, true_out):
        """How wrong it was, in the terms that matter to a report."""
        def pct(wrong, truth):
            return round(100.0 * wrong / truth, 1) if truth else None

        in_err = counted["in"] - true_in
        out_err = counted["out"] - true_out
        total_truth = true_in + true_out
        total_err = counted["crossings"] - total_truth
        # Errors in opposite directions cancel in the net figure: missing
        # four entries and inventing two exits nets out at two, which reads
        # as a good day and is not one. The verdict uses this instead.
        wrong = abs(in_err) + abs(out_err)
        return {
            "in_error": in_err,
            "out_error": out_err,
            "total_error": total_err,
            "wrong_either_way": wrong,
            "in_error_pct": pct(abs(in_err), true_in),
            "out_error_pct": pct(abs(out_err), true_out),
            "total_error_pct": pct(abs(total_err), total_truth),
            "error_pct": pct(wrong, total_truth),
        }

    # -- reporting -------------------------------------------------------

    def report_summary(self):
        trials = self.load_trials()
        if not trials:
            self.stdout.write("No trials recorded yet.")
            return
        self.stdout.write(self.style.MIGRATE_HEADING(
            f"{len(trials)} trial(s) in {self.trials_path()}\n"))
        self.stdout.write(f"  {'when':<17}{'camera':<10}{'truth':>9}"
                          f"{'counted':>9}{'error':>8}  note")
        for t in trials:
            truth = f"{t['true_in']}/{t['true_out']}"
            got = f"{t['counted']['in']}/{t['counted']['out']}"
            err = t["score"].get("error_pct", t["score"]["total_error_pct"])
            err = f"{err:.0f}%" if err is not None else "-"
            self.stdout.write(
                f"  {t['started'][:16]:<17}{t['camera_name'][:9]:<10}"
                f"{truth:>9}{got:>9}{err:>8}  {t.get('note', '')}")

    def report_one(self, trial):
        counted, score = trial["counted"], trial["score"]
        self.stdout.write("")
        self.stdout.write(self.style.MIGRATE_HEADING("Result"))
        self.stdout.write(f"  {'':<12}{'truth':>8}{'counted':>9}{'error':>8}")
        for key, truth in (("in", trial["true_in"]), ("out", trial["true_out"])):
            err = score[f"{key}_error"]
            self.stdout.write(
                f"  {key:<12}{truth:>8}{counted[key]:>9}{err:>+8}")
        total_truth = trial["true_in"] + trial["true_out"]
        self.stdout.write(f"  {'total':<12}{total_truth:>8}"
                          f"{counted['crossings']:>9}{score['total_error']:>+8}")

        self.stdout.write("")
        if counted["repeats"]:
            self.stdout.write(self.style.WARNING(
                f"  {counted['repeats']} crossing(s) came from a track that "
                f"had already crossed -- somebody counted twice."))
        late = trial.get("late_pickups")
        if late:
            self.stdout.write(self.style.WARNING(
                f"  {late} track(s) first appeared on top of the line. Each "
                f"one is an arrival nobody saw; move the line further from "
                f"where people come into view."))

        if score["total_error"] != score["wrong_either_way"]:
            self.stdout.write(
                f"  {score['wrong_either_way']} crossing(s) wrong in total; "
                f"the net figure of {score['total_error']:+d} is smaller "
                f"because the two directions cancelled.")
        pct = score["error_pct"]
        if pct is None:
            verdict = "nothing to compare against"
        elif pct <= 5:
            verdict = self.style.SUCCESS(f"within {pct}% -- good")
        elif pct <= 15:
            verdict = self.style.WARNING(f"out by {pct}% -- usable, worth tuning")
        else:
            verdict = self.style.ERROR(f"out by {pct}% -- do not report this")
        self.stdout.write(f"  Verdict: {verdict}")
        self.stdout.write(f"\n  Saved to {self.trials_path()}")

    # -- the trial itself ------------------------------------------------

    def ask_number(self, prompt):
        while True:
            try:
                raw = input(prompt).strip()
            except EOFError:
                raise CommandError(
                    "No answer given. Pass --true-in and --true-out when "
                    "nobody is at the keyboard.")
            if raw.isdigit():
                return int(raw)
            self.stdout.write("  A whole number, please.")

    def handle(self, *args, **options):
        if options["summary"]:
            self.report_summary()
            return

        camera = self.pick_camera(options["camera"])
        before = self.live_status(camera.pk)
        late_before = before.get("late_pickups")

        self.stdout.write(self.style.MIGRATE_HEADING(
            f"Trial on {camera.name}"))
        if not before:
            self.stdout.write(self.style.WARNING(
                "  The app does not seem to be running on this machine. The "
                "trial still works -- it reads the database -- but it cannot "
                "report late pickups.\n"))
        else:
            state = "counting" if before.get("running") else "NOT running"
            self.stdout.write(
                f"  camera is {state}, {before.get('fps', 0):.0f} fps\n")

        start = timezone.now()
        # `is not None`, not truthiness: --seconds 0 means "do not wait",
        # which is a real thing to ask for and is how the tests drive this.
        # Treating 0 as "not given" left the command blocked on input()
        # with nobody there to press anything.
        if options["seconds"] is not None:
            if options["seconds"] > 0:
                self.stdout.write(f"  Counting for {options['seconds']}s. Go.")
                time.sleep(options["seconds"])
        else:
            self.stdout.write("  Walk people through now.")
            try:
                input("  Press Enter when the run is finished. ")
            except EOFError:
                raise CommandError(
                    "Nothing to wait on. Use --seconds when nobody is at "
                    "the keyboard.")
        # A crossing is written a moment after it happens.
        if options["seconds"] is None or options["seconds"] > 0:
            time.sleep(1.5)
        end = timezone.now() + timedelta(seconds=1)

        counted = self.crossings_between(camera, start, end)
        self.stdout.write(f"\n  The app counted {counted['in']} in and "
                          f"{counted['out']} out.")

        true_in = options["true_in"]
        true_out = options["true_out"]
        if true_in is None:
            true_in = self.ask_number("  How many actually walked IN?  ")
        if true_out is None:
            true_out = self.ask_number("  How many actually walked OUT? ")

        after = self.live_status(camera.pk)
        late_after = after.get("late_pickups")
        late = None
        if late_before is not None and late_after is not None:
            late = late_after - late_before

        trial = {
            "started": start.isoformat(),
            "ended": end.isoformat(),
            "camera_id": camera.pk,
            "camera_name": camera.name,
            "line_position": camera.line_position,
            "line_orientation": camera.line_orientation,
            "zoom": camera.zoom_box(),
            "note": options["note"],
            "counted": counted,
            "true_in": true_in,
            "true_out": true_out,
            "late_pickups": late,
            "score": self.score(counted, true_in, true_out),
        }

        path = self.trials_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(trial) + "\n")

        self.report_one(trial)
