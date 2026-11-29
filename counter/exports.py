"""Turning report rows into a CSV file somebody can open in a spreadsheet.

This is the admin's export, which always concerns events and may cover
several at once, so every row names its event. The API's ``?format=csv``
is a different shape on purpose: it can be scoped to a camera or to
nothing at all, where an event column would be blank on every row.
"""

from __future__ import annotations

import csv
import re

from django.http import HttpResponse
from django.utils import timezone

from .models import Crossing
from .reports import _bounds, daily_counts, resolve_range

# One definition, used by the admin export and by the API. They used to
# build this separately and a test caught them drifting apart the moment a
# column was added.
DAILY_COLUMNS = ["event", "date", "in", "out", "net",
                 "visits", "at_least", "agreement",
                 "peak_inside", "peak_at"]


def daily_row(event_name, row):
    """One CSV line, in the order DAILY_COLUMNS declares."""
    return [
        event_name,
        row["date"],
        row["in"],
        row["out"],
        row["net"],
        row["visits"],
        row["at_least"],
        row["agreement"],
        row.get("peak", ""),
        row.get("peak_at") or "",
    ]

# What the event column says when the export is not scoped to one. A blank
# reads as missing data; this reads as what it is.
ALL_EVENTS = "All events"


def safe_filename(*parts) -> str:
    """A filename a browser and a filesystem will both accept.

    Event names are free text: "Doors open 9–5 (east)" would otherwise
    produce a download nobody can save.
    """
    joined = "_".join(str(p) for p in parts if p)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", joined)
    # Collapse dot runs and drop leading ones: "..-..-etc" is a filename
    # nobody meant to ask for.
    cleaned = re.sub(r"\.{2,}", ".", cleaned).strip("-_.")
    return (cleaned or "export")[:120]


# The per-crossing export: one row per crossing rather than per day. Kept
# here beside the daily one for the same reason -- the native window and the
# API both write this file, and a column added to one of them only is a bug
# the next person meets as "the two exports disagree".
CROSSING_COLUMNS = ["event", "camera", "occurred_at", "direction", "track_id",
                    "confidence", "line_offset", "speed",
                    "box_width", "box_height"]


def _blank(value):
    """Missing measurements read as empty cells, not as the word None."""
    return "" if value is None else value


def crossing_row(row):
    """One CSV line for a crossing, in the order CROSSING_COLUMNS declares."""
    return [
        row.event.name if row.event else ALL_EVENTS,
        row.camera.name,
        timezone.localtime(row.occurred_at).isoformat(),
        row.direction,
        row.track_id,
        _blank(row.confidence),
        _blank(row.line_offset),
        _blank(row.speed),
        _blank(row.box_width),
        _blank(row.box_height),
    ]


def crossing_queryset(start=None, end=None, days=None, camera=None, event=None):
    """The crossings in a window, ordered the way both exports write them.

    Returns ``(rows, window_start, window_end)`` so the caller can name the
    file after the window it actually got, which is not always the one it
    asked for: resolve_range caps very long ranges.
    """
    window_start, window_end = resolve_range(start, end, days)
    begin, finish = _bounds(window_start, window_end)

    rows = Crossing.objects.filter(occurred_at__gte=begin, occurred_at__lt=finish)
    if camera is not None:
        rows = rows.filter(camera=camera)
    if event is not None:
        rows = rows.filter(event=event)
    rows = rows.select_related("camera", "event").order_by("occurred_at", "id")
    return rows, window_start, window_end


def crossings_filename(event, window_start, window_end):
    """The name both exports give the file, so two copies match on disk."""
    label = safe_filename(event.name if event else "all-events",
                          f"{window_start.isoformat()}_{window_end.isoformat()}")
    return f"crossings_{label}.csv"


def write_crossings_csv(handle, rows):
    """Write the per-crossing file to anything csv.writer accepts."""
    writer = csv.writer(handle)
    writer.writerow(CROSSING_COLUMNS)
    written = 0
    for row in rows.iterator():
        writer.writerow(crossing_row(row))
        written += 1
    return written


def event_rows(event, start=None, end=None):
    """Daily rows for one event, as ``(event_name, row)`` pairs.

    Without an explicit window it uses the event's own: exporting "the
    conference" should mean the conference, not the last thirty days.
    """
    if start is None and end is None:
        start = event.starts_at.date()
        end = event.ends_at.date() if event.ends_at else None

    rows = daily_counts(start=start, end=end, event=event)
    return [(event.name, row) for row in rows]


def write_daily_csv(response, pairs):
    writer = csv.writer(response)
    writer.writerow(DAILY_COLUMNS)
    for event_name, row in pairs:
        writer.writerow(daily_row(event_name, row))
    return response


def events_csv_response(events, start=None, end=None):
    """A CSV download covering one or several events."""
    pairs = []
    for event in events:
        pairs.extend(event_rows(event, start=start, end=end))

    if len(events) == 1:
        name = safe_filename("visitors", events[0].name)
    else:
        name = safe_filename("visitors", f"{len(events)}-events")

    if start or end:
        window_start, window_end = resolve_range(start, end, None)
        name = safe_filename(name, window_start.isoformat(), window_end.isoformat())

    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = f'attachment; filename="{name}.csv"'
    return write_daily_csv(response, pairs)
