"""Dashboard, MJPEG stream and the JSON API."""

import csv

from django.conf import settings
from django.http import (
    Http404,
    HttpResponse,
    HttpResponseForbidden,
    StreamingHttpResponse,
)
from django.db.models import Max, Q
from django.shortcuts import get_object_or_404, render
from django.utils import timezone
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from .alerts import alert_channels, alerts_enabled
from .camera import REGISTRY, mjpeg_frames
from .supervisor import current_supervisor
from .daywindow import occupancy_window_start
from .health import STATUS_OK, build_report
from .models import Alert, Camera, Crossing, Event, active_event_for
from .permissions import _is_operator
from .exports import ALL_EVENTS, safe_filename
from .reports import (
    _bounds,
    DEFAULT_DAYS,
    busiest_hours,
    daily_counts,
    hourly_profile,
    local_today,
    opening_span,
    parse_date,
    peak_occupancy,
    resolve_range,
    summarise,
    weekday_hour_matrix,
)


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------

def dashboard(request):
    return render(request, "counter/dashboard.html", _page_context(request, "dashboard"))


def cameras_page(request):
    """The live views, on their own page.

    They were under the reports on the dashboard, where every camera
    streams MJPEG continuously whether or not anybody has scrolled far
    enough to see them. A page of their own means the streams only run
    when somebody is actually watching.
    """
    return render(request, "counter/cameras.html", _page_context(request, "cameras"))


def _page_context(request, page):
    cameras = list(Camera.objects.all())
    running = {row["camera_id"] for row in REGISTRY.stats() if row["running"]}
    for camera in cameras:
        camera.is_running = camera.pk in running
    return (
        {
            "page": page,
            "cameras": cameras,
            "has_cameras": bool(cameras),
            # For the event filter. Newest first: the one somebody wants
            # to look at is nearly always the most recent.
            "events": Event.objects.order_by("-starts_at"),
            # Shown until the operator deletes the file, because a
            # generated password nobody can find is no better than none.
            "initial_admin": _initial_admin_note(),
            # Controls are hidden rather than left to fail with a 403.
            "can_operate": _is_operator(request),
        }
    )


def _initial_admin_note():
    """The first-run password file, while it is still there."""
    from .firstrun import USERNAME, password_path

    path = password_path(settings.DATA_DIR)
    if not path.exists():
        return None
    try:
        return {"username": USERNAME, "path": str(path),
                "password": _read_initial_password(path)}
    except OSError:
        return None


@api_view(["POST"])
def initial_admin_delete(request):
    """Delete the first-run password file.

    The notice tells people to delete it once they have signed in and
    changed the password, and until now that meant finding a file in a
    directory most people never open. Staff only: this is the one copy of
    a password nobody has memorised, and the account it belongs to cannot
    hand it back -- the database holds a hash, not the password.
    """
    from .firstrun import password_path

    path = password_path(settings.DATA_DIR)
    if not path.exists():
        # Already gone is the state the caller wanted, not an error.
        return Response({"deleted": False, "reason": "already gone",
                         "path": str(path)})
    try:
        path.unlink()
    except OSError as error:
        return Response({"deleted": False, "reason": str(error),
                         "path": str(path)}, status=500)
    return Response({"deleted": True, "path": str(path)})


def _read_initial_password(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("password:"):
            return line.split(":", 1)[1].strip()
    return ""


def _reads_allowed(request) -> bool:
    return getattr(settings, "COUNTER_PUBLIC_READS", True) or _is_operator(request)


# ---------------------------------------------------------------------------
# video
# ---------------------------------------------------------------------------

def video_feed(request, camera_id: int):
    """Live annotated MJPEG stream for a running camera."""
    if not _reads_allowed(request):
        return HttpResponseForbidden("Authentication required to view this stream.")

    worker = REGISTRY.get(camera_id)
    if worker is None:
        raise Http404("camera is not running")

    response = StreamingHttpResponse(
        mjpeg_frames(worker),
        content_type="multipart/x-mixed-replace; boundary=frame",
    )
    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response["X-Accel-Buffering"] = "no"
    return response


def snapshot(request, camera_id: int):
    """The most recent annotated frame as a single JPEG."""
    if not _reads_allowed(request):
        return HttpResponseForbidden("Authentication required to view this camera.")

    worker = REGISTRY.get(camera_id)
    if worker is None:
        raise Http404("camera is not running")
    jpeg = worker.snapshot()
    if jpeg is None:
        raise Http404("no frame captured yet")
    return HttpResponse(jpeg, content_type="image/jpeg")


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------

def _camera_payload(camera, worker=None):
    payload = {
        "id": camera.pk,
        "name": camera.name,
        "source": camera.source,
        "is_active": camera.is_active,
        "line_position": camera.line_position,
        # None when the whole frame is used, so a client can tell at a
        # glance whether what it is watching is the full view.
        "zoom": camera.zoom_box(),
        "line_orientation": camera.line_orientation,
        "invert_direction": camera.invert_direction,
        "totals": camera.totals(),
        "occupancy": camera.occupancy(),
        "today": camera.totals_today(),
        "running": bool(worker and worker.is_alive()),
    }
    if worker is not None:
        payload["live"] = worker.stats()
    return payload


@api_view(["GET"])
def camera_list(request):
    cameras = Camera.objects.all()
    return Response(
        {"cameras": [_camera_payload(c, REGISTRY.get(c.pk)) for c in cameras]}
    )


@api_view(["GET"])
def camera_detail(request, camera_id: int):
    camera = get_object_or_404(Camera, pk=camera_id)
    return Response(_camera_payload(camera, REGISTRY.get(camera.pk)))


@api_view(["POST"])
def camera_start(request, camera_id: int):
    camera = get_object_or_404(Camera, pk=camera_id)
    worker = REGISTRY.start(camera)

    # Give the capture a moment so an unopenable source reports immediately.
    worker.join(timeout=1.5)
    if worker.error:
        return Response(
            {"detail": worker.error, "camera_id": camera.pk},
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return Response(_camera_payload(camera, worker))


@api_view(["POST"])
def camera_stop(request, camera_id: int):
    """Stop the worker now.

    Temporary where a supervisor is running: it restarts any active
    camera that is not alive, so this holds for a cooldown and no longer.
    Disabling is what keeps a camera off.
    """
    camera = get_object_or_404(Camera, pk=camera_id)
    stopped = REGISTRY.stop(camera.pk)
    return Response({
        "camera_id": camera.pk,
        "stopped": stopped,
        "is_active": camera.is_active,
        # So the page can say so rather than letting somebody watch a
        # camera they just stopped come back by itself.
        "will_restart": bool(camera.is_active and current_supervisor() is not None),
    })


@api_view(["POST"])
def camera_enable(request, camera_id: int):
    """Mark the camera active, so the supervisor keeps it running."""
    return _set_active(camera_id, True)


@api_view(["POST"])
def camera_disable(request, camera_id: int):
    """Mark the camera inactive and stop it.

    The durable off switch. Stop alone is undone by the supervisor within
    a cooldown; this is what somebody means by "turn that camera off".
    """
    return _set_active(camera_id, False)


def _set_active(camera_id, active):
    camera = get_object_or_404(Camera, pk=camera_id)
    if camera.is_active != active:
        camera.is_active = active
        camera.save(update_fields=["is_active"])

    stopped = False
    if not active:
        # Do not wait for the supervisor's next pass to act on it.
        stopped = REGISTRY.stop(camera.pk)

    return Response({
        "camera_id": camera.pk,
        "is_active": camera.is_active,
        "stopped": stopped,
    })


@api_view(["GET"])
def crossings_csv(request):
    """Every crossing in a window, one row each, with its provenance.

    The daily report says how many; this says which, and how sure the
    machine was about each one. It is what a hand count is compared
    against when the totals disagree.
    """
    try:
        start, end, days, camera, event = _daily_params(request)
    except ValueError as exc:
        return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

    window_start, window_end = resolve_range(start, end, days)
    begin, finish = _bounds(window_start, window_end)

    rows = Crossing.objects.filter(occurred_at__gte=begin, occurred_at__lt=finish)
    if camera is not None:
        rows = rows.filter(camera=camera)
    if event is not None:
        rows = rows.filter(event=event)
    rows = rows.select_related("camera", "event").order_by("occurred_at", "id")

    label = safe_filename(
        event.name if event else "all-events",
        f"{window_start.isoformat()}_{window_end.isoformat()}")
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = f'attachment; filename="crossings_{label}.csv"'

    writer = csv.writer(response)
    writer.writerow(["event", "camera", "occurred_at", "direction", "track_id",
                     "confidence", "line_offset", "speed",
                     "box_width", "box_height"])
    for row in rows.iterator():
        writer.writerow([
            row.event.name if row.event else ALL_EVENTS,
            row.camera.name,
            timezone.localtime(row.occurred_at).isoformat(),
            row.direction,
            row.track_id,
            "" if row.confidence is None else row.confidence,
            "" if row.line_offset is None else row.line_offset,
            "" if row.speed is None else row.speed,
            "" if row.box_width is None else row.box_width,
            "" if row.box_height is None else row.box_height,
        ])
    return response


@api_view(["GET"])
def camera_crossings(request, camera_id: int):
    camera = get_object_or_404(Camera, pk=camera_id)
    try:
        limit = min(500, max(1, int(request.query_params.get("limit", 50))))
    except (TypeError, ValueError):
        limit = 50
    crossings = camera.crossings.all()[:limit]
    return Response(
        {
            "camera_id": camera.pk,
            "count": len(crossings),
            "crossings": [
                {
                    "id": crossing.pk,
                    "track_id": crossing.track_id,
                    "direction": crossing.direction,
                    "occurred_at": crossing.occurred_at.isoformat(),
                    "event_id": crossing.event_id,
                }
                for crossing in crossings
            ],
        }
    )


@api_view(["POST"])
def camera_reset(request, camera_id: int):
    """Delete this camera's recorded crossings. Does not stop the worker."""
    camera = get_object_or_404(Camera, pk=camera_id)
    deleted, _ = Crossing.objects.filter(camera=camera).delete()
    return Response({"camera_id": camera.pk, "deleted": deleted})


@api_view(["GET"])
def overall_stats(request):
    today = local_today()
    cameras = Camera.objects.all()
    per_camera = [_camera_payload(c, REGISTRY.get(c.pk)) for c in cameras]
    total_in = sum(c["totals"]["in"] for c in per_camera)
    total_out = sum(c["totals"]["out"] for c in per_camera)

    # Occupancy is summed per camera from the daily reset, never derived
    # from lifetime totals, which drift upward as exits are missed.
    occupied = sum(c["occupancy"]["inside"] for c in per_camera)
    occupancy_net = sum(c["occupancy"]["net"] for c in per_camera)

    # Say what occupancy is actually measured from. While an event runs it
    # counts from the event, not the daily reset, and a tile reading
    # "since 00:00" would then be wrong.
    scoped = {c["occupancy"]["event_name"] for c in per_camera
              if c["occupancy"]["event_name"]}
    if len(scoped) == 1:
        scope_label = f"since {scoped.pop()} began"
    elif scoped:
        scope_label = "since each event began"
    else:
        scope_label = f"since {settings.COUNTER_OCCUPANCY_RESET_AT}"

    return Response(
        {
            "totals": {"in": total_in, "out": total_out},
            "occupancy": {
                "inside": occupied,
                "net": occupancy_net,
                "since": occupancy_window_start().isoformat(),
                "resets_at": settings.COUNTER_OCCUPANCY_RESET_AT,
                "scope": scope_label,
            },
            "today": {
                "in": sum(c["today"]["in"] for c in per_camera),
                "out": sum(c["today"]["out"] for c in per_camera),
                # Walked across all cameras together, not summed per camera:
                # two entrances busy at different times do not make one
                # bigger crowd.
                "peak": peak_occupancy(start=today, end=today),
            },
            "running_cameras": sum(1 for c in per_camera if c["running"]),
            "cameras": per_camera,
        }
    )


# ---------------------------------------------------------------------------
# per-date reporting
# ---------------------------------------------------------------------------

def _daily_params(request):
    """Pull and validate the reporting window from the query string."""
    params = request.query_params if hasattr(request, "query_params") else request.GET

    start = parse_date(params.get("start"))
    end = parse_date(params.get("end"))

    raw_days = (params.get("days") or "").strip()
    if raw_days:
        try:
            days = int(raw_days)
        except ValueError:
            raise ValueError(f"'{raw_days}' is not a whole number of days")
        if days < 1:
            raise ValueError("days must be at least 1")
    else:
        days = DEFAULT_DAYS

    camera = None
    raw_camera = (params.get("camera") or "").strip()
    if raw_camera:
        try:
            camera = Camera.objects.get(pk=int(raw_camera))
        except (ValueError, Camera.DoesNotExist):
            raise ValueError(f"no camera with id '{raw_camera}'")

    event = None
    raw_event = (params.get("event") or "").strip()
    if raw_event:
        try:
            event = Event.objects.get(pk=int(raw_event))
        except (ValueError, Event.DoesNotExist):
            raise ValueError(f"no event with id '{raw_event}'")

    return start, end, days, camera, event


@api_view(["GET"])
def daily_report(request):
    """Crossings per calendar date, in the project's local timezone.

    ``?days=30`` (default), or an explicit ``?start=&end=`` window.
    ``?camera=<id>`` narrows to one camera, ``?format=csv`` downloads it.
    """
    try:
        start, end, days, camera, event = _daily_params(request)
    except ValueError as exc:
        return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

    rows = daily_counts(start=start, end=end, days=days, camera=camera, event=event)
    window_start, window_end = resolve_range(start, end, days)

    params = request.query_params
    if (params.get("format") or "").lower() == "csv":
        label = f"{window_start.isoformat()}_{window_end.isoformat()}"
        if camera is not None:
            label = f"camera{camera.pk}_{label}"
        if event is not None:
            # Otherwise exporting three events gives three files with the
            # same name, and the second two land as "(1)" and "(2)".
            label = safe_filename(event.name, label)
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = (
            f'attachment; filename="visitors_{label}.csv"'
        )
        # Every row names its event, so a file still says what it covers
        # once it is off the dashboard and in somebody's spreadsheet.
        scope = event.name if event is not None else ALL_EVENTS
        writer = csv.writer(response)
        # The same columns and the same row builder the admin export uses,
        # so the two downloads cannot drift apart. visits is the figure to
        # quote, at_least the floor, agreement how far in and out were.
        from .exports import DAILY_COLUMNS, daily_row

        writer.writerow(DAILY_COLUMNS)
        for row in rows:
            writer.writerow(daily_row(scope, row))
        return response

    return Response({
        "start": window_start.isoformat(),
        "end": window_end.isoformat(),
        "camera_id": camera.pk if camera else None,
        "camera_name": camera.name if camera else None,
        "event_id": event.pk if event else None,
        "event_name": event.name if event else None,
        "summary": summarise(rows),
        "days": rows,
    })


@api_view(["GET"])
def hourly_report(request):
    """Arrivals by hour of day, for staffing decisions.

    Same window parameters as the daily report. ``?matrix=1`` adds a
    weekday-by-hour breakdown, which is what you want when Sunday and
    Friday look nothing alike. ``?format=csv`` downloads the profile.
    """
    try:
        start, end, days, camera, event = _daily_params(request)
    except ValueError as exc:
        return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

    profile = hourly_profile(start=start, end=end, days=days, camera=camera, event=event)
    window_start, window_end = resolve_range(start, end, days)

    params = request.query_params
    if (params.get("format") or "").lower() == "csv":
        label = f"{window_start.isoformat()}_{window_end.isoformat()}"
        if camera is not None:
            label = f"camera{camera.pk}_{label}"
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = (
            f'attachment; filename="visitors_by_hour_{label}.csv"'
        )
        scope = event.name if event is not None else ALL_EVENTS
        writer = csv.writer(response)
        writer.writerow(["event", "hour", "in", "out", "average_in",
                         "share_percent"])
        for row in profile:
            writer.writerow([scope, row["label"], row["in"], row["out"],
                             row["average_in"], row["share"]])
        return response

    payload = {
        "start": window_start.isoformat(),
        "end": window_end.isoformat(),
        "camera_id": camera.pk if camera else None,
        "camera_name": camera.name if camera else None,
        "event_id": event.pk if event else None,
        "event_name": event.name if event else None,
        "days": (window_end - window_start).days + 1,
        "busiest": busiest_hours(profile),
        "opening_span": opening_span(profile),
        "hours": profile,
    }

    if (params.get("matrix") or "").lower() in ("1", "true", "yes"):
        payload["matrix"] = weekday_hour_matrix(
            start=start, end=end, days=days, camera=camera, event=event)

    return Response(payload)


# ---------------------------------------------------------------------------
# health
# ---------------------------------------------------------------------------

def _last_event_times(cameras):
    """Most recent crossing per camera, in one query."""
    rows = (
        Crossing.objects.filter(camera__in=cameras)
        .values("camera_id")
        .order_by()
        .annotate(last=Max("occurred_at"))
    )
    return {row["camera_id"]: row["last"] for row in rows}


@api_view(["GET"])
def health(request):
    """Whether the cameras are actually working.

    Always 200 by default so a dashboard can poll it. Monitoring tools that
    alert on status codes should pass ``?strict=1``, which returns 503 when
    anything is wrong.
    """
    cameras = list(Camera.objects.all())
    report = build_report(cameras, REGISTRY, _last_event_times(cameras))

    strict = (request.query_params.get("strict") or "").lower() in ("1", "true", "yes")
    code = status.HTTP_200_OK
    if strict and report["status"] != STATUS_OK:
        code = status.HTTP_503_SERVICE_UNAVAILABLE

    return Response(report, status=code)


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------

def _event_payload(event, now=None):
    now = now or timezone.now()
    running = event.is_running(now)
    peak = event.peak_occupancy()
    payload = {
        "id": event.pk,
        "name": event.name,
        "starts_at": event.starts_at.isoformat(),
        "ends_at": event.ends_at.isoformat(),
        "is_active": event.is_active,
        "running": running,
        "finished": event.has_finished(now),
        "cameras": [{"id": c.pk, "name": c.name} for c in event.cameras.all()],
        "covers_all_cameras": not event.cameras.exists(),
        "attendance": event.totals(),
        "peak": peak,
        "capacity": event.capacity_state(peak=peak),
        "notes": event.notes,
    }
    if running:
        payload["seconds_remaining"] = max(
            0, int((event.ends_at - now).total_seconds()))
    return payload


@api_view(["GET"])
def event_list(request):
    """Scheduled events, newest first.

    ``?running=1`` narrows to what is happening now; ``?camera=<id>`` to
    events covering a particular camera.
    """
    now = timezone.now()
    events = Event.objects.prefetch_related("cameras")

    raw_camera = (request.query_params.get("camera") or "").strip()
    if raw_camera:
        try:
            camera = Camera.objects.get(pk=int(raw_camera))
        except (ValueError, Camera.DoesNotExist):
            return Response({"detail": f"no camera with id '{raw_camera}'"},
                            status=status.HTTP_400_BAD_REQUEST)
        events = [e for e in events if e.covers_camera(camera)]

    only_running = (request.query_params.get("running") or "").lower() in (
        "1", "true", "yes")
    if only_running:
        events = [e for e in events if e.is_running(now)]

    return Response({
        "count": len(list(events)),
        "events": [_event_payload(e, now) for e in events],
    })


@api_view(["GET"])
def event_detail(request, event_id: int):
    event = get_object_or_404(
        Event.objects.prefetch_related("cameras"), pk=event_id)
    payload = _event_payload(event)
    payload["hours"] = hourly_profile(
        start=timezone.localtime(event.starts_at).date(),
        end=timezone.localtime(event.ends_at).date(),
        event=event,
    )
    payload["busiest"] = busiest_hours(payload["hours"])
    return Response(payload)


@api_view(["GET"])
def current_event(request):
    """What is running right now, across all cameras."""
    now = timezone.now()
    running = [e for e in Event.objects.prefetch_related("cameras")
               if e.is_running(now)]
    return Response({
        "running": bool(running),
        "events": [_event_payload(e, now) for e in running],
    })


# ---------------------------------------------------------------------------
# alerts
# ---------------------------------------------------------------------------

def _alert_payload(alert, now=None):
    now = now or timezone.now()
    return {
        "id": alert.pk,
        "kind": alert.kind,
        "key": alert.key,
        "state": alert.state,
        "level": alert.level,
        "message": alert.message,
        "camera": alert.camera.name if alert.camera else None,
        "camera_id": alert.camera_id,
        "event": alert.event.name if alert.event else None,
        "event_id": alert.event_id,
        "started_at": alert.started_at.isoformat(),
        "resolved_at": alert.resolved_at.isoformat() if alert.resolved_at else None,
        "open": alert.is_open,
        "duration": alert.duration_label(now),
        # Whether anyone was actually told, which is not the same as
        # whether we tried.
        "delivered": alert.delivered,
        "delivery_error": alert.delivery_error,
    }


@api_view(["GET"])
def alert_list(request):
    """Alerts, open ones first then most recent.

    ``?open=1`` for only what is wrong now, ``?kind=health|capacity``,
    ``?limit=`` (default 50, max 500).
    """
    now = timezone.now()
    alerts = Alert.objects.select_related("camera", "event")

    if (request.query_params.get("open") or "").lower() in ("1", "true", "yes"):
        alerts = alerts.filter(resolved_at__isnull=True)

    kind = (request.query_params.get("kind") or "").strip()
    if kind:
        if kind not in dict(Alert.KIND_CHOICES):
            return Response({"detail": f"unknown kind '{kind}'"},
                            status=status.HTTP_400_BAD_REQUEST)
        alerts = alerts.filter(kind=kind)

    try:
        limit = min(500, max(1, int(request.query_params.get("limit", 50))))
    except (TypeError, ValueError):
        limit = 50

    # Open first, then newest -- ordered in the database, not after the
    # slice, so a long-running problem cannot be pushed off the end by a
    # dozen newer ones that are already fixed.
    rows = list(
        alerts.annotate(still_open=Q(resolved_at__isnull=True))
        .order_by("-still_open", "-started_at", "-id")[:limit]
    )
    open_count = Alert.objects.filter(resolved_at__isnull=True).count()

    return Response({
        "count": len(rows),
        "open": open_count,
        "enabled": alerts_enabled(),
        "channels": alert_channels(),
        "alerts": [_alert_payload(alert, now) for alert in rows],
    })
