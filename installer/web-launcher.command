#!/bin/bash
# Opens VisitorsTracker's web window: the older one, with the admin in it.
#
# You only need this for the things the app's own window leaves out --
# more than one login with separate permissions, the crossings and alerts
# listed one at a time, and the HTTP API. For counting at a door, open
# VisitorsTracker itself.
#
# It is the same program and the same database either way; this file only
# passes it a word. There is nothing extra installed for the web window.
#
# Copy this out of the disk image before using it. A file left on the
# image goes away when the image is ejected.
APP="/Applications/VisitorsTracker.app"
[ -d "$APP" ] || APP="$HOME/Applications/VisitorsTracker.app"

if [ ! -d "$APP" ]; then
  echo "VisitorsTracker is not in Applications."
  echo
  echo "Open the disk image and drag the app to Applications first, then"
  echo "double-click this again."
  read -r -p "Press Enter to close. "
  exit 1
fi

open -n "$APP" --args web
