#!/bin/bash
# Opens VisitorsTracker's native window: no web server, no browser in it.
#
# Double-clicking the app itself opens the web window instead. One binary
# draws either, chosen by the argument below, so this file is the whole
# difference between the two -- there is no second application to install
# and no second copy of your data.
#
# Copy this out of the disk image before using it. A file left on the image
# goes away when the image is ejected.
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

open -n "$APP" --args native
