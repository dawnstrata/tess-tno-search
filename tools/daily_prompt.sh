#!/bin/zsh
# 11:00 daily (launchd: ~/Library/LaunchAgents/local.tess-tno-scan.prompt.plist): ask before launching a 1-hour scan.
cd "$(dirname "$0")/.." || exit 1
ans=$(osascript -e 'button returned of (display dialog "Launch today'"'"'s 1-hour TESS TNO scan?" buttons {"Skip", "Launch"} default button "Launch" with title "TESS TNO scan" giving up after 3600)' 2>/dev/null)
[ "$ans" = "Launch" ] || exit 0
if pgrep -f "src/scan.py run" >/dev/null; then
  osascript -e 'display notification "A scan is already running." with title "TESS TNO scan"'; exit 0
fi
nohup caffeinate -i .venv/bin/python src/scan.py run --hours 1 >> results/scan_daily.log 2>&1 &
osascript -e 'display notification "Started. Report goes to scan/reports/." with title "TESS TNO scan"'
