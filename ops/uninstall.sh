#!/bin/sh
# 매일 도는 정리 담당 launchd 해제.
DST="$HOME/Library/LaunchAgents/com.dev.brain-maintain.plist"
launchctl unload "$DST" 2>/dev/null || true
rm -f "$DST"
echo "해제됨: $DST"
