#!/bin/sh
# 정리 담당 launchd 등록 (매일 09:30 `--auto`: 기계 점검 후 기준 넘을 때만 정식 실행). 검토 후 직접 실행할 것.
set -e
SRC="$(cd "$(dirname "$0")" && pwd)/com.dev.brain-maintain.plist"
DST="$HOME/Library/LaunchAgents/com.dev.brain-maintain.plist"
plutil -lint "$SRC"
mkdir -p "$HOME/Library/LaunchAgents" "$(dirname "$SRC")/../data/maintain"
cp "$SRC" "$DST"
launchctl unload "$DST" 2>/dev/null || true
launchctl load "$DST"
echo "설치됨: $DST (매일 09:30 점검, 기준 미달이면 조용히 종료). 즉시 시험: launchctl start com.dev.brain-maintain"
