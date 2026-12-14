#!/bin/sh
# 정리 담당 launchd 등록 (매일 09:30 `--auto`: 기계 점검 후 기준 넘을 때만 정식 실행). 검토 후 직접 실행할 것.
# 이 스크립트가 있는 폴더를 모듈 루트로, 지금의 $HOME 을 홈으로 plist 에 채워 설치한다.
set -e
OPS="$(cd "$(dirname "$0")" && pwd -P)"
ROOT="$(dirname "$OPS")"
SRC="$OPS/com.dev.brain-maintain.plist"
DST="$HOME/Library/LaunchAgents/com.dev.brain-maintain.plist"
mkdir -p "$HOME/Library/LaunchAgents" "$ROOT/data/maintain"
RENDERED=$(mktemp "${TMPDIR:-/tmp}/brain-plist.XXXXXX")
trap 'rm -f "$RENDERED"' EXIT
sh "$OPS/render-plist.sh" "$SRC" "$ROOT" "$HOME" > "$RENDERED"
plutil -lint "$RENDERED"
cp "$RENDERED" "$DST"
launchctl unload "$DST" 2>/dev/null || true
launchctl load "$DST"
echo "설치됨: $DST (매일 09:30 점검, 기준 미달이면 조용히 종료). 즉시 시험: launchctl start com.dev.brain-maintain"
