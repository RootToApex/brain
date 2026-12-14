#!/bin/sh
# 기록 체계 훅. 로컬만·빠르게·실패해도 세션을 막지 않는다(항상 종료 코드 0).
# 파이썬이 모듈을 못 읽는 등 비정상 종료하면(훅 안 예외는 hooks.py 가 DB 에 남긴다) DB 와 무관한 표식 파일에
# 시각·이벤트 한 줄을 남긴다 — brain-rec status 가 읽어 보인다.
FAIL="${BRAIN_HOOK_FAIL_FILE:-$HOME/.local/state/brain/hook-fail.txt}"
ERR=$(mktemp "${TMPDIR:-/tmp}/rec-hook.XXXXXX" 2>/dev/null) || ERR=/dev/null
ROOT="${BRAIN_ROOT:-$(cd "$(dirname "$0")/../.." && pwd -P)}"
PYTHONPATH="$ROOT" /usr/bin/python3 -m brain.record.hooks "$1" 2>"$ERR"
rc=$?
if [ "$rc" -ne 0 ]; then
  mkdir -p "$(dirname "$FAIL")" 2>/dev/null
  msg=$( [ "$ERR" != /dev/null ] && tail -n 1 "$ERR" 2>/dev/null | tr -d '\n' | cut -c1-300 )
  printf '%s %s rc=%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${1:-?}" "$rc" "$msg" >> "$FAIL" 2>/dev/null
fi
[ "$ERR" != /dev/null ] && rm -f "$ERR"
exit 0
