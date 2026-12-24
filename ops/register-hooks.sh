#!/bin/sh
# 기록 체계 등록. 사용자가 한 번 실행한다. 다시 실행해도 같은 결과(멱등).
#  1) ~/.claude/settings.json 백업 → 훅 5개 추가(기존 훅은 그대로) → 훅 변경 요약 출력(설정 값은 출력 안 함)
#     SessionStart(작업자 상태·전역 결정 주입) · UserPromptSubmit(관련 결정 주입·승인 신호)
#     PostToolUse AskUserQuestion(선택지 답) · ConfigChange(설정 변경 시각·세션) · SessionEnd(작업자 깨우기)
#  2) ~/.claude 설정 git(로컬, 원격 없음) — 없으면 초기화. 사용자가 만든 저장소가 이미 있으면 건드리지 않는다
#  3) 수집 기준 시각(since) — 없으면 지금. 그보다 앞선 대화도 record.retro_run.since 부터 모은다
#  4) launchd: 작업자 30분(com.dev.brain-record) · 주간 검토 월 09:00(com.dev.brain-record-review)
# 되돌리기: 출력 끝의 "되돌리기" 명령.
set -eu
OPS="$(cd "$(dirname "$0")" && pwd -P)"
BRAIN="$(dirname "$OPS")"
HOOK="$BRAIN/ops/hooks/rec-hook.sh"
S="${SETTINGS:-$HOME/.claude/settings.json}"
# 링크면 가리키는 파일을 고친다(mv 로 링크가 끊기지 않게).
[ ! -L "$S" ] || S="$(/usr/bin/python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$S")"
DRY=0
for a in "$@"; do [ "$a" = "--dry-run" ] && DRY=1; done
TS=$(date +%Y%m%d-%H%M%S)
BK_DIR="${BACKUP_DIR:-$HOME/.claude/backups/$(date +%Y-%m-%d)}"

SNAP=$(mktemp "${TMPDIR:-/tmp}/brain-settings-snap.XXXXXX")
TMP=$(mktemp "${TMPDIR:-/tmp}/brain-settings-new.XXXXXX")
NEW=""
LOCK="$S.brain-lock"
LOCKED=0
cleanup() {
  rm -f "$SNAP" "$TMP"
  [ -z "$NEW" ] || rm -f "$NEW"
  [ "$LOCKED" = 0 ] || rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT

# 훅 5개만 더한 후보를 만든다. 원본은 읽기만 한다.
make_candidate() {
  jq --arg h "$HOOK" '
    def add(ev; matcher; arg; t):
      ($h + " " + arg) as $direct
      | ("/bin/sh " + $direct) as $command
      | def ours: .command == $direct or .command == $command;
      .hooks[ev] |= ((. // [])
        | map(if any(.hooks[]?; ours)
              then .hooks |= map(select(ours | not)) | select(.hooks | length > 0)
              else . end)
        | . + [({hooks: [{type: "command", command: $command, timeout: t}]}
                + (if matcher == null then {} else {matcher: matcher} end))]);
    add("SessionStart"; null; "session-start"; 5)
    | add("UserPromptSubmit"; null; "prompt"; 5)
    | add("PostToolUse"; "AskUserQuestion"; "ask-answer"; 5)
    | add("ConfigChange"; null; "config-change"; 5)
    | add("SessionEnd"; null; "session-end"; 2)
  ' "$SNAP" > "$TMP"
  jq empty "$TMP"
}

# 설정 전체는 출력하지 않는다. 우리 훅의 이벤트·명령과 바뀐 이벤트 이름만 보인다.
show_changes() {
  echo "--- 훅 변경 요약(설정의 다른 값은 출력하지 않음) ---"
  jq -r --slurpfile new "$TMP" --arg h "$HOOK" '
    . as $old
    | ["SessionStart","UserPromptSubmit","PostToolUse","ConfigChange","SessionEnd"][]
    | . as $ev
    | ($old.hooks[$ev] // []) as $a | ($new[0].hooks[$ev] // []) as $b
    | (if $a == $b then "그대로" else "바뀜" end) as $st
    | "\($ev): \($st) -> \([$b[].hooks[]? | select((.command // "") | contains($h)) | .command] | join(" ; "))"
  ' "$SNAP"
}

# 같은 설정 파일을 동시에 바꾸는 쪽이 둘이 되지 않게 잠근다.
if [ "$DRY" = 0 ]; then
  n=0
  until mkdir "$LOCK" 2>/dev/null; do
    n=$((n + 1))
    [ "$n" -ge 50 ] && { echo "설정 잠금을 얻지 못함: $LOCK (다른 설치가 돌고 있지 않으면 지우고 다시 실행)" >&2; exit 1; }
    sleep 0.2
  done
  LOCKED=1
fi

# 읽은 뒤 원본이 바뀌었으면 처음부터 다시 읽어 후보를 만든다(다른 작성자의 변경을 덮지 않는다).
tries=0
while :; do
  cp -p "$S" "$SNAP"
  make_candidate
  if [ "$DRY" = 1 ]; then
    show_changes
    echo "(--dry-run: 아무것도 안 바꿈)"
    exit 0
  fi
  if cmp -s "$TMP" "$SNAP"; then
    echo "settings.json: 훅이 이미 등록돼 있음(바꾸지 않음)"
    break
  fi
  mkdir -p "$BK_DIR"
  BK=$(mktemp "$BK_DIR/settings.json.pre-record-hooks-$TS.XXXXXX")
  cp -p "$SNAP" "$BK"
  show_changes
  NEW=$(mktemp "$S.XXXXXX")
  cp "$TMP" "$NEW"
  chmod "$(stat -L -f %Lp "$S" 2>/dev/null || stat -L -c %a "$S")" "$NEW"
  if cmp -s "$SNAP" "$S"; then
    mv "$NEW" "$S"
    NEW=""
    echo "백업: $BK"
    break
  fi
  rm -f "$NEW" "$BK"
  NEW=""
  tries=$((tries + 1))
  [ "$tries" -ge 5 ] && { echo "설정이 계속 바뀌어 등록하지 못함" >&2; exit 1; }
done

cd "$BRAIN"
PYTHONPATH="$BRAIN" /usr/bin/python3 - <<'PY'
from brain.record import cfg, cfggit
c = cfg()
d = c["config_git"]["dir"]
print("설정 git:", "새로 초기화" if cfggit.init_repo(d, c["config_git"]["author"]) else "이미 있음", d)
PY
PYTHONPATH="$BRAIN" /usr/bin/python3 -m brain.record init

mkdir -p "$HOME/Library/LaunchAgents" "$HOME/.local/state/brain"
for L in com.dev.brain-record com.dev.brain-record-review; do
  sh "$OPS/render-plist.sh" "$BRAIN/ops/$L.plist" "$BRAIN" "$HOME" > "$TMP"
  plutil -lint "$TMP" >/dev/null
  cp "$TMP" "$HOME/Library/LaunchAgents/$L.plist"
  launchctl bootout "gui/$(id -u)/$L" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/$L.plist"
  echo "launchd 등록: $L"
done
launchctl kickstart "gui/$(id -u)/com.dev.brain-record" && echo "작업자 첫 실행 시작(로그 ~/.local/state/brain/launchd-record.log)"
echo
AGENTS="$HOME/Library/LaunchAgents"
echo "되돌리기: ${BK:+cp '$BK' '$S'; }launchctl bootout gui/$(id -u)/com.dev.brain-record; launchctl bootout gui/$(id -u)/com.dev.brain-record-review; rm -f '$AGENTS/com.dev.brain-record.plist' '$AGENTS/com.dev.brain-record-review.plist'"
[ -n "${BK:-}" ] || echo "훅은 이번에 바꾸지 않아 백업이 없다. 훅도 빼려면 $S 에서 rec-hook.sh 가 든 항목 5개를 지운다."
echo "상태 보기: $BRAIN/bin/brain-rec status   (또는 PYTHONPATH=$BRAIN python3 -m brain.record status)"
