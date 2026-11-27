#!/bin/sh
# 기록 체계 등록. 사용자가 한 번 실행한다. 다시 실행해도 같은 결과(멱등).
#  1) ~/.claude/settings.json 백업 → 훅 5개 추가(기존 훅은 그대로) → 바뀐 부분 diff 출력
#     SessionStart(작업자 상태·전역 결정 주입) · UserPromptSubmit(관련 결정 주입·승인 신호)
#     PostToolUse AskUserQuestion(선택지 답) · ConfigChange(설정 변경 시각·세션) · SessionEnd(작업자 깨우기)
#  2) ~/.claude 설정 git(로컬, 원격 없음) — 없으면 초기화
#  3) 수집 기준 시각(since) — 없으면 지금
#  4) launchd: 작업자 30분(com.dev.brain-record) · 주간 검토 월 09:00(com.dev.brain-record-review)
# 되돌리기: 출력 끝의 "되돌리기" 명령.
set -eu
BRAIN=/Users/dev/Developer/projects/brain
HOOK="$BRAIN/ops/hooks/rec-hook.sh"
S="${SETTINGS:-$HOME/.claude/settings.json}"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
TS=$(date +%Y%m%d-%H%M%S)
BK_DIR="${BACKUP_DIR:-$HOME/.claude/backups/$(date +%Y-%m-%d)}"
mkdir -p "$BK_DIR"
BK=$(mktemp "$BK_DIR/settings.json.pre-record-hooks-$TS.XXXXXX")
cp -p "$S" "$BK"
echo "백업: $BK"

TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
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
' "$S" > "$TMP"
jq empty "$TMP"
echo "--- settings.json 바뀐 부분 ---"
diff -u "$BK" "$TMP" || true
if [ "$DRY" = 1 ]; then rm -f "$BK"; echo "(--dry-run: 아무것도 안 바꿈)"; exit 0; fi
if ! cmp -s "$TMP" "$S"; then
  mv "$TMP" "$S"
  chmod 644 "$S"
fi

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
  plutil -lint "$BRAIN/ops/$L.plist" >/dev/null
  cp "$BRAIN/ops/$L.plist" "$HOME/Library/LaunchAgents/$L.plist"
  launchctl bootout "gui/$(id -u)/$L" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/$L.plist"
  echo "launchd 등록: $L"
done
launchctl kickstart "gui/$(id -u)/com.dev.brain-record" && echo "작업자 첫 실행 시작(로그 ~/.local/state/brain/launchd-record.log)"
echo
echo "되돌리기: cp '$BK' '$S' && launchctl bootout gui/$(id -u)/com.dev.brain-record; launchctl bootout gui/$(id -u)/com.dev.brain-record-review"
echo "상태 보기: $BRAIN/bin/brain-rec status   (또는 PYTHONPATH=$BRAIN python3 -m brain.record status)"
