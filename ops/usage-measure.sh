#!/bin/sh
# 추출 사용량 실측 — 다른 작업이 없을 때 직접 돌린다(실행하면 모델을 부른다).
#   직접 조회(작은 haiku 호출 1번) → 시험용 DB 사본의 대기 구간 N개 추출 → 직접 조회 → 5시간·주간 % 차이와 구간당 토큰
# 쓰기: ops/usage-measure.sh <시험용 DB 사본> [N=5] [모델=haiku] [방식=slim]
#   예: cp /tmp/copy.db /tmp/m.db && ops/usage-measure.sh /tmp/m.db 5 haiku slim
# 운영 DB(~/.local/state/brain/record.db)를 주지 말 것 — 후보가 실제로 쌓인다.
# 정밀도: 상태줄 캐시는 정수 %, 직접 조회는 소수(utilization)까지 → five_hour_delta_util 로 같이 출력.
set -eu
BRAIN=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
DB="${1:?시험용 DB 경로}"; N="${2:-5}"; MODEL="${3:-haiku}"; MODE="${4:-slim}"
case "$DB" in /*) ;; *) DB="$PWD/$DB";; esac
cd "$BRAIN"
PYTHONPATH="$BRAIN" /usr/bin/python3 - "$DB" "$N" "$MODEL" "$MODE" "$BRAIN/data/record/usage-measure.jsonl" <<'PY'
import os
import sys

from brain.record import cfg

db, n, model, mode, out = sys.argv[1:]
c = cfg()
if not c.get("llm_extract", False):
    print("전체 추출이 꺼져 있어 사용량을 실측할 수 없음", file=sys.stderr)
    sys.exit(2)
db = os.path.realpath(db)
operating = (c["db"], os.path.expanduser("~/.local/state/brain/record.db"))
if db in {os.path.realpath(path) for path in operating}:
    print("운영 DB 는 안 됨", file=sys.stderr)
    sys.exit(2)
if not os.path.isfile(db):
    print("시험용 DB 파일 없음", file=sys.stderr)
    sys.exit(2)

from brain.record.usage import main

sys.exit(main(["measure", "--db", db, "--n", n, "--model", model, "--mode", mode, "--out", out]))
PY
