"""작업자 상태 — 시작 훅·`rec status` 공용."""
import datetime
import json
import time

from . import parse_ts, today
from .db import counter

STAGES = ["작업자", "수집", "추출", "행", "전송", "결과 미확인", "GitHub", "설정 git", "백업", "지식 발행", "POLICY 사본"]


def _age_days(d):
    try:
        return (datetime.date.today() - datetime.date.fromisoformat(d[:10])).days
    except (TypeError, ValueError):
        return None


def summary_lines(con, c, short=False):
    L = []
    st = {r["stage"]: dict(r) for r in con.execute("SELECT * FROM worker_state")}
    if not st:
        return ["작업자: 아직 한 번도 안 돎(등록 전이거나 첫 실행 전)"]
    parts = []
    for s in STAGES:
        r = st.get(s)
        if not r:
            continue
        mark = "✗%s" % r["err_kind"] if r.get("err_kind") else "✓"
        parts.append("%s %s(마지막 성공 %s)" % (s, mark, (r.get("last_ok") or "없음")[5:16]))
    L.append("작업자 단계: " + " · ".join(parts))
    q = {r["status"]: r["n"] for r in con.execute("SELECT status, COUNT(*) n FROM queue GROUP BY status")}
    seg = {r["status"]: r["n"] for r in con.execute("SELECT status, COUNT(*) n FROM segments GROUP BY status")}
    backlog = seg.get("대기", 0) + seg.get("실패", 0)
    lag = "따라잡는 중" if seg.get("대기", 0) > 2 else "정상"
    L.append("미처리 구간 %d(실패 %d) · 대기열 대기 %d · 결과 미확인 %d · 대상 거부 %d · 검사 거부 %d · 실패 %d · 오너 편집 %d · 지연 %s" % (
        backlog, seg.get("실패", 0), q.get("대기", 0), q.get("결과 미확인", 0), q.get("대상 거부", 0),
        q.get("검사 거부", 0), q.get("실패", 0), q.get("오너 편집", 0), lag))
    errs = [r for r in con.execute("SELECT path, parse_errors FROM files WHERE parse_errors>0")]
    if errs:
        L.append("파서 실패: %d개 파일 %d줄 — 건수 미확인" % (len(errs), sum(r["parse_errors"] for r in errs)))
    rq = counter(con, today(), "requestion")
    calls = counter(con, today(), "extract_calls")
    if rq:
        L.append("재질문 발생(오늘) %d" % rq)
    if seg.get("대기", 0) and calls >= c["daily_extract_cap"]:
        L.append("밀린 분량: 구간 %d (하루 상한 %d 도달)" % (seg["대기"], c["daily_extract_cap"]))
    # 확인 필요 — 담당별 건수 + 가장 오래된 경과일
    rv = {}
    for r in con.execute("SELECT review_owner, review_date FROM records WHERE review='확인 필요'"):
        k = r["review_owner"] or "미정"
        a = _age_days(r["review_date"])
        cur = rv.get(k, [0, 0])
        rv[k] = [cur[0] + 1, max(cur[1], a or 0)]
    if rv:
        L.append("확인 필요: " + " · ".join("%s %d건(최고 %d일)" % (k, v[0], v[1]) for k, v in sorted(rv.items())))
        over = [k for k, v in rv.items() if v[1] > c["review_overdue_days"]]
        if over:
            L.append("먼저 처리: 기준일 %d일을 넘긴 확인 필요(%s) — 허브 첫 일" % (c["review_overdue_days"], ", ".join(over)))
    return L
