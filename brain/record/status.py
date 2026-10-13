"""작업자 상태 — 시작 훅·`rec status` 공용."""
import datetime
import json
import time

from . import parse_ts, today
from .db import counter

STAGES = ["작업자", "수집", "추출", "행", "전송", "결과 미확인", "GitHub", "설정 git", "백업", "지식 발행", "POLICY 사본", "대화 색인"]


def _age_days(d):
    try:
        return (datetime.date.today() - datetime.date.fromisoformat(d[:10])).days
    except (TypeError, ValueError):
        return None


def failure_lines(con, days=7):
    """훅 실패·대화 색인 실패(로그에만 남던 것). 없으면 []. 시작 주입의 작업자 요약 맨 위에 나온다."""
    since = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
    parts = []
    for key, name, stage in (("hook_fail", "훅 실패", "훅"), ("conv_index_fail", "대화 색인 실패", "대화 색인")):
        rows = con.execute("SELECT day, n FROM counters WHERE key=? AND day>=? ORDER BY day", (key, since)).fetchall()
        if not rows:
            continue
        r = con.execute("SELECT last_err, err_kind, detail FROM worker_state WHERE stage=?", (stage,)).fetchone()
        last = ""
        if r and r["last_err"]:
            last = " · 마지막 %s(%s) %s" % (r["last_err"][5:16].replace("T", " "), r["err_kind"] or "-", (r["detail"] or "")[:60])
        parts.append("%s 오늘 %d · %d일간 %d%s" % (name, counter(con, today(), key), days, sum(x["n"] for x in rows), last))
    return ["⚠ 실패 기록: " + " | ".join(parts)] if parts else []


def summary_lines(con, c, short=False):
    L = failure_lines(con)
    st = {r["stage"]: dict(r) for r in con.execute("SELECT * FROM worker_state")}
    if not st:
        return L + ["작업자: 아직 한 번도 안 돎(등록 전이거나 첫 실행 전)"] + usage_lines(con, c)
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
    L += usage_lines(con, c)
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


def retro_progress(con, c, now=None):
    """소급 남은 구간·주당 처리량·예상 완료. 처리량 = 지난 7일 실적(없으면 주간 상한 ÷ 구간당 %p)."""
    from .db import meta_get
    from .usage import rcfg
    r = rcfg(c)
    since = meta_get(con, "since")
    if not r["enabled"] or not since:
        return None
    left = done7 = 0
    for row in con.execute("SELECT status, units, updated_at FROM segments"):
        try:
            u0 = (json.loads(row["units"] or "[]") or [{}])[0]
        except ValueError:
            continue
        if not (u0.get("ts") and u0["ts"] < since):
            continue
        if row["status"] != "성공":
            left += 1
        elif row["updated_at"] and _age_days(row["updated_at"]) is not None and _age_days(row["updated_at"]) < 7:
            done7 += 1
    cap_rate = r["weekly_cap_pct"] / r["per_segment_w_pct"] if r["per_segment_w_pct"] else 0
    eta = None
    if left and cap_rate:  # 처리량은 주간 소급 상한이 정한다(밤 6시간 × 30분 회차면 상한보다 많이 돌 수 있음)
        eta = (datetime.date.today() + datetime.timedelta(days=7.0 * left / cap_rate)).isoformat()
    return {"left": left, "per_week": round(cap_rate), "done7": done7,
            "basis": "주간 상한 %.0f%%p ÷ 구간당 %.2f%%p" % (r["weekly_cap_pct"], r["per_segment_w_pct"]), "eta": eta}


def usage_lines(con, c):
    from .usage import rcfg, week_usage
    try:
        w = week_usage(con, c)
    except Exception:
        return []
    r = rcfg(c)
    L = ["이번 주 기록 체계 사용량(주간 %%p 추정): 라이브 %.2f(호출 %d · 측정 %.0f · 구간당 %.2f 추정 %.2f) · 소급 %.2f / 상한 %.0f"
         % (w["live"]["used"], w["live"]["calls"], w["live"]["measured"], r["per_segment_w_pct"], w["live"]["estimate"],
            w["retro"]["used"], r["weekly_cap_pct"])]
    p = retro_progress(con, c)
    if p:
        L.append("소급: 남은 구간 %d · 주당 최대 %d구간(%s) · 지난 7일 처리 %d · 예상 완료 %s · 밤 %02d~%02d시만" % (
            p["left"], p["per_week"], p["basis"], p["done7"], p["eta"] or "-", r["hours"][0], r["hours"][1]))
    return L
