"""작업자 상태 — 시작 훅·`rec status` 공용."""
import datetime
import json
import os
import re
import sqlite3
import stat
import time
from contextlib import contextmanager

from . import DEFAULTS, local, parse_ts, today
from .db import counter

REQUESTION_KEY = "requestion_v2"  # rows.requestion_check 가 올린다(옛 카운터 requestion 과 분리)

STAGES = ["작업자", "수집", "추출", "행", "전송", "결과 미확인", "GitHub", "설정 git", "백업", "지식 발행", "POLICY 사본", "대화 색인"]


def _age_days(d):
    try:
        return (datetime.date.today() - datetime.date.fromisoformat(d[:10])).days
    except (TypeError, ValueError):
        return None


# 훅 실패 표식 파일: 기본 = 로그와 같은 폴더의 hook-fail.txt(운영 ~/.local/state/brain/hook-fail.txt), 설정 키 hook_fail_file 로 바꾼다. 한 줄 = 시각·이벤트(훅 스크립트가 DB 와 무관하게 적는다)


def hook_fail_line(c=None, days=7, now=None):
    """DB 가 아니라 표식 파일로 남는 훅 실패(모듈 로딩 실패를 셸이 삼키던 것). 최근 days 일 줄 수와 마지막 줄. 없으면 None."""
    if not c:
        return None
    # 기본 경로 = 로그와 같은 폴더(운영: ~/.local/state/brain/) — 시험이 임시 로그를 쓰면 표식 파일도 임시 폴더라 운영 파일을 안 읽는다
    p = os.path.expanduser(c.get("hook_fail_file") or os.path.join(os.path.dirname(c.get("log") or os.path.expanduser("~/.local/state/brain/record.log")),
                                                                  "hook-fail.txt"))
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except OSError:
        return None
    if not lines:
        return None
    cut = ((now or datetime.datetime.now()) - datetime.timedelta(days=days)).strftime("%Y-%m-%d")
    recent = []
    for ln in lines:
        m = re.search(r"\d{4}-\d{2}-\d{2}", ln)
        if m is None or m.group(0) >= cut:  # 날짜를 못 읽는 줄은 센다(숨기지 않는다)
            recent.append(ln)
    if not recent:
        return None
    return "⚠ 훅 실패(표식 파일): 최근 %d일 %d건 · 마지막 %s" % (days, len(recent), recent[-1][:100])


def failure_lines(con, days=7, c=None):
    """훅 실패·대화 색인 실패(로그에만 남던 것). 없으면 []. 시작 주입의 작업자 요약 맨 위에 나온다."""
    hf = hook_fail_line(c, days)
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
    return ([hf] if hf else []) + (["⚠ 실패 기록: " + " | ".join(parts)] if parts else [])


@contextmanager
def skip_locked(con):
    """읽기 명령의 부수 쓰기는 잠금 대기 없이 시도한다."""
    timeout = con.execute("PRAGMA busy_timeout").fetchone()[0]
    con.execute("PRAGMA busy_timeout=0")
    try:
        yield
    except sqlite3.OperationalError as exc:
        if not str(exc).startswith(("database is locked", "database table is locked", "database schema is locked")):
            raise
    finally:
        con.execute("PRAGMA busy_timeout=%d" % timeout)


def _file_bytes(path):
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _storage_line(con, c):
    sizes = []
    backup_dir = (c.get("backup") or {}).get("dir")
    if backup_dir:
        root = os.path.expanduser(backup_dir)
        total = 0
        if not os.path.islink(root):
            for folder, _, names in os.walk(root):
                total += sum(_file_bytes(os.path.join(folder, name)) or 0 for name in names)
        sizes.append("백업 %d B" % total)
    if c.get("log"):
        log = os.path.expanduser(c["log"])
        folder = os.path.dirname(log)
        for path in dict.fromkeys((log, os.path.join(folder, "launchd-record.log"), os.path.join(folder, "reranker.log"))):
            size = _file_bytes(path)
            if size is not None:
                sizes.append("%s %d B" % (os.path.basename(path), size))
    count, size = con.execute(
        "SELECT COUNT(*), COALESCE(SUM(length(CAST(k AS BLOB)) + length(CAST(COALESCE(v, '') AS BLOB))), 0) "
        "FROM meta WHERE k GLOB 'prompt:*'").fetchone()
    sizes.append("prompt: %d건 %d B" % (count, size))
    return "저장 크기 · " + " · ".join(sizes)


def summary_lines(con, c, short=False):
    from .rows import waiting_lines
    from .send import CONFIRMED_REJECTION, UNCERTAIN_ROUNDS
    L = failure_lines(con, c=c)
    waiting = ["⚠ DB 잠금으로 기다림 날짜 전환을 건너뜀"]
    with skip_locked(con):
        waiting = waiting_lines(con)
    L += waiting
    captures = con.execute("SELECT COUNT(*) FROM captures WHERE status='포착만'").fetchone()[0]
    if captures:
        L.append("포착만 %d건 — 후보 없이 제안·답 원문 보존" % captures)
    if not c.get("llm_extract", False):
        n = con.execute("SELECT COUNT(*) FROM segments WHERE status!='성공'").fetchone()[0]
        L.append("전체 추출 꺼짐(설정) · 미처리 구간 %d · 정기 모델 검토 중지" % n)
    docs = sum(1 for r in con.execute("SELECT props FROM records")
               for d in local.props(r).get("문서 반영", []) if d.get("status") == "미반영")
    if docs:
        L.append("문서 반영 대기 %d건 — 대상 문서를 확인한 뒤 반영 근거를 남긴다" % docs)
    from ..maintain import index_refresh_warning
    try:
        warning = index_refresh_warning()
    except (AttributeError, KeyError, TypeError):
        warning = "⚠ 문서 갱신 상태를 읽지 못함"
    backlog_lines = _embedding_backlog_lines(c)
    if warning and not (backlog_lines and backlog_lines[0].startswith("문서 임베딩 밀림 0개")
                        and "야간 처리 대기" in warning):
        L.append(warning)
    L += backlog_lines
    if not short:
        L.append(_storage_line(con, c))
    blocked = con.execute("""SELECT id, last_error FROM queue WHERE status='차단' AND op='create' ORDER BY id""").fetchall()
    if blocked:
        confirmed = [r for r in blocked if (r["last_error"] or "").startswith(CONFIRMED_REJECTION + ": ")]
        first = (confirmed or blocked)[0]
        L.append("노션 전송 차단 %d건 · 확정 거부 %d건 · 대기열 %d · %s" %
                 (len(blocked), len(confirmed), first["id"], first["last_error"] or "사유 없음"))
    stopped = con.execute("""SELECT COUNT(*) FROM queue q JOIN meta m ON m.k=? || q.id
      WHERE q.status='결과 미확인' AND q.op='create' AND CAST(m.v AS INTEGER)>=?""",
                          (UNCERTAIN_ROUNDS, c.get("uncertain_max_rounds", DEFAULTS["uncertain_max_rounds"]))).fetchone()[0]
    if stopped:
        L.append("결과 미확인 자동 확인 중단 %d건" % stopped)
    st = {r["stage"]: dict(r) for r in con.execute("SELECT * FROM worker_state")}
    if not st:
        return L + ["작업자: 아직 한 번도 안 돎(등록 전이거나 첫 실행 전)"] + usage_lines(con, c) + missed_lines(con, c)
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
    backlog = seg.get("대기", 0) + seg.get("실패", 0) + seg.get("차단", 0)
    lag = "따라잡는 중" if seg.get("대기", 0) > 2 else "정상"
    if not c.get("llm_extract", False):
        lag = "전체 추출 꺼짐(설정)"
    if seg.get("차단"):  # 재시도 소진 — 같은 세션 뒤 구간이 순서 때문에 멈춰 있다
        from .worker import blocked_line
        L.append(blocked_line(con))
    L.append("미처리 구간 %d(실패 %d · 차단 %d) · 대기열 대기 %d · 결과 미확인 %d · 대상 거부 %d · 검사 거부 %d · 실패 %d · 오너 편집 %d · 지연 %s" % (
        backlog, seg.get("실패", 0), seg.get("차단", 0), q.get("대기", 0), q.get("결과 미확인", 0), q.get("대상 거부", 0),
        q.get("검사 거부", 0), q.get("실패", 0), q.get("오너 편집", 0), lag))
    L += usage_lines(con, c)
    errs = [r for r in con.execute("SELECT path, parse_errors FROM files WHERE parse_errors>0")]
    if errs:
        L.append("파서 실패: %d개 파일 %d줄 — 건수 미확인" % (len(errs), sum(r["parse_errors"] for r in errs)))
    rq = counter(con, today(), REQUESTION_KEY)  # 새 규칙 카운터만 — 옛 규칙의 'requestion' 은 과잉 판정이라 안 센다
    calls = counter(con, today(), "extract_calls")
    if rq:
        L.append("재질문 발생(오늘) %d" % rq)
    if c.get("cap_mode", "budget") == "segments" and seg.get("대기", 0) and calls >= c["daily_extract_cap"]:  # 예산 모드에선 하루 상한이 없다
        L.append("밀린 분량: 구간 %d (하루 상한 %d 도달)" % (seg["대기"], c["daily_extract_cap"]))
    # 확인 필요 — 담당별 건수 + 가장 오래된 경과일
    rv = {}
    retro = _retro_unconfirmed(con)
    for r in con.execute("""SELECT page_id, review_owner, review_date FROM records WHERE review='확인 필요'
                          AND NOT (db='todo' AND COALESCE(status,'') IN ('기다림','보류(조건 부족)'))"""):
        if r["page_id"] in retro:  # 소급 미확정은 대기열에서 뺀다(recall 보조 결과로만)
            continue
        k = r["review_owner"] or "미정"
        a = _age_days(r["review_date"])
        cur = rv.get(k, [0, 0])
        rv[k] = [cur[0] + 1, max(cur[1], a or 0)]
    if rv:
        L.append("확인 필요: " + " · ".join("%s %d건(최고 %d일)" % (k, v[0], v[1]) for k, v in sorted(rv.items())))
        over = [k for k, v in rv.items() if v[1] > c["review_overdue_days"]]
        if over:
            L.append("먼저 처리: 기준일 %d일을 넘긴 확인 필요(%s) — 허브 첫 일" % (c["review_overdue_days"], ", ".join(over)))
    if retro:
        L.append("소급 미확정 %d건 — 시작 주입·관련 결정 주입·확인 필요 대기열·자동 검토에서 제외(recall 보조 결과로만)" % len(retro))
    L += missed_lines(con, c)
    return L


def _embedding_backlog_lines(c, now=None, *, document_dir=None, conversation_dir=None):
    from .. import conv
    from ..indexer import document_generation
    lines = []
    now = time.time() if now is None else now
    try:
        directory = document_dir or document_generation()
        path = os.path.join(directory, 'vectors_meta.json')
        with open(path, encoding='utf-8') as f:
            docs = json.load(f)
        pending = docs.get('pending_hashes', [])
        since = docs.get('pending_since', {})
        saved_at = os.path.getmtime(path)
        oldest = min((since.get(h, saved_at) for h in pending), default=now)
        lines.append(_embedding_backlog_line("문서", len(pending), now - oldest))
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        lines.append("⚠ 문서 임베딩 밀림을 읽지 못함")
    try:
        directory = conversation_dir or os.path.expanduser(c.get('semantic_dir') or conv.CONV_DIR)
        state = conv.load_semantic_state(directory)
        if state.get('last_tick') is not None or state.get('built_at') or state['pending']:
            pending = state['pending']
            since = state.get('pending_since', {})
            oldest = min((since.get(h, state.get('queue_since', now)) for h in pending), default=now)
            lines.append(_embedding_backlog_line("대화", len(pending), now - oldest))
    except (OSError, ValueError):
        lines.append("⚠ 대화 임베딩 밀림을 읽지 못함")
    return lines


def _embedding_backlog_line(label, count, age):
    warning = "⚠ " if count > 16 or (count and age >= 86400) else ""
    return "%s%s 임베딩 밀림 %d개 · 최장 %d분" % (warning, label, count, max(0, int(age // 60)))


def _retro_unconfirmed(con):
    from .usage import retro_unconfirmed_ids
    try:
        return retro_unconfirmed_ids(con)  # 후보 연결·props.소급 공통 판별
    except Exception:
        return set()


def missed_lines(con, c):
    """놓친 결정 찾기가 못 본 오너 메시지(밀린 건수)와 이어보기 지점 — 조용히 버리지 않고 보여 준다."""
    try:
        from .review import missed_backlog
        n, cur = missed_backlog(con)
    except Exception:
        return []
    per = c.get("review_missed_batch", 15) * c.get("review_missed_batches", 60)
    if not c.get("llm_extract", False):
        return ["놓친 결정 찾기: 아직 못 본 오너 메시지 %d개(이어보기 지점 %s) · 전체 추출 꺼짐(설정)" % (n, (cur or "처음")[:16])]
    return ["놓친 결정 찾기: 아직 못 본 오너 메시지 %d개(이어보기 지점 %s) · 주 1회 최대 %d개씩 사용량 예산 안에서" % (n, (cur or "처음")[:16], per)]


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
        if not c.get("llm_extract", False):
            L.append("소급: 남은 구간 %d · 전체 추출 꺼짐(설정)" % p["left"])
            return L
        L.append("소급: 남은 구간 %d · 주당 최대 %d구간(%s) · 지난 7일 처리 %d · 예상 완료 %s · 밤 %02d~%02d시만" % (
            p["left"], p["per_week"], p["basis"], p["done7"], p["eta"] or "-", r["hours"][0], r["hours"][1]))
    return L
