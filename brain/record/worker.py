"""작업자 하나: 실행 잠금 · 단계별 상태 · 하루 처리 상한 · 새 구간 없으면 모델 호출 0.

순서: 설정 git → 수집 → 구간 → 추출 → 훅 후보 묶기 → 후보→로컬 원본 행 → (노션 발행 대기열) 결과 미확인 해소·전송
→ (하루 1회) GitHub 사본(로컬)·지식 발행·백업·대화 색인 → POLICY 사본(원본이 바뀌었을 때만).
"""
import datetime
import fcntl
import json
import os
import time

from . import DEFAULTS, cfg, log, now_iso, parse_ts, today
from .claude import ClaudeError
from .db import bump, connect, counter, meta_get, meta_set, stage_err, stage_ok, tx


class Locked(Exception):
    pass


def acquire(c):
    os.makedirs(os.path.dirname(c["lock"]), exist_ok=True)
    fd = os.open(c["lock"], os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise Locked()
    os.ftruncate(fd, 0)
    os.write(fd, ("%d %s\n" % (os.getpid(), now_iso())).encode())
    return fd


NIGHT_HOURS = [1, 6]  # 야간 일(대화 색인·임베딩·백업·GitHub·지식 발행)을 하는 시간대(로컬 시). c["night_hours"] 로 바꾼다
DAYTIME_DOCS_STAGE = "낮 문서 색인"


def _night_date(c, now):
    """야간 창을 시작한 로컬 날짜. 창 밖이면 다음 밤까지 기다린다."""
    lo, hi = c.get("night_hours") or NIGHT_HOURS
    local = time.localtime(now)
    h = local.tm_hour
    inside = (lo <= h < hi) if lo <= hi else (h >= lo or h < hi)
    if not inside:
        return None
    day = datetime.date(local.tm_year, local.tm_mon, local.tm_mday)
    if lo > hi and h < hi:
        day -= datetime.timedelta(days=1)
    return day.isoformat()


def in_night(c, now=None):
    return _night_date(c, time.time() if now is None else now) is not None


def _night_due(con, c, night, job, stage):
    done = meta_get(con, "night_" + job)
    if done is not None:
        return done != night
    if stage:  # 기존 DB에서는 단계별 성공 기록으로 현재 창의 완료를 확인한다.
        row = con.execute("SELECT last_ok FROM worker_state WHERE stage=? AND err_kind IS NULL",
                          (stage,)).fetchone()
        last_ok = parse_ts(row["last_ok"]) if row else None
        if last_ok and _night_date(c, last_ok.timestamp()) == night:
            meta_set(con, "night_" + job, night)
            return False
    return True


def _night_complete(con, pending, job, night):
    meta_set(con, "night_" + job, night)
    pending.remove(job)


def _is_retro(units_json, since):
    try:
        u0 = (json.loads(units_json or "[]") or [{}])[0]
    except ValueError:
        return False
    return bool(u0.get("ts") and since and u0["ts"] < since)


def _has_live_work(con, c, since):
    retro_sessions = set()
    for r in con.execute("SELECT session_id, units, status, attempts FROM segments WHERE status<>'성공' ORDER BY id"):
        session = r["session_id"]
        if session in retro_sessions:
            continue
        if _is_retro(r["units"], since):
            retro_sessions.add(session)
        elif r["status"] in ("대기", "실패", "추출 중") and r["attempts"] < c["max_attempts"]:
            return True
    return False


def order_segments(segs):
    """추출 순서: 라이브 먼저, 소급 나중 — 단 같은 세션 안은 구간 id 순서(since 경계에 걸친 세션의 순서가 뒤집히지 않게).
    세션 단위 묶음: 세션에 소급 구간이 하나라도 있으면 그 세션 전체가 소급 쪽 묶음에 든다."""
    retro_sess = {s["session_id"] for s in segs if s["_retro"]}
    first = {}
    for s in segs:
        first[s["session_id"]] = min(first.get(s["session_id"], s["id"]), s["id"])
    return sorted(segs, key=lambda x: (x["session_id"] in retro_sess, first[x["session_id"]], x["id"]))


REORDER_KEY = "reextract_after:"
REORDER_REASON = "재추출: 같은 세션 앞 구간을 먼저 처리한 뒤 순서대로"


def pending_by_session(con):
    """세션 → 아직 처리 안 한(성공 아닌: 대기·실패·추출 중·재시도 대기·관문 보류) 구간 id 목록(오름차순)."""
    out = {}
    for r in con.execute("SELECT id, session_id FROM segments WHERE status<>'성공' ORDER BY id"):
        out.setdefault(r["session_id"], []).append(r["id"])
    return out


BLOCKED = "차단"  # 재시도 한도(max_attempts)를 다 쓴 구간 — 같은 세션 뒤 구간이 순서 때문에 보류되므로 경고하고 손으로 재시작


def mark_blocked(con, c):
    """재시도를 다 쓴 실패·추출 중 구간 → '차단'(사유 앞에 '재시도 소진'). → 새로 차단한 구간 수. 모델 호출 없음."""
    from .db import changelog, tx as _tx
    ids = [r["id"] for r in con.execute("SELECT id FROM segments WHERE status IN ('실패','추출 중') AND attempts>=?",
                                        (c["max_attempts"],))]
    if ids:
        with _tx(con):
            for i in ids:
                con.execute("UPDATE segments SET status=?, reason='재시도 소진(' || attempts || '회): ' || COALESCE(reason,''), updated_at=? "
                            "WHERE id=?", (BLOCKED, now_iso(), i))
                changelog(con, "구간 차단(재시도 소진)", "seg:%d" % i, {})
    return len(ids)


def blocked_info(con):
    """차단 구간마다 (구간 id, 세션, 그 세션에서 순서 때문에 보류되는 뒤 구간 수, 사유)."""
    out = []
    for r in con.execute("SELECT id, session_id, reason FROM segments WHERE status=? ORDER BY id", (BLOCKED,)).fetchall():
        n = con.execute("SELECT COUNT(*) FROM segments WHERE session_id=? AND id>? AND status<>'성공'", (r["session_id"], r["id"])).fetchone()[0]
        out.append((r["id"], r["session_id"] or "-", n, r["reason"] or ""))
    return out


def blocked_line(con):
    """경고 한 줄(없으면 None) — 작업자 결과·status·시작 주입이 같이 쓴다."""
    info = blocked_info(con)
    if not info:
        return None
    parts = ["세션 %s 구간 %d(뒤 구간 %d 보류)" % (s[:8], i, n) for i, s, n, _ in info[:5]]
    return "⚠ 재시도 소진 차단 %d구간: %s%s — 원인을 고친 뒤 brain-rec unblock %s --reason .." % (
        len(info), " · ".join(parts), " 외" if len(info) > 5 else "", ",".join(str(i) for i, _, _, _ in info))


def mark_reordered(con, apply=False):
    """이미 순서가 뒤집힌 세션(앞 구간 미처리인데 뒤 구간 성공)을 찾아 '앞 구간 처리 뒤 재추출' 표시를 남긴다.
    → [(세션, 뒤 구간 id, 앞 미처리 구간 id 목록)]."""
    from .db import tx as _tx
    pend = pending_by_session(con)
    out = []
    for r in con.execute("SELECT id, session_id FROM segments WHERE status='성공' ORDER BY id").fetchall():
        early = [i for i in pend.get(r["session_id"], []) if i < r["id"]]
        if early and meta_get(con, REORDER_KEY + str(r["id"])) is None:
            out.append((r["session_id"], r["id"], early))
    if apply and out:
        with _tx(con):
            for sess, sid, early in out:
                meta_set(con, REORDER_KEY + str(sid), json.dumps({"session": sess, "earlier": early, "at": now_iso()}))
    return out


def release_reordered(con):
    """표시된 뒤 구간: 그 세션의 표시 안 된 앞 구간이 모두 끝났으면 옛 산출을 거두고 '대기'로(이번 회차부터 id 순서로 재추출).
    → 풀린 구간 수."""
    from .extract import retract_segments
    marks = {}
    for r in con.execute("SELECT k FROM meta WHERE k LIKE ?", (REORDER_KEY + "%",)).fetchall():
        sid = int(r["k"][len(REORDER_KEY):])
        seg = con.execute("SELECT session_id FROM segments WHERE id=?", (sid,)).fetchone()
        if seg:
            marks.setdefault(seg["session_id"], []).append(sid)
    n = 0
    for sess, ids in marks.items():
        first = min(ids)
        if con.execute("SELECT COUNT(*) FROM segments WHERE session_id=? AND id<? AND status<>'성공'", (sess, first)).fetchone()[0]:
            continue
        retract_segments(con, sorted(ids), REORDER_REASON, clear_unresolved=False,
                         meta_del=[REORDER_KEY + str(i) for i in ids])
        n += len(ids)
    return n


def _brief(st):
    if not isinstance(st, dict):
        return str(st)
    parts = []
    for db, v in st.items():
        if isinstance(v, dict):
            parts.append("%s 새%d 바뀜%d 오너%d 삭제%d" % (db, v.get("new", 0), v.get("changed", 0), v.get("owner_edit", 0),
                                                    v.get("deleted", 0)))
        else:
            parts.append("%s=%s" % (db, v))
    return " · ".join(parts)


def _sync_vectors(con, c, res):
    if not c.get("vectors", True) and not c.get('semantic_tick', False):
        return True
    try:
        from .. import load_config
        if c.get('semantic_tick', False):
            from .semantic import tick
            conf = load_config()
            conf['record'] = c
            result = tick(conf, record_con=con)
            if result.get("reason") in ("interval", "locked"):
                # 같은 회차의 앞 단계에서 완료됐다면 그 결과를 쓴다.
                previous = res.setdefault("semantic_tick", result)
                return not (previous.get("reason") or previous.get("error"))
            res["semantic_tick"] = result
            if result.get("error"):
                res["record_vectors_error"] = result["error"]
                stage_err(con, "기록 벡터", "변환", result["error"])
                return False
            stage_ok(con, "기록 벡터", str(result))
            return True
        from .vectors import sync_records, projection_config, projection_enabled
        conf = load_config()
        conf["record"] = c
        res["record_vectors"] = sync_records(con, conf)
        stage_ok(con, "기록 벡터", str(res["record_vectors"]))
        if projection_enabled(conf):
            res['record_projections'] = sync_records(con, projection_config(conf))
            stage_ok(con, '기록 투영 벡터', str(res['record_projections']))
        return True
    except Exception as e:
        stage_err(con, "기록 벡터", "변환", type(e).__name__)
        res["record_vectors_error"] = type(e).__name__
        return False


def _sync_daytime_docs(con, c, res, stop_at):
    work = res["daytime_docs"] = {}
    step = "index"
    try:
        from .. import load_config
        from ..indexer import build, embed_documents

        conf = dict(load_config(), record=c)
        work["index"] = build(conf, daytime=True, record_db=c["db"])
        if work["index"].get("skipped") == "locked":
            return
        step = "embed"
        now = time.monotonic()
        remaining = min(c.get("daytime_docs_max_sec", DEFAULTS["daytime_docs_max_sec"]), stop_at - time.time())
        work["embed"] = (embed_documents(conf, all_pending=True, deadline=now + remaining, daytime=True)
                         if remaining > 0 else {"skipped": "budget"})
        if work["embed"].get("skipped") == "locked":
            return
    except Exception as e:
        work[step] = {"error": ("%s: %s" % (type(e).__name__, e))[:200]}
    if work[step].get("error"):
        stage_err(con, DAYTIME_DOCS_STAGE, step, str(work))
    else:
        stage_ok(con, DAYTIME_DOCS_STAGE, str(work))


def run(c=None, no_sync=False, extract=True, send=True):
    """작업자 한 회차. 안의 모든 claude 호출(노션 중계·POLICY 사본 등)이 전역 cfg() 가 아니라 이 c 로 관문·기록한다(guard_cfg)."""
    from .usage import guard_cfg
    c = c or cfg()
    with guard_cfg(c):
        return _run(c, no_sync, extract, send)


def _run(c, no_sync, extract, send):
    llm_extract = c.get("llm_extract", False)
    extract = extract and llm_extract
    try:
        fd = acquire(c)
    except Locked:
        return {"skip": "이미 실행 중"}
    con = None
    try:
        t0 = time.time()
        stop_at = t0 + c["run_max_sec"]
        con = connect(c["db"])
        res = {"cost": 0.0}
        if not llm_extract:
            res["extract"] = "전체 추출 꺼짐(설정)"
        cost_box = []
        prev = meta_get(con, "run_open")
        if prev:  # 직전 실행이 끝 표시 없이 멈췄다(강제 종료·잠자기 중 종료 등)
            stage_err(con, "작업자", "중단", "직전 실행 %s 이 끝나지 않음" % prev)
        meta_set(con, "run_open", "%d %s" % (os.getpid(), now_iso()))
        since = meta_get(con, "since") or c.get("since")
        if not since:
            since = now_iso()
        meta_set(con, "since", since)
        if not no_sync and time.time() < stop_at:
            _sync_vectors(con, c, res)  # 매 시작 전체 대조: 로그 밖 변경도 exact hash로 복구
        # 설정 git(로컬, 모델 호출 없음)
        ids = None
        try:
            from . import cfggit
            from .send import allow_ids
            ids = allow_ids(con, c)
            res["config_git"] = cfggit.run(con, c, ids)
            stage_ok(con, "설정 git", str(res["config_git"])[:200])
        except Exception as e:
            stage_err(con, "설정 git", "git", e)
        # 수집
        try:
            from .collect import collect, segment
            from .usage import rcfg
            # 소급(기준 시각 앞): 같은 작업자가 같은 표로 모은다. 추출은 밤·주간 소급 상한 안에서만(아래)
            csince = min(since, rcfg(c)["since"]) if rcfg(c)["enabled"] and rcfg(c).get("since") else since
            n, errs, bad = collect(con, c, csince)
            made = segment(con, c)
            res.update({"new_messages": n, "parse_errors": errs, "segments_made": made})
            if errs:
                stage_err(con, "수집", "파서 실패", "%d줄(건수 미확인) %s" % (errs, bad[:3]))
            else:
                stage_ok(con, "수집", "새 메시지 %d · 새 구간 %d" % (n, made))
        except Exception as e:
            stage_err(con, "수집", "작업자", e)
        # 야간 일(하루 1회): GitHub 사본(로컬 할 일) · 지식 발행 · 백업 보관본 · 대화 색인. 결정·할 일은 로컬 원본이라 노션 동기화 없음
        from . import policy
        night = None if no_sync else _night_date(c, time.time())
        jobs = {"github": "GitHub", "backup": "백업", "conv": "대화 색인"}
        jobs["embed_backlog"] = None
        if c.get("vectors", True) or c.get("semantic_tick", False):
            jobs["vectors"] = None
        if send:
            jobs["publish"] = "지식 발행"
        pending = set()
        night_schedule_failed = False
        if night:
            for job, stage in jobs.items():
                try:
                    if _night_due(con, c, night, job, stage):
                        pending.add(job)
                except Exception as e:
                    if job not in {"conv", "embed_backlog"}:
                        night_schedule_failed = True
                    stage_err(con, stage or ("임베딩 밀림" if job == "embed_backlog" else "기록 벡터"), "야간 일정", e)
        pol = False
        try:
            if not no_sync:
                pol = bool(policy.pending(con, c))
        except Exception as e:
            stage_err(con, "POLICY 사본", "대상 확인", e)
        # 모델을 부를 일이 있을 때만 인증 확인 — 구독(claude.ai)이 아니면 모델 호출 0(API 과금 경로 차단)
        try:
            if c.get("require_subscription", True):
                need = (extract and con.execute("SELECT 1 FROM segments WHERE status IN ('대기','실패','추출 중') LIMIT 1").fetchone()
                        or send and con.execute("SELECT 1 FROM queue WHERE status IN ('대기','결과 미확인','실패','보냄') LIMIT 1").fetchone()
                        or pol or "publish" in pending and con.execute(
                            "SELECT 1 FROM records WHERE db='note' AND status='검증됨' AND notion_page_id IS NULL LIMIT 1").fetchone())
                if need:
                    from .claude import auth_method
                    am = auth_method()
                    res["auth"] = am
                    if am != "claude.ai":
                        prev = prev or "인증"
                        stage_err(con, "작업자", "인증", "authMethod=%s — 모델 호출 안 함" % am)
                        extract = send = False
        except Exception as e:
            prev = prev or "인증"
            stage_err(con, "작업자", "인증", e)
            extract = send = False
        extract_error = None
        try:
            # 건너뛸 프로젝트 폴더의 소급 구간은 모델 없이 넘긴다(시간대·예산과 무관 — 호출이 없다)
            from .usage import rcfg as _rcfg, skip_retro_segments
            if llm_extract and _rcfg(c)["enabled"]:
                res["retro_skipped_folders"] = skip_retro_segments(con, c, since)
            # 앞 구간이 다 끝났으면 뒤 구간을 다시 대기로(모델 호출 없음)
            if llm_extract:
                res["reorder_released"] = release_reordered(con)
            # 추출
            if extract:  # 사용량 예산(5시간 창·주간 %) — 넘으면 이번 회차는 쉬고 밀린 분량으로 둔다. 소급은 밤에만
                from .claude import logged_probe
                from .usage import gate
                # 할 라이브 구간이 없으면 관문(낡은 값이면 probe 호출)도 건너뛴다.
                okb, why = gate(c, probe_fn=logged_probe(c)) if _has_live_work(con, c, since) else (
                    True, "추출할 구간 없음 — 관문 생략")
                res["budget"] = why
                if not okb:
                    extract = False
                    res["backlog"] = "사용량 예산: " + why
                    stage_err(con, "추출", "사용량 예산", why)
            if extract:
                from .extract import extract_segment
                cap = c["daily_extract_cap"] if c.get("cap_mode", "budget") == "segments" else 10 ** 9
                ok = fail = 0
                from .usage import log_call, rate_over, rcfg, retro_gate
                segs = [dict(r) for r in con.execute(
                    "SELECT * FROM segments WHERE status IN ('대기','실패','추출 중') AND attempts<? ORDER BY id", (c["max_attempts"],))]
                for seg in segs:
                    u0 = (json.loads(seg["units"] or "[]") or [{}])[0]
                    seg["_retro"] = bool(u0.get("ts") and u0["ts"] < since)
                segs = order_segments(segs)  # 라이브 먼저, 같은 세션 안은 구간 id 순서
                pend = pending_by_session(con)  # 같은 세션의 앞 구간이 아직 처리 안 됐으면 뒤 구간(라이브 포함)도 보류
                retro_skipped = held = 0
                for seg in segs:
                    if time.time() >= stop_at:
                        break
                    sp = pend.get(seg["session_id"]) or []
                    if sp and sp[0] < seg["id"]:
                        held += 1
                        retro_skipped += 1 if seg["_retro"] else 0  # 소급 구간이면 '소급 남은 구간'에도 센다
                        continue
                    if seg["_retro"]:
                        okr, why_r = retro_gate(con, c)
                        if not okr:
                            retro_skipped += 1
                            res["retro"] = why_r
                            continue
                        if rcfg(c).get("skip_no_owner", True) and not any(u.get("role") == "user" for u in json.loads(seg["units"])):
                            with tx(con):  # 제외 규칙 b: 오너 발화 0 구간은 모델을 안 부른다
                                con.execute("UPDATE segments SET status='성공', reason='소급: 오너 발화 없음 — 모델 안 부름', updated_at=? WHERE id=?",
                                            (now_iso(), seg["id"]))
                            if seg["id"] in sp:
                                sp.remove(seg["id"])
                            continue
                    if counter(con, today(), "extract_calls") >= cap:
                        res["backlog"] = "하루 상한 %d 도달" % cap
                        break
                    if seg["status"] == "실패" and parse_ts(seg["updated_at"]) and \
                            time.time() - parse_ts(seg["updated_at"]).timestamp() < c["retry_sec"]:
                        continue
                    try:
                        k, meta = extract_segment(con, c, seg)
                        ok += 1
                        if seg["id"] in sp:
                            sp.remove(seg["id"])
                        cost_box.append(meta["cost"])
                        if meta.get("calls", 1):
                            log_call(con, "retro" if seg["_retro"] else "live", meta.get("rate"), seg["id"])
                        over = rate_over(c, meta.get("rate"))  # 진행 중에도 5시간 창·주간 한도 확인
                        if over:
                            res["backlog"] = "사용량 예산: %s — 남은 구간은 다음 회차" % over
                            break
                    except (ClaudeError, ValueError, KeyError, TypeError) as e:
                        kind = getattr(e, "kind", "파싱 실패")
                        if kind == "사용량 예산":  # 관문에 막힌 것 — 구간 실패가 아니다(시도 횟수도 안 씀)
                            res["backlog"] = "사용량 예산: %s" % str(e)[:120]
                            stage_err(con, "추출", kind, str(e)[:200])
                            break
                        fail += 1
                        with tx(con):
                            con.execute("UPDATE segments SET status='실패', reason=?, updated_at=? WHERE id=?",
                                        ("%s: %s" % (kind, str(e)[:300]), now_iso(), seg["id"]))
                            # 실패한 추출 호출도 사용량 기록에 남긴다 — 호출이 사용량을 썼을 수 있다
                            log_call(con, ("retro" if seg["_retro"] else "live") + "-실패", getattr(e, "rate", None), seg["id"])
                        stage_err(con, "추출", kind, "구간 %d: %s" % (seg["id"], str(e)[:200]))
                res.update({"extracted": ok, "extract_failed": fail})
                if held:
                    res["held_order"] = held  # 같은 세션 앞 구간이 남아 보류한 구간 수
                if retro_skipped:
                    res["retro_waiting"] = retro_skipped
                if ok and not fail:
                    stage_ok(con, "추출", "구간 %d" % ok)
        except Exception as e:
            extract_error = e
        # 재시도를 다 쓴 구간은 '차단'으로 표시하고 경고 — 같은 세션 뒤 구간이 순서 보류로 조용히 멈추지 않게
        try:
            if llm_extract:
                mark_blocked(con, c)
            bl = blocked_line(con)
            if bl:
                res["blocked"] = bl
                stage_err(con, "추출", "재시도 소진", bl)
        except Exception as e:
            stage_err(con, "추출", "차단 표시", e)
        if extract_error is not None:
            stage_err(con, "추출", "작업자", extract_error)
        # 훅 후보 묶기 + 후보→행
        try:
            from .rows import merge_captures, plan_rows
            from .send import allow_ids
            res["captures"] = merge_captures(con, c)
            res["rows"] = plan_rows(con, c, allow_ids(con, c) if ids is None else ids)
            stage_ok(con, "행", str(res["rows"]))
        except Exception as e:
            stage_err(con, "행", "작업자", e)
        if not no_sync and time.time() < stop_at:
            _sync_vectors(con, c, res)  # 행 갱신 commit 뒤; 실패해도 전송 단계와 분리
        # 전송
        if send:
            try:
                from .send import mark_stale_sent, resolve_uncertain, retry_failed
                mark_stale_sent(con, c)
                retry_failed(con, c)
                res["uncertain"] = resolve_uncertain(con, c, cost_box)
                stage_ok(con, "결과 미확인", str(res["uncertain"]))
            except Exception as e:
                stage_err(con, "결과 미확인", "노션", e)
            try:
                from .send import send_creates
                s1, f1 = send_creates(con, c, cost_box, stop_at)
                res["sent"], res["send_failed"] = s1, f1
                if f1:
                    stage_err(con, "전송", "노션", "실패 %d" % f1)
                else:
                    stage_ok(con, "전송", "보냄 %d" % s1)
            except Exception as e:
                stage_err(con, "전송", "노션", e)
        # 시간 상한은 단계 시작 전에 확인한다. 완료 표시는 실제로 끝난 단계에만 남긴다.
        if "github" in pending and time.time() < stop_at:
            try:
                from .github import sync_github
                res["github"] = sync_github(con, c)
                if res["github"]["실패"]:
                    stage_err(con, "GitHub", "GitHub", "조회 실패 %d" % res["github"]["실패"])
                else:
                    stage_ok(con, "GitHub", str(res["github"]))
                    _night_complete(con, pending, "github", night)
            except Exception as e:
                stage_err(con, "GitHub", "GitHub", e)
        if send and "publish" in pending and time.time() < stop_at:
            try:
                from .send import publish_verified, send_creates
                res["publish"] = publish_verified(con, c)
                s1, f1 = send_creates(con, c, cost_box, stop_at)
                if f1:
                    stage_err(con, "지식 발행", "노션", "실패 %d" % f1)
                elif not con.execute("""SELECT 1 FROM queue WHERE op='create' AND req_key LIKE 'pub:%'
                  AND status IN ('대기','결과 미확인','실패','보냄') LIMIT 1""").fetchone():
                    stage_ok(con, "지식 발행", "보냄 %d" % s1)
                    _night_complete(con, pending, "publish", night)
            except Exception as e:
                stage_err(con, "지식 발행", "노션", e)
        if "backup" in pending and time.time() < stop_at:
            try:
                from . import backup
                d, man = backup.make(con, c, day=night)
                kept, gone = backup.prune(backup.bdir(c), **(c.get("backup", {}).get("keep") or {}))
                res["backup"] = {"dir": d, "counts": man["counts"], "pruned": len(gone)}
                stage_ok(con, "백업", "%s 행 %s · 남김 %d" % (d[-10:], man["counts"], len(kept)))
                _night_complete(con, pending, "backup", night)
            except Exception as e:
                stage_err(con, "백업", "백업", e)
        if "vectors" in pending and time.time() < stop_at:
            try:
                if _sync_vectors(con, c, res):
                    _night_complete(con, pending, "vectors", night)
            except Exception as e:
                stage_err(con, "기록 벡터", "야간 완료 표시", e)
        if night and not night_schedule_failed and not (pending - {"conv", "embed_backlog"}):
            try:
                if meta_get(con, "last_sync_night") != night:
                    with tx(con):
                        meta_set(con, "last_sync", now_iso())
                        meta_set(con, "last_sync_night", night)
            except Exception as e:
                stage_err(con, "야간 동기화", "완료 표시", e)
        if "conv" in pending and time.time() < stop_at:  # 실패는 같은 밤에 다시 시도한다.
            try:
                from .. import conv
                m = conv.build(days=c.get("conv_days"))
                res["conv_index"] = {"pieces": m["pieces"], "messages": m["messages"]}
                stage_ok(con, "대화 색인", "조각 %s" % m["pieces"])
                with tx(con):
                    meta_set(con, "last_conv_sync", now_iso())
                    _night_complete(con, pending, "conv", night)
            except Exception as e:
                log(c, "대화 색인 실패 %s" % e)
                stage_err(con, "대화 색인", "색인", "%r" % (e,))
                bump(con, today(), "conv_index_fail")
                res["conv_index_error"] = str(e)[:200]
        if night and c.get("conv_embed", True) and res.get("semantic_tick", {}).get("pending"):
            pending.add("embed_backlog")
        if "embed_backlog" in pending and time.time() < stop_at:
            try:
                from .. import load_config
                from ..indexer import embed_documents
                from .semantic import drain_night
                lo, hi = c.get("night_hours") or NIGHT_HOURS
                window_end = (datetime.datetime.fromisoformat(night)
                              + datetime.timedelta(hours=hi + (24 if lo > hi else 0))).timestamp()
                conf = dict(load_config(), record=c)
                work = res["embed_backlog"] = {}
                now = time.monotonic()
                deadline = now + max(0, min(stop_at, window_end) - time.time())
                do_conv = c.get("conv_embed", True)
                try:
                    work["docs"] = embed_documents(conf, all_pending=True,
                                                   deadline=(now + deadline) / 2 if do_conv else deadline)
                except Exception as e:
                    work["docs"] = dict(error=type(e).__name__)
                if do_conv:
                    try:
                        work["conv"] = drain_night(conf, deadline=deadline)
                    except Exception as e:
                        work["conv"] = dict(error=type(e).__name__)
                if "conv" not in pending and all(r.get("pending") == 0 for r in work.values()):
                    stage_ok(con, "임베딩 밀림", str(work))
                    with tx(con):
                        _night_complete(con, pending, "embed_backlog", night)
                elif any(r.get("error") for r in work.values()):
                    stage_err(con, "임베딩 밀림", "변환", str(work))
            except Exception as e:
                stage_err(con, "임베딩 밀림", "야간 완료 표시", e)
        # 로컬 md 사본(POLICY·블로그 글·보고서): 원본 해시가 바뀐 것만, 사용량 예산 안에서
        if send and pol:
            try:
                from .send import allow_ids as _ids
                res["copies"] = policy.run_all(con, c, _ids(con, c), cost_box)
                errs = {k: v["error"] for k, v in res["copies"].items() if isinstance(v, dict) and v.get("error")}
                if errs:
                    stage_err(con, "POLICY 사본", "노션", str(errs)[:300])
                else:
                    stage_ok(con, "POLICY 사본", str(res["copies"])[:200])
            except Exception as e:
                stage_err(con, "POLICY 사본", "노션", e)
        if not no_sync and not night and c.get("daytime_docs", DEFAULTS["daytime_docs"]) and time.time() < stop_at:
            _sync_daytime_docs(con, c, res, stop_at)
        res["cost"] = round(sum(cost_box), 4)
        res["model_calls"] = len(cost_box) + res.get("extract_failed", 0)
        res["sec"] = round(time.time() - t0, 1)
        meta_set(con, "last_run", now_iso())
        con.execute("DELETE FROM meta WHERE k='run_open'")
        if not prev:
            stage_ok(con, "작업자", "정상 종료")
        log(c, "worker %s" % res)
        return res
    finally:
        try:
            if con is not None:
                con.close()
        finally:
            os.close(fd)
