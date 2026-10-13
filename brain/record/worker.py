"""작업자 하나: 실행 잠금 · 단계별 상태 · 하루 처리 상한 · 새 구간 없으면 모델 호출 0.

순서: 설정 git → 수집 → 구간 → 추출 → 훅 후보 묶기 → 후보→로컬 원본 행 → (노션 발행 대기열) 결과 미확인 해소·전송
→ (하루 1회) GitHub 사본(로컬)·지식 발행·백업·대화 색인 → POLICY 사본(원본이 바뀌었을 때만).
"""
import fcntl
import json
import os
import time

from . import cfg, log, now_iso, parse_ts, today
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


def _due(con, key, hours):
    t = parse_ts(meta_get(con, key))
    return (not t) or (time.time() - t.timestamp() > hours * 3600)


NIGHT_HOURS = [1, 6]  # 야간 일(대화 색인·임베딩·백업·GitHub·지식 발행)을 하는 시간대(로컬 시). c["night_hours"] 로 바꾼다


def in_night(c, now=None):
    """지금이 야간 시간대인가. 밤을 놓치면(맥이 자고 있었다 등) 24시간 조건이 계속 '됨'이라 다음 밤 시간대에 돈다."""
    lo, hi = c.get("night_hours") or NIGHT_HOURS
    h = time.localtime(now or time.time()).tm_hour
    return (lo <= h < hi) if lo <= hi else (h >= lo or h < hi)


def order_segments(segs):
    """추출 순서: 라이브 먼저, 소급 나중 — 단 같은 세션 안은 구간 id 순서(since 경계에 걸친 세션의 순서가 뒤집히지 않게).
    세션 단위 묶음: 세션에 소급 구간이 하나라도 있으면 그 세션 전체가 소급 쪽 묶음에 든다."""
    retro_sess = {s["session_id"] for s in segs if s["_retro"]}
    first = {}
    for s in segs:
        first[s["session_id"]] = min(first.get(s["session_id"], s["id"]), s["id"])
    return sorted(segs, key=lambda x: (x["session_id"] in retro_sess, first[x["session_id"]], x["id"]))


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


def run(c=None, no_sync=False, extract=True, send=True):
    c = c or cfg()
    try:
        fd = acquire(c)
    except Locked:
        return {"skip": "이미 실행 중"}
    t0 = time.time()
    stop_at = t0 + c["run_max_sec"]
    con = connect(c["db"])
    res = {"cost": 0.0}
    cost_box = []
    try:
        prev = meta_get(con, "run_open")
        if prev:  # 직전 실행이 끝 표시 없이 멈췄다(강제 종료·잠자기 중 종료 등)
            stage_err(con, "작업자", "중단", "직전 실행 %s 이 끝나지 않음" % prev)
        meta_set(con, "run_open", "%d %s" % (os.getpid(), now_iso()))
        since = meta_get(con, "since") or c.get("since")
        if not since:
            since = now_iso()
        meta_set(con, "since", since)
        from .send import allow_ids
        ids = allow_ids(con, c)
        # 설정 git(로컬, 모델 호출 없음)
        try:
            from . import cfggit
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
        # 모델을 부를 일이 있을 때만 인증 확인 — 구독(claude.ai)이 아니면 모델 호출 0(API 과금 경로 차단)
        need = con.execute("SELECT (SELECT COUNT(*) FROM segments WHERE status IN ('대기','실패','추출 중')) + "
                           "(SELECT COUNT(*) FROM queue WHERE status IN ('대기','결과 미확인','실패','보냄'))").fetchone()[0]
        # 야간 일(하루 1회): GitHub 사본(로컬 할 일) · 지식 발행 · 백업 보관본 · 대화 색인. 결정·할 일은 로컬 원본이라 노션 동기화 없음
        from . import policy
        night = (not no_sync) and _due(con, "last_sync", c["sync_every_hours"]) and in_night(c)
        night_conv = (not no_sync) and _due(con, "last_conv_sync", c["sync_every_hours"]) and in_night(c)
        try:
            if no_sync:
                raise OSError("끔")
            pol = bool(policy.pending(con, c))
        except OSError:
            pol = False
        need = need or pol or bool(night and con.execute("SELECT 1 FROM records WHERE db='note' AND status='검증됨' AND notion_page_id IS NULL LIMIT 1").fetchone())
        if need and c.get("require_subscription", True):
            from .claude import auth_method
            am = auth_method()
            res["auth"] = am
            if am != "claude.ai":
                prev = prev or "인증"
                stage_err(con, "작업자", "인증", "authMethod=%s — 모델 호출 안 함" % am)
                extract = send = False
        # 건너뛸 프로젝트 폴더의 소급 구간은 모델 없이 넘긴다(시간대·예산과 무관 — 호출이 없다)
        from .usage import rcfg as _rcfg, skip_retro_segments
        if _rcfg(c)["enabled"]:
            res["retro_skipped_folders"] = skip_retro_segments(con, c, since)
        # 추출
        if extract:  # 사용량 예산(5시간 창·주간 %) — 넘으면 이번 회차는 쉬고 밀린 분량으로 둔다. 소급은 밤에만
            from .usage import bcfg, gate
            work = 0  # 라이브 구간만 센다 — 소급 구간은 아래에서 retro_gate(밤 시간대 확인 뒤 gate)가 따로 본다
            for r in con.execute("SELECT units FROM segments WHERE status IN ('대기','실패','추출 중') AND attempts<?",
                                 (c["max_attempts"],)):
                u0 = (json.loads(r["units"] or "[]") or [{}])[0]
                if not (u0.get("ts") and u0["ts"] < since):
                    work += 1
            # 할 라이브 구간이 없으면 관문(낡은 값이면 probe 호출)도 건너뛴다 — 새 구간 없으면 모델 호출 0
            okb, why = gate(c) if work else (True, "추출할 구간 없음 — 관문 생략")
            res["budget"] = why
            if not okb:
                extract = False
                res["backlog"] = "사용량 예산: " + why
                stage_err(con, "추출", "사용량 예산", why)
        if extract:
            from .extract import extract_segment
            from .usage import bcfg
            cap = c["daily_extract_cap"] if c.get("cap_mode", "budget") == "segments" else 10 ** 9
            ok = fail = 0
            from .usage import log_call, rate_over, rcfg, retro_gate
            segs = [dict(r) for r in con.execute(
                "SELECT * FROM segments WHERE status IN ('대기','실패','추출 중') AND attempts<? ORDER BY id", (c["max_attempts"],))]
            for seg in segs:
                u0 = (json.loads(seg["units"] or "[]") or [{}])[0]
                seg["_retro"] = bool(u0.get("ts") and u0["ts"] < since)
            segs = order_segments(segs)  # 라이브 먼저, 같은 세션 안은 구간 id 순서
            retro_skipped = 0
            for seg in segs:
                if time.time() > stop_at:
                    break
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
                    stage_err(con, "추출", kind, "구간 %d: %s" % (seg["id"], str(e)[:200]))
            res.update({"extracted": ok, "extract_failed": fail})
            if retro_skipped:
                res["retro_waiting"] = retro_skipped
            if ok and not fail:
                stage_ok(con, "추출", "구간 %d" % ok)
        # 훅 후보 묶기 + 후보→행
        try:
            from .rows import merge_captures, plan_rows
            res["captures"] = merge_captures(con, c)
            res["rows"] = plan_rows(con, c, ids)
            stage_ok(con, "행", str(res["rows"]))
        except Exception as e:
            stage_err(con, "행", "작업자", e)
        # 전송
        if send:
            from .send import mark_stale_sent, resolve_uncertain, retry_failed, send_creates
            try:
                mark_stale_sent(con, c)
                retry_failed(con, c)
                res["uncertain"] = resolve_uncertain(con, c, cost_box)
                stage_ok(con, "결과 미확인", str(res["uncertain"]))
            except Exception as e:
                stage_err(con, "결과 미확인", "노션", e)
            try:
                s1, f1 = send_creates(con, c, cost_box, stop_at)
                res["sent"], res["send_failed"] = s1, f1
                if f1:
                    stage_err(con, "전송", "노션", "실패 %d" % f1)
                else:
                    stage_ok(con, "전송", "보냄 %d" % s1)
            except Exception as e:
                stage_err(con, "전송", "노션", e)
        if night:
            try:
                from .github import sync_github
                res["github"] = sync_github(con, c)
                if res["github"]["실패"]:
                    stage_err(con, "GitHub", "GitHub", "조회 실패 %d" % res["github"]["실패"])
                else:
                    stage_ok(con, "GitHub", str(res["github"]))
            except Exception as e:
                stage_err(con, "GitHub", "GitHub", e)
            if send:
                try:
                    from .send import publish_verified, send_creates
                    res["publish"] = publish_verified(con, c)
                    s1, f1 = send_creates(con, c, cost_box, stop_at)
                    (stage_err(con, "지식 발행", "노션", "실패 %d" % f1) if f1 else stage_ok(con, "지식 발행", "보냄 %d" % s1))
                except Exception as e:
                    stage_err(con, "지식 발행", "노션", e)
            try:
                from . import backup
                d, man = backup.make(con, c)
                kept, gone = backup.prune(backup.bdir(c), **(c.get("backup", {}).get("keep") or {}))
                res["backup"] = {"dir": d, "counts": man["counts"], "pruned": len(gone)}
                stage_ok(con, "백업", "%s 행 %s · 남김 %d" % (d[-10:], man["counts"], len(kept)))
            except Exception as e:
                stage_err(con, "백업", "백업", e)
            meta_set(con, "last_sync", now_iso())
        if night_conv:  # 대화 색인·임베딩 — 실패하면 last_conv_sync 를 안 올려 다음 회차에 다시(실패는 상태·카운터에 남김)
            try:
                from .. import conv
                m = conv.build(days=c.get("conv_days"))
                res["conv_index"] = {"pieces": m["pieces"], "messages": m["messages"]}
                if c.get("conv_embed", True):  # 새 조각만 임베딩(해시 같으면 재사용)
                    e = conv.embed_sync()
                    res["conv_index"].update({"embed_new": e["new"], "embed_sec": round(e["sec"])})
                meta_set(con, "last_conv_sync", now_iso())
                stage_ok(con, "대화 색인", "조각 %s" % m["pieces"])
            except Exception as e:
                log(c, "대화 색인 실패 %s" % e)
                stage_err(con, "대화 색인", "색인", "%r" % (e,))
                bump(con, today(), "conv_index_fail")
                res["conv_index_error"] = str(e)[:200]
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
        con.close()
        os.close(fd)
