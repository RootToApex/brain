"""구독 사용량(5시간 창·주간 %) 읽기 + 사용량 예산.

어디서 오나:
- `claude -p --output-format stream-json --verbose` 는 매 호출마다 `rate_limit_event` 를 낸다:
  rate_limit_info.unifiedWindows.{five_hour,seven_day}.utilization(0~1)·resetsAt. 작업자의 추출·노션 호출이 이걸
  ~/.local/state/brain/usage-last.json 에 남긴다(claude.save_rate).
- ~/.claude/statusline/usage-cache.json(f_pct·w_pct)은 상태줄이 그릴 때만(대화 세션이 열려 있을 때) 갱신된다.
- 둘 다 낡았으면 probe() 로 아주 작은 호출 한 번(haiku, 도구·훅 없음)을 해서 직접 잰다.
"""
import json
import os
import subprocess
import sys
import time

from .claude import CWD, NO_HOOKS, _stream, child_env, rate_usage, valid_usage

LAST = os.path.expanduser("~/.local/state/brain/usage-last.json")
STATUSLINE = os.path.expanduser("~/.claude/statusline/usage-cache.json")
DEFAULT = {"enabled": True, "five_hour_max": 60, "weekly_max": 85, "max_age_min": 30, "retro_hours": [1, 7],
           "probe_stale": True}
WINDOW_LIMITS = (("f", "5시간", "five_hour_max"), ("w", "주간", "weekly_max"))


def bcfg(c):
    d = dict(DEFAULT)
    d.update(c.get("budget") or {})
    return d


def _load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _known_usage(d):
    return isinstance(d, dict) and any(valid_usage(d.get(k)) for k in ("f_pct", "w_pct"))


def _denied_status(d):
    # 예전 캐시에는 상태 키가 없을 수 있다. 새 응답은 rate_usage 에서 상태 키를 항상 만든다.
    if isinstance(d, dict):
        for key, label in (("status", "응답"), ("f_status", "5시간 창"), ("w_status", "주간 창")):
            if key in d and d[key] != "allowed":
                return "%s 상태 %s" % (label, d[key] if d[key] is not None else "보고 없음")
    return None


def current(max_age_min=30, now=None):
    """→ dict(f_pct, w_pct, src, age_min) 또는 None(믿을 값 없음). 리셋 시각이 지난 값·오래된 값은 버린다."""
    now = now or time.time()
    best = None
    for p, src in ((LAST, "작업자 호출"), (STATUSLINE, "상태줄")):
        d = _load(p)
        if not (_known_usage(d) or _denied_status(d)):
            continue
        age = (now - (d.get("saved_at") or 0)) / 60
        if age > max_age_min:
            continue
        if any(valid_usage(d.get(pct)) and d.get(reset) and now >= d[reset]
               for pct, reset in (("f_pct", "f_rst"), ("w_pct", "w_rst"))):
            continue
        if best is None or d["saved_at"] > best["saved_at"]:
            best = dict(d, src=src, age_min=round(age, 1))
    return best


def probe(model="haiku", timeout=60):
    """작은 호출로 직접 잰다. → dict 또는 None."""
    cmd = ["claude", "-p", "--model", model, "--safe-mode", "--settings", NO_HOOKS, "--no-session-persistence",
           "--tools", "", "--output-format", "stream-json", "--verbose"]
    os.makedirs(CWD, exist_ok=True)
    try:
        p = subprocess.run(cmd, input="ok 라고만 답해", cwd=CWD, env=child_env(), capture_output=True, text=True,
                           timeout=timeout)
    except Exception:
        return None
    _, rate = _stream(p.stdout)
    if not isinstance(rate, dict) or not rate:
        return None
    u = rate_usage(rate)
    if not (_known_usage(u) or _denied_status(u)):
        return None
    return dict(u, src="직접 조회", saved_at=int(time.time()))


def fresh_usage(b, now=None, probe_fn=None):
    """최근 값이 있으면 그것, 낡았으면 작은 probe(haiku)로 갱신. → (dict 또는 None, 출처 설명).
    probe 가 막혀 있으면(probe_stale=false) 낡은 값만 보고 None."""
    now = now or time.time()
    u = current(b["max_age_min"], now)
    if _known_usage(u) or _denied_status(u):
        return u, ""
    if not b.get("probe_stale", True):
        return None, "최근 값 없음"
    p = (probe_fn or probe)()
    if _known_usage(p) or _denied_status(p):
        p["age_min"] = 0
        return p, "직접 조회"
    return None, "직접 조회 실패"


def _usage_decision(u, b):
    reason = _denied_status(u)
    if not reason and not _known_usage(u):
        return False, "사용량 확인 실패(보고된 창 없음)"
    windows = []
    for prefix, label, limit_key in WINDOW_LIMITS:
        pct = u.get(prefix + "_pct")
        if not valid_usage(pct):
            windows.append("%s 보고 없음" % label)
            continue
        util = u.get(prefix + "_util")
        windows.append("%s %g%%" % (label, 100 * util if valid_usage(util) else pct))
        limit = b[limit_key]
        over = util >= limit / 100 if valid_usage(util) else pct >= limit
        if not reason and over:
            reason = "%s 상한 %s%% 도달" % (label, limit)
    if reason:
        windows.insert(0, reason)
    return reason is None, " · ".join(windows)


def gate(c, now=None, probe_fn=None):
    """이번 회차(또는 이번 호출)에 모델을 불러도 되나. → (허용, 사유). 값이 낡았으면 probe 로 갱신하고,
    보고된 창이 없으면 막는다. budget.probe_stale=false 는 probe 만 끈다."""
    b = bcfg(c)
    if not b["enabled"]:
        return True, "예산 꺼짐"
    now = now or time.time()
    if c.get("retro"):
        lo, hi = b["retro_hours"]
        h = time.localtime(now).tm_hour
        if not (lo <= h < hi):
            return False, "소급은 밤(%02d~%02d시)에만" % (lo, hi)
    u, note = fresh_usage(b, now, probe_fn)
    if u is None:
        return False, "사용량 확인 실패(%s) · 5시간 보고 없음 · 주간 보고 없음" % note
    ok, reason = _usage_decision(u, b)
    return ok, "%s (%s)" % (reason, u["src"])


def rate_over(c, rate):
    """진행 중에도 호출이 돌려준 사용량과 상태를 검사한다. → 차단 사유 또는 None."""
    b = bcfg(c)
    if not b["enabled"]:
        return None
    u = rate_usage(rate) if isinstance(rate, dict) and rate else None
    ok, reason = _usage_decision(u, b)
    return None if ok else reason


def guard_call(c, kind):
    """모델을 부르기 직전 관문(claude.py 의 모든 호출이 지난다). 막히면 ClaudeError('사용량 예산')."""
    from .claude import ClaudeError
    ok, why = gate(c)
    if not ok:
        raise ClaudeError("사용량 예산", why)


def record_call(c, kind, rate=None, seg_id=None, ok=True):
    """호출 한 번을 usage_log 에 남긴다(실패한 호출도). 기록이 안 돼도 호출을 막지 않는다 — 단 작업자가 DB 를 오래 잡고 있어
    기록이 밀리면 몇 번 다시 시도하고, 끝내 못 하면 로그에 남긴다."""
    last = None
    for i in range(4):
        try:
            from .db import connect
            con = connect(c["db"])
            try:
                log_call(con, kind if ok else kind + "-실패", rate, seg_id)
                return True
            finally:
                con.close()
        except Exception as e:
            last = e
            time.sleep(1.5 * (i + 1))
    try:
        from . import log
        log(c, "usage_log 기록 실패(%s): %s" % (kind, str(last)[:120]))
    except Exception:
        pass
    return False


class guard_cfg:
    """with guard_cfg(c): ... — 안의 claude 호출(claude._guard)이 전역 cfg() 대신 호출부 설정 c 로 관문을 지나고 그 c 의 DB 에 기록한다.
    (시험·사본 실행이 운영 usage_log 에 쓰지 않게.) c 가 None 이면 아무것도 안 바꾼다."""

    def __init__(self, c):
        self.c = c

    def __enter__(self):
        from . import claude
        self.prev = claude.GUARD_C
        if self.c is not None:
            claude.GUARD_C = self.c
        return self

    def __exit__(self, *a):
        from . import claude
        claude.GUARD_C = self.prev
        return False


def retro_unconfirmed_ids(con):
    """소급(수집 기준 시각 since 이전 원문)에서 나온 '미확정' 행의 표시 ID 집합. 이 행들은 시작 주입과 검토 대기열에서 빼고
    recall 보조 결과로만 쓴다 — 수백 건이 한꺼번에 '확인 필요'로 쌓이는 것을 막는다.
    판별(자동 검토·시작 주입·관련 결정 주입·recall·status 가 모두 이 함수 하나): ① 후보에 이어진 행은 후보 원문 시각 < since
    ② 후보 없이 만든 행(주간 검토 놓친 결정 찾기 등)은 props.소급."""
    from .db import meta_get
    out = {r["page_id"] for r in con.execute(
        "SELECT page_id FROM records WHERE status='미확정' AND json_extract(props, '$.\"소급\"') IS NOT NULL")}
    since = meta_get(con, "since")
    if since:
        out |= {r["page_id"] for r in con.execute(
            """SELECT r.page_id FROM records r JOIN candidates c ON c.req_key=r.record_key
               WHERE r.status='미확정' AND c.ts IS NOT NULL AND c.ts < ?""", (since,))}
    return out


def measure(db, n, model=None, mode=None, out=None):
    """사용량 실측: 직접 조회 → 대기 구간 n개 추출 → 직접 조회. 정수 % 차이와 토큰 합계(구간당)를 낸다.
    db 는 시험용 사본을 줄 것(운영 DB 를 주면 실제로 후보가 쌓인다)."""
    from . import cfg
    from .db import connect, is_operating_db
    from .extract import extract_segment
    c = cfg()
    if is_operating_db(db, c):
        print("운영 DB 는 안 됨", file=sys.stderr)
        raise SystemExit(2)
    c["db"] = os.path.abspath(db)
    if model:
        c["extract_model"] = model
    con = connect(c["db"])
    segs = [dict(r) for r in con.execute("SELECT * FROM segments WHERE status IN ('대기','실패') ORDER BY id LIMIT ?", (n,))]
    before = probe()
    t0 = time.time()
    tot = {"segments": 0, "calls": 0, "in_tokens": 0, "out_tokens": 0, "cost": 0.0, "fail": 0}
    for s in segs:
        try:
            k, m = extract_segment(con, c, s, mode=mode)
            tot["segments"] += 1
            for x in ("calls", "in_tokens", "out_tokens", "cost"):
                tot[x] += m.get(x) or 0
        except Exception as e:
            tot["fail"] += 1
            print("구간 %d 실패: %s" % (s["id"], e), file=sys.stderr)
    after = probe()
    res = {"before": before, "after": after, "sec": round(time.time() - t0), **tot}
    if before and after:
        for key, delta in (("f_pct", "five_hour_delta_pct"), ("w_pct", "weekly_delta_pct")):
            if valid_usage(before.get(key)) and valid_usage(after.get(key)):
                res[delta] = after[key] - before[key]
        if before.get("f_util") is not None and after.get("f_util") is not None:
            res["five_hour_delta_util"] = round(after["f_util"] - before["f_util"], 4)
    if tot["segments"]:
        res["per_segment"] = {x: round(tot[x] / tot["segments"], 4) for x in ("calls", "in_tokens", "out_tokens", "cost")}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="brain.record.usage")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("now", help="최근 값(작업자 호출·상태줄) — 호출 없음")
    sp.add_parser("probe", help="작은 호출 한 번으로 직접 조회")
    m = sp.add_parser("measure", help="직접 조회 → 구간 N개 추출 → 직접 조회")
    m.add_argument("--db", required=True)
    m.add_argument("--n", type=int, default=5)
    m.add_argument("--model")
    m.add_argument("--mode", choices=["slim", "full"])
    m.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "now":
        print(json.dumps(current(10 ** 6), ensure_ascii=False))
    elif a.cmd == "probe":
        print(json.dumps(probe(), ensure_ascii=False))
    else:
        measure(a.db, a.n, a.model, a.mode, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------- 라이브·소급 몫 주간 사용량(소급은 주간 상한 안에서만) ----------

RETRO_DEFAULT = {"enabled": True, "since": "2026-01-01T00:00:00Z", "hours": [1, 7], "weekly_cap_pct": 10.0,
                 "per_segment_w_pct": 0.06,
                 # 건너뛸 프로젝트(작업 폴더 이름에 패턴이 들어가거나 folder_axes 가 이 축들을 가리킴)의 소급 구간은 모델을 안 부른다
                 "skip_folders": ["-archive-"], "skip_axes": ["testDemo"]}
SKIP_REASON = "소급 제외: 건너뛸 프로젝트"


def skip_folder(c, file):
    """소급 구간의 작업 폴더가 건너뛸 프로젝트인가(폴더 이름 패턴 또는 폴더→축 매핑)."""
    import os
    r = rcfg(c)
    folder = os.path.basename(os.path.dirname(file or ""))
    if not folder:
        return False
    if any(p and p in folder for p in r.get("skip_folders") or []):
        return True
    return (c.get("folder_axes") or {}).get(folder) in (r.get("skip_axes") or [])


def is_retro_seg(since, units_json):
    """구간의 모든 조각이 기준 시각 앞인가. 하나라도 라이브거나 시각이 없으면 아니다."""
    try:
        units = json.loads(units_json or "[]")
    except ValueError:
        return False
    return bool(since and units) and all(u.get("ts") and u["ts"] < since for u in units)


def skip_retro_segments(con, c, since):
    """건너뛸 프로젝트의 소급 구간(대기·실패·추출 중)을 모델 호출 없이 '성공'(사유 SKIP_REASON)으로. → 건수. 라이브 조각이 하나라도 든 구간은 그대로."""
    from . import now_iso
    from .db import tx
    ids = [r["id"] for r in con.execute("SELECT id, file, units FROM segments WHERE status IN ('대기','실패','추출 중')")
           if is_retro_seg(since, r["units"]) and skip_folder(c, r["file"])]
    if ids:
        with tx(con):
            for i in ids:
                con.execute("UPDATE segments SET status='성공', reason=?, updated_at=? WHERE id=?", (SKIP_REASON, now_iso(), i))
    return len(ids)


def rcfg(c):
    d = dict(RETRO_DEFAULT)
    d.update(c.get("retro_run") or {})
    return d


def log_call(con, kind, rate, seg_id=None):
    w = ((rate or {}).get("unifiedWindows") or {})
    sd, fh = w.get("seven_day") or {}, w.get("five_hour") or {}
    con.execute("INSERT INTO usage_log(ts,kind,seg_id,w_util,f_util,w_rst) VALUES(datetime('now'),?,?,?,?,?)",
                (kind, seg_id, sd.get("utilization"), fh.get("utilization"), sd.get("resetsAt")))


def week_usage(con, c, now=None):
    """이번 주간 창의 몫별 사용량. 창 = 현재 시각 기준(seven_day resetsAt 이 아직 안 지난 값). 마지막 기록의 창이 이미 지났으면
    새 주라 모두 0 부터다(마지막 기록의 창으로 정하면 새 주에도 지난주 몫이 풀리지 않았다).
    측정 = 호출 사이 주간 util 증가분을 그 호출 몫으로(1%p 단위라 거칠다), 추정 = 호출 수 × 구간당 주간 %p(기본 0.06,
    라이브·소급만 — probe·검토 등 그 밖의 호출은 측정분만). 쓰는 값 = 둘 중 큰 것. → {kind: {...}}"""
    now = now or time.time()
    rows = [dict(r) for r in con.execute("SELECT * FROM usage_log ORDER BY id")]
    futures = [r["w_rst"] for r in rows if r["w_rst"] and r["w_rst"] > now]
    known = [r for r in rows if r["w_rst"]]
    if futures:
        rst = max(futures)
        rows = [r for r in rows if r["w_rst"] == rst]
    elif known:
        rst = None
        rows = []  # 기록된 창이 전부 지났다 = 새 주, 아직 호출 없음
    else:
        rst = None  # 주간 창 정보가 아예 없는 기록만 — 예전 방식으로 전부 센다
    per = rcfg(c)["per_segment_w_pct"]
    out = {k: {"calls": 0, "measured": 0.0, "estimate": 0.0} for k in ("live", "retro", "other")}
    prev = None
    for r in rows:
        kind = (r["kind"] or "live").removesuffix("-실패")  # 실패한 live·retro 호출도 그 몫(소급 상한)에 센다. probe-실패는 other
        k = kind if kind in out else "other"
        out[k]["calls"] += 1
        if prev is not None and r["w_util"] is not None and prev["w_util"] is not None and r["w_util"] > prev["w_util"]:
            out[k]["measured"] += 100 * (r["w_util"] - prev["w_util"])
        if r["w_util"] is not None:
            prev = r
    for k, v in out.items():
        v["estimate"] = round(v["calls"] * per, 2) if k != "other" else 0.0
        v["measured"] = round(v["measured"], 2)
        v["used"] = max(v["measured"], v["estimate"])
    out["window_reset"] = rst
    return out


def retro_gate(con, c, now=None):
    """소급 구간을 지금 처리해도 되나: 밤 시간대 + 이번 주 소급 몫 상한 + 5시간 창 규칙(gate)."""
    r = rcfg(c)
    now = now or time.time()
    lo, hi = r["hours"]
    h = time.localtime(now).tm_hour
    if not (lo <= h < hi):
        return False, "소급은 밤(%02d~%02d시)에만" % (lo, hi)
    u = week_usage(con, c, now)["retro"]
    if u["used"] >= r["weekly_cap_pct"]:
        return False, "이번 주 소급 몫 %.1f%%p ≥ 상한 %.0f%%p" % (u["used"], r["weekly_cap_pct"])
    from .claude import logged_probe  # 순환 import 피하려 지연 import
    return gate(dict(c, retro=False), now, probe_fn=logged_probe(c))
