"""훅 진입점. 모두 로컬만, 빠르게, 실패해도 세션을 막지 않는다(항상 종료 코드 0).

  python3 -m brain.record.hooks session-start | prompt | ask-answer | config-change | session-end
"""
import json
import hashlib
import os
import re
import sqlite3
import subprocess
import sys
import time
import tempfile

from . import cfg, log, now_iso
from .db import connect


HOOK_BUSY_SEC = 0.2  # SQLite 잠금 한 번의 대기 상한. 셸 훅의 5초 제한 안에서 주입 시간을 남긴다.


def _out(event, ctx):
    if ctx:
        sys.stdout.write(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": ctx}},
                                    ensure_ascii=False))


# ---------- 시작 훅: 작업자 상태 + 전역·항상 읽기 결정 ----------

def worker_summary(con, c):
    from .status import summary_lines
    return summary_lines(con, c, short=True)


def copy_time(con):
    """로컬 원본 표의 마지막 갱신 시각(결정·할 일의 원본이 로컬이다 — 노션 사본 아님)."""
    from .local import newest
    return "로컬 원본 갱신 %s" % ((newest(con) or "없음")[:16])


def _dec_date(r, p):
    """결정 날짜: 행의 결정 날짜(날짜 칸) → 없으면 처음 만든 시각. 소급·갱신(updated_at)으로 순서가 흔들리지 않게."""
    return (p.get("date:날짜:start") or (r.get("created_at") or ""))[:10]


def start_context(con, c):
    """작업자 상태 + '항상 읽기' 결정(먼저, 번호·제목만) + 전역 결정(내용 일부). 결정 날짜 최신순, 줄 단위로 자르고 잘린 건수를 적는다."""
    lines = ["[기록 체계 — 시작 주입]"]
    lines += worker_summary(con, c)
    from .usage import retro_unconfirmed_ids
    skip = retro_unconfirmed_ids(con)  # 소급에서 나온 미확정은 시작 주입에서 뺀다(recall 보조 결과로만)
    rows = []
    for r in con.execute("""SELECT * FROM records WHERE db='decision' AND status IN ('유효','일부 대체')
           AND (axis='전역' OR always_read=1)"""):
        r = dict(r)
        if r["page_id"] in skip:
            continue
        p = json.loads(r["props"] or "{}")
        m = re.search(r"(\d+)$", r["display_id"] or "")
        rows.append((r["always_read"] or 0, _dec_date(r, p), int(m.group(1)) if m else 0, r, p))
    rows.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    lines.append("결정 %s · 질문하기 전에 recall <축> <낱말> 로 찾는다" % copy_time(con))
    if not rows:
        return "\n".join(lines)[:c["start_inject_chars"]]
    na = sum(1 for x in rows if x[0])
    lines.append("항상 읽기 %d건 · 전역 %d건 (항상 읽기는 제목만, 먼저 · 결정 날짜 최신순):" % (na, len(rows) - na))
    limit = c["start_inject_chars"]
    used = sum(len(x) + 1 for x in lines)
    shown = 0
    for i, (_, d, _, r, p) in enumerate(rows):
        if rows[i][0]:  # 항상 읽기: 번호와 제목만(80자 상한) — 내용은 recall 로 본다
            ln = "- %s %s" % (r["display_id"], re.sub(r"\s+", " ", r["title"] or "")[:80])
        else:
            from .rows import shown_body
            ln = "- %s [%s·%s·%s] %s — %s" % (r["display_id"], r["status"], r["axis"], d, r["title"], shown_body(r, p, 160))
        left = len(rows) - i - 1
        tail = len("… 외 %d건 — recall 전역 으로 전부 본다" % (left + 1)) + 1
        if used + len(ln) + 1 + (tail if left else 0) > limit:
            break
        lines.append(ln)
        used += len(ln) + 1
        shown += 1
    if shown < len(rows):
        lines.append("… 외 %d건 — recall 전역 으로 전부 본다" % (len(rows) - shown))
    return "\n".join(lines)


# ---------- UserPromptSubmit: 관련 결정 주입 + 승인 신호 ----------

def load_signals(path):
    sig = []
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.split("#", 1)[0].strip()
                if ln:
                    sig.append(ln)
    except OSError:
        pass
    return sig


def _norm(t):
    return re.sub(r"[\s.!~?,]+", " ", (t or "").strip()).strip().lower()


def is_approval(prompt, signals, max_chars):
    """짧은 승인·거절 신호면 True. LLM 판단 없음. 목록 줄은 정확 일치, 're:' 로 시작하면 정규식."""
    raw = (prompt or "").strip().lower()
    t = _norm(prompt)
    if not t or len(t) > max_chars:
        return False
    for s in signals:
        if s.startswith("!re:") and re.search(s[4:], raw):
            return False
    for s in signals:
        if s.startswith("!re:"):
            continue
        if s.startswith("re:"):
            if re.search(s[3:], t):
                return True
        elif t == _norm(s):
            return True
    return False


def last_assistant(transcript, max_bytes=400_000):
    """transcript 끝에서 직전 허브 텍스트 응답(제안) → (uuid, text)."""
    from .collect import parse_line, ParseError
    try:
        sz = os.path.getsize(transcript)
        with open(transcript, "rb") as f:
            f.seek(max(0, sz - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return None, ""
    for ln in reversed(data.splitlines()):
        try:
            o = json.loads(ln)
            m = parse_line(o)
        except (ValueError, ParseError):
            continue
        if m and m["role"] == "assistant":
            return m["uuid"], m["text"]
    return None, ""


_POOL_CACHE = None


def relevant_pool(con, *, cache_dir=None, audit=None):
    """기존 BM25 필드·출력과 같은 순서의 현재 의미 입력을 함께 만든다."""
    from ..text import tokenize
    from .vectors import project_row
    from .rows import current_search_body, is_active
    from .usage import retro_unconfirmed_ids
    global _POOL_CACHE
    started = time.monotonic()
    skip = retro_unconfirmed_ids(con)  # 소급 미확정은 프롬프트 주입에서도 뺀다
    rows = [dict(r) for r in con.execute("SELECT * FROM records WHERE db='decision'") if r["page_id"] not in skip]
    know = [dict(r) for r in con.execute("SELECT * FROM records WHERE db='note'")]
    read_sec = time.monotonic() - started
    # changelog 밖의 직접 수정/철회와 후보·since 변경도 놓치지 않는다.
    base = os.path.dirname(__file__)
    code = [os.path.join(base, p) for p in ('hooks.py', 'vectors.py', '../text.py', 'rows.py', 'usage.py')]
    version = [(p, os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in code]
    digest = hashlib.sha256(json.dumps(version).encode())
    # props는 이미 JSON 문자열이다. 다시 이스케이프한 거대 JSON을 만들지 않는다.
    for r in rows + know:
        raw = (r['props'] or '').encode()
        digest.update(len(raw).to_bytes(8, 'big'))
        digest.update(raw)
    digest.update(json.dumps([[v for k, v in r.items() if k != 'props'] for r in rows + know],
                             ensure_ascii=False).encode())
    key = digest.hexdigest()
    cache_path = os.path.join(cache_dir, 'inject-pool-v2.json') if cache_dir else None
    source = 'miss'
    pool = None
    if _POOL_CACHE and _POOL_CACHE[:2] == (key, cache_path):
        pool, source = _POOL_CACHE[2], 'memory'
    elif cache_path and not con.in_transaction:
        try:
            with open(cache_path, encoding='utf-8') as f:
                saved = json.load(f)
            if saved['key'] == key:
                tokens = saved['tokens']
                pool = ([[tokens[i] for i in doc] for doc in saved['docs']],
                        [tuple(m) for m in saved['meta']], saved['rows'])
                source = 'disk'
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            pass
    if pool is not None:
        _POOL_CACHE = (key, cache_path, pool)
        if audit is not None:
            audit.update(pool_cache=source, pool_read_sec=read_sec, pool_sec=time.monotonic() - started)
        return pool
    docs, meta, semantic_rows = [], [], []
    for r in rows:
        p = json.loads(r["props"] or "{}")
        if not is_active(r, p) or (r["kind"] == "설정 변경" and r["status"] == "미확정"):  # 설정 변경 사건은 방침 아님
            continue
        body = current_search_body(r, p)
        if body is None:
            continue
        scope = p.get("적용 범위", "") if r["status"] != "일부 대체" else ""
        search_body = body if r["status"] == "일부 대체" else p.get("내용", "")
        remaining = p.get("남은 범위", "") if r["status"] != "일부 대체" else ""
        docs.append(tokenize("%s %s %s %s" % (r["title"], search_body, scope, remaining)))
        meta.append((r["display_id"], r["status"], r["axis"], r["title"], re.sub(r"\s+", " ", body)[:400], "결정"))
        r['props'] = p
        semantic_rows.append(project_row(r))
    for r in know:
        p = json.loads(r["props"] or "{}")
        if not is_active(r, p):
            continue
        body = current_search_body(r, p)
        if body is None:
            continue
        cause = p.get("원인", "") if r["status"] != "일부 대체" else ""
        docs.append(tokenize("%s %s %s" % (r["title"], body, cause)))
        meta.append((r["display_id"], r["status"] or r["kind"], r["axis"], r["title"], body, "지식(%s)" % (r["kind"] or "?")))
        r['props'] = p
        semantic_rows.append(project_row(r))
    pool = docs, meta, semantic_rows
    if cache_path and not con.in_transaction:
        temp_path = None
        try:
            os.makedirs(cache_dir, exist_ok=True)
            tokens = list(dict.fromkeys(t for doc in docs for t in doc))
            token_ids = {t: i for i, t in enumerate(tokens)}
            with tempfile.NamedTemporaryFile(mode='w', dir=cache_dir, encoding='utf-8', delete=False) as f:
                temp_path = f.name
                f.write(json.dumps(dict(key=key, tokens=tokens, docs=[[token_ids[t] for t in doc] for doc in docs],
                                        meta=meta, rows=semantic_rows), ensure_ascii=False, separators=(',', ':')))
            os.replace(temp_path, cache_path)
        except (OSError, ValueError):
            pass  # 캐시 쓰기 실패는 현재 DB 결과를 훼손하지 않는다.
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
    _POOL_CACHE = (key, cache_path, pool)
    if audit is not None:
        audit.update(pool_cache=source, pool_read_sec=read_sec, pool_sec=time.monotonic() - started)
    return pool


def relevant(con, c, prompt, *, cfg=None, store=None, embed_fn=None, clock=time.monotonic, deadline=None, audit=None, post=None):
    """최신 DB의 기존 BM25를 먼저 계산한다. 정상 의미 0개는 그대로 기권한다."""
    from ..search import bm25_rank
    from ..text import record_query
    from .inject_vec import semantic_relevant
    if cfg is None and c.get('inject_mode', 'semantic') != 'bm25':
        from .. import load_config
        cfg = load_config()
    pool_cfg = dict((cfg or {}).get('record', {}), **c)
    # 명시한 저장 경로가 없는 합성/직접 호출은 메모리만 사용한다.
    cache_dir = os.path.expanduser(pool_cfg['vector_dir']) if pool_cfg.get('vector_dir') else None
    if pool_cfg.get('inject_candidate') == 'W':
        cache_dir = os.path.expanduser(pool_cfg['projection_vector_dir']) if pool_cfg.get('projection_vector_dir') else None
    pool_audit = {}
    docs, meta, rows = relevant_pool(con, cache_dir=cache_dir, audit=pool_audit)
    rank = bm25_rank(record_query(prompt), docs)
    if c.get('inject_mode', 'semantic') == 'bm25':
        indices = [i for score, i in rank if score >= c['inject_min_score']][:c['inject_max']]
        result = dict(indices=indices, fallback=False, reason='bm25')
    else:
        cfg = dict(cfg, record=dict(cfg.get('record', {}), **c))
        result = semantic_relevant(rows, cfg, prompt, rank, store, embed_fn, clock, deadline, post=post)
    if audit is not None:
        audit.update(result, **pool_audit)
    return [meta[i] for i in result['indices']]


# 오너 말이 아닌 출처 필드(jsonl 판별 collect.owner_role·parse_line 이 보는 isMeta·isCompactSummary·isSidechain + 요약 표시용 isVisibleInTranscriptOnly)
HOOK_NOT_OWNER_FLAGS = ("isMeta", "isCompactSummary", "isSidechain", "isVisibleInTranscriptOnly")


def _capture_prompt(con, c, sid, tr, body):
    if sid:  # rec 인용 대조용: 세션의 마지막 오너 프롬프트
        con.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                    ("prompt:%s" % sid, json.dumps({"ts": now_iso(), "transcript": tr, "text": body[:4000]}, ensure_ascii=False)))
    if is_approval(body, load_signals(c["approval_signals"]), c["approval_max_chars"]):
        puuid, ptext = last_assistant(tr) if tr else (None, "")
        con.execute("""INSERT INTO captures(path,session_id,transcript,ts,proposal_uuid,proposal_text,answer_text,status,created_at)
          VALUES('승인 신호',?,?,?,?,?,?,'대기',?)""", (sid, tr, now_iso(), puuid, ptext[-4000:], body, now_iso()))


def on_prompt(con, c, inp, *, deadline=None, capture=True):
    raw = inp.get("prompt") or ""
    sid = inp.get("session_id") or ""
    tr = inp.get("transcript_path") or ""
    from .collect import OWNER_ORIGINS, excluded_project, is_owner_text, owner_body
    # 훅 입력의 출처 필드도 본다 — 메타(스킬 인자 등)·압축 요약·사이드체인은 본문이 일반 문장이어도 오너 말이 아니다.
    # (그래도 훅 본문은 UUID 가 없어 '유효' 근거가 못 된다 — rows.owner_messages 는 UUID 있는 jsonl·messages 메시지만 대조한다.)
    owner = (is_owner_text(raw) and (inp.get("origin") or {}).get("kind") in OWNER_ORIGINS
             and not any(inp.get(k) for k in HOOK_NOT_OWNER_FLAGS))
    body = owner_body(raw)  # 오너 원문 = 하네스 블록(<system-reminder> 등)을 뗀 본문 하나 — 저장·승인 신호·인용 대조 모두
    try:
        hits = relevant(con, c, body or raw, deadline=deadline)
        if not hits:
            return None
        lines = ["[기록 체계 — 관련 결정·지식 (%s)]" % copy_time(con)]
        for did, st, ax, title, excerpt, src in hits:
            lines.append("- %s [%s·%s·%s] %s — %s" % (did, st, ax, src, title, re.sub(r"\s+", " ", excerpt or "")[:200]))
        return "\n".join(lines)
    finally:
        if owner and capture and not excluded_project(c, tr):
            try:
                _capture_prompt(con, c, sid, tr, body)
            except sqlite3.Error as e:
                record_failure("prompt", e, c)


def on_ask_answer(con, c, inp):
    from .collect import excluded_project
    if excluded_project(c, inp.get("transcript_path") or ""):
        return
    ti = inp.get("tool_input") or {}
    tr = inp.get("tool_response")
    q = " | ".join("%s (선택지: %s)" % (x.get("question", ""), " / ".join(o.get("label", "") for o in x.get("options", [])))
                   for x in ti.get("questions", []))
    ans = tr.get("answers") if isinstance(tr, dict) else tr
    con.execute("""INSERT INTO captures(path,session_id,transcript,ts,proposal_text,answer_text,tool_use_id,status,created_at)
      VALUES('선택지 답',?,?,?,?,?,?,'대기',?)""", (inp.get("session_id"), inp.get("transcript_path"), now_iso(), q,
                                                json.dumps(ans, ensure_ascii=False), inp.get("tool_use_id"), now_iso()))


def on_config_change(con, c, inp):
    con.execute("INSERT INTO config_changes(ts,session_id,source,file_path) VALUES(?,?,?,?)",
                (now_iso(), inp.get("session_id"), inp.get("source"), inp.get("file_path")))


def wake_worker(c):
    """분리 실행으로 깨우기만(SessionEnd 예산 1.5초)."""
    uid = os.getuid()
    try:
        p = subprocess.run(["launchctl", "kickstart", "gui/%d/%s" % (uid, c["launchd_label"])],
                           capture_output=True, timeout=1)
        if p.returncode == 0:
            return "kickstart"
    except Exception:
        pass
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    subprocess.Popen(["/usr/bin/python3", "-m", "brain.record", "worker"], cwd=root,
                     env=dict(os.environ, PYTHONPATH=root), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return "detached"


HOOK_FAIL_FILE = "~/.local/state/brain/hook-fail.txt"  # DB 와 독립된 실패 표식(셸 rec-hook.sh 와 같은 파일)


def fail_file(c=None):
    """설정 키 hook_fail_file → 환경변수 BRAIN_HOOK_FAIL_FILE → 로그와 같은 폴더의 hook-fail.txt(status.py 와 같은 규칙)."""
    c = c or {}
    if c.get("hook_fail_file"):
        return os.path.expanduser(c["hook_fail_file"])
    if os.environ.get("BRAIN_HOOK_FAIL_FILE"):
        return os.path.expanduser(os.environ["BRAIN_HOOK_FAIL_FILE"])
    if c.get("log"):
        return os.path.join(os.path.dirname(os.path.expanduser(c["log"])), "hook-fail.txt")
    return os.path.expanduser(HOOK_FAIL_FILE)


def mark_fail_file(ev, detail, c=None):
    """표식 파일에 '시각 이벤트 내용' 한 줄(UTC ISO). 실패해도 조용히."""
    try:
        p = fail_file(c)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write("%s %s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ev or "?",
                                    re.sub(r"\s+", " ", str(detail))[:300]))
    except Exception:
        pass


def _lock_error(e):
    return isinstance(e, sqlite3.OperationalError) and any(word in str(e).lower() for word in ("locked", "busy"))


def record_failure(ev, e, c=None):
    """훅 실패를 로그와 DB(counters.hook_fail·worker_state '훅')에 남긴다 — `brain-rec status`·시작 주입 첫 줄에 보인다.
    DB 자체가 실패 원인이면 DB 대신 표식 파일(hook-fail.txt)에 남긴다. 어떤 경우에도 예외를 밖으로 내지 않는다."""
    try:
        c = c or cfg()
    except Exception as e2:
        mark_fail_file(ev, "설정 읽기 실패 %r / %r" % (e2, e))
        return
    try:
        log(c, "훅 %s 실패: %r" % (ev, e))
        if _lock_error(e):
            mark_fail_file(ev, "DB 잠금으로 훅 기록 실패 %r" % (e,), c)
            return
        from .db import bump, stage_err
        from . import today
        con = connect(c["db"], timeout=HOOK_BUSY_SEC)
        try:
            bump(con, today(), "hook_fail")
            stage_err(con, "훅", ev, "%r" % (e,))
        finally:
            con.close()
    except Exception as e2:
        mark_fail_file(ev, "DB 기록 실패 %r / 원래 %r" % (e2, e), c)


def main(argv=None):
    started = time.monotonic()
    argv = argv if argv is not None else sys.argv[1:]
    ev = argv[0] if argv else ""
    try:
        raw = sys.stdin.read() if not sys.stdin.isatty() else ""
        inp = json.loads(raw) if raw.strip() else {}
    except Exception:
        inp = {}
    c = con = None
    try:
        c = cfg()
        if ev == "session-end":
            wake_worker(c)
            return 0
        capture = True
        try:
            con = connect(c["db"], timeout=HOOK_BUSY_SEC)
        except sqlite3.OperationalError as e:
            if ev != "prompt" or not _lock_error(e):
                raise
            record_failure(ev, e, c)
            con = connect(c["db"], timeout=HOOK_BUSY_SEC, readonly=True)
            capture = False
        if ev == "session-start":
            _out("SessionStart", start_context(con, c))
        elif ev == "prompt":
            budget = c.get("hook_deadline_sec", c.get("inject_deadline_sec", 1.0))
            deadline = started + min(budget, 4.0) - 0.05
            _out("UserPromptSubmit", on_prompt(con, c, inp, deadline=deadline, capture=capture))
        elif ev == "ask-answer":
            on_ask_answer(con, c, inp)
        elif ev == "config-change":
            on_config_change(con, c, inp)
    except Exception as e:  # 세션을 막지 않는다
        record_failure(ev, e, c)
    finally:
        if con is not None:
            con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
