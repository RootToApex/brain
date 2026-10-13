"""훅 진입점. 모두 로컬만, 빠르게, 실패해도 세션을 막지 않는다(항상 종료 코드 0).

  python3 -m brain.record.hooks session-start | prompt | ask-answer | config-change | session-end
"""
import json
import os
import re
import subprocess
import sys
import time

from . import cfg, log, now_iso, parse_ts
from .db import connect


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


def relevant(con, c, prompt):
    """로컬 원본 표(결정 + 지식 조사·운영법·초안)를 BM25 로. 노션 발행 지식은 노션에서 읽는다.
    공통 상태 필터(rows.is_active): 반려 지식·철회됨·대체됨·재추출로 거둔 행은 주입하지 않는다. 일부 대체는 남은 범위를 먼저."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .rows import is_active, shown_body
    from .usage import retro_unconfirmed_ids
    skip = retro_unconfirmed_ids(con)  # 소급 미확정은 프롬프트 주입에서도 뺀다
    rows = [dict(r) for r in con.execute("SELECT * FROM records WHERE db='decision'") if r["page_id"] not in skip]
    know = [dict(r) for r in con.execute("SELECT * FROM records WHERE db='note'")]
    docs, meta = [], []
    for r in rows:
        p = json.loads(r["props"] or "{}")
        if not is_active(r, p) or (r["kind"] == "설정 변경" and r["status"] == "미확정"):  # 설정 변경 사건은 방침 아님
            continue
        docs.append(tokenize("%s %s %s %s" % (r["title"], p.get("내용", ""), p.get("적용 범위", ""), p.get("남은 범위", ""))))
        meta.append((r["display_id"], r["status"], r["axis"], r["title"], shown_body(r, p, 400), "결정"))
    for r in know:
        p = json.loads(r["props"] or "{}")
        if not is_active(r, p):
            continue
        body = p.get("근거 상세") or p.get("해결법") or p.get("내용") or ""
        docs.append(tokenize("%s %s %s" % (r["title"], body, p.get("원인", ""))))
        meta.append((r["display_id"], r["status"] or r["kind"], r["axis"], r["title"], body, "지식(%s)" % (r["kind"] or "?")))
    rank = [x for x in bm25_rank(prompt, docs) if x[0] >= c["inject_min_score"]][:c["inject_max"]]
    return [meta[i] for _, i in rank]


# 오너 말이 아닌 출처 필드(jsonl 판별 collect.owner_role·parse_line 이 보는 isMeta·isCompactSummary·isSidechain + 요약 표시용 isVisibleInTranscriptOnly)
HOOK_NOT_OWNER_FLAGS = ("isMeta", "isCompactSummary", "isSidechain", "isVisibleInTranscriptOnly")


def on_prompt(con, c, inp):
    raw = inp.get("prompt") or ""
    sid = inp.get("session_id") or ""
    tr = inp.get("transcript_path") or ""
    from .collect import OWNER_ORIGINS, is_owner_text, owner_body
    # 훅 입력의 출처 필드도 본다 — 메타(스킬 인자 등)·압축 요약·사이드체인은 본문이 일반 문장이어도 오너 말이 아니다.
    # (그래도 훅 본문은 UUID 가 없어 '유효' 근거가 못 된다 — rows.owner_messages 는 UUID 있는 jsonl·messages 메시지만 대조한다.)
    owner = (is_owner_text(raw) and (inp.get("origin") or {}).get("kind") in OWNER_ORIGINS
             and not any(inp.get(k) for k in HOOK_NOT_OWNER_FLAGS))
    body = owner_body(raw)  # 오너 원문 = 하네스 블록(<system-reminder> 등)을 뗀 본문 하나 — 저장·승인 신호·인용 대조 모두
    if sid and owner:  # rec 인용 대조용: 세션의 마지막 '오너' 프롬프트(서브에이전트 보고·작업 알림·셸 출력은 넣지 않는다)
        con.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                    ("prompt:%s" % sid, json.dumps({"ts": now_iso(), "transcript": tr, "text": body[:4000]}, ensure_ascii=False)))
    if owner and is_approval(body, load_signals(c["approval_signals"]), c["approval_max_chars"]):
        puuid, ptext = last_assistant(tr) if tr else (None, "")
        con.execute("""INSERT INTO captures(path,session_id,transcript,ts,proposal_uuid,proposal_text,answer_text,status,created_at)
          VALUES('승인 신호',?,?,?,?,?,?,'대기',?)""", (sid, tr, now_iso(), puuid, ptext[-4000:], body, now_iso()))
    prompt = body or raw
    hits = relevant(con, c, prompt)
    if not hits:
        return None
    lines = ["[기록 체계 — 관련 결정·지식 (%s)]" % copy_time(con)]
    for did, st, ax, title, body, src in hits:
        lines.append("- %s [%s·%s·%s] %s — %s" % (did, st, ax, src, title, re.sub(r"\s+", " ", body or "")[:200]))
    return "\n".join(lines)


def on_ask_answer(con, c, inp):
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
        from .db import bump, stage_err
        from . import today
        con = connect(c["db"])
        try:
            bump(con, today(), "hook_fail")
            stage_err(con, "훅", ev, "%r" % (e,))
        finally:
            con.close()
    except Exception as e2:
        mark_fail_file(ev, "DB 기록 실패 %r / 원래 %r" % (e2, e), c)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    ev = argv[0] if argv else ""
    try:
        raw = sys.stdin.read() if not sys.stdin.isatty() else ""
        inp = json.loads(raw) if raw.strip() else {}
    except Exception:
        inp = {}
    try:
        c = cfg()
        if ev == "session-end":
            wake_worker(c)
            return 0
        con = connect(c["db"])
        if ev == "session-start":
            _out("SessionStart", start_context(con, c))
        elif ev == "prompt":
            _out("UserPromptSubmit", on_prompt(con, c, inp))
        elif ev == "ask-answer":
            on_ask_answer(con, c, inp)
        elif ev == "config-change":
            on_config_change(con, c, inp)
    except Exception as e:  # 세션을 막지 않는다
        record_failure(ev, e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
