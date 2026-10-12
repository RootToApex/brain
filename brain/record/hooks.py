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


def start_context(con, c):
    lines = ["[기록 체계 — 시작 주입]"]
    lines += worker_summary(con, c)
    newest = con.execute("SELECT MAX(copied_at) m FROM notion_copy WHERE db='decision'").fetchone()["m"]
    stale = (not newest) or (time.time() - parse_ts(newest).timestamp() > c["copy_stale_hours"] * 3600)
    rows = [dict(r) for r in con.execute(
        """SELECT * FROM notion_copy WHERE db='decision' AND status IN ('유효','일부 대체')
           AND (axis='전역' OR always_read=1) ORDER BY copied_at DESC""")]
    lines.append("결정 사본 색인 시각: %s%s" % (newest or "없음", " (낡음 — '결정 없음' 아님, 필요하면 recall)" if stale else ""))
    if rows:
        lines.append("전역·항상 읽기 결정 %d건:" % len(rows))
        for r in rows:
            p = json.loads(r["props"] or "{}")
            lines.append("- D-%s [%s·%s] %s — %s" % (r["display_id"] or "?", r["status"], r["axis"], r["title"],
                                                    re.sub(r"\s+", " ", p.get("내용", ""))[:160]))
    pend = con.execute("SELECT COUNT(*) n FROM queue WHERE db='decision' AND status NOT IN ('완료')").fetchone()["n"]
    if pend:
        lines.append("아직 노션에 안 간 결정 대기열 %d건(질문 전에 UserPromptSubmit 주입·rec status 확인)" % pend)
    s = "\n".join(lines)
    return s[:c["start_inject_chars"]]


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
    from ..search import bm25_rank
    from ..text import tokenize
    rows = [dict(r) for r in con.execute(
        "SELECT * FROM notion_copy WHERE db='decision' AND status IN ('유효','일부 대체','미확정')")]
    pend = [dict(r) for r in con.execute(
        "SELECT * FROM queue WHERE db='decision' AND op='create' AND status NOT IN ('완료')")]
    docs, meta = [], []
    for r in rows:
        p = json.loads(r["props"] or "{}")
        docs.append(tokenize("%s %s %s" % (r["title"], p.get("내용", ""), p.get("적용 범위", ""))))
        meta.append(("D-%s" % (r["display_id"] or "?"), r["status"], r["axis"], r["title"], p.get("내용", ""), "사본"))
    for q in pend:
        p = json.loads(q["payload"])["props"]
        docs.append(tokenize("%s %s" % (p.get("제목", ""), p.get("내용", ""))))
        meta.append(("대기열", p.get("상태"), p.get("축"), p.get("제목", ""), p.get("내용", ""), "대기열(" + q["status"] + ")"))
    rank = [x for x in bm25_rank(prompt, docs) if x[0] >= c["inject_min_score"]][:c["inject_max"]]
    return [meta[i] for _, i in rank]


def on_prompt(con, c, inp):
    prompt = inp.get("prompt") or ""
    sid = inp.get("session_id") or ""
    tr = inp.get("transcript_path") or ""
    if is_approval(prompt, load_signals(c["approval_signals"]), c["approval_max_chars"]):
        puuid, ptext = last_assistant(tr) if tr else (None, "")
        con.execute("""INSERT INTO captures(path,session_id,transcript,ts,proposal_uuid,proposal_text,answer_text,status,created_at)
          VALUES('승인 신호',?,?,?,?,?,?,'대기',?)""", (sid, tr, now_iso(), puuid, ptext[-4000:], prompt, now_iso()))
    hits = relevant(con, c, prompt)
    if not hits:
        return None
    newest = con.execute("SELECT MAX(copied_at) m FROM notion_copy WHERE db='decision'").fetchone()["m"]
    lines = ["[기록 체계 — 관련 결정 (사본 색인 %s, 낡았으면 recall)]" % (newest or "없음")]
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
        try:
            log(cfg(), "훅 %s 실패: %r" % (ev, e))
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
