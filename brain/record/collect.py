"""대화 수집: 전역 기준 시각 + 파일별 처리 지점 + 전역 메시지 UUID. 서브에이전트 대화 제외.

메시지 UUID·원문 범위를 보존한다. 모르는 형식 줄은 숨기지 않고 '파서 실패'로 센다.
"""
import glob
import hashlib
import json
import os
import re
import textwrap
import time

from . import now_iso, parse_ts
from .db import tx

# 하네스가 사용자 입력에 붙이는 블록: 시스템 알림·IDE 첨부. 닫는 태그가 없으면(4,000자 자르기 등) 끝까지 뗀다.
_HARNESS = re.compile(r"<(system-reminder|ide_opened_file|ide_selection)>.*?(?:</\1>|\Z)", re.S)
_FRAME = re.compile(r"The report follows:\n(.*?)(?:\n</agent-message>|\Z)", re.S)
LABEL = {"user": "오너", "assistant": "허브", "agent": "서브에이전트 보고", "meta": "스킬 호출 인자",
         "shell": "셸 입출력", "summary": "압축 요약", "system": "시스템 표시"}
CONTEXT_ROLES = ("shell", "summary", "system")   # 오너 말이 아닌 사용자 줄 — 추출에는 맥락 전용으로만 보인다(항목 귀속 금지)
SHELL_MAX = 1500
TAIL_BYTES = 4096   # 파일이 덧붙이기만 됐는지 대조하는, 처리 지점 바로 앞 조각의 크기

# 오너가 쓴 말이 아닌 사용자 입력: 서브에이전트 보고·작업 알림·시스템 알림·셸 입출력·명령·압축 요약·중단 표시.
# 프롬프트 훅은 jsonl 객체 없이 본문만 받으므로 본문 앞머리로도 가린다.
NOT_OWNER_PREFIX = {
    "agent": ("<agent-message", "Another Claude session sent a message", "[Subagent hand-back]"),
    "drop": ("<task-notification", "[SYSTEM NOTIFICATION", "<command-", "<local-command", "Caveat: The messages below",
             "<user-prompt-submit-hook>"),
    "shell": ("<bash-input>", "<bash-stdout>", "<bash-stderr>"),
    "summary": ("This session is being continued from a previous conversation",),
    "system": ("[Request interrupted by user", "Your claude.ai usage limit has reset"),
}
OWNER_ORIGINS = (None, "human")   # 오너가 친 줄: origin 없음(옛 형식) 또는 origin.kind=human(새 형식)


class ParseError(Exception):
    pass


def _typed(obj, key, kind):
    """obj[key] 를 kind 자료형으로. 없거나 비었으면 빈 값, 자료형이 다르면 그 줄만 ParseError."""
    if not isinstance(obj, dict):
        raise ParseError("%s 를 담은 객체 형식" % key)
    value = obj.get(key) or kind()
    if not isinstance(value, kind):
        raise ParseError("%s 형식" % key)
    return value


def _identifier(obj, key):
    """식별자·시각 문자열. 짝 잃은 대리 문자가 든 값은 바꿔 쓰면 다른 식별자가 되므로 그 줄을 ParseError 로 센다."""
    value = _typed(obj, key, str)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ParseError("%s 문자" % key)
    return value


def owner_body(txt):
    """오너 원문 = 하네스가 붙인 블록(<system-reminder> 등)을 떼어낸 본문 하나.
    판별(text_role·is_owner_text)·저장(수집 parse_line·프롬프트 훅 meta)·인용 대조(rows.owner_messages) 모두 이 함수를 쓴다."""
    return _HARNESS.sub("", txt or "").strip()


def text_role(txt):
    """본문 앞머리만으로 본 역할 → 'user'(오너 말) 또는 agent/drop/shell/summary/system."""
    t = owner_body(txt)
    for role, pre in NOT_OWNER_PREFIX.items():
        if t.startswith(pre):
            return role
    return "user"


def is_owner_text(txt):
    """프롬프트 훅·인용 대조용: 이 본문이 오너가 쓴 말인가(서브에이전트 보고·알림·셸·압축 요약이 아니다)."""
    return bool(owner_body(txt)) and text_role(txt) == "user"  # 알림 블록만 있는 입력은 오너 말이 아니다


def owner_role(o, txt):
    """jsonl 사용자 줄 하나의 역할(오너 판별 한 곳). → user(오너) / agent / meta / shell / summary / system / None(수집 안 함).
    오너 = type=user · 사이드체인 아님 · origin 없음 또는 human · isMeta·isCompactSummary 아님 · tool_result 없음(단 선택지 답은
    오너가 고른 답이라 오너) · 본문이 NOT_OWNER_PREFIX 로 시작하지 않음."""
    kind = _typed(o, "origin", dict).get("kind")
    blocks = (o.get("message") or {}).get("content")
    tool_res = isinstance(blocks, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks)
    tr = text_role(txt)
    if kind == "task-notification" or tr == "drop":
        return None
    if kind == "peer" or tr == "agent":
        return "agent"
    if o.get("isCompactSummary") or tr == "summary":
        return "summary"
    if o.get("isMeta"):
        return "meta"
    if tool_res or o.get("toolUseResult") is not None:
        tur = o.get("toolUseResult")
        return "user" if (isinstance(tur, dict) and "answers" in tur and tr == "user") else None
    if tr in ("shell", "system"):
        return tr
    if kind not in OWNER_ORIGINS:
        return "system"
    return "user"


def _skill_args(txt):
    best, tag = -1, ""
    for mk in ("## User Request", "ARGUMENTS:"):
        i = txt.rfind(mk)
        if i > best:
            best, tag = i, mk
    return txt[best + len(tag):].strip() if best >= 0 else ""


def _ask_text(inp):
    out = []
    for q in _typed(inp, "questions", list):
        opts = " / ".join(_typed(o, "label", str) for o in _typed(q, "options", list))
        out.append("%s (선택지: %s)" % (q.get("question", ""), opts))
    return "[선택지 질문] " + " | ".join(out)


def parse_line(o):
    """jsonl 객체 하나 → dict(uuid, role, text, ts, session_id, extra) 또는 None(수집 대상 아님).
    user/assistant 인데 형식을 모르면 ParseError."""
    if not isinstance(o, dict):
        raise ParseError("JSON 객체 아님")
    typ = o.get("type")
    if typ not in ("user", "assistant") or o.get("isSidechain"):
        return None
    uuid = _identifier(o, "uuid")
    msg = o.get("message")
    if not uuid or not isinstance(msg, dict):
        raise ParseError("uuid/message 없음")
    c = msg.get("content")
    extra = {}
    if isinstance(c, str):
        txt = c
    elif isinstance(c, list):
        parts = []
        for b in c:
            if not isinstance(b, dict):
                raise ParseError("블록 형식")
            bt = b.get("type")
            if bt == "text":
                parts.append(_typed(b, "text", str))
            elif bt == "tool_use" and b.get("name") == "AskUserQuestion":
                parts.append(_ask_text(_typed(b, "input", dict)))
                extra["ask_tool_use_id"] = _identifier(b, "id")
            elif bt == "tool_result":
                tur = o.get("toolUseResult")
                if isinstance(tur, dict) and "answers" in tur:
                    ans = tur.get("answers")
                    parts.append("[선택지 답] " + json.dumps(ans, ensure_ascii=False))
                    extra["ask_result_id"] = _identifier(b, "tool_use_id")
        txt = "\n".join(p for p in parts if p)
    else:
        raise ParseError("content 형식")
    txt = owner_body(txt).encode("utf-8", "replace").decode("utf-8")  # 짝 잃은 대리 문자는 DB·색인에 못 쓴다
    if not txt:
        return None
    role = typ
    if typ == "user":
        role = owner_role(o, txt)
        if role is None:
            return None
        if role == "agent":
            m = _FRAME.search(txt)
            txt = textwrap.dedent(m.group(1) if m else txt).strip()
        elif role == "meta":
            txt = _skill_args(txt)
        elif role == "shell":
            txt = txt[:SHELL_MAX]
    if not txt:
        return None
    return {"uuid": uuid, "role": role, "text": txt, "ts": _identifier(o, "timestamp"),
            "session_id": _identifier(o, "sessionId"), "extra": extra}


def _project_dir(path):
    return os.path.basename(os.path.dirname(path))


def excluded_project(c, path):
    """대화 파일이 수집 제외 프로젝트(exclude_project_regex)의 것인가. 수집·대화 색인·훅 저장·인용 원문 조회가 이 판정 하나를 쓴다."""
    rx = c.get("exclude_project_regex")
    return bool(rx and re.search(rx, _project_dir(path)))


def list_files(c):
    return sorted(p for p in glob.glob(c["projects_glob"]) if not excluded_project(c, p))


def _tail_hash(data):
    return hashlib.sha256(data).hexdigest()


def scan_file(con, c, path, since):
    """새 줄을 읽어 messages 에 넣는다. 반환 (새 메시지 수, 파서 실패 수).
    처리 지점 바로 앞 조각의 지문이 저장한 것과 다르면 교체·재작성된 파일이라 처음부터 읽는다(이미 본 UUID 는 전역 표가 막는다).
    지문이 없는 옛 행은 이어 읽고 이번 회차에 지문을 남긴다."""
    try:
        st = os.stat(path)
    except OSError:
        return 0, 0
    ident = "%d:%d" % (st.st_ino, st.st_mtime_ns)
    row = con.execute("SELECT offset, size, parse_errors, ident, tail_hash FROM files WHERE path=?", (path,)).fetchone()
    since_dt = parse_ts(since)
    if row:
        off = row["offset"]
        if row["size"] == st.st_size and row["ident"] == ident:
            return 0, 0
    else:
        off = st.st_size if since_dt and st.st_mtime < since_dt.timestamp() else 0
    with open(path, "rb") as f:
        f.seek(max(0, off - TAIL_BYTES))
        before = f.read(min(off, TAIL_BYTES))
        if off > st.st_size or row and row["tail_hash"] and row["tail_hash"] != _tail_hash(before):
            off, before = 0, b""
            f.seek(0)
        data = f.read()
    chunk = data[:data.rfind(b"\n") + 1]  # 쓰는 중인 마지막 줄은 다음 회차에
    old_errs = row["parse_errors"] if off and row else 0
    new, errs, last = 0, 0, None
    pos = off  # 줄 시작 바이트 위치 = 원문 위치
    with tx(con):
        for raw in chunk.split(b"\n"):
            lineno = pos
            pos += len(raw) + 1
            if not raw.strip():
                continue
            try:
                o = json.loads(raw.decode("utf-8", "replace"))
                m = parse_line(o)
            except (ValueError, ParseError):
                errs += 1
                continue
            if not m:
                continue
            if since and m["ts"] and m["ts"] < since:
                continue
            cur = con.execute("INSERT OR IGNORE INTO messages(uuid,file,line,session_id,ts,role,text,extra) VALUES(?,?,?,?,?,?,?,?)",
                              (m["uuid"], path, lineno, m["session_id"], m["ts"], m["role"], m["text"],
                               json.dumps(m["extra"], ensure_ascii=False) if m["extra"] else None))
            if cur.rowcount:
                new += 1
                last = m["uuid"]
                link_captures(con, m)
        con.execute("""INSERT INTO files(path,offset,last_uuid,size,parse_errors,updated_at,ident,tail_hash) VALUES(?,?,?,?,?,?,?,?)
          ON CONFLICT(path) DO UPDATE SET offset=excluded.offset, last_uuid=COALESCE(excluded.last_uuid, files.last_uuid),
          size=excluded.size, parse_errors=excluded.parse_errors, updated_at=excluded.updated_at,
          ident=excluded.ident, tail_hash=excluded.tail_hash""",
                    (path, off + len(chunk), last, st.st_size, old_errs + errs, now_iso(), ident,
                     _tail_hash((before + chunk[-TAIL_BYTES:])[-TAIL_BYTES:])))
    return new, errs


def link_captures(con, m):
    """훅이 잡은 승인 신호·선택지 답을 실제 메시지 UUID 와 잇는다(원문 위치로 묶기 위해)."""
    ex = m["extra"]
    if ex.get("ask_tool_use_id"):
        con.execute("UPDATE captures SET proposal_uuid=? WHERE tool_use_id=? AND proposal_uuid IS NULL",
                    (m["uuid"], ex["ask_tool_use_id"]))
    if ex.get("ask_result_id"):
        con.execute("UPDATE captures SET answer_uuid=? WHERE tool_use_id=? AND answer_uuid IS NULL",
                    (m["uuid"], ex["ask_result_id"]))
    if m["role"] == "user":
        con.execute("""UPDATE captures SET answer_uuid=? WHERE id=(SELECT id FROM captures WHERE session_id=? AND
          path='승인 신호' AND answer_uuid IS NULL AND trim(answer_text)=trim(?) ORDER BY id LIMIT 1)""",
                    (m["uuid"], m["session_id"], m["text"]))


def collect(con, c, since):
    """→ (새 메시지 수, 파서 실패 줄 수, [(파일, 파서 실패 줄 수 또는 읽기 오류 이름)])."""
    tot_new = tot_err = 0
    bad = []
    for p in list_files(c):
        try:
            n, e = scan_file(con, c, p, since)
        except OSError as error:  # 못 읽은 파일은 지점을 옮기지 않아 다음 회차에 다시 읽는다. DB 오류는 그대로 올린다
            bad.append((p, type(error).__name__))
            continue
        tot_new += n
        tot_err += e
        if e:
            bad.append((p, e))
    return tot_new, tot_err, bad


# ---------- 구간 나누기 ----------

def _units_for(msg, size, overlap):
    """긴 메시지는 나눈다(생략 없음). 겹침은 다음 조각의 맥락으로만 간다."""
    t = msg["text"]
    if len(t) <= size:
        return [(0, len(t))]
    out, s = [], 0
    while s < len(t):
        out.append((s, min(len(t), s + size)))
        s += size
    return out


def segment(con, c, settle_sec=600, min_chars=1500):
    """세그먼트 안 된 메시지를 파일·세션별로 구간에 넣는다. 활동 중인 짧은 꼬리는 잠시 기다린다."""
    size, overlap = c["segment_chars"], c["overlap_chars"]
    made = 0
    groups = con.execute("""SELECT file, session_id FROM messages WHERE seg_id IS NULL
        GROUP BY file, session_id ORDER BY file, MIN(line)""").fetchall()
    for path, sid in groups:
        msgs = [dict(r) for r in con.execute(
            "SELECT uuid,ts,role,text FROM messages WHERE file=? AND session_id IS ? AND seg_id IS NULL ORDER BY line",
            (path, sid))]
        if not msgs:
            continue
        total = sum(len(m["text"]) for m in msgs)
        try:
            idle = time.time() - os.path.getmtime(path)
        except OSError:
            idle = settle_sec + 1
        if total < min_chars and idle < settle_sec:
            continue
        # 앞 구간 꼬리(맥락 전용)
        prev = [dict(r) for r in con.execute(
            "SELECT uuid,role,ts,text FROM messages WHERE file=? AND session_id IS ? AND seg_id IS NOT NULL ORDER BY line DESC LIMIT 6",
            (path, sid))]
        ctx, n = [], 0
        for p in prev:
            if n >= overlap:
                break
            tail = p["text"][-(overlap - n):]
            ctx.insert(0, {"uuid": p["uuid"], "role": p["role"], "ts": p["ts"],
                           "start": len(p["text"]) - len(tail), "end": len(p["text"])})
            n += len(tail)
        cur, cur_n, segs = [], 0, []
        for m in msgs:
            for (a, b) in _units_for(m, size, overlap):
                u = {"uuid": m["uuid"], "role": m["role"], "ts": m["ts"], "start": a, "end": b}
                if cur and cur_n + (b - a) > size:
                    segs.append(cur)
                    cur, cur_n = [], 0
                cur.append(u)
                cur_n += b - a
        if cur:
            segs.append(cur)
        with tx(con):
            for units in segs:
                # 조각난 긴 메시지의 앞 조각 꼬리를 맥락으로
                u0 = units[0]
                seg_ctx = ctx
                if u0["start"] > 0:
                    a = max(0, u0["start"] - overlap)
                    seg_ctx = [{"uuid": u0["uuid"], "role": u0["role"], "ts": u0["ts"], "start": a, "end": u0["start"]}]
                cur_ = con.execute("INSERT INTO segments(file,session_id,units,context,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                                   (path, sid, json.dumps(units), json.dumps(seg_ctx), "대기", now_iso(), now_iso()))
                seg_id = cur_.lastrowid
                for u in units:
                    con.execute("UPDATE messages SET seg_id=? WHERE uuid=? AND seg_id IS NULL", (seg_id, u["uuid"]))
                made += 1
                last = units[-1]
                ctx = [{"uuid": last["uuid"], "role": last["role"], "ts": last["ts"],
                        "start": max(last["start"], last["end"] - overlap), "end": last["end"]}]
    return made
