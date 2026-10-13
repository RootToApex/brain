"""주간 검토의 모델 판정 — launchd 주간 작업(com.dev.brain-record-review → `brain.record review`) 안에서 돈다.

1. 지식 초안 판정: 로컬 지식 중 TIL·트러블슈팅 '초안'을 원문 구간(근거의 메시지 UUID 앞뒤)과 대조해
   '검증됨' 또는 반려(사유)로. 검증됨이 되면 노션 발행 대기열로(send.publish_verified — 다음 작업자 회차에 보냄).
2. 놓친 결정 찾기: 지난 7일 오너 메시지 중 로컬 원본에 이어진 행이 없는 것을 모아, 그 안에 오너가 정한 것·시킨 것이
   있는데 기록이 없으면 '미확정 + 확인 필요(주간 검토)' 행으로 만든다(자동 확정 안 함).
모델 호출은 묶음으로(판정 5건·메시지 15개씩), 사용량 예산(usage.gate) 안에서만. 기본 모델 haiku(review_model).
"""
import json
import os
import re

from . import now_iso, today
from .claude import ClaudeError, run_extract as _run_extract
from .db import changelog, meta_get, meta_set, tx


def run_extract(prompt, schema, model, timeout):
    """주간 검토의 모델 호출은 모두 사용량 관문(예산)을 지나고 usage_log 에 남는다. 막히면 ClaudeError('사용량 예산')."""
    return _run_extract(prompt, schema, model, timeout, kind="review")

JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["results"],
    "properties": {"results": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "verdict", "reason"],
        "properties": {"id": {"type": "string"},
                       "verdict": {"type": "string", "enum": ["검증됨", "반려"]},
                       "reason": {"type": "string", "description": "반려면 무엇이 원문과 다르거나 없는지. 검증됨이면 대조한 근거 한 줄"}}}}}}

JUDGE_PROMPT = """너는 지식 초안 검토자다. 각 초안을 그 아래 원문 구간과 대조해 판정한다.
- 검증됨: 제목·증상·원인·해결법(또는 TIL 내용)이 원문에 실제로 있고, 원문이 말하지 않은 원인·결과를 지어내지 않았다.
- 반려: 원문에 없는 내용이 있거나, 원인이 추측뿐이거나, 원문과 다르거나, 원문이 비어 있어 확인할 수 없다. 이유를 구체적으로.
애매하면 반려. 판정만 하고 고쳐 쓰지 않는다.

{items}
"""

MISS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["results"],
    "properties": {"results": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["msg", "missed"],
        "properties": {"msg": {"type": "string"}, "missed": {"type": "boolean"},
                       "kind": {"type": "string", "enum": ["결정", "번복", "철회", "할 일", "미결 논의", ""]},
                       "title": {"type": "string"}, "content": {"type": "string"},
                       "quote": {"type": "string", "description": "오너 메시지에서 그대로"}}}}}}

MISS_PROMPT = """아래는 오너 메시지([o..])와 그 바로 앞 허브 응답 끝부분이다. 각 오너 메시지에 대해,
오너가 정한 것(결정·번복·철회)·시킨 일(할 일)·정하지 못하고 남긴 논의가 있는데 [기록된 것] 목록에 없으면 missed=true 와 함께
kind·title·content·quote 를 채워라. 잡담·진행 확인·이미 기록된 것은 missed=false. 하나의 메시지에 여럿이면 가장 중요한 하나.

[기록된 것(로컬 원본, 관련 순)]
{records}

[오너 메시지]
{msgs}
"""

UUID_RX = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def source_window(con, uuid, before=2, after=2, max_chars=3000):
    """근거 메시지와 같은 대화 앞뒤 몇 개."""
    m = con.execute("SELECT * FROM messages WHERE uuid=?", (uuid,)).fetchone()
    if not m:
        return ""
    rows = [dict(r) for r in con.execute(
        "SELECT uuid, role, ts, text FROM messages WHERE session_id=? ORDER BY ts", (m["session_id"],))]
    i = next((k for k, r in enumerate(rows) if r["uuid"] == uuid), 0)
    out = []
    for r in rows[max(0, i - before): i + after + 1]:
        t = r["text"]
        lim = max_chars if r["uuid"] == uuid else max_chars // 3
        out.append("[%s %s%s] %s" % (r["role"], (r["ts"] or "")[:16], " ★근거" if r["uuid"] == uuid else "", t[:lim]))
    return "\n".join(out)


def judge_notes(con, c, cost_box, model=None, limit=40, batch=5):
    """→ 통계. 판정한 행에는 '주간 검토 판정' 을 남겨 같은 내용을 다시 판정하지 않는다."""
    from . import local
    model = model or c.get("review_model", "haiku")
    # 이미 반려 판정한(그 뒤 안 고친) 초안은 SQL 에서 먼저 빼고 LIMIT — 반려 40건이 새 초안을 영원히 막던 결함
    rows = [dict(r) for r in con.execute(
        """SELECT * FROM records WHERE db='note' AND status='초안' AND kind IN ('TIL','트러블슈팅')
           AND NOT (COALESCE(json_extract(props, '$."주간 검토 판정"'), '') LIKE '반려%'
                    AND COALESCE(json_extract(props, '$._judged_at'), '') >= COALESCE(updated_at, ''))
           ORDER BY created_at LIMIT ?""", (limit,))]
    todo = [(r, json.loads(r["props"] or "{}")) for r in rows]
    st = {"want": len(todo), "검증됨": 0, "반려": 0, "fail": 0}
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        items = []
        for r, p in part:
            txt = p.get("근거", "") + " " + (r["body"] or "")
            uu = re.findall(r"메시지 ([0-9A-Za-z-]{2,})", txt) + UUID_RX.findall(txt)
            src = source_window(con, uu[0]) if uu else ""
            fields = "\n".join("%s: %s" % (k, p.get(k)) for k in ("제목", "종류", "내용", "증상", "원인", "해결법", "결과") if p.get(k))
            items.append("### 초안 %s\n%s\n--- 원문 구간\n%s" % (r["page_id"], fields, src or "(원문 없음)"))
        try:
            out, meta = run_extract(JUDGE_PROMPT.format(items="\n\n".join(items)), JUDGE_SCHEMA, model, c["claude_timeout_sec"])
            cost_box.append(meta["cost"])
        except ClaudeError as e:
            st["fail"] += len(part)
            st["error"] = str(e)[:200]
            continue
        got = {x["id"]: x for x in out.get("results", [])}
        with tx(con):
            for r, p in part:
                x = got.get(r["page_id"])
                if not x:
                    st["fail"] += 1
                    continue
                if x["verdict"] == "검증됨":
                    local.update(con, r["page_id"], {"검증": "검증됨", "주간 검토 판정": "검증됨: " + x["reason"][:300]},
                                    "주간 검토 검증")
                else:
                    up = {"주간 검토 판정": "반려: " + x["reason"][:300], "검토": "확인 필요", "검토 담당": "주간 검토",
                          "검토 사유": "주간 검토 반려: " + x["reason"][:200], "검토 다음 행동": "원문과 대조해 고치거나 버린다",
                          "date:검토 올린 날:start": today()}
                    local.update(con, r["page_id"], up, "주간 검토 반려")
                    con.execute("UPDATE records SET props=json_set(props,'$._judged_at',?) WHERE page_id=?",
                                (now_iso(), r["page_id"]))
                st[x["verdict"]] += 1
    return st


def unlinked_owner_messages(con, days=7, since=None):
    """since(없으면 지난 N일) 이후 오너 메시지 전부 — 행이 이미 있는 메시지도 뺀다(한 메시지의 A·B 중 A만 저장돼도
    그 메시지를 통째로 빼서 B 가 영원히 안 보였다). 이미 이어진 행은 find_missed 가 '기록된 것'으로 모델에 같이 보인다."""
    since = since or con.execute("SELECT datetime('now', ?)", ("-%d day" % days,)).fetchone()[0].replace(" ", "T")
    return [dict(r) for r in con.execute(
        "SELECT m.* FROM messages m WHERE m.role='user' AND m.ts>? AND length(m.text)>=2 ORDER BY m.ts", (since,))]


MISSED_CURSOR = "review_missed_cursor"


def linked_records(con, uuid):
    """이 오너 메시지에서 나온(후보 → 로컬 행) 기록들의 (표시 ID, 상태, 제목)."""
    return [(r["page_id"], r["status"], r["title"]) for r in con.execute(
        """SELECT r.page_id, r.status, r.title FROM candidates c JOIN records r ON r.record_key=c.req_key
           WHERE c.src_uuid=?""", (uuid,))]


def find_missed(con, c, cost_box, model=None, days=7, batch=15, limit=120, since=None, msgs=None):
    """→ 통계. 놓친 것은 '미확정 + 확인 필요(주간 검토)' 행으로(포착 경로 = 주간 검토)."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .rows import enqueue, evidence, review
    model = model or c.get("review_model", "haiku")
    use_cursor = msgs is None
    if use_cursor:  # 이어보기 지점 = 마지막으로 본 메시지 ts. 처음엔 지난 N일부터, 그 뒤엔 거기서 이어서(14일보다 오래된 건 버림)
        floor = con.execute("SELECT datetime('now', ?)", ("-%d day" % max(days, 14),)).fetchone()[0].replace(" ", "T")
        cur = meta_get(con, MISSED_CURSOR)
        start = since or (max(cur, floor) if cur else con.execute(
            "SELECT datetime('now', ?)", ("-%d day" % days,)).fetchone()[0].replace(" ", "T"))
        msgs = unlinked_owner_messages(con, days, start)[:limit]
    recs = [dict(r) for r in con.execute(
        "SELECT page_id, title, props, status FROM records WHERE db IN ('decision','todo')")]
    docs = [tokenize("%s %s" % (r["title"], json.loads(r["props"] or "{}").get("내용", ""))) for r in recs]
    st = {"messages": len(msgs), "missed": 0, "fail": 0}
    for i in range(0, len(msgs), batch):
        part = msgs[i:i + batch]
        lines, rel = [], set()
        for k, m in enumerate(part, 1):
            hub = con.execute("""SELECT text FROM messages WHERE session_id=? AND role='assistant' AND ts<? ORDER BY ts DESC LIMIT 1""",
                              (m["session_id"], m["ts"])).fetchone()
            lines.append("[o%d · %s] 앞 허브: …%s\n오너: %s" % (k, m["ts"][:16], (hub["text"][-600:] if hub else ""), m["text"][:1500]))
            for _, j in bm25_rank(m["text"][:500], docs)[:3]:
                rel.add(j)
            for pid, _, _ in linked_records(con, m["uuid"]):  # 이 메시지에서 이미 나온 행은 항상 보여 준다(A 만 저장돼도 B 를 찾게)
                j = next((x for x, rr in enumerate(recs) if rr["page_id"] == pid), None)
                if j is not None:
                    rel.add(j)
        rtxt = "\n".join("- %s [%s] %s" % (recs[j]["page_id"], recs[j]["status"], recs[j]["title"]) for j in sorted(rel)) or "(없음)"
        try:
            out, meta = run_extract(MISS_PROMPT.format(records=rtxt, msgs="\n\n".join(lines)), MISS_SCHEMA, model,
                                    c["claude_timeout_sec"])
            cost_box.append(meta["cost"])
        except ClaudeError as e:
            st["fail"] += len(part)
            st["error"] = str(e)[:200]
            if use_cursor:
                break  # 건너뛰고 뒤 묶음을 보면 이어보기 지점이 실패한 묶음을 넘어간다
            continue
        if use_cursor:
            meta_set(con, MISSED_CURSOR, part[-1]["ts"])  # 이 묶음까지 봤다(실패한 묶음은 위에서 continue — 지점을 안 올려 다음에 다시)
        with tx(con):
            for x in out.get("results", []):
                if not x.get("missed"):
                    continue
                mm = re.match(r"o(\d+)", x.get("msg", ""))
                if not mm or not (1 <= int(mm.group(1)) <= len(part)):
                    continue
                m = part[int(mm.group(1)) - 1]
                kind = x.get("kind") or "미결 논의"
                db = "todo" if kind == "할 일" else "decision"
                cand = {"session_id": m["session_id"], "src_uuid": m["uuid"], "ts": m["ts"], "quote": x.get("quote") or m["text"][:200]}
                props = {"제목": (x.get("title") or m["text"][:60])[:200], "근거": evidence(cand), "축": "미정", "출처": "정산",
                         "포착 경로": ["주간 검토"], "기록 키": "miss:%s:%s" % (m["uuid"], kind)}
                if db == "decision":
                    props.update({"종류": "결정", "상태": "미확정", "내용": x.get("content", ""),
                                  "date:날짜:start": m["ts"][:10], "date:날짜:is_datetime": 0})
                else:
                    props.update({"종류": "작업", "상태": "열림", "다음 행동": x.get("content", "")})
                review(props, "주간 검토가 찾은 놓친 %s — 원문 대조 필요" % kind, owner="허브",
                       nxt="원문을 열어 맞으면 상태를 정하고, 아니면 지운다")
                stt = enqueue(con, c, props["기록 키"], "create", db, "local", props, "## 인용\n> " + cand["quote"], None,
                              m["file"] if "file" in m else "", None)
                if stt == "기록":
                    st["missed"] += 1
                    changelog(con, "주간 검토 놓친 행", m["uuid"], {"kind": kind, "title": props["제목"]})
    return st


# ---------- 미확정 결정 · 미정 축 판정 — 확인 필요(주간 검토)로 쌓이기만 하던 것을 원문 구간과 대조해 처리 ----------

PENDING_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["results"],
    "properties": {"results": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "verdict", "reason"],
        "properties": {"id": {"type": "string"},
                       "verdict": {"type": "string", "enum": ["유효", "철회", "허브 몫"]},
                       "quote": {"type": "string", "description": "유효일 때만: 원문 구간의 [user] 메시지에서 그대로 옮긴 오너의 말"},
                       "reason": {"type": "string"}}}}}}

PENDING_PROMPT = """너는 기록 검토자다. 아래 '미확정' 결정 각각을 원문 구간과 대조해 판정한다. 원문의 [user] 가 오너, [assistant] 가 허브다.
결정이란 이후에도 지켜야 할 규칙·방침·선택이다(나중에 다시 물으면 안 되는 것). 그 자리의 진행 지시·일회성 승인·요청은 결정이 아니다.
- 유효: 오너가 [user] 메시지에서 그 결정을 직접 말했거나 허브의 제안에 분명히 승인했고, 결정의 성격(위 정의)이 맞다. quote 에 그 [user] 메시지의 말을 원문 그대로(바꾸지 말고) 적는다.
- 철회: 일회성 진행 지시·요청·승인이거나, 원문에 근거가 없거나, 허브의 추측·소감일 뿐이다.
- 허브 몫: 원문만으로는 못 정한다(오너 승인 여부가 불분명, 구간이 비었음, 판단이 갈림). 애매하면 이것.
판정만 하고 고쳐 쓰지 않는다. reason 은 한 줄.

{items}
"""

AXIS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["results"],
    "properties": {"results": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "axis", "reason"],
        "properties": {"id": {"type": "string"}, "axis": {"type": "string"}, "reason": {"type": "string"}}}}}}

AXIS_PROMPT = """아래 기록 각각이 어느 축(프로젝트·주제)에 속하는지 원문 구간·작업 폴더를 보고 정한다.
축 목록과 뜻:
{axes}
- 제품·주제 이름이 원문이나 작업 폴더에 직접 나올 때만 그 축. 모든 프로젝트에 공통인 작업 규칙이면 '전역'.
- 어느 축인지 확실하지 않으면 '미정'(억지로 고르지 않는다).
axis 는 위 목록의 이름 그대로 또는 '미정'. reason 은 한 줄.

{items}
"""

_WS = re.compile(r"\s+")


def _norm_ws(t):
    return _WS.sub(" ", t or "").strip()


def record_source(con, r):
    """기록 행의 원문 메시지 UUID. 후보(기록 키로 이어짐) → 근거 칸의 UUID 순. 없으면 None."""
    cand = con.execute("SELECT src_uuid FROM candidates WHERE req_key=?", (r.get("record_key"),)).fetchone() if r.get("record_key") else None
    if cand and cand["src_uuid"]:
        return cand["src_uuid"]
    p = json.loads(r.get("props") or "{}")
    for u in UUID_RX.findall("%s %s" % (p.get("근거", ""), r.get("body") or "")):
        if con.execute("SELECT 1 FROM messages WHERE uuid=?", (u,)).fetchone():
            return u
    return None


def window_messages(con, uuid, before=3, after=3):
    m = con.execute("SELECT session_id FROM messages WHERE uuid=?", (uuid,)).fetchone()
    if not m:
        return []
    rows = [dict(x) for x in con.execute("SELECT uuid, role, ts, text FROM messages WHERE session_id=? ORDER BY ts", (m["session_id"],))]
    i = next((k for k, x in enumerate(rows) if x["uuid"] == uuid), 0)
    return rows[max(0, i - before): i + after + 1]


def _fmt_window(msgs, uuid, max_chars=2500):
    out = []
    for x in msgs:
        lim = max_chars if x["uuid"] == uuid else max_chars // 3
        out.append("[%s %s%s] %s" % ("user" if x["role"] == "user" else "assistant", (x["ts"] or "")[:16],
                                      " ★근거" if x["uuid"] == uuid else "", x["text"][:lim]))
    return "\n".join(out)


def _mark(con, did, key):
    con.execute("UPDATE records SET props=json_set(props, ?, ?) WHERE page_id=?", ('$.' + key, now_iso(), did))


def _clear_review():
    return {k: None for k in ("검토", "검토 사유", "검토 담당", "검토 다음 행동", "date:검토 올린 날:start", "date:검토 올린 날:is_datetime")}


def judge_pending(con, c, cost_box, model=None, limit=None, batch=5):
    """미확정 + 확인 필요(주간 검토) 결정을 원문 구간과 대조해 유효 / 철회됨 / 허브 몫으로. 회당 limit 건(이어보기: 판정한 행엔 표시가 붙어
    다음 회차는 안 본 것부터). 유효는 모델이 대 준 오너의 말이 원문 [user] 메시지에 실제로 있을 때만."""
    from . import local
    model = model or c.get("review_model", "haiku")
    limit = limit if limit is not None else c.get("review_pending_limit", 30)
    rows = [dict(r) for r in con.execute(
        """SELECT * FROM records WHERE db='decision' AND status='미확정' AND review='확인 필요' AND review_owner='주간 검토'
           AND COALESCE(json_extract(props, '$._pj_at'), '') < COALESCE(updated_at, '')
           ORDER BY created_at LIMIT ?""", (limit,))]
    st = {"want": len(rows), "유효": 0, "철회됨": 0, "허브 몫": 0, "fail": 0}
    todo = []
    for r in rows:
        u = record_source(con, r)
        if not u:  # 원문 위치가 없다(노션에서 옮긴 옛 행 등) — 모델에 안 물어보고 허브 몫으로
            with tx(con):
                local.update(con, r["page_id"], {"검토 담당": "허브", "검토 사유": ((json.loads(r["props"] or "{}").get("검토 사유") or "")
                                                                          + " / 주간 검토: 원문 위치 없음 — 허브가 판단")[:300]}, "주간 검토 판정(허브 몫)")
                _mark(con, r["page_id"], "_pj_at")
            st["허브 몫"] += 1
            continue
        todo.append((r, u, window_messages(con, u)))
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        items = []
        for r, u, win in part:
            p = json.loads(r["props"] or "{}")
            items.append("### 결정 %s\n제목: %s\n내용: %s\n사유(왜 미확정): %s\n--- 원문 구간\n%s" % (
                r["page_id"], r["title"], (p.get("내용") or "")[:500], (p.get("검토 사유") or "")[:200], _fmt_window(win, u)))
        try:
            out, meta = run_extract(PENDING_PROMPT.format(items="\n\n".join(items)), PENDING_SCHEMA, model, c["claude_timeout_sec"])
            cost_box.append(meta["cost"])
        except ClaudeError as e:
            st["fail"] += len(part)
            st["error"] = str(e)[:200]
            break  # 예산에 막혔거나 모델 장애 — 남은 건 다음 회차(표시가 없으니 그대로 이어서 본다)
        got = {x["id"]: x for x in out.get("results", [])}
        with tx(con):
            for r, u, win in part:
                x = got.get(r["page_id"])
                if not x:
                    st["fail"] += 1
                    continue
                verdict, reason = x["verdict"], (x.get("reason") or "")[:200]
                if verdict == "유효":
                    q = _norm_ws(x.get("quote"))
                    if not (len(q) >= 2 and any(w["role"] == "user" and q in _norm_ws(w["text"]) for w in win)):
                        verdict, reason = "허브 몫", "유효 판정이나 오너 인용이 원문 [user] 메시지에 없음 — " + reason
                p = json.loads(r["props"] or "{}")
                if verdict == "유효":
                    up = dict(_clear_review(), **{"상태": "유효", "결정자": ["오너"], "주간 검토 판정": "유효: " + reason})
                    local.update(con, r["page_id"], up, "주간 검토 판정(유효)")
                    st["유효"] += 1
                elif verdict == "철회":
                    up = dict(_clear_review(), **{"상태": "철회됨", "철회 근거": "주간 검토: " + reason, "주간 검토 판정": "철회: " + reason})
                    local.update(con, r["page_id"], up, "주간 검토 판정(철회됨)")
                    st["철회됨"] += 1
                else:
                    up = {"검토 담당": "허브", "검토 사유": ((p.get("검토 사유") or "") + " / 주간 검토: " + reason)[:300],
                          "주간 검토 판정": "허브 몫: " + reason}
                    local.update(con, r["page_id"], up, "주간 검토 판정(허브 몫)")
                    st["허브 몫"] += 1
                _mark(con, r["page_id"], "_pj_at")
                changelog(con, "주간 검토 미확정 판정", r["page_id"], {"verdict": verdict})
    return st


def judge_axes(con, c, cost_box, model=None, limit=None, batch=8):
    """축 '미정' 행(결정·할 일·지식)을 원문 구간·작업 폴더로 판정해 축을 정한다(판정 안 되면 미정 그대로, 표시를 붙여 같은 행을 반복하지 않음)."""
    from . import local
    model = model or c.get("review_model", "haiku")
    limit = limit if limit is not None else c.get("review_axis_limit", 40)
    axes = list(c["axes"])
    rows = [dict(r) for r in con.execute(
        """SELECT * FROM records WHERE axis='미정'
           AND COALESCE(json_extract(props, '$._aj_at'), '') < COALESCE(updated_at, '') ORDER BY created_at LIMIT ?""", (limit,))]
    st = {"want": len(rows), "정함": 0, "미정 유지": 0, "fail": 0}
    hints = "\n".join("- %s: %s" % (a, (c.get("axis_hints") or {}).get(a, "")) for a in axes)
    fa = c.get("folder_axes") or {}
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        items = []
        for r in part:
            u = record_source(con, r)
            win = window_messages(con, u, 2, 2) if u else []
            folder = ""
            if u:
                f = con.execute("SELECT file FROM messages WHERE uuid=?", (u,)).fetchone()
                folder = os.path.basename(os.path.dirname(f["file"] or "")) if f else ""
            p = json.loads(r["props"] or "{}")
            items.append("### %s [%s]\n제목: %s\n내용: %s\n작업 폴더: %s%s\n--- 원문 구간\n%s" % (
                r["page_id"], r["db"], r["title"], (p.get("내용") or p.get("해결법") or p.get("다음 행동") or "")[:300], folder or "-",
                (" (힌트: %s)" % fa[folder]) if folder in fa else "", _fmt_window(win, u, 1500) if win else "(원문 없음)"))
        try:
            out, meta = run_extract(AXIS_PROMPT.format(axes=hints, items="\n\n".join(items)), AXIS_SCHEMA, model, c["claude_timeout_sec"])
            cost_box.append(meta["cost"])
        except ClaudeError as e:
            st["fail"] += len(part)
            st["error"] = str(e)[:200]
            break
        got = {x["id"]: x for x in out.get("results", [])}
        with tx(con):
            for r in part:
                x = got.get(r["page_id"])
                if not x:
                    st["fail"] += 1
                    continue
                if x["axis"] in axes:
                    p = json.loads(r["props"] or "{}")
                    up = {"축": x["axis"]}
                    reasons = [t for t in (p.get("검토 사유") or "").split(" / ") if t]
                    left = [t for t in reasons if not t.startswith("축 판정 안 됨")]
                    if len(left) != len(reasons):
                        if left:
                            up["검토 사유"] = " / ".join(left)
                        else:
                            up.update(_clear_review())
                    local.update(con, r["page_id"], up, "축 판정(주간 검토)")
                    st["정함"] += 1
                else:
                    st["미정 유지"] += 1
                _mark(con, r["page_id"], "_aj_at")
    return st


def run(con, c):
    """주간 검토 모델 판정 전체. 사용량 예산을 넘으면 건너뛴다(다음 주 또는 수동)."""
    from .usage import gate
    from .claude import auth_method
    res = {}
    okb, why = gate(c)
    res["budget"] = why
    if not okb:
        return res
    if c.get("require_subscription", True) and auth_method() != "claude.ai":
        res["skip"] = "구독 인증 아님 — 모델 호출 안 함"
        return res
    cb = []
    res["notes"] = judge_notes(con, c, cb)
    res["pending"] = judge_pending(con, c, cb)
    res["axes"] = judge_axes(con, c, cb)
    res["missed"] = find_missed(con, c, cb)
    from .send import publish_verified
    res["publish_queue"] = publish_verified(con, c)
    res["cost"] = round(sum(cb), 4)
    return res
