"""주간 검토의 모델 판정 — launchd 주간 작업(com.dev.brain-record-review → `brain.record review`) 안에서 돈다.

1. 지식 초안 판정: 로컬 지식 중 TIL·트러블슈팅 '초안'을 원문 구간(근거의 메시지 UUID 앞뒤)과 대조해
   '검증됨' 또는 반려(사유)로. 검증됨이 되면 노션 발행 대기열로(send.publish_verified — 다음 작업자 회차에 보냄).
2. 놓친 결정 찾기: 지난 7일 오너 메시지 중 로컬 원본에 이어진 행이 없는 것을 모아, 그 안에 오너가 정한 것·시킨 것이
   있는데 기록이 없으면 '미확정 + 확인 필요(주간 검토)' 행으로 만든다(자동 확정 안 함).
모델 호출은 묶음으로(판정 5건·메시지 15개씩), 사용량 예산(usage.gate) 안에서만. 기본 모델 haiku(review_model).

검토도 작업자 잠금을 잡고(run), 모델을 기다리는 사이 바뀐 행은 쓰기 직전 tx 안에서 다시 읽어 건너뛴다.
유효 판정은 오너 인용 대조(rows.verify_owner_quote)를 통과해야 하고 rows.make_valid 한 곳으로 올린다.
놓친 결정 찾기는 기간 하한 없이 커서로 끝까지, 회당 상한은 설정(review_missed_batches)과 사용량 예산.
"""
import hashlib
import json
import os
import re

from . import now_iso, today
from .claude import ClaudeError, run_extract as _run_extract
from .db import changelog, meta_get, meta_set, tx


def run_extract(prompt, schema, model, timeout, c=None):
    """주간 검토의 모델 호출은 모두 사용량 관문(예산)을 지나고 usage_log 에 남는다. 막히면 ClaudeError('사용량 예산').
    c 를 주면 그 설정(DB)으로 관문·기록 — 전역 cfg() 의 운영 usage_log 에 쓰지 않는다."""
    from .usage import guard_cfg
    with guard_cfg(c):
        return _run_extract(prompt, schema, model, timeout, kind="review")


def _stale(con, r):
    """모델 응답을 기다리는 사이 이 행이 바뀌었나 — 읽어 둔 상태·갱신 시각·칸 내용과 지금 값이 다르면 True. tx 안에서 부른다."""
    cur = con.execute("SELECT status, updated_at, props FROM records WHERE page_id=?", (r["page_id"],)).fetchone()
    return (cur is None or cur["status"] != r["status"] or (cur["updated_at"] or "") != (r["updated_at"] or "")
            or (cur["props"] or "") != (r["props"] or ""))  # 갱신 시각은 밀리초 단위라 같은 순간의 두 번 쓰기를 놓칠 수 있어 칸 내용도 본다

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
kind·title·content·quote 를 채워라. 잡담·진행 확인·이미 기록된 것은 missed=false. 하나의 메시지에 서로 다른 것이 여럿이면
같은 msg 로 항목을 여러 개 낸다(각각 따로 기록된다, 최대 5). 메시지에 놓친 것이 없으면 msg 하나에 missed=false 로 한 번만.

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
    st = {"want": len(todo), "검증됨": 0, "반려": 0, "fail": 0, "바뀐 행 건너뜀": 0}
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
            out, meta = run_extract(JUDGE_PROMPT.format(items="\n\n".join(items)), JUDGE_SCHEMA, model, c["claude_timeout_sec"], c=c)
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
                if _stale(con, r):  # 모델을 기다리는 사이 오너·작업자가 고쳤다 — 덮어쓰지 않는다
                    st["바뀐 행 건너뜀"] += 1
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


def unlinked_owner_messages(con, days=7, since=None, limit=None):
    """since(없으면 지난 N일) 이후 오너 메시지 — 행이 이미 있는 메시지도 뺀다(한 메시지의 A·B 중 A만 저장돼도
    그 메시지를 통째로 빼서 B 가 영원히 안 보였다). 이미 이어진 행은 find_missed 가 '기록된 것'으로 모델에 같이 보인다."""
    since = since or con.execute("SELECT datetime('now', ?)", ("-%d day" % days,)).fetchone()[0].replace(" ", "T")
    return [dict(r) for r in con.execute(
        "SELECT m.* FROM messages m WHERE m.role='user' AND m.ts>? AND length(m.text)>=2 ORDER BY m.ts" + (" LIMIT %d" % limit if limit else ""),
        (since,))]


MISSED_CURSOR = "review_missed_cursor"
MISSED_PER_MSG = 5  # 한 메시지에서 회수하는 항목 최대


def missed_backlog(con):
    """놓친 결정 찾기가 아직 못 본 오너 메시지 수와 이어보기 지점(status 가 표시한다)."""
    cur = meta_get(con, MISSED_CURSOR)
    n = con.execute("SELECT COUNT(*) FROM messages WHERE role='user' AND length(text)>=2 AND ts>?", (cur or "0",)).fetchone()[0]
    return n, cur


def linked_records(con, uuid):
    """이 오너 메시지에서 나온(후보 → 로컬 행) 기록들의 (표시 ID, 상태, 제목)."""
    return [(r["page_id"], r["status"], r["title"]) for r in con.execute(
        """SELECT r.page_id, r.status, r.title FROM candidates c JOIN records r ON r.record_key=c.req_key
           WHERE c.src_uuid=?""", (uuid,))]


def find_missed(con, c, cost_box, model=None, days=7, batch=None, limit=None, since=None, msgs=None):
    """→ 통계. 놓친 것은 '미확정 + 확인 필요(주간 검토)' 행으로(포착 경로 = 주간 검토).
    기간 하한 없이 이어보기 지점(커서)부터 끝까지 이어 본다. 회당 상한 = 묶음 크기(review_missed_batch)×횟수(review_missed_batches),
    그리고 사용량 예산(호출마다 관문 — 막히면 거기서 멈춤). 커서는 묶음 결과 저장과 같은 tx 에서 전진한다.
    한 메시지에서 여러 항목을 회수할 수 있다(MISSED_PER_MSG)."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .rows import enqueue, evidence, review
    model = model or c.get("review_model", "haiku")
    batch = batch or c.get("review_missed_batch", 15)
    use_cursor = msgs is None
    left0 = None
    if use_cursor:
        limit = limit or batch * c.get("review_missed_batches", 60)
        start = since or meta_get(con, MISSED_CURSOR) or "0"
        msgs = unlinked_owner_messages(con, days, start, limit)
        left0 = missed_backlog(con)[0]
    elif limit:
        msgs = msgs[:limit]
    retro_since = meta_get(con, "since") or ""
    recs = [dict(r) for r in con.execute(
        "SELECT page_id, title, props, status FROM records WHERE db IN ('decision','todo')")]
    docs = [tokenize("%s %s" % (r["title"], json.loads(r["props"] or "{}").get("내용", ""))) for r in recs]
    st = {"messages": len(msgs), "missed": 0, "fail": 0, "backlog_before": left0}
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
                                    c["claude_timeout_sec"], c=c)
            cost_box.append(meta["cost"])
        except ClaudeError as e:
            st["fail"] += len(part)
            st["error"] = str(e)[:200]
            if use_cursor:
                break  # 건너뛰고 뒤 묶음을 보면 이어보기 지점이 실패한 묶음을 넘어간다(사용량 예산에 막힌 경우도 여기서 끝)
            continue
        with tx(con):
            taken = {}
            for x in out.get("results", []):
                if not x.get("missed"):
                    continue
                mm = re.match(r"o(\d+)", x.get("msg", ""))
                if not mm or not (1 <= int(mm.group(1)) <= len(part)):
                    continue
                m = part[int(mm.group(1)) - 1]
                if taken.get(m["uuid"], 0) >= MISSED_PER_MSG:
                    continue
                taken[m["uuid"]] = taken.get(m["uuid"], 0) + 1
                kind = x.get("kind") or "미결 논의"
                db = "todo" if kind == "할 일" else "decision"
                cand = {"session_id": m["session_id"], "src_uuid": m["uuid"], "ts": m["ts"], "quote": x.get("quote") or m["text"][:200]}
                title = (x.get("title") or m["text"][:60])[:200]
                retro = bool(retro_since and m["ts"] < retro_since)
                key = "miss:%s:%s:%s" % (m["uuid"], kind, hashlib.sha1(title.encode()).hexdigest()[:8])
                props = {"제목": title, "근거": evidence(cand), "축": "미정", "출처": "정산",
                         "포착 경로": ["주간 검토"], "기록 키": key}
                if retro:
                    props["소급"] = "예"  # 소급 구간에서 나온 미확정은 시작 주입·허브 대기열에서 뺀다
                if db == "decision":
                    props.update({"종류": "결정", "상태": "미확정", "내용": x.get("content", ""),
                                  "date:날짜:start": m["ts"][:10], "date:날짜:is_datetime": 0})
                else:
                    props.update({"종류": "작업", "상태": "열림", "다음 행동": x.get("content", "")})
                review(props, "주간 검토가 찾은 놓친 %s — 원문 대조 필요" % kind, owner="주간 검토" if retro else "허브",
                       nxt="원문을 열어 맞으면 상태를 정하고, 아니면 지운다")
                stt = enqueue(con, c, props["기록 키"], "create", db, "local", props, "## 인용\n> " + cand["quote"], None,
                              m["file"] if "file" in m else "", None)
                if stt == "기록":
                    st["missed"] += 1
                    changelog(con, "주간 검토 놓친 행", m["uuid"], {"kind": kind, "title": props["제목"]})
            if use_cursor:
                meta_set(con, MISSED_CURSOR, part[-1]["ts"])  # 결과 저장과 같은 tx — 저장이 실패하면 지점도 안 간다
    if use_cursor:
        st["backlog_after"] = missed_backlog(con)[0]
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
    st = {"want": len(rows), "유효": 0, "철회됨": 0, "허브 몫": 0, "fail": 0, "바뀐 행 건너뜀": 0, "임시 경로(make_valid 없음)": 0}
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
            out, meta = run_extract(PENDING_PROMPT.format(items="\n\n".join(items)), PENDING_SCHEMA, model, c["claude_timeout_sec"], c=c)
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
                if _stale(con, r):  # 모델을 기다리는 사이 바뀐 행은 덮어쓰지 않는다
                    st["바뀐 행 건너뜀"] += 1
                    continue
                verdict, reason = x["verdict"], (x.get("reason") or "")[:200]
                vq = None
                if verdict == "유효":
                    vq = owner_quote_in_window(con, c, x.get("quote"), win)  # 오너 인용 대조 공통 함수 — 2글자 부분 일치 아님
                    if not vq:
                        verdict, reason = "허브 몫", "유효 판정이나 오너 인용이 원문 [user] 메시지에 없음 — " + reason
                p = json.loads(r["props"] or "{}")
                if verdict == "유효":
                    ok, why = make_valid(con, c, r, x.get("quote"), "오너", vq, reason, st)
                    if not ok:
                        verdict, reason = "허브 몫", "유효로 올리지 못함(%s) — %s" % (why, reason)
                if verdict == "유효":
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


def owner_quote_in_window(con, c, quote, win):
    """모델이 댄 오너의 말이 원문 구간의 오너 메시지 중 하나에 실제로 있나 → 대조 결과(dict, ok=True) 또는 None.
    대조는 rows.verify_owner_quote(오너 인용 대조 공통 함수)가 한다 — 4글자 미만은 메시지 전체가 그 말일 때만."""
    from .rows import verify_owner_quote
    q = _norm_ws(quote)
    if not q:
        return None
    for w in win:
        if w["role"] != "user":
            continue
        v = verify_owner_quote(con, c, q, uuid=w["uuid"])
        if v.get("ok"):
            return v
    return None


def make_valid(con, c, r, quote, decider, ver, reason, st=None):
    """미확정 행을 '유효'로 올린다. 공통 함수 rows.make_valid(con, c, row, quote, decider, evidence)가 있으면 그것 한 곳으로
    (원문 대조·결정자 기록·상태 전이), 없으면 임시로 기존 경로(검토 칸 비우고 상태·결정자만) — 이때 st 에 건수를 남긴다. → (성공, 사유)"""
    from . import local
    try:
        from .rows import make_valid as _mv, evidence
    except ImportError:
        _mv = None
    if _mv is not None:
        ev = evidence({"session_id": (ver or {}).get("session"), "src_uuid": (ver or {}).get("uuid"), "ts": (ver or {}).get("ts"), "quote": quote})
        res = _mv(con, c, r, quote, decider, ev)
        if res is False or (isinstance(res, dict) and not res.get("ok", True)):
            return False, (res.get("why") if isinstance(res, dict) else "") or "make_valid 거부"
        cur = local.get(con, r["page_id"])
        left = [t for t in (json.loads(cur["props"] or "{}").get("검토 사유") or "").split(" / ")
                if t and not t.startswith(("원문 대조 필요", "주간 검토"))]  # 주간 검토가 풀려던 사유만 걷는다(다른 사유는 남긴다)
        up = {"주간 검토 판정": "유효: " + reason}
        if left:
            up["검토 사유"] = " / ".join(left)
        else:
            up.update(_clear_review())
        local.update(con, r["page_id"], up, "주간 검토 판정(유효)")
        return True, ""
    if st is not None:
        st["임시 경로(make_valid 없음)"] = st.get("임시 경로(make_valid 없음)", 0) + 1
    up = dict(_clear_review(), **{"상태": "유효", "결정자": [decider], "주간 검토 판정": "유효: " + reason})
    local.update(con, r["page_id"], up, "주간 검토 판정(유효)")
    return True, ""


def judge_axes(con, c, cost_box, model=None, limit=None, batch=8):
    """축 '미정' 행(결정·할 일·지식)을 원문 구간·작업 폴더로 판정해 축을 정한다(판정 안 되면 미정 그대로, 표시를 붙여 같은 행을 반복하지 않음)."""
    from . import local
    model = model or c.get("review_model", "haiku")
    limit = limit if limit is not None else c.get("review_axis_limit", 40)
    axes = list(c["axes"])
    rows = [dict(r) for r in con.execute(
        """SELECT * FROM records WHERE axis='미정'
           AND COALESCE(json_extract(props, '$._aj_at'), '') < COALESCE(updated_at, '') ORDER BY created_at LIMIT ?""", (limit,))]
    st = {"want": len(rows), "정함": 0, "미정 유지": 0, "fail": 0, "바뀐 행 건너뜀": 0}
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
            out, meta = run_extract(AXIS_PROMPT.format(axes=hints, items="\n\n".join(items)), AXIS_SCHEMA, model, c["claude_timeout_sec"], c=c)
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
                if _stale(con, r):
                    st["바뀐 행 건너뜀"] += 1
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


def run(con, c, lock=True):
    """주간 검토 모델 판정 전체. 사용량 예산을 넘으면 건너뛴다(다음 주 또는 수동).
    작업자와 같은 잠금을 잡고 돈다 — 작업자가 도는 중이면 건너뛰고, 검토 중에는 작업자 회차가 쉰다.
    그래도 모델을 기다리는 사이 바뀐 행은 쓰기 직전 tx 에서 다시 읽어 건너뛴다(잠금 밖에서 rec·confirm 이 고칠 수 있으므로)."""
    from .usage import gate
    from .claude import auth_method
    res = {}
    fd = None
    if lock:
        from .worker import Locked, acquire
        try:
            fd = acquire(c)
        except Locked:
            res["skip"] = "작업자가 돌고 있음 — 이번 검토는 건너뜀(다음 실행에서)"
            return res
    try:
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
    finally:
        if fd is not None:
            os.close(fd)
