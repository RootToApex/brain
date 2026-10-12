"""주간 검토의 모델 판정 — launchd 주간 작업(com.dev.brain-record-review → `brain.record review`) 안에서 돈다.

1. 지식 초안 판정: 로컬 지식 중 TIL·트러블슈팅 '초안'을 원문 구간(근거의 메시지 UUID 앞뒤)과 대조해
   '검증됨' 또는 반려(사유)로. 검증됨이 되면 노션 발행 대기열로(send.publish_verified — 다음 작업자 회차에 보냄).
2. 놓친 결정 찾기: 지난 7일 오너 메시지 중 로컬 원본에 이어진 행이 없는 것을 모아, 그 안에 오너가 정한 것·시킨 것이
   있는데 기록이 없으면 '미확정 + 확인 필요(주간 검토)' 행으로 만든다(자동 확정 안 함).
모델 호출은 묶음으로(판정 5건·메시지 15개씩), 사용량 예산(usage.gate) 안에서만. 기본 모델 haiku(review_model).
"""
import json
import re

from . import now_iso, today
from .claude import ClaudeError, run_extract
from .db import changelog, tx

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
    rows = [dict(r) for r in con.execute(
        "SELECT * FROM records WHERE db='note' AND status='초안' AND kind IN ('TIL','트러블슈팅') ORDER BY created_at LIMIT ?",
        (limit,))]
    todo = []
    for r in rows:
        p = json.loads(r["props"] or "{}")
        if (p.get("주간 검토 판정") or "").startswith("반려") and p.get("_judged_at", "") >= (r["updated_at"] or ""):
            continue
        todo.append((r, p))
    st = {"want": len(todo), "검증됨": 0, "반려": 0, "fail": 0}
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        items = []
        for r, p in part:
            txt = p.get("근거", "") + " " + (r["body"] or "")
            uu = re.findall(r"메시지 ([0-9A-Za-z-]{2,})", txt) + UUID_RX.findall(txt)
            src = source_window(con, uu[0]) if uu else ""
            fields = "\n".join("%s: %s" % (k, p.get(k)) for k in ("제목", "종류", "증상", "원인", "해결법", "결과") if p.get(k))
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
    """지난 N일 오너 메시지 중 후보(→로컬 행)와 이어지지 않은 것."""
    since = since or con.execute("SELECT datetime('now', ?)", ("-%d day" % days,)).fetchone()[0].replace(" ", "T")
    rows = [dict(r) for r in con.execute(
        """SELECT m.* FROM messages m WHERE m.role='user' AND m.ts>=? AND length(m.text)>=2
           AND NOT EXISTS (SELECT 1 FROM candidates c JOIN records r ON r.record_key=c.req_key WHERE c.src_uuid=m.uuid)
           ORDER BY m.ts""", (since,))]
    return rows


def find_missed(con, c, cost_box, model=None, days=7, batch=15, limit=120, since=None, msgs=None):
    """→ 통계. 놓친 것은 '미확정 + 확인 필요(주간 검토)' 행으로(포착 경로 = 주간 검토)."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .rows import enqueue, evidence, review
    model = model or c.get("review_model", "haiku")
    msgs = msgs if msgs is not None else unlinked_owner_messages(con, days, since)[:limit]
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
        rtxt = "\n".join("- %s [%s] %s" % (recs[j]["page_id"], recs[j]["status"], recs[j]["title"]) for j in sorted(rel)) or "(없음)"
        try:
            out, meta = run_extract(MISS_PROMPT.format(records=rtxt, msgs="\n\n".join(lines)), MISS_SCHEMA, model,
                                    c["claude_timeout_sec"])
            cost_box.append(meta["cost"])
        except ClaudeError as e:
            st["fail"] += len(part)
            st["error"] = str(e)[:200]
            continue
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
    res["missed"] = find_missed(con, c, cb)
    from .send import publish_verified
    res["publish_queue"] = publish_verified(con, c)
    res["cost"] = round(sum(cb), 4)
    return res
