"""로컬 원본 표 — 결정·할 일·미결 논의·설정 변경과 지식 중 조사·방법·운영법·초안은 SQLite 가 원본이다.

노션에는 오너가 직접 읽는 것(TIL·트러블슈팅·정책 등, 검증됨)을 발행한다(send.py). 블로그 글·보고서 사본은 policy.py 가 맡는다. 여기 행은 노션으로 가지 않는다.
표시 ID: DEC-n(결정) · TSK-n(할 일) · KNW-n(지식). 노션에서 가져온 행은 노션 번호 그대로, 새 행은 가장 큰 번호 + 1.
props 는 속성 이름 그대로(노션 시절과 같은 이름 — 훅·검색·검사 코드를 그대로 쓴다). 관계 값은 표시 ID 목록.
"""
import json
import re

from . import now_iso
from .db import changelog

PREFIX = {"decision": "DEC", "todo": "TSK", "note": "KNW"}
DB_LOCAL = {"decision": "decision", "todo": "todo", "knowledge": "note", "note": "note"}
REL_KEYS = ("관련 결정", "대체한 결정", "대체된 결정", "개정 대상", "개정 제안")


def props(row):
    """저장된 행의 속성을 읽는다."""
    raw = row.get("props") if isinstance(row, dict) else row["props"]
    return json.loads(raw or "{}")


def _cols(props):
    return {"title": props.get("제목") or "", "axis": props.get("축"), "status": props.get("상태") or props.get("검증"),
            "kind": props.get("종류"), "always_read": 1 if props.get("항상 읽기") == "__YES__" else 0,
            "review": props.get("검토"), "review_owner": props.get("검토 담당"),
            "review_date": props.get("date:검토 올린 날:start"), "record_key": props.get("기록 키") or None,
            "source": props.get("출처")}


def next_id(con, db):
    pre = PREFIX[db]
    n = 0
    for r in con.execute("SELECT display_id FROM records WHERE db=?", (db,)):
        m = re.match(r"%s-(\d+)$" % pre, r["display_id"] or "")
        if m:
            n = max(n, int(m.group(1)))
    return "%s-%d" % (pre, n + 1)


def create(con, db, props, body="", display_id=None, notion_page_id=None, created_at=None):
    """→ (표시 ID, 새로 만들었나). 같은 기록 키가 있으면 그 행(중복 요청)."""
    db = DB_LOCAL[db]
    props = {k: v for k, v in props.items() if not k.startswith("_")}
    key = props.get("기록 키")
    if key:
        r = con.execute("SELECT page_id FROM records WHERE record_key=?", (key,)).fetchone()
        if r:
            return r["page_id"], False
    did = display_id or next_id(con, db)
    props["표시 ID"] = did
    c = _cols(props)
    t = now_iso()
    con.execute("""INSERT INTO records(page_id,db,display_id,title,axis,status,kind,always_read,review,review_owner,review_date,
      record_key,props,body,notion_page_id,source,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (did, db, did, c["title"], c["axis"], c["status"], c["kind"], c["always_read"], c["review"], c["review_owner"],
                 c["review_date"], c["record_key"], json.dumps(props, ensure_ascii=False), body, notion_page_id, c["source"],
                 created_at or t, t))
    changelog(con, "로컬 행 생성", did, {"db": db, "제목": c["title"][:80]})
    return did, True


def update(con, did, up, why="갱신"):
    r = con.execute("SELECT * FROM records WHERE page_id=?", (did,)).fetchone()
    if not r:
        return False
    updated = props(r)
    old = {k: updated.get(k) for k in up}
    updated.update({k: v for k, v in up.items() if not k.startswith("_") and v is not None})
    for k, v in up.items():
        if v is None:
            updated.pop(k, None)  # None = 칸 지우기
    c = _cols(updated)
    # 가져오기에서 중복 키를 속성에만 남긴 행은 키를 직접 바꿀 때만 열을 갱신한다.
    record_key = c["record_key"] if "기록 키" in up else r["record_key"]
    source = c["source"] if "출처" in up else r["source"]
    if updated.get('검색 문장'):
        from .search_text import fresh
        current = dict(r, title=c['title'], status=c['status'], props=updated)
        if not fresh(current, updated):
            updated['검색 문장 상태'] = '갱신 필요'
    con.execute("""UPDATE records SET title=?,axis=?,status=?,kind=?,always_read=?,review=?,review_owner=?,review_date=?,
      record_key=?,source=?,props=?,updated_at=? WHERE page_id=?""",
                (c["title"], c["axis"], c["status"], c["kind"], c["always_read"], c["review"], c["review_owner"],
                 c["review_date"], record_key, source, json.dumps(updated, ensure_ascii=False), now_iso(), did))
    changelog(con, "로컬 행 " + why, did, {"전": old, "후": up})
    return True


def get(con, did):
    r = con.execute("SELECT * FROM records WHERE page_id=?", (did,)).fetchone()
    return dict(r) if r else None


def rows(con, db):
    return [dict(r) for r in con.execute("SELECT * FROM records WHERE db=?", (DB_LOCAL[db],))]


def newest(con):
    return con.execute("SELECT MAX(updated_at) m FROM records").fetchone()["m"]
