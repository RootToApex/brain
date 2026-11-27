"""노션 발행 전용 대기열 — 노션에는 오너가 직접 읽는 지식(TIL·트러블슈팅·정책, 검증됨)을 보낸다. 블로그 글·보고서 사본은 policy.py 가 따로 올린다.

결정·할 일·미결 논의·설정 변경·지식 초안은 로컬 원본 표(local.py)에 있고 노션으로 보내지 않는다.
상태: 대기 → 보냄 → 완료 / 결과 미확인 → (기록 키로 확인한 건만) 완료 / 실패 → 대기 또는 차단 / 대상 거부 / 검사 거부.
"""
from collections import deque
import json
import time

from . import log, now_iso, parse_ts
from .check import allowed, load_allowlist
from .db import changelog, tx
from .notion import INPUT_REJECTED, NotionError, confirmed_page_id, create_pages, rows_by_keys, unescape

AI_PROPS = {"상태", "검증", "GitHub 상태 사본", "date:GitHub 조회 시각:start", "기록 키", "출처", "원문 생략",
            "원문 생략 사유", "포착 경로"}
DB_NAME = {"decision": "결정", "todo": "할 일", "knowledge": "지식"}


def allow_ids(con, c):
    extra = [r["id"] for r in con.execute("SELECT id FROM allowed_targets")]
    return load_allowlist(c["allowlist"], extra)


def add_allowed(con, c, page_id, note):
    page_id = confirmed_page_id(page_id) or page_id
    con.execute("INSERT OR IGNORE INTO allowed_targets(id,note,created_at) VALUES(?,?,?)", (page_id, note, now_iso()))
    if c.get("allowlist_append") and not allowed(page_id, load_allowlist(c["allowlist"])):
        try:
            with open(c["allowlist"], "a", encoding="utf-8") as f:
                f.write("%s # 작업자 행 %s\n" % (page_id, " ".join(note.split())[:60]))
        except OSError as e:
            log(c, "허용 목록 추가 실패 %s" % e)


def copy_upsert(con, db, page_id, props, ai_written=None, display_id=None, replace=False, edited=None, owner_edited=None):
    """사본 한 행. replace=True(노션에서 읽은 행 전체)면 옛 속성과 합치지 않는다 — 노션에서 비운 값도 사본에서 비게."""
    if display_id is not None:
        display_id = "".join(ch for ch in str(display_id) if ch.isdigit()) or None
    title = unescape(props.get("제목") or "")
    old = con.execute("SELECT ai_last, props FROM notion_copy WHERE page_id=?", (page_id,)).fetchone()
    ai_last = json.loads(old["ai_last"]) if old and old["ai_last"] else {}
    if ai_written:
        ai_last.update(ai_written)
    merged = {} if replace else (json.loads(old["props"]) if old and old["props"] else {})
    merged.update(props)
    con.execute("""INSERT INTO notion_copy(page_id,db,title,axis,status,kind,always_read,review,review_owner,review_date,
      record_key,props,ai_last,copied_at,display_id,last_edited,owner_edited) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(page_id) DO UPDATE SET db=excluded.db,title=excluded.title,axis=excluded.axis,status=excluded.status,
      kind=excluded.kind,always_read=excluded.always_read,review=excluded.review,review_owner=excluded.review_owner,
      review_date=excluded.review_date,record_key=excluded.record_key,props=excluded.props,ai_last=excluded.ai_last,
      copied_at=excluded.copied_at,display_id=COALESCE(excluded.display_id,notion_copy.display_id),
      last_edited=COALESCE(excluded.last_edited,notion_copy.last_edited),
      owner_edited=COALESCE(excluded.owner_edited,notion_copy.owner_edited)""",
                (page_id, db, title, merged.get("축"), merged.get("상태") or merged.get("검증"), merged.get("종류"),
                 1 if merged.get("항상 읽기") == "__YES__" else 0, merged.get("검토"), merged.get("검토 담당"),
                 merged.get("date:검토 올린 날:start"), merged.get("기록 키"), json.dumps(merged, ensure_ascii=False),
                 json.dumps(ai_last, ensure_ascii=False), now_iso(), display_id, edited or merged.get("마지막 편집"),
                 owner_edited))


def _ai_part(props):
    return {k: v for k, v in props.items() if k in AI_PROPS}


def mark_stale_sent(con, c):
    lim = c["sent_stale_sec"]
    n = 0
    for r in con.execute("SELECT id, sent_at FROM queue WHERE status='보냄'").fetchall():
        t = parse_ts(r["sent_at"])
        if not t or time.time() - t.timestamp() > lim:
            con.execute("UPDATE queue SET status='결과 미확인', updated_at=? WHERE id=?", (now_iso(), r["id"]))
            n += 1
    return n


def resolve_uncertain(con, c, cost_box, wait=None):
    """기록 키를 간격을 두고 두 번까지 조회한다. 페이지를 확인한 건만 완료한다."""
    items = [dict(r) for r in con.execute("SELECT * FROM queue WHERE status='결과 미확인' AND op='create'")]
    by_db = {}
    for it in items:
        by_db.setdefault(it["db"], []).append(it)
    res = {"완료": 0, "결과 미확인": len(items)}
    for db, its in by_db.items():
        found = {it["req_key"]: {} for it in its}
        for attempt in range(2):
            if attempt:
                time.sleep(c["uncertain_wait_sec"] if wait is None else wait)
            keys = [key for key, pages in found.items() if len(pages) != 1 or None in pages]
            rows = rows_by_keys(c, db, keys, cost_box)
            for r in rows:
                key = r.get("기록 키")
                if key in keys:
                    found[key][confirmed_page_id(r.get("url"))] = r
            if all(len(pages) == 1 and None not in pages for pages in found.values()):
                break
        with tx(con):
            for it in its:
                pages = found[it["req_key"]]
                if len(pages) != 1 or None in pages:
                    continue
                pid, r = next(iter(pages.items()))
                updated = con.execute("""UPDATE queue SET status='완료', notion_id=?, last_error=NULL, updated_at=?
                  WHERE id=? AND status='결과 미확인'""", (pid, now_iso(), it["id"]))
                if not updated.rowcount:
                    continue
                if it["req_key"].startswith("pub:"):
                    con.execute("UPDATE records SET notion_page_id=? WHERE page_id=?", (pid, it["req_key"][4:]))
                pl = json.loads(it["payload"])
                copy_upsert(con, db, pid, pl["props"], _ai_part(pl["props"]), r.get("표시 ID"))
                add_allowed(con, c, pid, pl["props"].get("제목", ""))
                changelog(con, "AI 쓰기(결과 미확인 → 확인)", pid, {"key": it["req_key"]})
                res["완료"] += 1
                res["결과 미확인"] -= 1
    return res


def _resolve_refs(con, props):
    """'@q:<요청 키>' 관계 자리를 실제 노션 ID 로. 못 풀면 None(다음에)."""
    out = dict(props)
    for k, v in props.items():
        if isinstance(v, list) and any(isinstance(x, str) and x.startswith("@q:") for x in v):
            ids = []
            for x in v:
                if isinstance(x, str) and x.startswith("@q:"):
                    r = con.execute("SELECT notion_id FROM queue WHERE req_key=? AND status='완료'", (x[3:],)).fetchone()
                    if not r:
                        return None
                    ids.append(r["notion_id"])
                else:
                    ids.append(x)
            out[k] = ids
    return out


def _block_create(con, c, queue_id, error):
    detail = "재시도 소진: %s" % (error or "전송 실패")
    con.execute("UPDATE queue SET status='차단', last_error=?, updated_at=? WHERE id=?", (detail, now_iso(), queue_id))
    changelog(con, "노션 전송 차단", "queue:%d" % queue_id, {"사유": detail})
    log(c, "노션 전송 차단 · 대기열 %d · %s" % (queue_id, detail))


def _hold_legacy_uncertain(con, row):
    # 이전 코드는 중계 오류 종류를 두 번 붙였다. 이 기록만으로는 쓰기 실행 여부를 확인할 수 없다.
    error = row["last_error"] or ""
    kind, _, detail = error.partition(": ")
    if not detail.startswith(kind + ": ") or kind not in (
        "노션 호출 실패", "페이로드 불일치", "결과 파일 못 읽음", "결과 파싱 실패", "노션 오류", "호출 안 됨", "허용 밖 도구 시도",
    ):
        return False
    con.execute("""UPDATE queue SET status='결과 미확인', updated_at=?
      WHERE id=? AND op='create' AND status IN ('실패','대기') AND last_error=?""", (now_iso(), row["id"], error))
    return True


def retry_failed(con, c):
    """실패는 간격을 두고 다시 대기로 돌리고, 예전 데이터에 남은 재시도 소진 건은 차단한다."""
    n = 0
    with tx(con):
        for r in con.execute("SELECT id, op, updated_at, attempts, last_error FROM queue WHERE status='실패'").fetchall():
            if r["op"] == "create" and _hold_legacy_uncertain(con, r):
                continue
            if r["attempts"] >= c["max_attempts"]:
                _block_create(con, c, r["id"], r["last_error"])
                continue
            t = parse_ts(r["updated_at"])
            if not t or time.time() - t.timestamp() > c["retry_sec"]:
                con.execute("UPDATE queue SET status='대기' WHERE id=?", (r["id"],))
                n += 1
    return n


def send_creates(con, c, cost_box, stop_at=None):
    ids = allow_ids(con, c)
    waiting = con.execute("SELECT * FROM queue WHERE status='대기' AND op='create' ORDER BY id").fetchall()
    items = [dict(r) for r in waiting if not _hold_legacy_uncertain(con, r)]
    sent = failed = 0
    if items:  # 사용량 예산 관문 — 막히면 '보냄'으로 바꾸기 전에 멈춘다(대기 그대로, 다음 회차)
        from .claude import logged_probe
        from .usage import gate
        okb, why = gate(c, probe_fn=logged_probe(c))
        if not okb:
            log(c, "노션 전송 쉼: %s" % why)
            return 0, 0
    by_db = {}
    for it in items:
        by_db.setdefault(it["db"], []).append(it)
    for db, its in by_db.items():
        ds = c["notion"]["%s_ds" % db]
        if not allowed(ds, ids):
            with tx(con):
                for it in its:
                    con.execute("UPDATE queue SET status='대상 거부', last_error=? WHERE id=?", ("허용 목록 밖: " + ds, it["id"]))
            continue
        size = c["notion_batch"]
        batches = deque(its[i:i + size] for i in range(0, len(its), size))
        while batches:
            if stop_at and time.time() > stop_at:
                return sent, failed
            batch, pages = [], []
            with tx(con):
                for it in batches.popleft():
                    pl = json.loads(it["payload"])
                    props = _resolve_refs(con, pl["props"])
                    if props is None:
                        continue
                    updated = con.execute("""UPDATE queue SET status='보냄', attempts=attempts+1, sent_at=?, updated_at=?
                      WHERE id=? AND status='대기' AND attempts=?""", (now_iso(), now_iso(), it["id"], it["attempts"]))
                    if updated.rowcount:
                        it["_props"] = props
                        batch.append(it)
                        pages.append({"properties": props, "content": pl["content"] or ""})
            if not batch:
                continue
            try:
                out = create_pages(c, ds, pages, cost_box)
            except NotionError as e:
                if e.kind == INPUT_REJECTED and not e.uncertain and len(batch) > 1:
                    # 도구 입력 검사에서 전체가 거부된 경우만 개별 시도로 바꾼다.
                    with tx(con):
                        for it in batch:
                            con.execute("""UPDATE queue SET status='대기', attempts=attempts-1, sent_at=NULL, updated_at=?
                              WHERE id=?""", (now_iso(), it["id"]))
                    batches.extendleft([it] for it in reversed(batch))
                    continue
                detail = str(e)[:300]
                with tx(con):
                    for it in batch:
                        if not e.uncertain and it["attempts"] + 1 >= c["max_attempts"]:
                            _block_create(con, c, it["id"], detail)
                            continue
                        st = "결과 미확인" if e.uncertain else "실패"
                        con.execute("UPDATE queue SET status=?, last_error=?, updated_at=? WHERE id=?",
                                    (st, detail, now_iso(), it["id"]))
                failed += len(batch)
                log(c, "노션 생성 %s %s" % ("결과 미확인" if e.uncertain else "실패", e))
                continue
            got = {o["key"]: o for o in out if o.get("key")}
            with tx(con):
                for it in batch:
                    o = got.get(it["req_key"])
                    if not o:
                        con.execute("UPDATE queue SET status='결과 미확인', last_error=?, updated_at=? WHERE id=?",
                                    ("생성 응답에서 기록 키와 페이지 ID 를 확인할 수 없음", now_iso(), it["id"]))
                        continue
                    con.execute("UPDATE queue SET status='완료', notion_id=?, last_error=NULL, updated_at=? WHERE id=?",
                                (o["id"], now_iso(), it["id"]))
                    copy_upsert(con, db, o["id"], it["_props"], _ai_part(it["_props"]))
                    body = json.loads(it["payload"]).get("content") or ""
                    con.execute("""INSERT OR REPLACE INTO bodies(page_id,db,content,source,edited,fetched_at)
                      VALUES(?,?,?,?,?,?)""", (o["id"], db, body, "작업자 보냄", now_iso(), now_iso()))
                    add_allowed(con, c, o["id"], it["_props"].get("제목", ""))
                    if it["req_key"].startswith("pub:"):  # 로컬 지식 → 노션 발행 완료 표시
                        con.execute("UPDATE records SET notion_page_id=? WHERE page_id=?", (o["id"], it["req_key"][4:]))
                    changelog(con, "AI 쓰기", o["id"], {"key": it["req_key"], "db": db})
                    sent += 1
    return sent, failed


PUBLISH_KINDS = ("TIL", "트러블슈팅", "정책")
KNOWLEDGE_PROPS = {"제목", "종류", "축", "근거", "근거 상세", "증상", "원인", "해결법", "결과", "검증", "검토", "검토 사유",
                   "검토 담당", "검토 다음 행동", "date:검토 올린 날:start", "date:검토 올린 날:is_datetime", "기록 키",
                   "원문 생략", "원문 생략 사유", "출처", "재처리 조건"}


BODY_SECTIONS = ("내용", "증상", "원인", "해결법", "결과")


def publish_body(props, body):
    """노션 발행 본문: 지식의 내용·증상·원인·해결법·결과를 절로 먼저, 그 뒤에 인용·원문 위치(로컬 본문). 빈 칸은 뺀다."""
    out = []
    for k in BODY_SECTIONS:
        v = (props.get(k) or "").strip() if isinstance(props.get(k), str) else ""
        if v:
            out += ["## %s" % k, v, ""]
    if (body or "").strip():
        out += ["## 근거", body.strip()]
    return "\n".join(out).strip()


def publish_verified(con, c, allowed_ids=None):
    """로컬 지식 중 검증됨 + 발행 종류(TIL·트러블슈팅·정책) + 아직 노션에 없는 행 → 노션 발행 대기열(쓰기 직전 검사 포함)."""
    from .check import check_payload
    allowed_ids = allowed_ids if allowed_ids is not None else allow_ids(con, c)
    n = {"대기": 0, "검사 거부": 0, "대상 거부": 0}
    ds = c["notion"]["knowledge_ds"]
    rows = [dict(r) for r in con.execute(
        "SELECT * FROM records WHERE db='note' AND status='검증됨' AND notion_page_id IS NULL AND kind IN (%s)"
        % ",".join("?" * len(PUBLISH_KINDS)), PUBLISH_KINDS)]
    for r in rows:
        key = "pub:" + r["display_id"]
        if con.execute("SELECT 1 FROM queue WHERE req_key=?", (key,)).fetchone():
            continue
        full = json.loads(r["props"] or "{}")
        props = {k: v for k, v in full.items() if k in KNOWLEDGE_PROPS}
        props["기록 키"] = key
        ok, props, content, flags, miss = check_payload("knowledge", props, publish_body(full, r["body"] or ""),
                                                        "로컬 %s" % r["display_id"])
        st, err = "대기", None
        if not ok:
            st, err = "검사 거부", "필수 칸 없음: " + ", ".join(miss)
        elif not allowed(ds, allowed_ids):
            st, err = "대상 거부", "허용 목록 밖: " + ds
        with tx(con):
            con.execute("""INSERT OR IGNORE INTO queue(req_key,op,db,target,payload,status,last_error,flags,created_at,updated_at)
              VALUES(?,?,?,?,?,?,?,?,?,?)""", (key, "create", "knowledge", ds,
                                               json.dumps({"props": props, "content": content}, ensure_ascii=False), st, err,
                                               json.dumps(flags, ensure_ascii=False), now_iso(), now_iso()))
        n[st] += 1
    return n
