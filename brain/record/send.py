"""노션 발행 전용 대기열 — 노션에는 오너가 직접 읽는 지식(TIL·트러블슈팅·정책, 검증됨)을 보낸다. 블로그 글·보고서 사본은 policy.py 가 따로 올린다.

결정·할 일·미결 논의·설정 변경·지식 초안은 로컬 원본 표(local.py)에 있고 노션으로 보내지 않는다.
상태: 대기 → 보냄 → 완료 / 결과 미확인 → (기록 키로 확인한 건만) 완료 / 실패 → 대기 또는 차단 / 대상 거부 / 검사 거부.
"""
from collections import deque
from contextlib import nullcontext
import json
import re
import time

from . import DEFAULTS, log, now_iso, parse_ts
from .check import allowed, check_payload, load_allowlist
from .db import changelog, tx
from .history import source_texts
from .notion import (INPUT_REJECTED, REQUEST_REJECTED, TARGET_MISSING, WRITE_DENIED, NotionError, confirmed_page_id,
                     create_pages, legacy_rejection, page_id_of, rows_by_keys, unescape)

AI_PROPS = {"상태", "검증", "GitHub 상태 사본", "date:GitHub 조회 시각:start", "기록 키", "출처", "원문 생략",
            "원문 생략 사유", "포착 경로"}
UNCERTAIN_ROUNDS = "notion_uncertain_rounds:"
CONFIRMED_REJECTION = "확정 거부"
NOT_PUBLISH = "지식 발행 요청이 아님 — 원본은 로컬에만 둔다"
NOT_CURRENT = "로컬 행이 발행 대상이 아님"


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
    with (nullcontext() if con.in_transaction else tx(con)):
        for r in con.execute("SELECT id, sent_at FROM queue WHERE status='보냄'").fetchall():
            t = parse_ts(r["sent_at"])
            if not t or time.time() - t.timestamp() > lim:
                con.execute("UPDATE queue SET status='결과 미확인', updated_at=? WHERE id=?", (now_iso(), r["id"]))
                con.execute("DELETE FROM meta WHERE k=?", (UNCERTAIN_ROUNDS + str(r["id"]),))
                n += 1
    return n


def resolve_uncertain(con, c, cost_box, wait=None):
    """기록 키를 회차당 두 번까지 조회한다. 오류 없이 끝났으나 확인 못 한 회차만 센다."""
    limit = c.get("uncertain_max_rounds", DEFAULTS["uncertain_max_rounds"])
    items = con.execute("""SELECT q.*, COALESCE(CAST(m.v AS INTEGER), 0) AS rounds
      FROM queue q LEFT JOIN meta m ON m.k=? || q.id WHERE q.status='결과 미확인' AND q.op='create'""",
                        (UNCERTAIN_ROUNDS,)).fetchall()
    by_db = {}
    res = {"완료": 0, "결과 미확인": len(items), "차단": 0}
    for it in items:
        rejection = legacy_rejection(it["last_error"])
        if rejection:
            with tx(con):
                current = con.execute("""SELECT 1 FROM queue WHERE id=? AND status='결과 미확인'
                  AND last_error=? AND notion_id IS NULL""", (it["id"], it["last_error"])).fetchone()
                if not current:
                    continue
                _block_create(con, c, it["id"], rejection, CONFIRMED_REJECTION)
                con.execute("DELETE FROM meta WHERE k=?", (UNCERTAIN_ROUNDS + str(it["id"]),))
            res["차단"] += 1
            res["결과 미확인"] -= 1
        elif it["rounds"] < limit:
            moved = _moved_target(c, it)
            if not moved:
                by_db.setdefault(it["db"], []).append(it)
            elif moved not in (it["last_error"] or ""):  # 다른 자료 모음에서 '없음'을 세지 않는다
                con.execute("UPDATE queue SET last_error=?, updated_at=? WHERE id=? AND status='결과 미확인'",
                            ("%s · %s" % (moved, it["last_error"] or ""), now_iso(), it["id"]))
    for db, its in by_db.items():
        found = {it["req_key"]: {} for it in its}
        lookup_error = None
        prior_calls = len(cost_box or ())
        for attempt in range(2):
            if attempt:
                time.sleep(c["uncertain_wait_sec"] if wait is None else wait)
            keys = [key for key, pages in found.items() if len(pages) != 1 or None in pages]
            try:
                rows = rows_by_keys(c, db, keys, cost_box)
            except NotionError as e:
                if attempt == 0 and len(cost_box or ()) == prior_calls and getattr(e.__cause__, "kind", None) == "사용량 예산":
                    raise
                lookup_error = e
                break
            for r in rows:
                key = r.get("기록 키")
                if key in keys:
                    found[key][confirmed_page_id(r.get("url"))] = r
            if all(len(pages) == 1 and None not in pages for pages in found.values()):
                break
        with tx(con):
            for it in its:
                pages = found[it["req_key"]]
                counter_key = UNCERTAIN_ROUNDS + str(it["id"])
                if len(pages) != 1 or None in pages:
                    if lookup_error is None:
                        con.execute("""INSERT INTO meta(k,v) SELECT ?,1 FROM queue WHERE id=? AND status='결과 미확인'
                          ON CONFLICT(k) DO UPDATE SET v=CAST(v AS INTEGER)+1""", (counter_key, it["id"]))
                    continue
                pid, r = next(iter(pages.items()))
                updated = con.execute("""UPDATE queue SET status='완료', notion_id=?, last_error=NULL, updated_at=?
                  WHERE id=? AND status='결과 미확인'""", (pid, now_iso(), it["id"]))
                if not updated.rowcount:
                    continue
                con.execute("DELETE FROM meta WHERE k=?", (counter_key,))
                if it["req_key"].startswith("pub:"):
                    con.execute("UPDATE records SET notion_page_id=? WHERE page_id=?", (pid, it["req_key"][4:]))
                pl = json.loads(it["payload"])
                copy_upsert(con, db, pid, pl["props"], _ai_part(pl["props"]), r.get("표시 ID"))
                add_allowed(con, c, pid, pl["props"].get("제목", ""))
                changelog(con, "AI 쓰기(결과 미확인 → 확인)", pid, {"key": it["req_key"]})
                res["완료"] += 1
                res["결과 미확인"] -= 1
        if lookup_error:
            raise lookup_error
    return res


def _block_create(con, c, queue_id, error, why="재시도 소진"):
    detail = "%s: %s" % (why, error or "전송 실패")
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
    with (nullcontext() if con.in_transaction else tx(con)):
        updated = con.execute("""UPDATE queue SET status='결과 미확인', updated_at=?
          WHERE id=? AND op='create' AND status IN ('실패','대기') AND last_error=?""", (now_iso(), row["id"], error))
        if updated.rowcount:
            con.execute("DELETE FROM meta WHERE k=?", (UNCERTAIN_ROUNDS + str(row["id"]),))
    return True


def _mark_create_uncertain(con, queue_id, detail):
    updated = con.execute("""UPDATE queue SET status='결과 미확인', last_error=?, updated_at=?
      WHERE id=? AND status='보냄'""", (detail, now_iso(), queue_id))
    if updated.rowcount:
        con.execute("DELETE FROM meta WHERE k=?", (UNCERTAIN_ROUNDS + str(queue_id),))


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


def _moved_target(c, it):
    """등록할 때의 자료 모음이 지금 설정과 다르면 그 사유, 같으면 None. 대상을 적지 않은 옛 건은 설정을 따른다."""
    ds = c["notion"]["%s_ds" % it["db"]]
    if it["target"] and page_id_of(it["target"]) != page_id_of(ds):
        return "발행 대상이 바뀜: %s → %s" % (it["target"], ds)
    return None


def _current_request(con, c, it):
    """대기 건의 발행 내용을 지금 로컬 원본으로 만든다. → (payload, flags). 보낼 수 없으면 상태와 이유를 남기고 None.
    호출부 트랜잭션 안에서."""
    payload, flags, refused = None, None, ("노션 제외", NOT_PUBLISH)
    if it["req_key"].startswith("pub:"):
        payload, flags, refused = _publish_request(con, c, it["req_key"])
        moved = _moved_target(c, it)
        if not refused and moved:
            refused = ("차단", moved)
    if refused:
        con.execute("UPDATE queue SET status=?, last_error=?, updated_at=? WHERE id=? AND status='대기' AND attempts=?",
                    refused + (now_iso(), it["id"], it["attempts"]))
        changelog(con, "노션 전송 보류", "queue:%d" % it["id"], {"사유": refused[1]})
        return None
    return payload, flags


def send_creates(con, c, cost_box, stop_at=None):
    ids = allow_ids(con, c)
    waiting = con.execute("SELECT * FROM queue WHERE status='대기' AND op='create' ORDER BY id").fetchall()
    items = []
    for r in waiting:
        if _hold_legacy_uncertain(con, r):
            continue
        with tx(con):
            if _current_request(con, c, r):
                items.append(dict(r))
    sent = failed = 0
    if items:  # 사용량 예산 관문 — 막히면 '보냄'으로 바꾸기 전에 멈춘다(대기 그대로, 다음 회차)
        from .claude import logged_probe
        from .usage import gate
        okb, why = gate(c, probe_fn=logged_probe(c))
        if not okb:
            log(c, "노션 전송 쉼: %s" % why)
            return 0, 0
    ds = c["notion"]["knowledge_ds"]
    if not allowed(ds, ids):
        with tx(con):
            for it in items:
                con.execute("UPDATE queue SET status='대상 거부', last_error=? WHERE id=?", ("허용 목록 밖: " + ds, it["id"]))
        return 0, 0
    size = c["notion_batch"]
    batches = deque(items[i:i + size] for i in range(0, len(items), size))
    while batches:
        if stop_at and time.time() > stop_at:
            return sent, failed
        batch, pages = [], []
        with tx(con):
            for it in batches.popleft():
                request = _current_request(con, c, it)  # 관문·앞 묶음을 기다리는 사이 원본이 바뀌었을 수 있다
                if not request:
                    continue
                updated = con.execute("""UPDATE queue SET status='보냄', attempts=attempts+1, payload=?, flags=?, sent_at=?,
                  updated_at=? WHERE id=? AND status='대기' AND attempts=?""",
                                      request + (now_iso(), now_iso(), it["id"], it["attempts"]))
                if updated.rowcount:
                    it["_payload"] = pl = json.loads(request[0])
                    batch.append(it)
                    pages.append({"properties": pl["props"], "content": pl["content"] or ""})
        if not batch:
            continue
        try:
            out = create_pages(c, ds, pages, cost_box)
        except NotionError as e:
            if e.kind in (INPUT_REJECTED, WRITE_DENIED) and not e.uncertain and len(batch) > 1:
                # 전체가 입력 검증에서 거부됐거나 실행 전에 막힌 경우만 개별 시도로 바꾼다.
                with tx(con):
                    for it in batch:
                        con.execute("""UPDATE queue SET status='대기', attempts=attempts-1, sent_at=NULL, updated_at=?
                          WHERE id=?""", (now_iso(), it["id"]))
                batches.extendleft([it] for it in reversed(batch))
                continue
            permanent = not e.uncertain and e.kind in (INPUT_REJECTED, REQUEST_REJECTED, TARGET_MISSING)
            detail = str(e) if permanent else str(e)[:300]
            if e.uncertain:
                # 새 미확인 기록의 잘린 응답을 예전 확정 거부로 다시 해석하지 않는다.
                detail = "기록 키 확인 필요: " + detail
            st = "결과 미확인" if e.uncertain else "실패"
            with tx(con):
                for it in batch:
                    if permanent:
                        _block_create(con, c, it["id"], detail, CONFIRMED_REJECTION)
                        continue
                    if not e.uncertain and it["attempts"] + 1 >= c["max_attempts"]:
                        _block_create(con, c, it["id"], detail)
                        continue
                    if e.uncertain:
                        _mark_create_uncertain(con, it["id"], detail)
                    else:
                        con.execute("UPDATE queue SET status='실패', last_error=?, updated_at=? WHERE id=?",
                                    (detail, now_iso(), it["id"]))
            failed += len(batch)
            if not permanent:
                log(c, "노션 생성 %s %s" % (st, e))
            continue
        got = {o["key"]: o for o in out if o.get("key")}
        with tx(con):
            for it in batch:
                o = got.get(it["req_key"])
                if not o:
                    _mark_create_uncertain(con, it["id"], "생성 응답에서 기록 키와 페이지 ID 를 확인할 수 없음")
                    continue
                con.execute("UPDATE queue SET status='완료', notion_id=?, last_error=NULL, updated_at=? WHERE id=?",
                            (o["id"], now_iso(), it["id"]))
                copy_upsert(con, "knowledge", o["id"], it["_payload"]["props"], _ai_part(it["_payload"]["props"]))
                body = it["_payload"].get("content") or ""
                con.execute("""INSERT OR REPLACE INTO bodies(page_id,db,content,source,edited,fetched_at)
                  VALUES(?,?,?,?,?,?)""", (o["id"], "knowledge", body, "작업자 보냄", now_iso(), now_iso()))
                add_allowed(con, c, o["id"], it["_payload"]["props"].get("제목", ""))
                con.execute("UPDATE records SET notion_page_id=? WHERE page_id=?", (o["id"], it["req_key"][4:]))  # 발행 완료 표시
                changelog(con, "AI 쓰기", o["id"], {"key": it["req_key"], "db": "knowledge"})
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


def _publish_payload(con, row, key):
    full = json.loads(row["props"] or "{}")
    props = {k: v for k, v in full.items() if k in KNOWLEDGE_PROPS}
    props["기록 키"] = key
    body = row["body"] or ""
    sources = source_texts(con, dict(row))
    unknown = sources is None and re.search(r"^>", body, re.M)
    if unknown:  # 원문에 비밀이 있는지 볼 수 없는 인용은 내보내지 않는다
        body = "원문 메시지를 확인하지 못해 인용을 뺐다. 로컬 %s 에 있다." % row["display_id"]
    _, props, content, flags, miss = check_payload("knowledge", props, publish_body(full, body),
                                                   "로컬 %s" % row["display_id"], source_text="\n".join(sources or ()))
    if unknown or flags["secret"]:  # 근거 칸에도 같은 원문의 인용이 들어 있다
        props = {k: re.sub("“[^”]*”", "“원문 생략”", v) if k.startswith("근거") else v for k, v in props.items()}
    return json.dumps({"props": props, "content": content}, ensure_ascii=False), flags, miss


def _publish_request(con, c, key):
    """발행 요청 키의 지금 로컬 원본 → (payload, flags, 거부). 거부 = None 또는 (대기열 상태, 이유).
    원본이 발행 대상이 아니면 payload 도 없다."""
    record = con.execute("SELECT * FROM records WHERE page_id=?", (key[4:],)).fetchone()
    if not record or record["notion_page_id"] or record["status"] != "검증됨" or record["kind"] not in PUBLISH_KINDS:
        return None, None, ("노션 제외", NOT_CURRENT)
    payload, flags, miss = _publish_payload(con, record, key)
    refused = None
    if record["axis"] in c.get("notion_skip_axes", DEFAULTS["notion_skip_axes"]):
        refused = ("노션 제외", "노션 제외 축: " + record["axis"])
    elif miss:
        refused = ("검사 거부", "필수 칸 없음: " + ", ".join(miss))
    return payload, json.dumps(flags, ensure_ascii=False), refused


def retry_blocked_create(con, c, queue_id, reason):
    """차단·제외·검사 거부된 건을 원인 해소 뒤 대기로 돌린다. 로컬 행의 지금 내용과 설정의 지금 대상을 다시 담는다."""
    with tx(con):
        row = con.execute("""SELECT * FROM queue WHERE id=? AND op='create' AND status IN ('차단','노션 제외','검사 거부')
          AND notion_id IS NULL""", (queue_id,)).fetchone()
        if not row:
            return "노션 생성 차단 건이 아님"
        if not row["req_key"].startswith("pub:"):
            return NOT_PUBLISH
        payload, flags, refused = _publish_request(con, c, row["req_key"])
        if refused:
            return refused[1]
        con.execute("""UPDATE queue SET status='대기', attempts=0, sent_at=NULL, last_error=NULL,
          target=?, payload=?, flags=?, updated_at=? WHERE id=?""",
                    (c["notion"]["knowledge_ds"], payload, flags, now_iso(), queue_id))
        changelog(con, "노션 전송 재시작", "queue:%d" % queue_id, {"사유": reason, "이전 오류": row["last_error"]})
    return None


def recheck_uncertain_create(con, queue_id, reason):
    """결과 미확인 생성 건의 자동 확인 횟수를 초기화한다."""
    with tx(con):
        row = con.execute("""SELECT 1 FROM queue WHERE id=? AND op='create' AND status='결과 미확인'
          AND notion_id IS NULL""", (queue_id,)).fetchone()
        if not row:
            return "노션 생성 결과 미확인 건이 아님"
        con.execute("DELETE FROM meta WHERE k=?", (UNCERTAIN_ROUNDS + str(queue_id),))
        changelog(con, "노션 자동 확인 재개", "queue:%d" % queue_id, {"사유": reason})
    return None


def publish_verified(con, c, allowed_ids=None):
    """로컬 지식 중 검증됨 + 발행 종류(TIL·트러블슈팅·정책) + 아직 노션에 없는 행 → 노션 발행 대기열(쓰기 직전 검사 포함)."""
    allowed_ids = allowed_ids if allowed_ids is not None else allow_ids(con, c)
    n = {"대기": 0, "검사 거부": 0, "대상 거부": 0, "노션 제외": 0}
    ds = c["notion"]["knowledge_ds"]
    rows = con.execute(
        "SELECT display_id FROM records WHERE db='note' AND status='검증됨' AND notion_page_id IS NULL AND kind IN (%s)"
        % ",".join("?" * len(PUBLISH_KINDS)), PUBLISH_KINDS).fetchall()
    for r in rows:
        key = "pub:" + r["display_id"]
        old = con.execute("SELECT id, status, last_error FROM queue WHERE req_key=?", (key,)).fetchone()
        if old:  # 대기 중에 거뒀다가 다시 발행 대상이 된 행만 되살린다
            if old["status"] == "노션 제외" and old["last_error"] == NOT_CURRENT:
                if retry_blocked_create(con, c, old["id"], "로컬 행이 다시 발행 대상이 됨") is None:
                    n["대기"] += 1
            continue
        payload, flags, refused = _publish_request(con, c, key)
        if not refused and not allowed(ds, allowed_ids):
            refused = ("대상 거부", "허용 목록 밖: " + ds)
        st, err = refused or ("대기", None)
        with tx(con):
            con.execute("""INSERT OR IGNORE INTO queue(req_key,op,db,target,payload,status,last_error,flags,created_at,updated_at)
              VALUES(?,?,?,?,?,?,?,?,?,?)""", (key, "create", "knowledge", ds, payload, st, err, flags, now_iso(), now_iso()))
        n[st] += 1
    return n
