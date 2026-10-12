"""대기열 전송 + 노션 사본(AI용, 한 방향 읽기의 최소분) + 오너 우선.

상태: 대기 → 보냄 → 완료 / 결과 미확인 → (기록 키로 두 번 조회) 완료 또는 대기(재전송) / 실패 / 대상 거부 / 검사 거부.
"""
import json
import time

from . import log, now_iso, parse_ts
from .check import allowed, load_allowlist
from .db import changelog, tx
from .notion import NotionError, create_pages, fetch_page, page_id_of, read_view, rows_by_keys, unescape, update_page

AI_PROPS = {"상태", "검증", "GitHub 상태 사본", "date:GitHub 조회 시각:start", "기록 키", "출처", "원문 생략",
            "원문 생략 사유", "포착 경로"}
DB_NAME = {"decision": "결정", "todo": "할 일", "knowledge": "지식"}


def allow_ids(con, c):
    extra = [r["id"] for r in con.execute("SELECT id FROM allowed_targets")]
    return load_allowlist(c["allowlist"], extra)


def add_allowed(con, c, page_id, note):
    con.execute("INSERT OR IGNORE INTO allowed_targets(id,note,created_at) VALUES(?,?,?)", (page_id, note, now_iso()))
    if c.get("allowlist_append"):
        try:
            with open(c["allowlist"], "a", encoding="utf-8") as f:
                f.write("%s # 작업자 행 %s\n" % (page_id, note[:60]))
        except OSError as e:
            log(c, "허용 목록 추가 실패 %s" % e)


def copy_upsert(con, db, page_id, props, ai_written=None, display_id=None):
    if display_id is not None:
        display_id = "".join(ch for ch in str(display_id) if ch.isdigit()) or None
    title = unescape(props.get("제목") or "")
    old = con.execute("SELECT ai_last, props FROM notion_copy WHERE page_id=?", (page_id,)).fetchone()
    ai_last = json.loads(old["ai_last"]) if old and old["ai_last"] else {}
    if ai_written:
        ai_last.update(ai_written)
    merged = json.loads(old["props"]) if old and old["props"] else {}
    merged.update(props)
    con.execute("""INSERT INTO notion_copy(page_id,db,title,axis,status,kind,always_read,review,review_owner,review_date,
      record_key,props,ai_last,copied_at,display_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(page_id) DO UPDATE SET db=excluded.db,title=excluded.title,axis=excluded.axis,status=excluded.status,
      kind=excluded.kind,always_read=excluded.always_read,review=excluded.review,review_owner=excluded.review_owner,
      review_date=excluded.review_date,record_key=excluded.record_key,props=excluded.props,ai_last=excluded.ai_last,
      copied_at=excluded.copied_at,display_id=COALESCE(excluded.display_id,notion_copy.display_id)""",
                (page_id, db, title, merged.get("축"), merged.get("상태") or merged.get("검증"), merged.get("종류"),
                 1 if merged.get("항상 읽기") == "__YES__" else 0, merged.get("검토"), merged.get("검토 담당"),
                 merged.get("date:검토 올린 날:start"), merged.get("기록 키"), json.dumps(merged, ensure_ascii=False),
                 json.dumps(ai_last, ensure_ascii=False), now_iso(), display_id))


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
    """결과 미확인: 기록 키로 두 번 조회 → 있으면 완료, 없으면 대기(재전송)."""
    items = [dict(r) for r in con.execute("SELECT * FROM queue WHERE status='결과 미확인' AND op='create'")]
    if not items:
        return {"완료": 0, "재전송": 0}
    by_db = {}
    for it in items:
        by_db.setdefault(it["db"], []).append(it)
    res = {"완료": 0, "재전송": 0}
    for db, its in by_db.items():
        found = {}
        for attempt in range(2):
            if attempt:
                time.sleep(c["uncertain_wait_sec"] if wait is None else wait)
            rows = rows_by_keys(c, db, [i["req_key"] for i in its if i["req_key"] not in found], cost_box)
            for r in rows:
                if r.get("기록 키"):
                    found[r["기록 키"]] = r
            if len(found) == len(its):
                break
        with tx(con):
            for it in its:
                r = found.get(it["req_key"])
                if r:
                    pid = page_id_of(r.get("url"))
                    con.execute("UPDATE queue SET status='완료', notion_id=?, updated_at=? WHERE id=?", (pid, now_iso(), it["id"]))
                    pl = json.loads(it["payload"])
                    copy_upsert(con, db, pid, pl["props"], _ai_part(pl["props"]), r.get("표시 ID"))
                    add_allowed(con, c, pid, pl["props"].get("제목", ""))
                    changelog(con, "AI 쓰기(결과 미확인 → 확인)", pid, {"key": it["req_key"]})
                    res["완료"] += 1
                else:
                    con.execute("UPDATE queue SET status='대기', updated_at=? WHERE id=?", (now_iso(), it["id"]))
                    res["재전송"] += 1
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


def retry_failed(con, c):
    """실패는 간격을 두고 상한까지 다시 대기로(모델·노션 장애 회복)."""
    n = 0
    for r in con.execute("SELECT id, updated_at, attempts FROM queue WHERE status='실패' AND attempts<?", (c["max_attempts"],)).fetchall():
        t = parse_ts(r["updated_at"])
        if not t or time.time() - t.timestamp() > c["retry_sec"]:
            con.execute("UPDATE queue SET status='대기' WHERE id=?", (r["id"],))
            n += 1
    return n


def send_creates(con, c, cost_box, stop_at=None):
    ids = allow_ids(con, c)
    items = [dict(r) for r in con.execute("SELECT * FROM queue WHERE status='대기' AND op='create' ORDER BY id")]
    sent = failed = 0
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
        for i in range(0, len(its), c["notion_batch"]):
            if stop_at and time.time() > stop_at:
                return sent, failed
            batch = []
            for it in its[i:i + c["notion_batch"]]:
                pl = json.loads(it["payload"])
                props = _resolve_refs(con, pl["props"])
                if props is None:
                    continue
                it["_props"] = props
                batch.append(it)
            if not batch:
                continue
            pages = [{"properties": it["_props"], "content": json.loads(it["payload"])["content"] or ""} for it in batch]
            with tx(con):
                for it in batch:
                    con.execute("UPDATE queue SET status='보냄', attempts=attempts+1, sent_at=?, updated_at=? WHERE id=?",
                                (now_iso(), now_iso(), it["id"]))
            try:
                out = create_pages(c, ds, pages, cost_box)
            except NotionError as e:
                with tx(con):
                    for it in batch:
                        st = "결과 미확인" if e.uncertain else "실패"
                        con.execute("UPDATE queue SET status=?, last_error=?, updated_at=? WHERE id=?",
                                    (st, "%s: %s" % (e.kind, str(e)[:300]), now_iso(), it["id"]))
                failed += len(batch)
                log(c, "노션 생성 실패 %s" % e)
                continue
            got = {o["key"]: o for o in out if o.get("key")}
            with tx(con):
                for it in batch:
                    o = got.get(it["req_key"])
                    if not o:
                        con.execute("UPDATE queue SET status='결과 미확인', updated_at=? WHERE id=?", (now_iso(), it["id"]))
                        continue
                    con.execute("UPDATE queue SET status='완료', notion_id=?, last_error=NULL, updated_at=? WHERE id=?",
                                (o["id"], now_iso(), it["id"]))
                    copy_upsert(con, db, o["id"], it["_props"], _ai_part(it["_props"]))
                    add_allowed(con, c, o["id"], it["_props"].get("제목", ""))
                    changelog(con, "AI 쓰기", o["id"], {"key": it["req_key"], "db": db})
                    sent += 1
    return sent, failed


def send_updates(con, c, cost_box, stop_at=None):
    """AI 관리 속성 갱신. 오너 우선: 노션 현재 값이 작업자가 마지막에 쓴(또는 사본) 값과 다르면 덮지 않는다."""
    ids = allow_ids(con, c)
    sent = failed = 0
    from .db import bump, counter
    from . import today
    for it in [dict(r) for r in con.execute("SELECT * FROM queue WHERE status='대기' AND op='update' ORDER BY id")]:
        if stop_at and time.time() > stop_at:
            break
        if counter(con, today(), "notion_updates") >= c.get("daily_update_cap", 60):
            break  # 하루 갱신 상한 — 남은 것은 대기(밀린 분량)
        bump(con, today(), "notion_updates")
        target = it["target"]
        if target.startswith("@q:"):  # 같은 대화 앞 결정 — 생성이 끝나야 대상이 정해진다
            r = con.execute("SELECT notion_id FROM queue WHERE req_key=? AND status='완료'", (target[3:],)).fetchone()
            if not r:
                continue
            target = r["notion_id"]
            con.execute("UPDATE queue SET target=? WHERE id=?", (target, it["id"]))
            ids = allow_ids(con, c)
        if not allowed(target, ids):
            con.execute("UPDATE queue SET status='대상 거부', last_error=? WHERE id=?", ("허용 목록 밖: " + target, it["id"]))
            continue
        props = json.loads(it["payload"])["props"]
        try:
            cur = fetch_page(c, target, cost_box)
        except NotionError as e:
            con.execute("UPDATE queue SET status='실패', last_error=?, attempts=attempts+1 WHERE id=?", (str(e)[:300], it["id"]))
            failed += 1
            continue
        title = unescape(cur["props"].get("제목") or cur.get("title") or "")
        if c.get("test_only_prefix") and not title.startswith(c["test_only_prefix"]):
            con.execute("UPDATE queue SET status='시험 제외', last_error=? WHERE id=?", ("시험 모드: 접두어 아닌 행", it["id"]))
            continue
        row = con.execute("SELECT ai_last, props FROM notion_copy WHERE page_id=?", (target,)).fetchone()
        base = {}
        if row:
            base = json.loads(row["props"] or "{}")
            base.update(json.loads(row["ai_last"] or "{}"))
        conflicts = {k: cur["props"].get(k) for k in props
                     if k in base and k in cur["props"] and cur["props"].get(k) != base.get(k)}
        if conflicts:
            with tx(con):
                con.execute("UPDATE queue SET status='오너 편집', last_error=? WHERE id=?",
                            (json.dumps(conflicts, ensure_ascii=False)[:300], it["id"]))
                changelog(con, "오너 편집", target, {"현재": conflicts, "작업자 마지막": {k: base.get(k) for k in conflicts}})
                copy_upsert(con, it["db"], target, dict(cur["props"]))
            continue
        with tx(con):
            con.execute("UPDATE queue SET status='보냄', attempts=attempts+1, sent_at=? WHERE id=?", (now_iso(), it["id"]))
        try:
            update_page(c, target, props, cost_box)
        except NotionError as e:
            st = "결과 미확인" if e.uncertain else "실패"
            con.execute("UPDATE queue SET status=?, last_error=? WHERE id=?", (st, str(e)[:300], it["id"]))
            failed += 1
            continue
        with tx(con):
            con.execute("UPDATE queue SET status='완료', notion_id=?, updated_at=? WHERE id=?", (target, now_iso(), it["id"]))
            merged = dict(cur["props"])
            merged.update(props)
            copy_upsert(con, it["db"], target, merged, _ai_part(props))
            changelog(con, "AI 갱신", target, props)
        sent += 1
    # 갱신의 결과 미확인은 다시 읽어 값이 같으면 완료
    for it in [dict(r) for r in con.execute("SELECT * FROM queue WHERE status='결과 미확인' AND op='update'")]:
        props = json.loads(it["payload"])["props"]
        try:
            cur = fetch_page(c, it["target"], cost_box)
        except NotionError:
            continue
        done = all(cur["props"].get(k) == v for k, v in props.items())
        con.execute("UPDATE queue SET status=? WHERE id=?", ("완료" if done else "대기", it["id"]))
    return sent, failed


def sync_decisions(con, c, cost_box):
    """결정 기본 보기를 view 모드로 끝까지 읽어 사본에. → (건수, 완결)."""
    rows, complete = read_view(c, c["notion"]["decision_view"], cost_box)
    with tx(con):
        for r in rows:
            pid = page_id_of(r.get("url"))
            props = {k: v for k, v in r.items() if k != "url"}
            for k in ("결정자", "의논 참여자", "포착 경로", "대체한 결정", "대체된 결정", "관련 결정"):
                if isinstance(props.get(k), str) and props[k].startswith("["):
                    try:
                        props[k] = json.loads(props[k])
                    except ValueError:
                        pass
            copy_upsert(con, "decision", pid, props, display_id=r.get("표시 ID"))
        con.execute("INSERT INTO lookups(ts,axis,ok,count,complete,note) VALUES(?,?,?,?,?,?)",
                    (now_iso(), "*", 1, len(rows), 1 if complete else 0, "결정 사본 갱신"))
    return len(rows), complete


def sync_todos(con, c, cost_box):
    """GitHub 링크가 있는 할 일만 사본에(GitHub 사본용). view 모드로 끝까지 읽는다."""
    rows, complete = read_view(c, c["notion"]["todo_view"], cost_box)
    more = not complete
    rows = [r for r in rows if r.get("GitHub 이슈·PR")]
    if c.get("test_only_prefix"):
        rows = [r for r in rows if unescape(r.get("제목") or "").startswith(c["test_only_prefix"])]
    with tx(con):
        for r in rows:
            props = {k: v for k, v in r.items() if k != "url"}
            copy_upsert(con, "todo", page_id_of(r.get("url")), props, display_id=r.get("표시 ID"))
        con.execute("INSERT INTO lookups(ts,axis,ok,count,complete,note) VALUES(?,?,?,?,?,?)",
                    (now_iso(), "*", 1, len(rows), 0 if more else 1, "할 일 GitHub 사본"))
    return len(rows), not more
