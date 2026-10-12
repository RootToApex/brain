"""POLICY 읽기 전용 사본 — ACME POLICY.md 를 노션 지식 DB 의 '정책 사본(POLICY)' 행 하나로.

- 원본은 POLICY.md. 노션 행은 한 방향 사본이다. 본문 맨 위에 'AI 관리 — 원본은 POLICY.md' 를 적는다.
- 원본 해시가 바뀌면 작업자가 다시 게시한다(본문 전체 교체 → 나머지 덧붙이기. 중간에 끊기면 다음 실행이 처음부터).
- 쓰기 직전 검사: 단어(codex|코덱스)가 든 문장은 바꿔 '요약' 표시 + 원문 생략(단어) + 원문 위치. 시크릿이 나오면 게시 안 함.
- 덮기 직전에 페이지를 읽어(fetch) '마지막 편집'이 작업자 마지막 쓰기보다 늦으면 덮지 않고 확인 필요로 올린다.
  오너가 검토를 '없음'으로 돌리면 다음 게시 때 원본으로 덮는다.
"""
import hashlib
import json
import os
import re

from . import log, now_iso, today
from .check import check_payload
from .db import changelog, meta_get, meta_set, tx
from .notion import T_CREATE, T_UPDATE, NotionError, create_pages, relay, update_page

KEY = "policy:ACME"
DEFAULT = {"path": "~/docs/POLICY.md", "axis": "ACME", "chunk_chars": 8000, "model": "sonnet",
           "title": "ACME POLICY.md 사본 (읽기 전용 · AI 관리)", "own_write_slack_sec": 180}


def pcfg(c):
    d = dict(DEFAULT)
    d.update(c.get("policy") or {})
    d["path"] = os.path.expanduser(d["path"])
    return d


def source(c):
    p = pcfg(c)["path"]
    with open(p, encoding="utf-8") as f:
        text = f.read()
    return text, hashlib.sha1(text.encode("utf-8")).hexdigest()


def split_md(text, size):
    """빈 줄 경계에서만 자른다(코드 블록·표 중간 금지). 한 덩어리가 size 를 넘으면 그대로 한 조각."""
    out, cur, n, fence = [], [], 0, False
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(```|~~~)", ln):
            fence = not fence
        cur.append(ln)
        n += len(ln) + 1
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if n >= size and not fence and ln.strip() == "" and not nxt.lstrip().startswith("|"):
            out.append("\n".join(cur).strip("\n"))
            cur, n = [], 0
    if cur and "\n".join(cur).strip():
        out.append("\n".join(cur).strip("\n"))
    return out


def build(c, text, sha):
    """→ (ok, props, chunks, flags, missing). 검사는 쓰기 직전 검사 한 곳(check_payload)을 그대로 쓴다."""
    p = pcfg(c)
    loc = "%s (sha1 %s)" % (p["path"].replace(os.path.expanduser("~"), "~"), sha[:12])
    head = ("> **AI 관리 — 원본은 `%s`.** 이 페이지는 읽기 전용 사본이다. 여기서 고치면 작업자가 덮지 않고 '확인 필요'로 올린다. "
            "원본 해시 %s · 게시 %s\n\n---\n\n") % (p["path"].replace(os.path.expanduser("~"), "~"), sha[:12], now_iso()[:16])
    props = {"제목": p["title"], "종류": "정책 사본(POLICY)", "축": p["axis"], "출처": "옮기기", "기록 키": KEY,
             "근거": "원본 %s · 게시 %s" % (loc, now_iso()[:16]), "검토": "없음"}
    ok, props, content, flags, miss = check_payload("knowledge", props, text, loc, source_text=text)
    if not ok:
        return False, props, [], flags, miss
    if flags.get("secret"):  # 정책 전문이 '원문 생략'으로 바뀌는 사본은 의미가 없다 — 게시하지 않고 알린다
        return False, props, [], flags, ["시크릿 의심:" + ",".join(flags["secret"])]
    return True, props, split_md(head + content, p["chunk_chars"]), flags, miss


def update_content(c, page_id, command, cost_box=None, **kw):
    args = dict({"page_id": page_id, "command": command, "allow_async": False}, **kw)
    calls = relay(c, T_UPDATE, args, cost_box=cost_box)
    r = calls[0]["result"] or ""
    if "warning" in r.lower():
        log(c, "정책 사본 경고: %s" % r[:200])
    return r


def owner_edited(con, c, pid, cost_box):
    """덮기 직전 확인: 페이지 '마지막 편집'이 작업자 마지막 쓰기보다 늦으면 누군가(오너) 고친 것. → (편집 시각 or None, 현재 속성)."""
    from .notion import fetch_page
    from . import parse_ts
    cur = fetch_page(c, pid, cost_box)
    last = meta_get(con, "policy_last_write")
    a, b = parse_ts(cur.get("edited")), parse_ts(last)
    slack = pcfg(c)["own_write_slack_sec"]
    if a and b and a.timestamp() > b.timestamp() + slack:
        return cur.get("edited"), cur.get("props") or {}
    return None, cur.get("props") or {}


def run(con, c, ids, cost_box, force=False):
    """→ 상태 dict. 원본이 그대로면 모델 호출 0. 덮기 전에 노션 사본이 고쳐졌는지 본다(고쳐졌으면 확인 필요, 안 덮음)."""
    from .send import add_allowed, copy_upsert
    p = pcfg(c)
    # 긴 본문을 그대로 옮겨 적어야 해서 중계 모델을 따로(haiku 가 8000자 조각 인자를 바꿔 호출 → 페이로드 불일치)
    c = dict(c, notion_model=p["model"])
    try:
        text, sha = source(c)
    except OSError as e:
        return {"error": "원본 못 읽음: %s" % e}
    pid = meta_get(con, "policy_page_id")
    prog = json.loads(meta_get(con, "policy_progress") or "{}")
    if not force and meta_get(con, "policy_src_hash") == sha and not prog:
        return {"same": sha[:12]}
    if pid and not prog:  # 처음부터 다시 게시하는 경우만(중간에 끊긴 게시를 잇는 중이면 우리 쓰기가 마지막 편집이다)
        sent = meta_get(con, "policy_review_sent")
        edited, cur = owner_edited(con, c, pid, cost_box)
        if sent:
            if cur.get("검토") == "확인 필요":
                return {"owner_edit": meta_get(con, "policy_owner_edit"), "review": "대기(덮지 않음)"}
            with tx(con):  # 오너가 검토를 내렸다 → 원본으로 다시 게시
                for k in ("policy_owner_edit", "policy_review_sent"):
                    con.execute("DELETE FROM meta WHERE k=?", (k,))
                changelog(con, "정책 사본 검토 해제", pid, {"검토": cur.get("검토")})
        elif edited:
            up = {"검토": "확인 필요", "검토 담당": "허브", "검토 사유": "노션 사본이 작업자 쓰기 뒤에 고쳐짐(%s) — 원본 POLICY.md 와 다를 수 있음" % edited,
                  "검토 다음 행동": "고친 내용을 POLICY.md 에 반영할지 확인. 끝나면 검토를 '없음'으로 — 그다음 원본이 바뀔 때 다시 게시",
                  "date:검토 올린 날:start": today()}
            update_page(c, pid, up, cost_box)
            with tx(con):
                meta_set(con, "policy_owner_edit", edited)
                meta_set(con, "policy_last_write", now_iso())
                meta_set(con, "policy_review_sent", now_iso())
                changelog(con, "정책 사본 확인 필요", pid, up)
            return {"owner_edit": edited, "review": "올림"}
    ok, props, chunks, flags, miss = build(c, text, sha)
    if not ok:
        with tx(con):
            changelog(con, "정책 사본 검사 거부", pid, {"missing": miss})
        return {"error": "쓰기 직전 검사 거부: %s" % ", ".join(miss)}
    ds = c["notion"]["knowledge_ds"]
    from .check import allowed
    if not allowed(ds, ids) or (pid and not allowed(pid, ids)):
        return {"error": "대상 거부(허용 목록 밖)"}
    with tx(con):
        meta_set(con, "policy_progress", json.dumps({"sha": sha, "done": 0, "n": len(chunks)}))
    if not pid:
        out = create_pages(c, ds, [{"properties": props, "content": chunks[0]}], cost_box)
        pid = out[0]["id"]
        with tx(con):
            meta_set(con, "policy_page_id", pid)
            copy_upsert(con, "knowledge", pid, props, {k: v for k, v in props.items() if k in ("기록 키", "출처", "원문 생략", "원문 생략 사유")})
            add_allowed(con, c, pid, p["title"])
            changelog(con, "정책 사본 생성", pid, {"sha": sha[:12]})
    else:
        update_content(c, pid, "replace_content", cost_box, new_str=chunks[0])
    with tx(con):
        meta_set(con, "policy_last_write", now_iso())
        meta_set(con, "policy_progress", json.dumps({"sha": sha, "done": 1, "n": len(chunks)}))
    for i in range(1, len(chunks)):
        update_content(c, pid, "insert_content", cost_box, content=chunks[i], position={"type": "end"})
        with tx(con):
            meta_set(con, "policy_last_write", now_iso())
            meta_set(con, "policy_progress", json.dumps({"sha": sha, "done": i + 1, "n": len(chunks)}))
    # 속성(근거·원문 생략)은 게시가 다 끝난 뒤에 — 원문 생략 표시를 지울 일도 있어 명시적으로 씀
    up = {"근거": props["근거"], "원문 생략": props.get("원문 생략", "__NO__"), "원문 생략 사유": props.get("원문 생략 사유", "")}
    update_page(c, pid, up, cost_box)
    from .send import AI_PROPS
    with tx(con):
        copy_upsert(con, "knowledge", pid, up, {k: v for k, v in up.items() if k in AI_PROPS})
        meta_set(con, "policy_last_write", now_iso())
        meta_set(con, "policy_src_hash", sha)
        con.execute("DELETE FROM meta WHERE k='policy_progress'")
        con.execute("INSERT OR REPLACE INTO bodies(page_id,db,content,source,edited,fetched_at) VALUES(?,?,?,?,?,?)",
                    (pid, "knowledge", "\n\n".join(chunks), "정책 사본 게시", now_iso(), now_iso()))
        changelog(con, "정책 사본 게시", pid, {"sha": sha[:12], "조각": len(chunks), "단어": flags.get("word"),
                                          "시크릿": flags.get("secret")})
    return {"published": sha[:12], "chunks": len(chunks), "page_id": pid, "word": flags.get("word")}
