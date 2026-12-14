"""로컬 md → 노션 읽기 전용 사본(원본은 로컬, 노션은 사본). 정책 문서·블로그 글·보고서를 다룬다.

  사본 종류(spec): POLICY.md → '정책 사본(POLICY)' · 블로그 글(`blog/초안/*.md` 등) → '블로그 글'
  · 보고서 정본 md → '보고서'(전화·이메일·주소는 노션 사본에서 가림). 한 파일 = 지식 DB 한 행.

- 원본은 POLICY.md. 노션 행은 한 방향 사본이다. 본문 맨 위에 'AI 관리 — 원본은 POLICY.md' 를 적는다.
- 원본 해시가 바뀌면 작업자가 다시 게시한다(본문 전체 교체 → 나머지 덧붙이기. 중간에 끊기면 다음 실행이 처음부터).
- 쓰기 직전 검사: 단어(codex|코덱스)가 든 문장은 바꿔 '요약' 표시 + 원문 생략(단어) + 원문 위치. 시크릿이 나오면 게시 안 함.
- 덮기 직전에 페이지를 읽어(fetch) '마지막 편집'이 작업자 마지막 쓰기보다 늦으면 덮지 않고 확인 필요로 올린다(끊긴 게시를 이을 때도).
  오너가 검토를 '없음'으로 돌리면 다음 게시 때 원본으로 덮는다. 편집 시각이나 검토 값을 읽지 못하면 덮지 않는다.
"""
import hashlib
import json
import os
import re
import time

from . import log, now_iso, parse_ts, today
from .check import allowed, check_payload
from .db import changelog, meta_get, meta_set, tx
from .notion import T_UPDATE, NotionError, create_pages, relay, update_page

KEY = "policy:ACME"
REVIEW_RECHECK_SEC = 24 * 60 * 60
DEFAULT = {"path": "~/docs/POLICY.md", "axis": "ACME", "chunk_chars": 8000, "model": "sonnet",
           "title": "ACME POLICY.md 사본 (읽기 전용 · AI 관리)"}
BLOG_DEFAULT = {"enabled": True, "globs": ["~/docs/blog/초안/*.md", "~/docs/blog/완성/*.md"],
                "axis": "blog"}
REPORT_DEFAULT = {"enabled": False, "axis": "notes", "files": []}


def pcfg(c, spec=None):
    """사본 하나의 설정. spec 이 없으면 POLICY(옛 호출 그대로)."""
    d = dict(DEFAULT)
    d.update(c.get("policy") or {})
    d.update({"key": "policy", "kind": "정책 사본(POLICY)", "record_key": KEY, "mask_contacts": False})
    if spec:
        d.update(spec)
    d["path"] = os.path.expanduser(d["path"])
    return d


def specs(c):
    """발행할 사본 목록(켜진 것만)."""
    import glob as _g
    out = []
    if (c.get("policy") or {}).get("enabled", True):
        out.append(pcfg(c))
    b = dict(BLOG_DEFAULT, **(c.get("blog") or {}))
    if b["enabled"]:
        blogs = {}
        for g in b["globs"]:
            for f in sorted(_g.glob(os.path.expanduser(g))):
                stem = os.path.splitext(os.path.basename(f))[0]
                blogs.setdefault(stem, {}).setdefault(os.path.realpath(f), f)
        for stem, files in blogs.items():
            paths = list(files.values())
            path = paths[0]
            draft = "/초안/" in path
            key = "blog:" + stem
            spec = pcfg(c, {"key": key, "path": path, "kind": "블로그 글", "axis": b["axis"],
                            "title": "블로그 %s: %s (사본)" % ("초안" if draft else "글", stem),
                            "record_key": key, "draft": draft})
            if len(paths) > 1:
                spec["collision"] = "블로그 사본 키 %s 충돌 · %s" % (key, " · ".join(paths))
            out.append(spec)
    r = dict(REPORT_DEFAULT, **(c.get("report") or {}))
    if r["enabled"]:
        for f in r["files"]:
            stem = os.path.splitext(os.path.basename(f))[0]
            out.append(pcfg(c, {"key": "report:" + stem, "path": f, "kind": "보고서", "axis": r["axis"],
                                "title": "보고서: %s (사본 · 연락처 가림)" % stem, "record_key": "report:" + stem,
                                "mask_contacts": True}))
    return out


def source(c, spec=None):
    p = pcfg(c, spec)["path"]
    with open(p, encoding="utf-8") as f:
        text = f.read()
    return text, hashlib.sha1(text.encode("utf-8")).hexdigest()


def review_due(con, key):
    sent = meta_get(con, key + "_review_sent")
    if not sent:
        return True
    last = parse_ts(meta_get(con, key + "_review_checked") or sent)
    return last is None or time.time() - last.timestamp() >= REVIEW_RECHECK_SEC


def pending(con, c):
    """원본 변경·게시 재개 대상과 키 충돌로 게시를 보류한 블로그 사본."""
    out = []
    for sp in specs(c):
        if sp.get("collision"):
            out.append(sp)
            continue
        try:
            sha = source(c, sp)[1]
        except OSError:
            continue
        key = sp["key"]
        if meta_get(con, key + "_rejected_hash") == sha:
            continue
        if (meta_get(con, key + "_progress") or meta_get(con, key + "_src_hash") != sha) and review_due(con, key):
            out.append(sp)
    return out


PHONE = re.compile(r"(?<!\d)(?:\+82[- ]?)?0?1[016789][- .]?\d{3,4}[- .]?\d{4}(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ADDR = re.compile(r"^(\s*[-*]?\s*(?:주소|거주지|address)\s*[:：].*)$", re.I | re.M)
ADDR2 = re.compile(r"[가-힣]+(?:특별시|광역시|시|도)\s+[가-힣]+(?:구|군|시)\s+[가-힣0-9]+(?:로|길|동)\s*\d[\d-]*")


def mask_contacts(text):
    """보고서 사본용: 전화·이메일·주소 가림. → (가린 글, 가린 개수)."""
    n = 0
    for rx, rep in ((EMAIL, "[이메일 가림]"), (PHONE, "[전화 가림]"), (ADDR2, "[주소 가림]")):
        text, k = rx.subn(rep, text)
        n += k
    text, k = ADDR.subn(lambda m: m.group(1).split(":")[0].split("：")[0] + ": [주소 가림]", text)
    return text, n + k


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


def build(c, text, sha, spec=None):
    """→ (ok, props, chunks, flags, missing). 검사는 쓰기 직전 검사 한 곳(check_payload)을 그대로 쓴다."""
    p = pcfg(c, spec)
    loc = "%s (sha1 %s)" % (p["path"].replace(os.path.expanduser("~"), "~"), sha[:12])
    masked = 0
    if p.get("mask_contacts"):
        text, masked = mask_contacts(text)
    head = ("> **AI 관리 — 원본은 `%s`.** 이 페이지는 읽기 전용 사본이다. 여기서 고치면 작업자가 덮지 않고 '확인 필요'로 올린다. "
            "원본 해시 %s · 게시 %s%s\n\n---\n\n") % (p["path"].replace(os.path.expanduser("~"), "~"), sha[:12], now_iso()[:16],
                                                  " · 연락처 %d곳 가림" % masked if p.get("mask_contacts") else "")
    props = {"제목": p["title"], "종류": p["kind"], "축": p["axis"], "출처": "옮기기", "기록 키": p["record_key"],
             "근거": "원본 %s · 게시 %s" % (loc, now_iso()[:16]), "검토": "없음"}
    if p.get("draft"):
        props["검증"] = "초안"
    ok, props, content, flags, miss = check_payload("knowledge", props, head + text, loc, source_text=text)
    flags["masked"] = masked
    if not ok:
        return False, props, [], flags, miss
    if flags.get("secret"):  # 정책 전문이 '원문 생략'으로 바뀌는 사본은 의미가 없다 — 게시하지 않고 알린다
        return False, props, [], flags, ["시크릿 의심:" + ",".join(flags["secret"])]
    return True, props, split_md(content, p["chunk_chars"]), flags, miss


def update_content(c, page_id, command, cost_box=None, **kw):
    args = dict({"page_id": page_id, "command": command, "allow_async": False}, **kw)
    calls = relay(c, T_UPDATE, args, cost_box=cost_box)
    r = calls[0]["result"] or ""
    if "warning" in r.lower():
        log(c, "정책 사본 경고: %s" % r[:200])
    return r


def owner_edited(con, c, pid, cost_box, key="policy"):
    """덮기 직전 확인: 페이지 '마지막 편집'이 작업자 마지막 쓰기보다 늦으면 누군가(오너) 고친 것. → (고쳐졌나, fetch 결과).
    작업자 쓰기 시각은 노션 응답을 받은 뒤에 적으므로 우리 쓰기의 편집 시각은 그보다 이르다 — 여유 시간을 두지 않는다."""
    from .notion import fetch_page
    cur = fetch_page(c, pid, cost_box)
    last = meta_get(con, key + "_last_write")
    if not parse_ts(cur.get("edited")):
        raise NotionError("편집 시각 못 읽음", "오너가 고쳤는지 확인할 수 없어 덮지 않음")
    return not last or cur["edited"] > last, cur  # 둘 다 밀리초 UTC 글자. parse_ts 는 초 아래를 버려 같은 초의 편집을 놓친다


def hold_for_owner(con, c, p, pid, cost_box, force=False):
    """덮기 직전 관문. 오너가 고쳤거나 검토가 풀리지 않았으면 덮지 않는 이유(결과 dict), 덮어도 되면 None."""
    K = p["key"]
    waiting = {"owner_edit": meta_get(con, K + "_owner_edit"), "review": "대기(덮지 않음)"}
    sent = meta_get(con, K + "_review_sent")
    if sent:
        if not force and not review_due(con, K):
            return waiting
        meta_set(con, K + "_review_checked", now_iso())
    edited, cur = owner_edited(con, c, pid, cost_box, K)
    if sent:
        review = (cur.get("props") or {}).get("검토")
        if review == "확인 필요":
            return waiting
        if review != "없음":
            return dict(waiting, error="검토 값을 확인할 수 없음(%s) — 덮지 않음. 덮어도 되면 '없음'으로 둘 것" % review)
        with tx(con):  # 오너가 검토를 내렸다 → 지금 본 편집까지는 덮어도 된다
            for k in (K + "_owner_edit", K + "_review_sent", K + "_review_checked"):
                con.execute("DELETE FROM meta WHERE k=?", (k,))
            meta_set(con, K + "_last_write", cur["edited"])
            changelog(con, p["kind"] + " 사본 검토 해제", pid, {"검토": review})
        return None
    if not edited:
        return None
    up = {"검토": "확인 필요", "검토 담당": "허브",
          "검토 사유": "노션 사본이 작업자 쓰기 뒤에 고쳐짐(%s) — 원본(%s)과 다를 수 있음" % (cur["edited"], os.path.basename(p["path"])),
          "검토 다음 행동": "고친 내용을 원본 md 에 반영할지 확인. 끝나면 검토를 '없음'으로 — 그다음 원본이 바뀔 때 다시 게시",
          "date:검토 올린 날:start": today()}
    update_page(c, pid, up, cost_box)
    with tx(con):
        meta_set(con, K + "_owner_edit", cur["edited"])
        meta_set(con, K + "_last_write", now_iso())
        meta_set(con, K + "_review_sent", now_iso())
        changelog(con, p["kind"] + " 사본 확인 필요", pid, up)
    return {"owner_edit": cur["edited"], "review": "올림"}


def own_write(con, key, write, *args, **kw):
    """사본 쓰기 하나. 끝난 시각, 또는 반영됐는지 모르게 끊긴 시각을 남긴다 — 그보다 늦은 편집만 오너 것으로 본다."""
    try:
        result = write(*args, **kw)
    except NotionError as e:
        if e.uncertain:
            meta_set(con, key + "_last_write", now_iso())
        raise
    meta_set(con, key + "_last_write", now_iso())
    return result


def find_created(c, record_key, cost_box):
    """결과 미확인: 기록 키를 간격을 두고 두 번 확인한다."""
    from .notion import page_id_of, rows_by_keys
    for attempt in range(2):
        if attempt:
            time.sleep(c["uncertain_wait_sec"])
        for row in rows_by_keys(c, "knowledge", [record_key], cost_box):
            if row.get("기록 키") == record_key:
                pid = page_id_of(row.get("url"))
                if not pid:
                    raise NotionError("결과 미확인", "기록 키가 일치하지만 페이지 ID 를 확인할 수 없음")
                return pid
    return None


def run(con, c, ids, cost_box, force=False, spec=None):
    """→ 상태 dict. 원본이 그대로면 모델 호출 0. 덮기 전에 노션 사본이 고쳐졌는지 본다(고쳐졌으면 확인 필요, 안 덮음)."""
    from .send import add_allowed, copy_upsert
    p = pcfg(c, spec)
    K = p["key"]
    if p.get("collision"):
        return {"error": p["collision"]}
    # 긴 본문을 그대로 옮겨 적어야 해서 중계 모델을 따로(haiku 가 8000자 조각 인자를 바꿔 호출 → 페이로드 불일치)
    c = dict(c, notion_model=p["model"])
    try:
        text, sha = source(c, spec)
    except OSError as e:
        return {"error": "원본 못 읽음: %s" % e}
    pid = meta_get(con, K + "_page_id")
    prog = json.loads(meta_get(con, K + "_progress") or "{}")
    if not force and meta_get(con, K + "_rejected_hash") == sha:
        return {"rejected": sha[:12]}
    if not force and meta_get(con, K + "_src_hash") == sha and not prog:
        return {"same": sha[:12]}
    ds = c["notion"]["knowledge_ds"]
    if not allowed(ds, ids) or (pid and not allowed(pid, ids)):  # 아래의 모든 노션 읽기·쓰기보다 먼저
        return {"error": "대상 거부(허용 목록 밖)"}
    if pid:
        held = hold_for_owner(con, c, p, pid, cost_box, force)
        if held:
            return held
    ok, props, chunks, flags, miss = build(c, text, sha, spec)
    if not ok:
        with tx(con):
            meta_set(con, K + "_rejected_hash", sha)
            changelog(con, p["kind"] + " 사본 검사 거부", pid, {"missing": miss})
        return {"error": "쓰기 직전 검사 거부: %s" % ", ".join(miss)}
    with tx(con):
        meta_set(con, K + "_progress", json.dumps({"sha": sha, "done": 0, "n": len(chunks)}))
    existing, recovered = bool(pid), False
    if not pid:
        if prog:  # 이전에 생성 요청을 보냈을 수 있다. 조회가 실패하면 진행 표시를 남긴다.
            pid = find_created(c, p["record_key"], cost_box)
            recovered = bool(pid)
        if not pid:
            try:
                out = own_write(con, K, create_pages, c, ds, [{"properties": props, "content": chunks[0]}], cost_box)
                pid = out[0]["id"] if out else None
                if not pid:
                    raise NotionError("결과 없음", "사본 페이지 ID 를 확인할 수 없음", uncertain=True)
            except NotionError as e:
                if not e.uncertain:
                    with tx(con):
                        con.execute("DELETE FROM meta WHERE k=?", (K + "_progress",))
                raise
        with tx(con):
            meta_set(con, K + "_page_id", pid)
            copy_upsert(con, "knowledge", pid, props, {k: v for k, v in props.items() if k in ("기록 키", "출처", "원문 생략", "원문 생략 사유")})
            add_allowed(con, c, pid, p["title"])
            action = " 사본 생성 확인" if recovered else " 사본 생성"
            changelog(con, p["kind"] + action, pid, {"sha": sha[:12]})
        if recovered:  # 만들어진 뒤 이번 실행까지 사이에 오너가 고쳤을 수 있다
            held = hold_for_owner(con, c, p, pid, cost_box, force)
            if held:
                return held
    if existing or recovered:
        own_write(con, K, update_content, c, pid, "replace_content", cost_box, new_str=chunks[0])
    meta_set(con, K + "_progress", json.dumps({"sha": sha, "done": 1, "n": len(chunks)}))
    for i in range(1, len(chunks)):
        own_write(con, K, update_content, c, pid, "insert_content", cost_box, content=chunks[i], position={"type": "end"})
        meta_set(con, K + "_progress", json.dumps({"sha": sha, "done": i + 1, "n": len(chunks)}))
    # 속성(근거·원문 생략)은 게시가 다 끝난 뒤에 — 원문 생략 표시를 지울 일도 있어 명시적으로 씀
    up = {"근거": props["근거"], "원문 생략": props.get("원문 생략", "__NO__"), "원문 생략 사유": props.get("원문 생략 사유", "")}
    own_write(con, K, update_page, c, pid, up, cost_box)
    from .send import AI_PROPS
    with tx(con):
        copy_upsert(con, "knowledge", pid, up, {k: v for k, v in up.items() if k in AI_PROPS})
        meta_set(con, K + "_src_hash", sha)
        con.execute("DELETE FROM meta WHERE k IN (?,?)", (K + "_progress", K + "_rejected_hash"))
        con.execute("INSERT OR REPLACE INTO bodies(page_id,db,content,source,edited,fetched_at) VALUES(?,?,?,?,?,?)",
                    (pid, "knowledge", "\n\n".join(chunks), p["kind"] + " 사본 게시", now_iso(), now_iso()))
        changelog(con, p["kind"] + " 사본 게시", pid, {"sha": sha[:12], "조각": len(chunks), "단어": flags.get("word"),
                                          "시크릿": flags.get("secret")})
    return {"published": sha[:12], "chunks": len(chunks), "page_id": pid, "word": flags.get("word"),
            "masked": flags.get("masked"), "key": K}


def run_all(con, c, ids, cost_box):
    """바뀐 사본만 차례로. 사용량 예산을 넘으면 거기서 멈춘다(남은 것은 다음 회차)."""
    from .usage import gate
    work = pending(con, c)
    out = {sp["key"]: {"error": sp["collision"]} for sp in work if sp.get("collision")}
    for sp in work:
        if sp.get("collision"):
            continue
        okb, why = gate(c)
        if not okb:
            out["_budget"] = why
            break
        try:
            out[sp["key"]] = run(con, c, ids, cost_box, spec=sp)
        except NotionError as e:
            out[sp["key"]] = {"error": str(e)[:200]}
    return out
