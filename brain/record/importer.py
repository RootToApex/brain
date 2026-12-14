"""노션 → 로컬 원본 가져오기(결정·할 일은 로컬이 원본).

대상: 결정 DB 전체 · 할 일 DB 전체 · 지식 DB 중 종류 '조사'·'방법·운영법'. '[시험]' 행과 표시 ID 숫자가 없는 행은 뺀다.
읽기: 각 DB 기본 보기(필터 없음)를 view 모드로 끝까지(100행씩 next_cursor). rows/SQL 은 쓰지 않는다.
변환: 표시 ID 는 노션 번호 그대로(DEC-n / TSK-n / KNW-n). 관계(URL)는 표시 ID 로. 노션이 붙인 자동 링크·이스케이프는 원래 글자로.
본문: 옮기기로 만든 행의 본문은 '원본 위치 + 인용'이라 속성(근거·내용·근거 상세)에 이미 있다 → 받지 않는다.
      그 밖(정산·즉시·오너 직접 등) 행만 fetch 로 본문을 받는다.
대조(기계): 읽은 행 수 = 넣은 행 수 · 행마다 속성(정규화 뒤) 같음 · 관계가 표시 ID 로 이어짐 · 앞서 읽은 노션 사본(notion_copy)과 건수.
노션 쪽은 아무것도 고치지 않는다(보관 페이지로 옮기는 건 허브).
"""
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from . import backup, now_iso
from .db import changelog
from .local import PREFIX, REL_KEYS
from .notion import fetch_many, page_id_of, read_view, unescape

TARGET = {"decision": "decision", "todo": "todo", "knowledge": "note"}
NOTE_KINDS = ("조사", "방법·운영법")
_MDLINK = re.compile(r"\[([^\]]+)\]\((?:https?://)?([^)]+)\)")
_CONTENT = re.compile(r"<content>\n?(.*?)\n?</content>", re.S)


def clean(v):
    """노션 표기 → 원래 글자: 자동 링크([결정.md:1](http://결정.md:1)) 풀기 · 마크다운 이스케이프 풀기 · <br> → 줄바꿈."""
    if not isinstance(v, str):
        return v
    v = _MDLINK.sub(lambda m: m.group(1) if m.group(1) == m.group(2) else m.group(0), v)
    v = unescape(v).replace("\\~", "~").replace("<br>", "\n")
    return v


def _pid32(x):
    return (page_id_of(x) or "").replace("-", "")


def convert(row, db, idmap):
    """보기 행 → (표시 ID, 노션 페이지 ID, props, 이어지지 않은 관계)."""
    pid = page_id_of(row.get("url"))
    did = idmap[_pid32(row.get("url"))]
    props, dangling = {}, []
    for k, v in row.items():
        if k == "url":
            continue
        if isinstance(v, str) and v.startswith("[") and v.endswith("]") and k in REL_KEYS + ("결정자", "의논 참여자", "포착 경로"):
            try:
                v = json.loads(v)
            except ValueError:
                pass
        if k in REL_KEYS and isinstance(v, list):
            out = []
            for u in v:
                m = idmap.get(_pid32(u))
                if m:
                    out.append(m)
                else:
                    out.append("notion:" + _pid32(u))
                    dangling.append((did, k, u))
            v = out
        elif isinstance(v, list):
            v = [clean(x) for x in v]
        else:
            v = clean(v)
        if k == "마지막 편집":
            k = "노션 마지막 편집"
        props[k] = v
    props["표시 ID"] = did
    props["노션 페이지"] = pid
    return did, pid, props, dangling


def read_all(c, cost_box, page_size=100):
    out = {}
    for db in ("decision", "todo", "knowledge"):
        rows, complete = read_view(c, c["notion"]["%s_view" % db], cost_box, page_size=page_size)
        out[db] = (rows, complete)
    return out


def plan(data):
    """읽은 행 → 가져올 행·제외 행·표시 ID 지도."""
    idmap, keep, skipped = {}, {}, {"시험": 0, "지식 다른 종류": 0}
    for db, (rows, _) in data.items():
        pre = PREFIX[TARGET[db]]
        keep[db] = []
        for r in rows:
            if clean(r.get("제목") or "").startswith("[시험]"):
                skipped["시험"] += 1
                continue
            if db == "knowledge" and r.get("종류") not in NOTE_KINDS:
                skipped["지식 다른 종류"] += 1
                continue
            m = re.search(r"(\d+)", str(r.get("표시 ID") or ""))
            if not m:
                skipped["표시 ID 숫자 없음"] = skipped.get("표시 ID 숫자 없음", 0) + 1
                continue
            idmap[_pid32(r.get("url"))] = "%s-%s" % (pre, m.group(1))
            keep[db].append(r)
    return keep, skipped, idmap


def need_body(props):
    return (props.get("출처") or "") != "옮기기"


class ImportRefused(Exception):
    pass


def check_read(con, data, keep, idmap):
    """끝까지 읽었고, 페이지마다 표시 ID 가 하나씩이고, 로컬에만 있는 행이 없는지 — 아니면 거부."""
    partial = [db for db, (_, complete) in data.items() if not complete]
    if partial:
        raise ImportRefused("노션 보기를 끝까지 읽지 못함(%s)" % ", ".join(partial))
    ids = Counter(idmap[_pid32(r.get("url"))] for rows in keep.values() for r in rows)
    shared = [did for did, n in ids.items() if n > 1]
    if shared:
        raise ImportRefused("여러 페이지의 표시 ID 가 같음(%s)" % ", ".join(shared[:20]))
    local_only = [r["page_id"] for r in con.execute("SELECT page_id FROM records ORDER BY page_id") if r["page_id"] not in ids]
    if local_only:
        raise ImportRefused("로컬에만 있는 행 %d건(%s)" % (len(local_only), ", ".join(local_only[:20])))


def check_overwrite(con, overwrite):
    existing = con.execute("SELECT 1 FROM records LIMIT 1").fetchone() is not None
    if existing and not overwrite:
        raise ImportRefused("로컬 원본에 행이 있습니다. 백업 후 덮어쓰려면 --overwrite 를 명시하세요.")
    return existing


def apply(con, keep, idmap, bodies=None, *, overwrite_config=None):
    """로컬 원본이 비어 있거나, 명시적으로 덮어쓰기를 요청해 백업을 마친 뒤에만 넣는다.
    호출부 트랜잭션 안에서 — 대조(verify)까지 끝나야 확정한다."""
    from .local import _cols
    st = {"rows": 0, "dangling": [], "dup_keys": 0}
    bodies = bodies or {}
    used = set()
    if check_overwrite(con, overwrite_config is not None):
        # 쓰기 트랜잭션이 원본을 고정하는 동안 별도 연결로 백업한다.
        db_path = con.execute("PRAGMA database_list").fetchone()[2]
        if not db_path:
            raise ImportRefused("파일에 저장된 로컬 원본만 백업할 수 있습니다.")
        try:
            with closing(sqlite3.connect(Path(db_path).as_uri() + "?mode=ro", uri=True)) as source:
                source.row_factory = con.row_factory
                name = "import-%s-%s" % (now_iso()[:10], uuid4().hex)
                st["backup"], _ = backup.make(source, overwrite_config, day=name)
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise ImportRefused("로컬 원본 백업 실패: %s" % exc) from exc
    for db, rows in keep.items():
        ldb = TARGET[db]
        for r in rows:
            did, pid, props, dang = convert(r, db, idmap)
            st["dangling"] += dang
            cc = _cols(props)
            if cc["record_key"] in used:  # 기록 키가 겹치면(옮기기 때 같은 줄에서 두 행) 뒤 행은 키 열을 비운다 — props 엔 남김
                cc["record_key"] = None
                st["dup_keys"] += 1
            if cc["record_key"]:
                used.add(cc["record_key"])
            con.execute("DELETE FROM records WHERE page_id=?", (did,))
            con.execute("""INSERT INTO records(page_id,db,display_id,title,axis,status,kind,always_read,review,review_owner,
              review_date,record_key,props,body,notion_page_id,source,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (did, ldb, did, cc["title"], cc["axis"], cc["status"], cc["kind"], cc["always_read"], cc["review"],
                         cc["review_owner"], cc["review_date"], cc["record_key"] if cc["record_key"] else None,
                         json.dumps(props, ensure_ascii=False), bodies.get(pid), pid, cc["source"], now_iso(), now_iso()))
            st["rows"] += 1
    changelog(con, "노션에서 가져오기", None, {"rows": st["rows"], "dangling": len(st["dangling"])})
    return st


def fetch_bodies(c, keep, cost_box, batch=5):
    want = [page_id_of(r.get("url")) for rs in keep.values() for r in rs if need_body(r)]
    out = {}
    for i in range(0, len(want), batch):
        got = fetch_many(c, want[i:i + batch], cost_box)
        for pid, x in got.items():
            if isinstance(x, tuple) and x[0]:  # 응답에 본문 글이 없으면 못 받은 것
                m = _CONTENT.search(x[0])
                out[pid] = m.group(1) if m else x[0]
    missing = [pid for pid in want if pid not in out]
    if missing:
        raise ImportRefused("본문 %d건을 받지 못함(%s)" % (len(missing), ", ".join(missing[:20])))
    return out


def mismatch(rep):
    """대조 보고 → 어긋난 것 한 줄."""
    return "대조 불일치 — 빠진 행 %s · 속성 차이 %s · 건수 노션 %s / 로컬 %s · 근거 %d/%d" % (
        rep["missing"][:20], rep["props_diff"][:20], rep["kept"], rep["local"], rep["evidence_ok"], rep["evidence"])


def verify(con, data, keep, idmap):
    """기계 대조. → 보고 dict."""
    rep = {"read": {db: len(r) for db, (r, _) in data.items()}, "complete": {db: cmp for db, (_, cmp) in data.items()},
           "kept": {db: len(r) for db, r in keep.items()}, "local": {}, "props_diff": [], "missing": [],
           "relations": 0, "relations_ok": 0, "evidence": 0, "evidence_ok": 0}
    for ldb in ("decision", "todo", "note"):
        rep["local"][ldb] = con.execute("SELECT COUNT(*) FROM records WHERE db=?", (ldb,)).fetchone()[0]
    for db, rows in keep.items():
        for r in rows:
            did, pid, props, _ = convert(r, db, idmap)
            got = con.execute("SELECT props, notion_page_id FROM records WHERE page_id=?", (did,)).fetchone()
            if not got:
                rep["missing"].append(did)
                continue
            gp = json.loads(got["props"])
            if gp != props or got["notion_page_id"] != pid:
                rep["props_diff"].append(did)
            # 원문 대조: 정규화 전 노션 값과 글자 대조(자동 링크·이스케이프 말고 다른 차이가 없어야)
            for k, v in r.items():
                if k in ("url", "표시 ID") or k in REL_KEYS:
                    continue
                kk = "노션 마지막 편집" if k == "마지막 편집" else k
                if isinstance(v, str) and not (v.startswith("[") and kk in ("결정자", "의논 참여자", "포착 경로")):
                    if clean(v) != gp.get(kk):
                        rep["props_diff"].append("%s:%s" % (did, k))
            for k in REL_KEYS:
                v = gp.get(k)
                if isinstance(v, list):
                    rep["relations"] += len(v)
                    rep["relations_ok"] += sum(1 for x in v if not str(x).startswith("notion:")
                                               and con.execute("SELECT 1 FROM records WHERE page_id=?", (x,)).fetchone())
            if r.get("근거"):
                rep["evidence"] += 1
                rep["evidence_ok"] += 1 if gp.get("근거") == clean(r["근거"]) else 0
    rep["earlier_copy"] = {r[0]: r[1] for r in con.execute("SELECT db, COUNT(*) FROM notion_copy GROUP BY db")}
    rep["ok"] = (all(rep["complete"].values()) and not rep["missing"] and not rep["props_diff"]
                 and rep["kept"]["decision"] == rep["local"]["decision"] and rep["kept"]["todo"] == rep["local"]["todo"]
                 and rep["kept"]["knowledge"] == rep["local"]["note"] and rep["evidence"] == rep["evidence_ok"])
    return rep
