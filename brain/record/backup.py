"""백업 보관본(야간) + 복원. 결정·할 일·지식 초안의 원본은 로컬 SQLite 라 이 백업이 유일한 사본이다.

  make(con, c)        → <backup.dir>/<YYYY-MM-DD>/{records.json, record.db, manifest.json}
                        records.json = 로컬 원본 전 행(속성·관계·근거·본문)
                        record.db    = SQLite 통째(sqlite3 backup API — 대기열·처리 지점·변경 로그·후보까지)
  prune(dir)          → 최근 7일 + 주마다 1개(5주) + 달마다 1개(12달)만 남김. 날짜 이름 폴더만 지운다
  restore_local(b, p) → 시험 위치(새 SQLite)에 로컬 원본 표를 다시 세움
  verify(b, con)      → 백업과 복원본을 행·속성·관계·근거·본문 단위로 대조
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import sqlite3

from . import now_iso
from .db import connect, tx

DEF_DIR = "~/.local/state/brain/backup"
REL_KEYS = {"관련 결정", "대체한 결정", "대체된 결정", "개정 대상", "개정 제안"}
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def bdir(c):
    return os.path.expanduser((c.get("backup") or {}).get("dir", DEF_DIR))


def snapshot(con):
    """로컬 원본 표 → dict(백업 본문). 결정·할 일·지식(조사·운영법·초안) 전 행: 속성·관계·근거·본문."""
    rows = {}
    for r in con.execute("SELECT * FROM records ORDER BY db, page_id"):
        d = dict(r)
        d["props"] = json.loads(d["props"] or "{}")
        rows.setdefault(r["db"], []).append(d)
    deleted = [dict(r) for r in con.execute("SELECT * FROM notion_deleted")]
    return {"made_at": now_iso(), "dbs": rows, "deleted": deleted,
            "counts": {db: len(v) for db, v in rows.items()},
            "bodies": sum(1 for v in rows.values() for x in v if x.get("body"))}


def make(con, c, day=None):
    day = day or datetime.date.today().isoformat()
    d = os.path.join(bdir(c), day)
    os.makedirs(d, exist_ok=True)
    snap = snapshot(con)
    txt = json.dumps(snap, ensure_ascii=False, indent=0)
    tmp = os.path.join(d, "records.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(txt)
    os.replace(tmp, os.path.join(d, "records.json"))
    dst_p = os.path.join(d, "record.db.tmp")
    if os.path.exists(dst_p):
        os.remove(dst_p)
    dst = sqlite3.connect(dst_p)
    try:
        con.backup(dst)
    finally:
        dst.close()
    os.replace(dst_p, os.path.join(d, "record.db"))
    man = {"made_at": snap["made_at"], "counts": snap["counts"], "bodies": snap["bodies"],
           "deleted": len(snap["deleted"]), "records_sha1": hashlib.sha1(txt.encode()).hexdigest()}
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return d, man


def prune(root, keep_daily=7, keep_weekly=5, keep_monthly=12):
    """남길 것: 최신 7개 · ISO 주마다 최신 1개(최근 5주) · 달마다 최신 1개(최근 12달). → (남김, 지움)."""
    if not os.path.isdir(root):
        return [], []
    days = sorted((x for x in os.listdir(root) if _DAY.match(x) and os.path.isdir(os.path.join(root, x))), reverse=True)
    keep = set(days[:keep_daily])
    weeks, months = {}, {}
    for x in days:
        dt = datetime.date.fromisoformat(x)
        weeks.setdefault(dt.isocalendar()[:2], x)
        months.setdefault((dt.year, dt.month), x)
    keep.update(sorted(weeks.values(), reverse=True)[:keep_weekly])
    keep.update(sorted(months.values(), reverse=True)[:keep_monthly])
    gone = [x for x in days if x not in keep]
    for x in gone:
        shutil.rmtree(os.path.join(root, x), ignore_errors=True)
    return sorted(keep, reverse=True), gone


def load(bpath):
    p = bpath if bpath.endswith(".json") else os.path.join(bpath, "records.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


COLS = ("page_id", "db", "display_id", "title", "axis", "status", "kind", "always_read", "review", "review_owner",
        "review_date", "record_key", "props", "body", "notion_page_id", "source", "created_at", "updated_at")


def restore_local(bpath, target_db):
    """시험 위치(새 SQLite)에 로컬 원본 표를 다시 세운다. 이미 있으면 거부(덮어쓰지 않음)."""
    if os.path.exists(target_db):
        raise FileExistsError(target_db)
    snap = load(bpath)
    con = connect(target_db)
    n = 0
    with tx(con):
        for db, rows in snap["dbs"].items():
            for r in rows:
                vals = [json.dumps(r["props"], ensure_ascii=False) if k == "props" else r.get(k) for k in COLS]
                con.execute("INSERT INTO records(%s) VALUES(%s)" % (",".join(COLS), ",".join("?" * len(COLS))), vals)
                n += 1
        for d in snap["deleted"]:
            con.execute("INSERT INTO notion_deleted(page_id,db,title,props,deleted_at,last_seen) VALUES(?,?,?,?,?,?)",
                        (d["page_id"], d["db"], d["title"], d["props"], d["deleted_at"], d["last_seen"]))
    return con, n


def verify(bpath, con):
    """백업 ↔ 복원본 대조(행·속성·관계·근거·본문). 관계는 표시 ID 가 복원본 안에 있어야 이어진 것. → 보고 dict."""
    snap = load(bpath)
    rep = {"rows": 0, "rows_ok": 0, "props_diff": [], "missing": [], "relations": 0, "relations_ok": 0,
           "relations_dangling": [], "evidence": 0, "evidence_ok": 0, "bodies": 0, "bodies_ok": 0}
    have = {r["page_id"]: dict(r) for r in con.execute("SELECT * FROM records")}
    for db, rows in snap["dbs"].items():
        for r in rows:
            rep["rows"] += 1
            got = have.get(r["page_id"])
            if not got:
                rep["missing"].append(r["page_id"])
                continue
            gp = json.loads(got["props"] or "{}")
            same_cols = all(got.get(k) == r.get(k) for k in COLS if k not in ("props",))
            if gp != r["props"] or not same_cols:
                rep["props_diff"].append(r["page_id"])
            else:
                rep["rows_ok"] += 1
            for k in REL_KEYS:
                v = r["props"].get(k)
                if isinstance(v, list):
                    for u in v:
                        rep["relations"] += 1
                        if u in have and gp.get(k) == v:
                            rep["relations_ok"] += 1
                        else:
                            rep["relations_dangling"].append((r["page_id"], k, u))
            if r["props"].get("근거"):
                rep["evidence"] += 1
                if gp.get("근거") == r["props"]["근거"]:
                    rep["evidence_ok"] += 1
            if r.get("body"):
                rep["bodies"] += 1
                if got.get("body") == r["body"]:
                    rep["bodies_ok"] += 1
    rep["ok"] = (not rep["missing"] and not rep["props_diff"] and rep["relations"] == rep["relations_ok"]
                 and rep["evidence"] == rep["evidence_ok"] and rep["bodies"] == rep["bodies_ok"])
    return rep
