"""백업 보관본(야간) + 복원. 결정·할 일·지식 초안의 원본은 로컬 SQLite 라 이 백업이 유일한 사본이다.

  make(con, c)        → <backup.dir>/<YYYY-MM-DD>/{records.json, record.db, manifest.json}
                        records.json = 로컬 원본 전 행(속성·관계·근거·본문). 세 파일은 같은 SQLite 스냅샷에서 만들어 한 번에 공개
                        record.db    = SQLite 통째(sqlite3 backup API — 대기열·처리 지점·변경 로그·후보까지)
  prune(dir)          → 최근 7일 + 주마다 1개(5주) + 달마다 1개(12달)만 남김. 날짜 이름 폴더만 지운다
  restore_local(b, p) → 시험 위치(새 SQLite)에 로컬 원본 표를 다시 세움(명세와 안 맞는 백업은 거부)
  verify(b, con)      → 명세 지문·건수와, 백업과 복원본을 행·속성·관계·근거·본문·삭제 이력 단위로 양방향 대조.
                        명세·지문이 없는 옛 형식은 fingerprint="없음"으로 알리고 복원은 그대로 한다
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time

from . import now_iso
from .db import connect, tx

DEF_DIR = "~/.local/state/brain/backup"
REL_KEYS = {"관련 결정", "대체한 결정", "대체된 결정", "개정 대상", "개정 제안"}
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STAGE = re.compile(r"^\..+\.(new|old)-")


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
    """SQLite 스냅샷 한 개에서 records.json·명세를 만들고, 완성한 세대 폴더를 한 번에 공개한다."""
    day = day or datetime.date.today().isoformat()
    root = bdir(c)
    d = os.path.join(root, day)
    os.makedirs(root, exist_ok=True)
    stage = tempfile.mkdtemp(prefix=".%s.new-" % day, dir=root)
    try:
        db_p = os.path.join(stage, "record.db")
        dst = sqlite3.connect(db_p)
        try:
            con.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")  # 백업 DB 는 -wal·-shm 없이 파일 하나로 둔다
            dst.row_factory = sqlite3.Row
            snap = snapshot(dst)
        finally:
            dst.close()
        for ext in ("-wal", "-shm"):  # 전환 뒤 남는 빈 보조 파일
            if os.path.exists(db_p + ext):
                os.remove(db_p + ext)
        txt = json.dumps(snap, ensure_ascii=False, indent=0)
        with open(os.path.join(stage, "records.json"), "w", encoding="utf-8") as f:
            f.write(txt)
        man = {"made_at": snap["made_at"], "counts": snap["counts"], "bodies": snap["bodies"],
               "deleted": len(snap["deleted"]), "records_sha1": hashlib.sha1(txt.encode()).hexdigest()}
        with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=1)
        old = None
        if os.path.lexists(d):
            old = tempfile.mkdtemp(prefix=".%s.old-" % day, dir=root)
            os.rename(d, os.path.join(old, "prev"))
        try:
            os.rename(stage, d)
        except OSError:
            if old:
                os.rename(os.path.join(old, "prev"), d)
            raise
        if old:
            shutil.rmtree(old, ignore_errors=True)
        _drop_stale(root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return d, man


def _drop_stale(root, max_age=3600):
    """중단된 백업이 남긴 작업 폴더를 지운다(한 시간 넘은 것만)."""
    for x in os.listdir(root):
        p = os.path.join(root, x)
        if _STAGE.match(x) and os.path.isdir(p) and time.time() - os.path.getmtime(p) > max_age:
            shutil.rmtree(p, ignore_errors=True)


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


def _paths(bpath):
    p = bpath if bpath.endswith(".json") else os.path.join(bpath, "records.json")
    return p, os.path.join(os.path.dirname(p), "manifest.json")


def load(bpath):
    with open(_paths(bpath)[0], encoding="utf-8") as f:
        return json.load(f)


def check_manifest(bpath):
    """백업 자체가 명세와 맞는지 본다. → (지문 상태 "일치"|"없음"|"불일치", 문제 목록).
    명세나 지문이 없는 옛 형식은 "없음"으로 알리고 문제로 세지 않는다."""
    jp, mp = _paths(bpath)
    with open(jp, "rb") as f:
        raw = f.read()
    try:
        snap = json.loads(raw.decode("utf-8"))
        counts = {db: len(v) for db, v in snap["dbs"].items()}
        deleted = len(snap["deleted"])
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return "손상", ["records.json 을 읽을 수 없음: %s: %s" % (type(e).__name__, e)]
    try:
        with open(mp, encoding="utf-8") as f:
            man = json.load(f)
        if not isinstance(man, dict):
            raise ValueError("명세가 객체가 아님")
    except FileNotFoundError:
        return "없음", []
    except ValueError as e:
        return "손상", ["manifest.json 이 비었거나 깨짐: %s" % e]
    problems = []
    status = "없음"
    if man.get("records_sha1"):
        status = "일치" if hashlib.sha1(raw).hexdigest() == man["records_sha1"] else "불일치"
        if status == "불일치":
            problems.append("records.json 지문이 명세와 다름")
    if "counts" in man and man["counts"] != counts:
        problems.append("행 수가 명세와 다름 %s != %s" % (counts, man["counts"]))
    if "deleted" in man and man["deleted"] != deleted:
        problems.append("삭제 이력 수가 명세와 다름")
    return status, problems


COLS = ("page_id", "db", "display_id", "title", "axis", "status", "kind", "always_read", "review", "review_owner",
        "review_date", "record_key", "props", "body", "notion_page_id", "source", "created_at", "updated_at")


def restore_local(bpath, target_db):
    """시험 위치(새 SQLite)에 로컬 원본 표를 다시 세운다. 이미 있으면 거부(덮어쓰지 않음)."""
    if os.path.exists(target_db):
        raise FileExistsError(target_db)
    _, problems = check_manifest(bpath)
    if problems:
        raise ValueError("백업이 명세와 맞지 않아 복원하지 않음: " + "; ".join(problems))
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
    fingerprint, problems = check_manifest(bpath)
    if fingerprint == "손상":
        return {"ok": False, "fingerprint": fingerprint, "manifest_problems": problems}
    snap = load(bpath)
    rep = {"fingerprint": fingerprint, "manifest_problems": problems, "extra": [], "deleted_missing": [],
           "deleted_extra": [], "rows": 0, "rows_ok": 0, "props_diff": [], "missing": [], "relations": 0, "relations_ok": 0,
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
    wanted = {r["page_id"] for rows in snap["dbs"].values() for r in rows}
    rep["extra"] = sorted(set(have) - wanted)
    old = {d["page_id"] for d in snap["deleted"]}
    now = {r["page_id"] for r in con.execute("SELECT page_id FROM notion_deleted")}
    rep["deleted_missing"], rep["deleted_extra"] = sorted(old - now), sorted(now - old)
    rep["ok"] = (not problems and not rep["extra"] and not rep["deleted_missing"] and not rep["deleted_extra"]
                 and not rep["missing"] and not rep["props_diff"] and rep["relations"] == rep["relations_ok"]
                 and rep["evidence"] == rep["evidence_ok"] and rep["bodies"] == rep["bodies_ok"])
    return rep
