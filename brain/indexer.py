"""index: 소스 수집 → data/index.json, data/chunks.jsonl, data/INDEX.md"""
import glob
import json
import os
import re
import time
from contextlib import contextmanager

from . import DATA, expand, load_config, short
from .text import chunk_lines, headings, parse_frontmatter


def _mem_axis(dirname):
    s = dirname
    if s.startswith("-Users-dev-"):
        s = s[len("-Users-dev-"):]
    elif s == "-Users-dev":
        s = "~"
    return "memory:" + s


def collect(cfg):
    """[(path, axis)] — 원본은 읽기만 한다."""
    skip = set(cfg["exclude_dirs"])
    out, seen = [], set()

    def add(p, axis):
        rp = os.path.realpath(p)
        if rp not in seen and os.path.isfile(p):
            seen.add(rp)
            out.append((p, axis))

    for r in cfg["roots"]:
        base = expand(r["path"])
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in skip and not d.startswith(".")]
            for fn in sorted(fns):
                if fn.endswith(".md"):
                    add(os.path.join(dp, fn), r["axis"])
    for f in cfg["files"]:
        add(expand(f["path"]), f["axis"])
    rd = expand(cfg.get("rules_dir", ""))
    if rd and os.path.isdir(rd):
        for p in sorted(glob.glob(os.path.join(rd, "*.md"))):
            add(p, "global")
    ex = re.compile(cfg.get("memory_exclude_dir_regex") or r"(?!x)x")
    for md in sorted(glob.glob(expand(cfg["memory_glob"]))):
        dn = os.path.basename(os.path.dirname(md))
        if ex.search(dn):
            continue
        for p in sorted(glob.glob(os.path.join(md, "*.md"))):
            add(p, _mem_axis(dn))
    return out


@contextmanager
def index_lock():
    """data/.index.lock 배타 잠금(비차단). 이미 잠겨 있으면 False 를 내주고 즉시 반환."""
    import fcntl
    os.makedirs(DATA, exist_ok=True)
    f = open(os.path.join(DATA, ".index.lock"), "w")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        f.close()


def atomic_write(path, text):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def build(cfg=None, embed=False, log=None):
    """잠겨 있으면(다른 index 가 실행 중) {"skipped": "locked"} 를 즉시 반환."""
    with index_lock() as got:
        if not got:
            return {"skipped": "locked"}
        return _build(cfg, embed, log)


def _build(cfg=None, embed=False, log=None):
    cfg = cfg or load_config()
    t0 = time.time()
    records, chunks = [], []
    for path, axis in collect(cfg):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            st = os.stat(path)
        except OSError:
            continue
        lines = text.split("\n")
        fm, _ = parse_frontmatter(text)
        hs = headings(lines)
        h1 = next((h[2] for h in hs if h[1] == 1), "")
        title = fm.get("name") or h1 or os.path.basename(path)
        rec = {
            "path": path, "axis": axis, "title": title,
            "description": fm.get("description", ""), "type": fm.get("type", ""),
            "mtime": st.st_mtime, "size": st.st_size, "lines": len(lines),
            "big": st.st_size > cfg["max_file_bytes"],
            "headings": [list(h) for h in hs],
        }
        records.append(rec)
        for s, e, h, t in chunk_lines(lines, cfg["chunk_max_lines"], title):
            chunks.append({"path": path, "axis": axis, "start": s, "end": e,
                           "heading": h, "mtime": st.st_mtime, "text": t})
    recs = record_chunks(cfg)
    chunks.extend(recs)
    os.makedirs(DATA, exist_ok=True)
    atomic_write(os.path.join(DATA, "index.json"),
                 json.dumps({"generated": time.time(), "records": records}, ensure_ascii=False))
    atomic_write(os.path.join(DATA, "chunks.jsonl"),
                 "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
    md = render_index_md(records, cfg["index_md_max_lines"])
    atomic_write(os.path.join(DATA, "INDEX.md"), md)
    res = {"files": len(records), "chunks": len(chunks), "records": len(recs), "sec": time.time() - t0,
           "index_md_lines": md.count("\n")}
    if embed:  # 임베딩 실패(ollama 꺼짐 등)가 색인 자체를 깨뜨리지 않게
        try:
            from .embed import sync
            # 기록 원본 조각은 기본으로 임베딩하지 않는다(처리 부담 — 켜려면 config embed.records=true). 검색은 BM25 로 잡힌다
            emb = chunks if cfg.get("embed", {}).get("records") else [c for c in chunks if not c["path"].startswith("rec:")]
            res["embed"] = sync(emb, cfg, log=log)
        except Exception as e:
            res["embed_error"] = "%s: %s" % (type(e).__name__, e)
    return res


RECORD_NAME = {"decision": "결정", "todo": "할 일", "note": "지식"}
RECORD_SKIP = {"기록 키", "원문 생략", "date:검토 올린 날:is_datetime", "date:날짜:is_datetime",
               "date:GitHub 조회 시각:is_datetime", "표시 ID", "마지막 편집"}


def record_chunks(cfg):
    """기록 체계 로컬 원본 표(결정·할 일·지식 조사·운영법·초안)를 검색 조각으로. 표가 없으면 빈 목록(색인은 안 깨짐).
    path = rec:<db>/<표시 ID> · heading = 'DEC-12 제목' · indexed_at = 그 행이 마지막으로 바뀐 시각."""
    try:
        import sqlite3
        from .record import cfg as rcfg
        dbp = rcfg()["db"]
        if not os.path.exists(dbp):
            return []
        con = sqlite3.connect("file:%s?mode=ro" % dbp, uri=True, timeout=5)
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute("SELECT * FROM records")]
        con.close()
    except Exception:
        return []
    from .record import parse_ts
    out = []
    for r in rows:
        try:
            props = json.loads(r["props"] or "{}")
        except ValueError:
            props = {}
        lines = []
        for k, v in props.items():
            if k in RECORD_SKIP or v in ("", None, [], "__NO__"):
                continue
            if isinstance(v, list):
                v = ", ".join(str(x) for x in v)
            lines.append("%s: %s" % (k, v))
        t = parse_ts(r.get("updated_at"))
        out.append({"path": "rec:%s/%s" % (r["db"], r["page_id"]), "axis": "기록", "start": 0, "end": 0,
                    "heading": "%s %s" % (r["display_id"], r.get("title") or ""),
                    "mtime": t.timestamp() if t else 0, "text": "\n".join(lines),
                    "indexed_at": r.get("updated_at"), "record": {"db": RECORD_NAME.get(r["db"], r["db"]),
                                                                  "id": r["display_id"], "status": r.get("status"),
                                                                  "axis": r.get("axis")}})
    return out


_KEY = re.compile(r"(인계|PLAN|README|CLAUDE|결정|운영법|_규칙|INDEX|POLICY)", re.I)


def _oneline(r):
    d = (r["description"] or r["title"]).replace("\n", " ")
    return "- %s — %s%s" % (short(r["path"]), d[:90], " [큰 파일:청크로만]" if r["big"] else "")


def render_index_md(records, max_lines):
    by_axis = {}
    for r in records:
        by_axis.setdefault(r["axis"], []).append(r)
    mem = {a: rs for a, rs in by_axis.items() if a.startswith("memory:")}
    other = {a: rs for a, rs in by_axis.items() if not a.startswith("memory:")}

    def build_lines(key_limit, sub_sample):
        L = ["# 세컨드 브레인 INDEX (자동 생성 — 직접 고치지 마라)",
             "검색: `bin/brain search \"질문\"` → 출력 줄 범위만 Read(offset/limit).", ""]
        for axis in sorted(other):
            rs = other[axis]
            L.append("## %s (%d개)" % (axis, len(rs)))
            keys = [r for r in rs if _KEY.search(os.path.basename(r["path"])) or os.path.basename(os.path.dirname(r["path"])) == "HANDOFF"]
            keys.sort(key=lambda r: -r["mtime"])
            shown = keys[:key_limit]
            for r in sorted(shown, key=lambda r: r["path"]):
                L.append(_oneline(r))
            rest = [r for r in rs if r not in shown]
            groups = {}
            for r in rest:
                rel = r["path"]
                parts = short(rel).split("/")
                # ~/Developer/<axis>/<sub>/... → <axis>/<sub>/
                g = "/".join(parts[:4]) + "/" if len(parts) > 4 else "/".join(parts[:-1]) + "/"
                groups.setdefault(g, []).append(r)
            for g in sorted(groups):
                rs2 = sorted(groups[g], key=lambda r: -r["mtime"])
                ex = "; ".join((x["title"] or "")[:28] for x in rs2[:sub_sample])
                L.append("- %s (%d개) — %s" % (g, len(rs2), ex))
            L.append("")
        L.append("## 메모리 (폴더별 묶음 — auto-memory, 폴더 간 중복은 `dupes`)")
        for axis in sorted(mem):
            rs = [r for r in mem[axis] if os.path.basename(r["path"]) != "MEMORY.md"]
            types = {}
            for r in rs:
                types[r["type"] or "?"] = types.get(r["type"] or "?", 0) + 1
            ts = ",".join("%s%d" % (k, v) for k, v in sorted(types.items()))
            ex = ", ".join(os.path.basename(r["path"])[:-3] for r in
                           sorted(rs, key=lambda r: -r["mtime"])[:4])
            L.append("- %s (%d개: %s) — %s%s" % (axis, len(rs), ts, ex, " …" if len(rs) > 4 else ""))
        return L

    for kl, ss in ((40, 4), (25, 3), (15, 2), (8, 1), (4, 0), (0, 0)):
        L = build_lines(kl, ss)
        if len(L) <= max_lines:
            break
    if len(L) > max_lines:
        L = L[:max_lines - 1] + ["- … (잘림)"]
    return "\n".join(L) + "\n"
