"""index: 소스 수집 → data/documents-<세대>/ 의 index.json·chunks.jsonl·INDEX.md. 다 만든 세대만 data/documents.json 이 가리킨다."""
import glob
import hashlib
import json
import os
import re
import time
import uuid
import shutil
import sqlite3
import zlib
from array import array
from collections import defaultdict
from contextlib import closing, contextmanager, nullcontext

from . import DATA, HOME_PROJECT, expand, load_config, short
from .claude_app import DOC_NAME, export_doc_names
from .text import (LEGACY_TERMS_FILE, TERMS_FILE, TERMS_VERSION, chunk_lines, chunk_terms, headings,
                   pack_term_numbers, parse_frontmatter, split_to_budget)

# 문서 세대별 낮 변환 완료 표시. 새 문서 세대로 복사하지 않는다.
DAYTIME_DOCS_COMPLETE = 'daytime_docs_complete'


def _mem_axis(dirname):
    s = dirname
    if s.startswith(HOME_PROJECT + "-"):
        s = s[len(HOME_PROJECT) + 1:]
    elif s == HOME_PROJECT:
        s = "~"
    return "memory:" + s


def _inside(rp, root):
    return rp == root or rp.startswith(root.rstrip(os.sep) + os.sep)


def collect(cfg, outside=None):
    """[(path, axis)] — 원본은 읽기만 한다. 폴더에서 모은 파일의 실제 위치(링크 해석 후)가 그 폴더 밖이면 뺀다.
    뺀 경로는 outside 목록에 담는다. 설정에 적은 경로 자체(폴더·files)가 링크인 것은 명시 허용이다."""
    skip = set(cfg["exclude_dirs"])
    out, seen = [], set()
    app_export = cfg.get("claude_app_export")
    # 설정된 raw와 같은 폴더의 docs_md만 생성 사본으로 본다.
    app_docs = None
    if app_export:
        parent = os.path.dirname(os.path.normpath(expand(app_export)))
        app_docs = os.path.realpath(os.path.join(parent, "docs_md"))
    app_names, app_checked = None, False

    def stale_app_doc(p, rp):
        nonlocal app_names, app_checked
        if app_docs is None:
            return False
        for parent, name in ((os.path.realpath(os.path.dirname(p)), os.path.basename(p)), os.path.split(rp)):
            if parent == app_docs and DOC_NAME.fullmatch(name):
                if not app_checked:
                    app_names = export_doc_names(app_export)
                    app_checked = True
                if app_names is not None and name not in app_names:
                    return True
        return False

    def add(p, axis, root=None):
        rp = os.path.realpath(p)
        if root is not None and not _inside(rp, os.path.realpath(root)):
            if outside is not None and os.path.isfile(p):
                outside.append(p)
            return
        if rp not in seen and os.path.isfile(p) and not stale_app_doc(p, rp):
            seen.add(rp)
            out.append((p, axis))

    for r in cfg["roots"]:
        base = expand(r["path"])
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in skip and not d.startswith(".")]
            for fn in sorted(fns):
                if fn.endswith(".md"):
                    add(os.path.join(dp, fn), r["axis"], base)
    for f in cfg["files"]:
        add(expand(f["path"]), f["axis"])
    rd = expand(cfg.get("rules_dir", ""))
    if rd and os.path.isdir(rd):
        for p in sorted(glob.glob(os.path.join(rd, "*.md"))):
            add(p, "global", rd)
    ex = re.compile(cfg.get("memory_exclude_dir_regex") or r"(?!x)x")
    for md in sorted(glob.glob(expand(cfg["memory_glob"]))):
        dn = os.path.basename(os.path.dirname(md))
        if ex.search(dn):
            continue
        for p in sorted(glob.glob(os.path.join(md, "*.md"))):
            add(p, _mem_axis(dn), md)
    return out


@contextmanager
def index_lock():
    """data/.index.lock 배타 잠금(비차단). 이미 잠겨 있으면 False 를 내주고 즉시 반환."""
    import fcntl
    from .embed import private_makedirs, private_open
    private_makedirs(DATA)
    f = open(os.path.join(DATA, ".index.lock"), "w", opener=private_open)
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
    from .embed import private_open
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8", opener=private_open) as f:
        f.write(text)
    os.replace(tmp, path)


def _write_chunks(directory, chunks):
    rows = ''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in chunks)
    atomic_write(os.path.join(directory, 'chunks.jsonl'), rows)
    _write_terms(os.path.join(directory, TERMS_FILE), chunks, hashlib.sha256(rows.encode('utf-8')).hexdigest())


def _write_terms(path, chunks, digest):
    from .embed import private_open
    postings = defaultdict(lambda: array('I'))
    lengths, variants = [], {}

    def add(chunk):
        i = len(lengths) // 3
        (body_len, body), (heading_len, heading), (name_len, name) = chunk_terms(chunk)
        lengths.extend((body_len, heading_len, name_len))
        for word in body.keys() | heading.keys() | name.keys():
            postings[word].extend((i, body[word], heading[word], name[word]))

    for chunk in chunks:
        add(chunk)
    for i, chunk in enumerate(chunks):
        if chunk['path'].startswith('rec:'):
            current = (chunk.get('record') or {}).get('current_text')
            if current is not None and current != chunk['text']:
                variants[i] = len(lengths) // 3
                add(dict(chunk, text=current))
    tmp = '%s.tmp.%s' % (path, uuid.uuid4().hex)
    os.close(private_open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
    try:
        with closing(sqlite3.connect(tmp)) as con, con:
            con.executescript('CREATE TABLE snapshot(version, digest, lengths, variants);'
                              'CREATE TABLE postings(word TEXT PRIMARY KEY, hits BLOB) WITHOUT ROWID;')
            con.execute('INSERT INTO snapshot VALUES(?, ?, ?, ?)',
                        (TERMS_VERSION, digest, pack_term_numbers(lengths), json.dumps(variants)))
            con.executemany('INSERT INTO postings VALUES(?, ?)',
                            ((word, zlib.compress(pack_term_numbers(postings[word]), level=1))
                             for word in sorted(postings)))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def build(cfg=None, embed=False, log=None, *, daytime=False, record_db=None):
    """잠겨 있으면(다른 index 가 실행 중) {"skipped": "locked"} 를 즉시 반환."""
    with index_lock() as got:
        if not got:
            return {"skipped": "locked"}
        result = _build(cfg, embed, log, record_db=record_db)
        if daytime and result.get('embed', {}).get('pending'):
            result['embed'].update(skipped='밀린 문서 조각 %d개 · 야간 처리 대기' % result['embed']['pending'])
        return result


def _build(cfg=None, embed=False, log=None, *, record_db=None):
    cfg = cfg or load_config()
    t0 = time.time()
    records, chunks = [], []
    unreadable, outside = 0, []
    for path, axis in collect(cfg, outside):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            st = os.stat(path)
        except OSError:
            unreadable += 1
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
            c = {"path": path, "axis": axis, "start": s, "end": e,
                 "heading": h, "mtime": st.st_mtime, "text": t}
            if cfg.get('splitter_version', 1) == 2:
                from .embed import clean_body, embed_text
                c['doc_start_char'] = sum(len(line) + 1 for line in lines[:s - 1])
                parts = split_to_budget(c, cfg)
                if not parts:
                    raise ValueError('문서 분할 누락')
                if len(parts) > 1 or 'body_start_char' in parts[0]:
                    end = 0
                    body = clean_body(t)
                    for p in parts:
                        a, b = p['body_start_char'], p['body_end_char']
                        if a > end or b <= a or b > len(body) or p['text'] != body[a:b]:
                            raise ValueError('문서 분할 범위 오류')
                        end = max(end, b)
                    if end != len(body):
                        raise ValueError('문서 분할 덮임 누락')
                for p in parts:
                    embed_text(p, cfg)
                chunks.extend(parts)
            else:
                chunks.append(c)
    recs = record_chunks(cfg, db=record_db)
    chunks.extend(recs)
    _restrict_document_files(DATA)
    if cfg.get('splitter_version', 1) == 2:
        result = _publish_v2(records, chunks, recs, cfg, embed, log, t0)
        result['unreadable_files'] = unreadable
        result['outside_root_files'] = len(outside)
        if unreadable and log:
            log("읽을 수 없어 건너뛴 문서 %d개" % unreadable)
        if outside and log:
            log("폴더 밖을 가리키는 링크라 색인하지 않은 문서 %d개" % len(outside))
        return result
    atomic_write(os.path.join(DATA, "index.json"),
                 json.dumps({"generated": time.time(), "records": records}, ensure_ascii=False))
    _write_chunks(DATA, chunks)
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
    if os.path.exists(os.path.join(DATA, 'documents.json')):
        publish_documents(dict(generation='.', splitter_version=1))
    return res


def document_generation(data=None):
    data = data or DATA
    try:
        with open(os.path.join(data, 'documents.json'), encoding='utf-8') as f:
            pointer = json.load(f)
        generation = pointer['generation']
        if generation != '.' and os.path.basename(generation) != generation:
            raise ValueError('문서 세대 경로 오류')
        return os.path.join(data, generation)
    except FileNotFoundError:
        return data


def _restrict_document_files(directory):
    from .embed import private_makedirs, restrict_files, restrict_store_files
    private_makedirs(directory)
    restrict_files(os.path.join(directory, name) for name in
                   ('chunks.jsonl', 'index.json', 'INDEX.md', TERMS_FILE, LEGACY_TERMS_FILE))
    restrict_store_files(os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json'))


def publish_documents(pointer):
    old = os.path.join(DATA, 'documents.json')
    if os.path.exists(old):
        with open(old, encoding='utf-8') as f:
            atomic_write(old + '.previous', f.read())
    atomic_write(old, json.dumps(pointer))
    keep = {pointer['generation']}
    if os.path.exists(old + '.previous'):
        with open(old + '.previous', encoding='utf-8') as f:
            keep.add(json.load(f)['generation'])
    for path in glob.glob(os.path.join(DATA, 'documents-*')):
        if os.path.isdir(path):
            if os.path.basename(path) in keep:
                _restrict_document_files(path)
            else:
                shutil.rmtree(path)


def embed_documents(cfg, log=None, all_pending=False, *, deadline=None, daytime=False):
    from .text import read_document_chunks
    # CLI는 이미 색인 잠금을 잡고, 작업자 단계는 여기서 잡는다.
    with (nullcontext(True) if deadline is None else index_lock()) as got:
        if not got:
            return dict(new=0, skipped='locked')
        directory = document_generation()
        if deadline is not None and not os.path.exists(os.path.join(directory, 'chunks.jsonl')):
            return dict(new=0, pending=0)
        _restrict_document_files(directory)
        chunks = read_document_chunks(directory)
        if any(c.get('input_version') != 'docs-v2' for c in chunks if not c['path'].startswith('rec:')):
            raise ValueError('먼저 brain index로 문서 v2 재분할 필요')
        # 문서는 그대로 두고 벡터 매니페스트만 원자적으로 공개한다.
        result = _embed_document_vectors(chunks, cfg, directory, log, all_pending, deadline=deadline)
        if daytime and result.get('pending') == 0 and not result.get('error'):
            atomic_write(os.path.join(directory, DAYTIME_DOCS_COMPLETE), '')
        return result


def _embed_document_vectors(chunks, cfg, directory, log, all_pending=False, *, deadline=None, background=False):
    from .embed import sync
    options = {}
    errors = []
    background = background or deadline is not None
    if not all_pending or deadline is not None:
        from .record.semantic import _request
        deadline = time.monotonic() + 10 if deadline is None else deadline

        def bounded_embed(texts):
            remaining = deadline - time.monotonic()
            if remaining <= .05:
                return None
            try:
                vectors = _request(texts, cfg, max(.001, remaining - .01))
            except TimeoutError:
                return None
            except Exception as error:
                if not background:
                    raise
                errors.append('%s: %s' % (type(error).__name__, error))
                return None
            return vectors if time.monotonic() <= deadline else None

        options.update(embed_fn=bounded_embed, batch=8, max_new=None if all_pending else 16)
    result = sync([c for c in chunks if not c['path'].startswith('rec:')], cfg,
                  vec_path=os.path.join(directory, 'vectors.f32'),
                  meta_path=os.path.join(directory, 'vectors_meta.json'),
                  input_version='docs-v2', retain_previous=True,
                  manifest={'splitter_version': 2}, log=log, keep_stale=True, **options)
    if errors:
        result['error'] = errors[0]
    return result


def _publish_v2(records, chunks, recs, cfg, embed, log, t0):
    from .embed import load_store
    generation = 'documents-' + uuid.uuid4().hex
    directory = os.path.join(DATA, generation)
    os.mkdir(directory, 0o700)
    previous = document_generation()
    if os.path.isdir(previous):
        _restrict_document_files(previous)
    mp = os.path.join(directory, 'vectors_meta.json')
    old = load_store(os.path.join(previous, 'vectors.f32'), os.path.join(previous, 'vectors_meta.json'))
    if old:
        old_file = old.get('file', 'vectors.f32')
        shutil.copy2(os.path.join(previous, old_file), os.path.join(directory, old_file))
        shutil.copy2(os.path.join(previous, 'vectors_meta.json'), mp)
    res = dict(files=len(records), chunks=len(chunks), records=len(recs), sec=time.time() - t0)
    if embed:
        try:
            res['embed'] = _embed_document_vectors(chunks, cfg, directory, log, background=True)
            if res['embed'].get('error'):
                res['embed_error'] = res['embed']['error']
        except Exception as error:
            res['embed_error'] = '%s: %s' % (type(error).__name__, error)
    for c in chunks:
        if not c['path'].startswith('rec:'):
            c['document_generation'] = directory
    md = render_index_md(records, cfg['index_md_max_lines'])
    _write_chunks(directory, chunks)
    atomic_write(os.path.join(directory, 'index.json'), json.dumps(dict(generated=time.time(), records=records, splitter_version=2)))
    atomic_write(os.path.join(directory, 'INDEX.md'), md)
    publish_documents(dict(generation=generation, splitter_version=2))
    res.update(index_md_lines=md.count('\n'), generation=generation)
    return res


RECORD_NAME = {"decision": "결정", "todo": "할 일", "note": "지식"}
RECORD_SKIP = {"기록 키", "원문 생략", "date:검토 올린 날:is_datetime", "date:날짜:is_datetime",
               "date:GitHub 조회 시각:is_datetime", "표시 ID", "마지막 편집"}


def record_chunks(cfg, strict=False, *, db=None):
    """기록 체계 로컬 원본 표(결정·할 일·지식 조사·운영법·초안)를 검색 조각으로. 표가 없으면 빈 목록(색인은 안 깨짐).
    strict=True 는 운영 검색용: DB 누락·읽기·props 파싱 실패를 예외로 전달한다.
    path = rec:<db>/<표시 ID> · heading = 'DEC-12 제목' · indexed_at = 그 행이 마지막으로 바뀐 시각."""
    try:
        import sqlite3
        from .record import cfg as rcfg
        dbp = rcfg()["db"] if db is None else db
        if not os.path.exists(dbp):
            if strict:
                raise FileNotFoundError("최신 기록 DB 없음")
            return []
        con = sqlite3.connect("file:%s?mode=ro" % dbp, uri=True, timeout=5)
        try:
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute("SELECT * FROM records")]
        finally:
            con.close()
    except Exception:
        if strict:
            raise
        return []
    from .record import parse_ts
    from .record.rows import current_search_body
    out = []
    for r in rows:
        try:
            props = json.loads(r["props"] or "{}")
            if not isinstance(props, dict):
                raise ValueError("기록 props는 객체여야 함")
        except ValueError:
            if strict:
                raise
            props = {}
        lines = []
        for k, v in props.items():
            if k in RECORD_SKIP or v in ("", None, [], "__NO__"):
                continue
            if isinstance(v, list):
                v = ", ".join(str(x) for x in v)
            lines.append("%s: %s" % (k, v))
        t = parse_ts(r.get("updated_at"))
        history = "\n".join(lines)
        current = current_search_body(r, props) if r.get("status") == "일부 대체" else history
        out.append({"path": "rec:%s/%s" % (r["db"], r["page_id"]), "axis": "기록", "start": 0, "end": 0,
                    "heading": "%s %s" % (r["display_id"], r.get("title") or ""),
                    "mtime": t.timestamp() if t else 0, "text": history,
                    "indexed_at": r.get("updated_at"), "record": {"db": RECORD_NAME.get(r["db"], r["db"]),
                                                                  "id": r["display_id"], "status": r.get("status"),
                                                                  "raw_db": r["db"], "props": props,
                                                                  "current_text": current, "history_text": history,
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
