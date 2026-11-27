"""현재 기록 full-v1/검색 문장 context 투영 별도 저장소. DB는 읽기만 한다."""
import fcntl
import json
import os
import re
import sqlite3
import time
from array import array

from .. import load_config
from ..embed import (_validate_vectors, load_store, ollama_embed, private_makedirs, private_open,
                     restrict_store_files, save_store, sync, text_hash)
from . import cfg as record_cfg
from .rows import current_search_body, is_active, search_sentence
from .usage import retro_unconfirmed_ids

INPUT_VERSION = "full-v1"
PROJECTION_VERSION = "proj-v3-search-text"
PROJECTIONS = ('title', 'body', 'context')
_STORE_CACHE = None


def _file_stamp(path):
    s = os.stat(path)
    return s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def options(cfg):
    return dict(vectors=True, vector_dir="~/.local/state/brain/record_vectors") | cfg.get("record", {})


def input_version(cfg):
    return options(cfg).get('vector_input_version', INPUT_VERSION)


def projection_enabled(cfg):
    rc = options(cfg)
    return (rc['vectors'] and rc.get('inject_mode', 'semantic') == 'semantic' and
            rc.get('inject_candidate', 'B') == 'W')


def projection_config(cfg):
    """명시한 별도 경로에서만 현재 투영판을 연다. 기본 full-v1 경로는 보존한다."""
    rc = options(cfg)
    path = rc.get('projection_vector_dir')
    if not path or os.path.realpath(os.path.expanduser(path)) == os.path.realpath(os.path.expanduser(rc['vector_dir'])):
        raise ValueError('projection_vector_dir는 full-v1과 다른 경로 필요')
    return dict(cfg, record=dict(rc, vector_dir=path, vector_input_version=PROJECTION_VERSION))


def axis_label(r, mode='none', axis_hints=None):
    if mode not in ('none', 'short', 'full'):
        raise ValueError('ce_axis_label은 none/short/full이어야 함')
    if mode == 'none':
        return ''
    from . import DEFAULTS
    axis = r.get('axis') or r['props'].get('축') or ''
    hints = DEFAULTS['axis_hints'] if axis_hints is None else axis_hints
    hint = hints.get(axis) or axis
    label = re.split(r'[(（]', hint, maxsplit=1)[0].strip() if mode == 'short' else hint.strip()
    return '[' + (label or axis) + ']' if label or axis else ''


def projection_inputs(r, *, ce_axis_label='none', axis_hints=None):
    p = r['props']
    title = r.get('title') or ''
    body = current_search_body(r, p) or ''
    scope = '' if r.get('status') == '일부 대체' else p.get('적용 범위') or ''
    label = axis_label(r, ce_axis_label, axis_hints)
    context = '\n'.join(str(x) for x in
                        (label or r.get('axis') or p.get('축'), r.get('kind'), title, search_sentence(r, p), scope) if x)
    return dict(title=title, body=body, context=context)


def projection_rows(rows):
    out = []
    for r in rows:
        for name, text in projection_inputs(r).items():
            key = json.dumps([r['page_id'], name], ensure_ascii=False, separators=(',', ':'))
            out.append(dict(r, page_id=key, vector_text=text, input_hash=text_hash(text)))
    return out


def store_paths(cfg):
    base = os.path.expanduser(options(cfg)["vector_dir"])
    return os.path.join(base, "vectors.f32"), os.path.join(base, "manifest.json")


def load_record_store(cfg):
    global _STORE_CACHE
    vp, mp = store_paths(cfg)
    e = cfg.get("embed", {})
    model = e.get("model", "bge-m3")
    try:
        key = (vp, mp, model, e.get('model_id', model), input_version(cfg), _file_stamp(mp))
        if _STORE_CACHE and _STORE_CACHE[0] == key:
            _, cached, vector_path, stamp = _STORE_CACHE
            if _file_stamp(vector_path) == stamp:
                return cached
    except OSError:
        return None
    store = load_store(vp, mp, model=model, input_version=input_version(cfg), model_id=e.get("model_id", model))
    if not store:
        return None
    keys, fingerprints = store.get("row_keys", []), store.get("state_fingerprints", [])
    if len(keys) != len(store["hashes"]) or len(keys) != len(fingerprints) or len(set(keys)) != len(keys):
        return None
    if store["ids"] != [key + ":0-0" for key in keys]:
        return None
    fingerprint = text_hash(json.dumps(list(zip(keys, fingerprints, store["hashes"]))))
    if fingerprint != store.get("snapshot_fingerprint"):
        return None
    vector_path = os.path.join(os.path.dirname(vp), store['file']) if store.get('file') else vp
    try:
        if _file_stamp(mp) == key[-1]:
            _STORE_CACHE = (key, store, vector_path, _file_stamp(vector_path))
    except OSError:
        return None
    return store


def record_input(r):
    if 'vector_text' in r:
        return r['vector_text']
    p = r["props"]
    body = current_search_body(r, p)
    parts = [r.get("title") or "", body or ""]
    if r.get("status") != "일부 대체":
        parts.extend([p.get("원인") or ""] if r["db"] == "note" else
                     [p.get("적용 범위") or "", p.get("남은 범위") or ""])
    return "\n".join(str(s) for s in parts if s)


def project_row(r, skip=()):
    r = dict(r)
    p = r.get("props") or {}
    if isinstance(p, str):
        p = json.loads(p)
    if not isinstance(p, dict):
        raise ValueError("기록 props는 객체여야 함")
    r["props"] = p
    if r["db"] not in ("decision", "note") or not is_active(r, p) or current_search_body(r, p) is None:
        return None
    r["hook_eligible"] = not (r["db"] == "decision" and
                                 (r["page_id"] in skip or (r.get("kind") == "설정 변경" and r.get("status") == "미확정")))
    r["input_hash"] = text_hash(record_input(r))
    r["fingerprint"] = text_hash(json.dumps([r["page_id"], r.get("status"), p], sort_keys=True, ensure_ascii=False))
    return r


def record_vector_rows(con, cfg=None):
    skip = retro_unconfirmed_ids(con)
    out = []
    for row in con.execute("SELECT * FROM records ORDER BY page_id"):
        r = project_row(dict(row), skip)
        if r is not None:
            out.append(r)
    return out


def matching_rows(rows, store):
    if not store:
        return []
    mapping = dict(zip(store["row_keys"], store["hashes"]))
    if store.get('input_version') == PROJECTION_VERSION:
        return [r for r in rows if all(mapping.get(p['page_id']) == p['input_hash'] for p in projection_rows([r]))]
    return [r for r in rows if mapping.get(r["page_id"]) == r["input_hash"]]


def repair_rows(rows, cfg, embed_fn=None, *, deadline=None, clock=time.monotonic):
    """지정 행만 같은 프로세스에서 보완한다. 전체 대조 cursor는 옮기지 않는다."""
    if not options(cfg)['vectors']:
        return None
    if input_version(cfg) == PROJECTION_VERSION:
        rows = projection_rows(rows)
    if deadline is None:
        deadline = clock() + min(1.0, options(cfg).get('inject_deadline_sec', 1.0))
    def remaining():
        left = deadline - clock()
        if left <= 0:
            raise TimeoutError('repair_deadline')
        return left
    remaining()
    vp, mp = store_paths(cfg)
    private_makedirs(os.path.dirname(vp))
    with open(os.path.join(os.path.dirname(vp), 'writer.lock'), 'a', opener=private_open) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        restrict_store_files(vp, mp)
        old = load_record_store(cfg)
        model = cfg.get('embed', {}).get('model', 'bge-m3')
        model_id = cfg.get('embed', {}).get('model_id', model)
        keys = list(old['row_keys']) if old else []
        hashes = list(old['hashes']) if old else []
        fingerprints = list(old['state_fingerprints']) if old else []
        vecs = array('f', old['vecs']) if old else array('f')
        dim = (old['dim'] or None) if old else cfg.get('embed', {}).get('dim')
        mapping = {key: i for i, key in enumerate(keys)}
        by_hash = {h: i for i, h in enumerate(hashes)}
        updated = set()
        for row in rows:
            try:
                left = remaining()
                key, h = row['page_id'], row['input_hash']
                i = mapping.get(key)
                if i is not None and hashes[i] == h and fingerprints[i] == row['fingerprint']:
                    continue
                cached = by_hash.get(h)
                if cached is not None:
                    vector = vecs[cached * dim:(cached + 1) * dim]
                else:
                    texts = [record_input(row)]
                    vectors = embed_fn(texts) if embed_fn else ollama_embed(texts, cfg, timeout=left)
                    remaining()
                    if len(vectors) != 1:
                        raise ValueError('repair_count')
                    dim = _validate_vectors(vectors, dim)
                    vector = array('f', vectors[0])
                    _validate_vectors([vector], dim)
                if i is None:
                    i = len(keys)
                    mapping[key] = i
                    keys.append(key); hashes.append(h); fingerprints.append(row['fingerprint'])
                    vecs.extend(vector)
                else:
                    # 덮어쓴 위치를 이전 해시로 재사용하지 않는다.
                    if by_hash.get(hashes[i]) == i:
                        by_hash.pop(hashes[i])
                    hashes[i], fingerprints[i] = h, row['fingerprint']
                    vecs[i * dim:(i + 1) * dim] = vector
                by_hash[h] = i
                updated.add(key)
            except Exception:
                # 한 행의 모델/응답 실패가 다른 행의 의미 비교를 막지 않는다.
                if clock() >= deadline:
                    break
                continue
        if not updated:
            return old
        remaining()
        manifest = dict(cursor=old.get('cursor', 0) if old else 0,
                        pending=[key for key in (old or {}).get('pending', []) if key not in updated],
                        pending_hashes=[h for h in (old or {}).get('pending_hashes', []) if h not in by_hash],
                        row_keys=keys, state_fingerprints=fingerprints,
                        snapshot_fingerprint=text_hash(json.dumps(list(zip(keys, fingerprints, hashes)))))
        save_store(model, dim, [key + ':0-0' for key in keys], hashes, vecs, vp, mp,
                   retain_previous=True, input_version=input_version(cfg), model_id=model_id, manifest=manifest)
        return load_record_store(cfg)


def sync_records(con, cfg=None, embed_fn=None, log=None, max_new=None, batch=16):
    cfg = cfg or load_config()
    if not options(cfg)["vectors"]:
        return {"disabled": True, "new": 0}
    if con.in_transaction:
        raise RuntimeError("기록 commit 뒤에만 벡터 갱신 가능")
    vp, mp = store_paths(cfg)
    private_makedirs(os.path.dirname(vp))
    with open(os.path.join(os.path.dirname(vp), "writer.lock"), "a", opener=private_open) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if max_new is not None else 0))
        except BlockingIOError:
            return dict(new=0, pending=1, skipped='locked')
        restrict_store_files(vp, mp)
        # 짧은 읽기 snapshot에서 cursor와 현재 행을 함께 읽고 모델 호출 전에 해제한다.
        con.execute("BEGIN")
        try:
            cursor = con.execute("SELECT COALESCE(MAX(id),0) FROM changelog").fetchone()[0]
            rows = record_vector_rows(con, cfg)
            if input_version(cfg) == PROJECTION_VERSION:
                rows = projection_rows(rows)
            con.commit()
        except Exception:
            con.rollback()
            raise
        old = load_record_store(cfg)
        pending = []
        if max_new is not None:
            have = set(old['hashes']) if old else set()
            selected, added = [], set()
            for row in rows:
                h = row['input_hash']
                if h in have or h in added or len(added) < max_new:
                    selected.append(row)
                    if h not in have:
                        added.add(h)
                else:
                    pending.append(row['page_id'])
            rows = selected
            if pending:
                cursor = old.get('cursor', 0) if old else 0
        chunks = [dict(path=r["page_id"], start=0, end=0, row=r) for r in rows]
        manifest = dict(cursor=cursor, pending=pending, row_keys=[r["page_id"] for r in rows],
                        state_fingerprints=[r["fingerprint"] for r in rows],
                        snapshot_fingerprint=text_hash(json.dumps([(r["page_id"], r["fingerprint"], r["input_hash"]) for r in rows])))
        if old and old.get("cursor") == cursor and old.get("snapshot_fingerprint") == manifest["snapshot_fingerprint"]:
            return dict(chunks=len(rows), new=0, reused=len(rows), removed=0, dim=old["dim"], sec=0.0, pending=len(pending))
        result = sync(chunks, cfg, embed_fn, vp, mp, log=log,
                      text_fn=lambda c: record_input(c["row"]), retain_previous=True,
                      input_version=input_version(cfg), manifest=manifest, batch=batch,
                      reuse_existing=old is not None if input_version(cfg) == PROJECTION_VERSION else True)
        result['pending'] = len(pending)
        result["removed"] = len(set(old["row_keys"] if old else []) - set(manifest["row_keys"]))
        return result


def sync_database(cfg=None, log=None):
    cfg = cfg or load_config()
    rc = record_cfg()
    rc.update(cfg.get("record", {}))
    dbp = os.path.expanduser(rc["db"])
    con = sqlite3.connect("file:%s?mode=ro" % dbp, uri=True)
    try:
        con.row_factory = sqlite3.Row
        return sync_records(con, cfg, log=log)
    finally:
        con.close()
