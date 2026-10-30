"""색인에 있는 출발점의 캐시 벡터로 관련 기록·문서·대화를 읽는다."""
import os
import sqlite3
import time
from operator import mul

from .embed import clean_body, embed_text, text_hash
from .text import tokenize

_STORE_CACHE = {}
_DOCUMENT_CACHE = {}


def _stamp(path):
    try:
        st = os.stat(path)
        return st.st_ino, st.st_mtime_ns, st.st_size
    except FileNotFoundError:
        return None


def _cached_store(vec_path, meta_path, cfg, loader=None):
    from . import embed
    model = cfg.get('embed', {}).get('model', 'bge-m3')
    key = (meta_path, model, cfg.get('embed', {}).get('model_id', model))
    entry = _STORE_CACHE.get(key)
    vector = os.path.join(os.path.dirname(vec_path), entry[1].get('file', os.path.basename(vec_path))) if entry and entry[1] else vec_path
    stamp = (_stamp(meta_path), _stamp(vector))
    if entry and entry[1] is not None and entry[0] == stamp:
        return entry[1]
    store = loader() if loader else embed.load_store(vec_path, meta_path)
    if store:
        vector = os.path.join(os.path.dirname(vec_path), store.get('file', os.path.basename(vec_path)))
    _STORE_CACHE[key] = ((_stamp(meta_path), _stamp(vector)), store)
    while len(_STORE_CACHE) > 6:
        _STORE_CACHE.pop(next(iter(_STORE_CACHE)))
    return store


def _vectors(store, cfg):
    model = cfg.get('embed', {}).get('model', 'bge-m3')
    model_id = cfg.get('embed', {}).get('model_id', model)
    if not store or store['model'] != model or store.get('model_id', model) != model_id:
        return {}
    if '_related_vectors' in store:
        return store['_related_vectors']
    dim = store['dim']
    data = memoryview(store['vecs'])
    vectors = {h: dict(vector=data[i*dim:(i+1)*dim], model=model, model_id=model_id, dim=dim)
               for i, h in enumerate(store['hashes'])}
    store['_related_vectors'] = vectors
    return vectors


def load_candidates(cfg=None):
    """원문 임의 경로를 열지 않는다. 기록은 매 호출 최신 읽기 전용 snapshot으로 확인한다."""
    from . import conv, search
    from .record import cfg as record_cfg
    from .record.vectors import load_record_store, matching_rows, record_input, record_vector_rows, store_paths
    from .indexer import document_generation
    from . import load_config
    cfg = cfg or load_config()
    out, errors = [], []
    try:
        directory = document_generation(search.DATA)
        signature = (directory, _stamp(os.path.join(directory, 'chunks.jsonl')))
        if _DOCUMENT_CACHE.get('signature') == signature:
            chunks = _DOCUMENT_CACHE['chunks']
        else:
            chunks = search.load_chunks()
            _DOCUMENT_CACHE.update(signature=signature, chunks=chunks)
        generation = next((c.get('document_generation') for c in chunks if c.get('document_generation')), None)
        from .embed import VEC_PATH, META_PATH
        st = _cached_store(os.path.join(generation, 'vectors.f32') if generation else VEC_PATH,
                           os.path.join(generation, 'vectors_meta.json') if generation else META_PATH, cfg)
        vectors = _vectors(st, cfg)
        for c in chunks:
            if c['path'].startswith('rec:'):
                continue
            out.append(dict(c, source='docs', key=os.path.abspath(os.path.expanduser(c['path'])),
                            **vectors.get(text_hash(embed_text(c, cfg)), {})))
        if not vectors:
            errors.append('docs:vector_unavailable')
    except (OSError, ValueError, SystemExit) as error:
        errors.append('docs:' + type(error).__name__)
    rc = record_cfg() | cfg.get('record', {})
    try:
        con = sqlite3.connect('file:%s?mode=ro' % os.path.expanduser(rc['db']), uri=True)
        try:
            con.row_factory = sqlite3.Row
            rows = record_vector_rows(con, cfg)
        finally:
            con.close()
        vp, mp = store_paths(cfg)
        st = _cached_store(vp, mp, cfg, loader=lambda: load_record_store(cfg))
        vectors = _vectors(st, cfg)
        matched = {r['page_id'] for r in matching_rows(rows, st)}
        for r in rows:
            key = r.get('display_id') or r['page_id']
            out.append(dict(source=r['db'], key=key, path='rec:%s/%s' % (r['db'], r['page_id']),
                            heading=r['title'], text=record_input(r), start=0, end=0,
                            **(vectors.get(r['input_hash'], {}) if r['page_id'] in matched else {})))
        if rows and not vectors:
            errors.append('record:vector_unavailable')
    except (OSError, ValueError, sqlite3.Error) as error:
        errors.append('record:' + type(error).__name__)
    try:
        corpus = conv.Corpus(rc.get('semantic_dir'), with_bm25=False)
        st = conv._load_store(corpus)
        vectors = _vectors(st, cfg)
        for p in corpus.pieces:
            if conv._skip(p):
                continue
            row = dict(p, source='conv', origin=p.get('source', 'claude_code'), key=p['uuid'], path=p['file'],
                       heading=p.get('title', ''), **vectors.get(conv.piece_hash(p, cfg), {}))
            out.append(row)
        if corpus.pieces and not vectors:
            errors.append('conv:vector_unavailable')
    except (OSError, ValueError, SystemExit) as error:
        errors.append('conv:' + type(error).__name__)
    return out, errors


def _canonical(path):
    return os.path.abspath(os.path.expanduser(path))


def resolve_seed(seed, candidates):
    if isinstance(seed, dict):
        seed = ((seed.get('record') or {}).get('id') or seed['path']) if 'source' not in seed else seed.get('key', seed['path'])
    rows = [r for r in candidates if r.get('active', True) and not r.get('skip') and
            (r['key'] == seed or r.get('path') == seed or
             (r['source'] == 'docs' and _canonical(r['path']) == _canonical(seed)))]
    if not rows:
        raise ValueError('색인에 없는 출발점: ' + str(seed))
    return rows


def rank_neighbors(seeds, candidates, k=6, threshold=.55, block_size=64, budget_sec=.2, return_reason=False):
    """문서 전체 조각과 후보의 최대 코사인. 전체 쌍 행렬을 만들지 않는다."""
    from .search import bm25_rank
    identity = {(r['source'], r['key']) for r in seeds}
    copies = {text_hash(clean_body(r['text']).strip()) for r in seeds}
    pool = [r for r in candidates if (r['source'], r['key']) not in identity
            and r.get('active', True) and not r.get('skip')
            and text_hash(clean_body(r['text']).strip()) not in copies]
    seed_vectors = [s for s in seeds if s.get('vector') is not None]
    scores = []
    started = time.monotonic()
    reason = None
    def signature(row):
        return row.get('model'), row.get('model_id', row.get('model')), row.get('dim')
    groups = {}
    for seed in seed_vectors:
        groups.setdefault(signature(seed), []).append(seed['vector'])
    try:
        import numpy as np
    except ImportError:
        np = None
    matrices = {key: np.asarray(vectors, dtype=np.float32) if np is not None else vectors
                for key, vectors in groups.items()}
    missing = []
    for start in range(0, len(pool) if seed_vectors else 0, block_size):
        if time.monotonic() - started > budget_sec:
            reason = 'display_budget'
            break
        block = {}
        for i in range(start, min(start + block_size, len(pool))):
            r = pool[i]
            key = signature(r)
            if r.get('vector') is not None and key in groups:
                block.setdefault(key, []).append(i)
            else:
                missing.append(i)
        for key, indices in block.items():
            if np is not None:
                matrix = np.asarray([pool[i]['vector'] for i in indices], dtype=np.float32)
                values = np.einsum('ij,kj->ik', matrix, matrices[key]).max(axis=1)
            else:
                values = [max(sum(map(mul, seed, pool[i]['vector'])) for seed in groups[key]) for i in indices]
            for i, score in zip(indices, values):
                if score >= threshold:
                    scores.append((float(score), i, 'vec'))
    if not seed_vectors:
        query = ' '.join(s.get('heading', '') + ' ' + s['text'] for s in seeds)
        scores = [(score, i, 'bm25') for score, i in bm25_rank(query, [tokenize(r.get('heading', '') + ' ' + r['text']) for r in pool])]
        reason = 'seed_vector_unavailable'
    elif missing and not reason:
        reason = 'candidate_vector_unavailable'
        query = ' '.join(s.get('heading', '') + ' ' + s['text'] for s in seeds)
        scores.extend((score, missing[i], 'bm25') for score, i in bm25_rank(query, [tokenize(pool[i]['text']) for i in missing]))
    scores.sort(key=lambda item: (item[2] != 'vec', -item[0], pool[item[1]]['source'], pool[item[1]]['key'], pool[item[1]].get('start', 0)))
    out, seen, seen_text = [], set(), set()
    for score, i, via in scores:
        row = pool[i]
        key = (row['source'], row['key'])
        content = text_hash(clean_body(row['text']).strip())
        if key in seen or content in seen_text:
            continue
        seen.add(key); seen_text.add(content)
        out.append(dict({key: value for key, value in row.items() if key != 'vector'}, score=score, via=via, reason=reason))
        if len(out) >= k:
            break
    return (out, reason) if return_reason else out


def related(seed, k=6, cfg=None, candidates=None, **kw):
    errors = []
    if candidates is None:
        candidates, errors = load_candidates(cfg)
    result = rank_neighbors(resolve_seed(seed, candidates), candidates, k=k, **kw)
    if kw.get('return_reason'):
        rows, reason = result
        return rows, ';'.join(errors) or reason
    return result


def annotate(results, cfg=None, candidates=None):
    if not results:
        return []
    errors = []
    if candidates is None:
        candidates, errors = load_candidates(cfg)
    out = []
    started = time.monotonic()
    for result in results:
        try:
            neighbors, reason = related(result, 3, candidates=candidates, return_reason=True,
                                        budget_sec=max(0, .2-(time.monotonic()-started)))
            reason = ';'.join(errors) or reason
        except ValueError:
            neighbors, reason = [], 'seed_unavailable'
        out.append(dict(result, related=neighbors, reason=reason))
    return out


def fmt_related(rows, reason=None):
    def label(r):
        if r['source'] in ('decision', 'note'):
            return ('결정 ' if r['source'] == 'decision' else '지식 ') + r['key']
        if r['source'] == 'conv':
            return '대화 %s %s-%s/%s' % (r['key'], r.get('start', 0), r.get('end', 0), r.get('origin', 'claude_code'))
        return '문서 %s:%s' % (r['path'], r.get('start', 1))
    text = ' · '.join('%s %.3f(%s)' % (label(r), r['score'], r['via']) for r in rows)
    return '  관련: ' + (text or ('사용 불가(bm25 폴백)' if reason else '없음'))
