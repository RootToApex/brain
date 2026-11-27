"""색인에 있는 출발점의 캐시 벡터로 관련 기록·문서·대화를 읽는다."""
import os
import sqlite3
import time
from operator import mul

from .embed import clean_body, document_hash, document_hashes, text_hash
from .text import tokenize

_STORE_CACHE = {}
_DOCUMENT_CACHE = {}
SIMILARITY_THRESHOLD = .55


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
    if 'rows' in store:
        rows = store['rows'].items()
    else:
        data = memoryview(store['vecs'])
        rows = ((h, (data, i * dim)) for i, h in enumerate(store['hashes']))
    vectors = {h: dict(vector=memoryview(data)[offset:offset + dim], model=model, model_id=model_id, dim=dim)
               for h, (data, offset) in rows}
    store['_related_vectors'] = vectors
    return vectors


def load_candidates(cfg=None, *, document_sources=None):
    """원문 임의 경로를 열지 않는다. 기록은 매 호출 최신 읽기 전용 snapshot으로 확인한다."""
    from . import conv, search
    from .record import cfg as record_cfg
    from .record.vectors import load_record_store, matching_rows, record_input, record_vector_rows, store_paths
    from .indexer import document_generation
    from . import load_config
    cfg = cfg or load_config()
    out, errors = [], []
    try:
        sources = document_sources or {}
        if 'chunks' in sources:
            chunks = sources['chunks']
        else:
            directory = document_generation(search.DATA)
            signature = (directory, _stamp(os.path.join(directory, 'chunks.jsonl')))
            if _DOCUMENT_CACHE.get('signature') == signature:
                chunks = _DOCUMENT_CACHE['chunks']
            else:
                chunks = search.load_chunks()
                _DOCUMENT_CACHE.update(signature=signature, chunks=chunks)
        generation = next((c.get('document_generation') for c in chunks if c.get('document_generation')), None)
        if 'store' in sources and sources.get('generation') == generation:
            st = sources['store']
        else:
            from .embed import VEC_PATH, META_PATH
            st = _cached_store(os.path.join(generation, 'vectors.f32') if generation else VEC_PATH,
                               os.path.join(generation, 'vectors_meta.json') if generation else META_PATH, cfg)
        vectors = _vectors(st, cfg)
        lookup = document_hashes(st) if vectors else None
        hashes = sources.get('hashes', {})
        for c in chunks:
            if c['path'].startswith('rec:'):
                continue
            h = hashes.get(id(c))
            if h is None and lookup:
                h = document_hash(c, cfg, lookup)
            out.append(dict(c, source='docs', key=os.path.abspath(os.path.expanduser(c['path'])),
                            **vectors.get(h, {})))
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
        corpus = conv.Corpus(rc.get('semantic_dir'), with_bm25=False, segmented=True)
        st = conv._load_store(corpus)
        vectors = _vectors(st, cfg)
        stale = getattr(corpus, 'semantic_state', {}).get('stale_hashes', {})
        for p in corpus.pieces:
            if conv._skip(p):
                continue
            row = dict(p, source='conv', origin=p.get('source', 'claude_code'), key=p['uuid'], path=p['file'],
                       heading=p.get('title', ''), **vectors.get(conv.piece_store_hash(p, cfg, stale, vectors), {}))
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


def rank_neighbors(seeds, candidates, k=6, threshold=SIMILARITY_THRESHOLD, block_size=64, budget_sec=.2, return_reason=False,
                   *, contents=None):
    """정규화된 출발 조각과 후보 저장 행의 최대 내적을 사용한다."""
    from .search import bm25_rank
    identity = {(r['source'], r['key']) for r in seeds}
    seed_vectors = [s for s in seeds if s.get('vector') is not None]

    def expired():
        return time.monotonic() - started > budget_sec

    def check_budget():
        if expired():
            raise TimeoutError

    timeout = ([], 'display_budget') if return_reason else []
    if seed_vectors:
        # 출발점마다 복사본을 거른 뒤 타이머를 시작한다. annotate는 이 준비 시간도 공용 예산에서 차감한다.
        copies = {text_hash(clean_body(r['text']).strip()) for r in seeds}
        pool = [r for r in candidates if (r['source'], r['key']) not in identity
                and r.get('active', True) and not r.get('skip')
                and text_hash(clean_body(r['text']).strip()) not in copies]
        started = time.monotonic()
    else:
        if contents is None:
            contents = {}

        def content(row):
            key = id(row)
            if key not in contents:
                contents[key] = text_hash(clean_body(row['text']).strip())
            return contents[key]

        started = time.monotonic()

        copies = {content(r) for r in seeds}
        pool = []
        try:
            for i, row in enumerate(candidates):
                if i % block_size == 0:
                    check_budget()
                if ((row['source'], row['key']) not in identity and row.get('active', True)
                        and not row.get('skip') and content(row) not in copies):
                    pool.append(row)
        except TimeoutError:
            return timeout
    scores = []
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
    missing = []
    group_starts = {}

    if seed_vectors and np is not None:
        if expired():
            return timeout
        indices_by_signature = {}
        for i, row in enumerate(pool):
            key = signature(row)
            if row.get('vector') is not None and key in groups:
                indices_by_signature.setdefault(key, []).append(i)
                group_starts.setdefault((i // block_size, key), i)
            else:
                missing.append(i)
        for key, indices in indices_by_signature.items():
            # Keep the same float32 contraction as the former numpy blocks.
            vectors = [pool[i]['vector'] for i in indices]
            if all(isinstance(v, memoryview) and v.format == 'f' and v.c_contiguous
                   and v.shape == (key[2],) for v in vectors):
                matrix = np.frombuffer(b''.join(vectors), dtype=np.float32).reshape(len(indices), key[2])
            else:
                matrix = np.asarray(vectors, dtype=np.float32)
            seeds_matrix = np.asarray(groups[key], dtype=np.float32)
            values = np.einsum('ij,kj->ik', matrix, seeds_matrix).max(axis=1)
            for i, score in zip(indices, values):
                if score >= threshold:
                    scores.append((float(score), i, 'vec'))
    elif seed_vectors:
        for i, row in enumerate(pool):
            if i % block_size == 0 and expired():
                return timeout
            key = signature(row)
            if row.get('vector') is not None and key in groups:
                score = max(sum(map(mul, seed, row['vector'])) for seed in groups[key])
                if score >= threshold:
                    scores.append((float(score), i, 'vec'))
            else:
                missing.append(i)
    if not seed_vectors or missing:
        indices = missing if seed_vectors else range(len(pool))
        reason = 'candidate_vector_unavailable' if seed_vectors else 'seed_vector_unavailable'
        query = ' '.join(s.get('heading', '') + ' ' + s['text'] for s in seeds)
        try:
            tokens = []
            for offset, i in enumerate(indices):
                if not seed_vectors or offset % block_size == 0:
                    check_budget()
                r = pool[i]
                text = r['text'] if seed_vectors else r.get('heading', '') + ' ' + r['text']
                tokens.append(tokenize(text))
            ranked = bm25_rank(query, tokens, check_budget=check_budget)
            check_budget()
        except TimeoutError:
            return timeout
        scores.extend((score, indices[i], 'bm25') for score, i in ranked)

    def sort_key(item):
        score, i, via = item
        row = pool[i]
        # Exact ties used to follow block order, then signature insertion order within a block.
        first = group_starts.get((i // block_size, signature(row)), i) if group_starts and via == 'vec' else i
        return via != 'vec', -score, row['source'], row['key'], row.get('start', 0), first, i

    scores.sort(key=sort_key)
    out, seen, seen_text = [], set(), set()
    for score, i, via in scores:
        row = pool[i]
        key = (row['source'], row['key'])
        h = text_hash(clean_body(row['text']).strip()) if seed_vectors else content(row)
        if key in seen or h in seen_text:
            continue
        seen.add(key); seen_text.add(h)
        out.append(dict({key: value for key, value in row.items() if key != 'vector'}, score=score, via=via, reason=reason))
        if len(out) >= k:
            break
    if seed_vectors and expired():
        return timeout
    return (out, reason) if return_reason else out


def related(seed, k=6, cfg=None, candidates=None, **kw):
    errors = []
    if candidates is None:
        candidates, errors = load_candidates(cfg)
    result = rank_neighbors(resolve_seed(seed, candidates), candidates, k=k, **kw)
    if kw.get('return_reason'):
        rows, reason = result
        return rows, reason if reason == 'display_budget' else ';'.join(errors) or reason
    return result


def annotate(results, cfg=None, candidates=None):
    if not results:
        return []
    errors = []
    contents = {}
    if candidates is None:
        sources = getattr(results, 'document_sources', None)
        candidates, errors = load_candidates(cfg, document_sources=sources) if sources else load_candidates(cfg)
    out = []
    started = time.monotonic()
    for result in results:
        try:
            neighbors, reason = related(result, 3, candidates=candidates, return_reason=True,
                                        budget_sec=max(0, .2-(time.monotonic()-started)), contents=contents)
            if reason != 'display_budget':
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
    return '  관련: ' + (text or ('시간 초과' if reason == 'display_budget'
                               else '사용 불가(bm25 폴백)' if reason else '없음'))
