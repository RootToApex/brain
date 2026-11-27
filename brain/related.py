"""색인에 있는 출발점의 캐시 벡터로 관련 기록·문서·대화를 읽는다."""
import math
import os
import sqlite3
import time
from collections import Counter, defaultdict
from operator import mul

from .embed import clean_body, document_hash, document_hashes, text_hash
from . import text
from .text import add_terms, tokenize

_STORE_CACHE = {}
_DOCUMENT_CACHE = {}
SIMILARITY_THRESHOLD = .55
DISPLAY_BUDGET = .2


class _CandidateRows(list):
    __slots__ = ('document_paths', 'terms', 'term_index', 'vector_positions')

    def __init__(self):
        self.document_paths = {}
        self.terms = {}
        self.term_index = None
        self.vector_positions = {}

    def add(self, row, vector):
        if vector is not None:
            fields, data, offset, norm = vector
            row.update(fields)
            self.vector_positions[id(row)] = data, offset, norm
        self.append(row)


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
    norms = None
    if 'rows' in store:
        rows = store['rows'].items()
    else:
        data = memoryview(store['vecs'])
        rows = ((h, (data, i * dim)) for i, h in enumerate(store['hashes']))
        norms = store.get('row_norms')
    vectors = {h: (dict(vector=memoryview(data)[offset:offset + dim], model=model, model_id=model_id, dim=dim),
                   data, offset // dim, norms[offset // dim] if norms is not None else None)
               for h, (data, offset) in rows}
    store['_related_vectors'] = vectors
    return vectors


def _conversation_snapshot(conv, directory):
    directory = directory or conv.CONV_DIR
    pointer = os.path.join(directory, 'semantic.json')
    stamp = _stamp(pointer)
    if stamp is not None:
        try:
            state = conv.load_semantic_state(directory)
            path = os.path.join(state.get('base_dir') or directory, 'pieces.jsonl')
            try:
                base, _ = text.read_jsonl(path)
            except FileNotFoundError:
                base = []
            pieces, store = conv.semantic_snapshot(directory, state, base_pieces=base, segmented=True)
            if _stamp(pointer) == stamp:
                return pieces, store, state.get('stale_hashes', {})
        except (OSError, ValueError, KeyError):
            pass  # 공개 세대 교체·손상 처리는 기존 Corpus 경로가 맡는다.
    corpus = conv.Corpus(directory, with_bm25=False, segmented=True)
    return corpus.pieces, conv._load_store(corpus), getattr(corpus, 'semantic_state', {}).get('stale_hashes', {})


def load_candidates(cfg=None, *, document_sources=None):
    """원문 임의 경로를 열지 않는다. 기록은 매 호출 최신 읽기 전용 snapshot으로 확인한다."""
    from . import conv, search
    from .record import cfg as record_cfg
    from .record.vectors import load_record_store, matching_rows, record_input, record_vector_rows, store_paths
    from .indexer import document_generation
    from . import load_config
    cfg = cfg or load_config()
    out, errors = _CandidateRows(), []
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
        terms = sources.get('terms', {})
        out.term_index = sources.get('term_index')
        for i, c in enumerate(chunks):
            if c['path'].startswith('rec:'):
                continue
            h = hashes.get(id(c))
            if h is None and lookup:
                h = document_hash(c, cfg, lookup)
            row = dict(c, source='docs', key=_normalized(c['path'], out.document_paths))
            out.add(row, vectors.get(h))
            if out.term_index:
                out.terms[id(row)] = i
            elif id(c) in terms:
                out.terms[id(row)] = terms[id(c)]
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
            out.add(dict(source=r['db'], key=key, path='rec:%s/%s' % (r['db'], r['page_id']),
                         heading=r['title'], text=record_input(r), start=0, end=0),
                    vectors.get(r['input_hash']) if r['page_id'] in matched else None)
        if rows and not vectors:
            errors.append('record:vector_unavailable')
    except (OSError, ValueError, sqlite3.Error) as error:
        errors.append('record:' + type(error).__name__)
    try:
        pieces, st, stale = _conversation_snapshot(conv, rc.get('semantic_dir'))
        vectors = _vectors(st, cfg)
        for p in pieces:
            if conv._skip(p):
                continue
            row = dict(p, source='conv', origin=p.get('source', 'claude_code'), key=p['uuid'], path=p['file'],
                       heading=p.get('title', ''))
            out.add(row, vectors.get(conv.piece_store_hash(p, cfg, stale, vectors)))
        if pieces and not vectors:
            errors.append('conv:vector_unavailable')
    except (OSError, ValueError, SystemExit) as error:
        errors.append('conv:' + type(error).__name__)
    return out, errors


def _canonical(path):
    return os.path.abspath(os.path.expanduser(path))


def _normalized(path, paths):
    if path not in paths:
        paths[path] = _canonical(path)
    return paths[path]


def _seed_key(seed):
    if isinstance(seed, dict):
        return ((seed.get('record') or {}).get('id') or seed['path']) if 'source' not in seed else seed.get('key', seed['path'])
    return seed


def _seed_index(candidates, seeds):
    literal, documents = defaultdict(list), defaultdict(list)
    paths = getattr(candidates, 'document_paths', {})
    keys = {_seed_key(seed) for seed in seeds}
    document_seeds = {_normalized(key, paths) for key in keys
                      if isinstance(key, (str, bytes, os.PathLike))}
    for i, row in enumerate(candidates):
        if not row.get('active', True) or row.get('skip'):
            continue
        key = row['key']
        path = row.get('path')
        if key in keys:
            literal[key].append(i)
        if path != key and path in keys:
            literal[path].append(i)
        if row['source'] == 'docs':
            normalized = _normalized(path, paths)
            if normalized in document_seeds:
                documents[normalized].append(i)
    return literal, documents, paths


def resolve_seed(seed, candidates, *, seed_index=None):
    seed = _seed_key(seed)
    literal, documents, paths = seed_index if seed_index is not None else _seed_index(candidates, [seed])
    indices = set(literal.get(seed, ()))
    if seed in paths:
        indices.update(documents.get(paths[seed], ()))
    rows = [candidates[i] for i in sorted(indices)]
    if not rows:
        raise ValueError('색인에 없는 출발점: ' + str(seed))
    return rows


def _signature(row):
    return row.get('model'), row.get('model_id', row.get('model')), row.get('dim')


def _matrix(np, vectors, dim):
    if all(isinstance(v, memoryview) and v.format == 'f' and v.c_contiguous
           and v.shape == (dim,) for v in vectors):
        return np.frombuffer(b''.join(vectors), dtype=np.float32).reshape(len(vectors), dim)
    return np.asarray(vectors, dtype=np.float32)


def rank_neighbors(seeds, candidates, k=6, threshold=SIMILARITY_THRESHOLD, block_size=64,
                   budget_sec=DISPLAY_BUDGET, return_reason=False, *, contents=None, lexical_terms=None,
                   started=None):
    """정규화된 출발 조각과 후보 저장 행의 최대 내적을 사용한다."""
    from .search import bm25_rank
    identity = {(r['source'], r['key']) for r in seeds}
    seed_vectors = [s for s in seeds if s.get('vector') is not None]
    if contents is None:
        contents = {}

    def content(row):
        key = id(row)
        if key not in contents:
            contents[key] = text_hash(clean_body(row['text']).strip())
        return contents[key]

    def expired():
        return time.monotonic() - started > budget_sec

    def check_budget():
        if expired():
            raise TimeoutError

    timeout = ([], 'display_budget') if return_reason else []
    if seed_vectors:
        copies = {content(r) for r in seeds}
        pool = []
        for i, row in enumerate(candidates):
            if started is not None and i and i % block_size == 0 and expired():
                return timeout
            if (row['source'], row['key']) not in identity and row.get('active', True) and not row.get('skip'):
                if content(row) not in copies:
                    pool.append(row)
        if started is None:
            started = time.monotonic()
    else:
        if started is None:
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
    groups = {}
    for seed in seed_vectors:
        groups.setdefault(_signature(seed), []).append(seed['vector'])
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
            if i and i % block_size == 0 and expired():
                return timeout
            key = _signature(row)
            if row.get('vector') is not None and key in groups:
                indices_by_signature.setdefault(key, []).append(i)
                group_starts.setdefault((i // block_size, key), i)
            else:
                missing.append(i)
        batch_size = max(block_size, 1024)
        for key, indices in indices_by_signature.items():
            seeds_matrix = np.asarray(groups[key], dtype=np.float32)
            for start in range(0, len(indices), batch_size):
                if expired():
                    return timeout
                block = indices[start:start + batch_size]
                vectors = [pool[i]['vector'] for i in block]
                matrix = _matrix(np, vectors, key[2])
                # 기존 float32 내적과 조각별 최대값을 보존한다.
                values = np.einsum('ij,kj->ik', matrix, seeds_matrix).max(axis=1)
                for i, score in zip(block, values):
                    if score >= threshold:
                        scores.append((float(score), i, 'vec'))
    elif seed_vectors:
        for i, row in enumerate(pool):
            if i % block_size == 0 and expired():
                return timeout
            key = _signature(row)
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
        saved_terms = getattr(candidates, 'terms', {})
        term_index = getattr(candidates, 'term_index', None)
        if lexical_terms is None:
            lexical_terms = {}
        include_heading = not seed_vectors
        try:
            words = list(dict.fromkeys(text.tokenize(query))) if term_index else None
            sparse = (term_index.select(words, {saved_terms[id(pool[i])] for i in indices
                                                if id(pool[i]) in saved_terms}, include_heading, 0, check_budget)
                      if term_index else {})
            stats = []
            for offset, i in enumerate(indices):
                if not seed_vectors or offset % block_size == 0:
                    check_budget()
                r = pool[i]
                if term_index and saved_terms.get(id(r)) in sparse:
                    stats.append(sparse[saved_terms[id(r)]])
                    continue
                key = (id(r), include_heading)
                if key not in lexical_terms:
                    if not term_index and id(r) in saved_terms:
                        body, heading, _ = saved_terms[id(r)]
                        lexical_terms[key] = add_terms(body, (heading, 1)) if include_heading else body
                    else:
                        raw = r.get('heading', '') + ' ' + r['text'] if include_heading else r['text']
                        tokens = tokenize(raw)
                        lexical_terms[key] = len(tokens), Counter(tokens)
                stats.append(lexical_terms[key])
            ranked = bm25_rank(query, stats, check_budget=check_budget, term_stats=True, query_words=words)
            check_budget()
        except TimeoutError:
            return timeout
        scores.extend((score, indices[i], 'bm25') for score, i in ranked)

    def sort_key(item):
        score, i, via = item
        row = pool[i]
        # Exact ties used to follow block order, then signature insertion order within a block.
        first = group_starts.get((i // block_size, _signature(row)), i) if group_starts and via == 'vec' else i
        return via != 'vec', -score, row['source'], row['key'], row.get('start', 0), first, i

    scores.sort(key=sort_key)
    out, seen, seen_text = [], set(), set()
    for score, i, via in scores:
        row = pool[i]
        key = (row['source'], row['key'])
        h = content(row)
        if key in seen or h in seen_text:
            continue
        seen.add(key); seen_text.add(h)
        out.append(dict({key: value for key, value in row.items() if key != 'vector'}, score=score, via=via, reason=reason))
        if len(out) >= k:
            break
    if expired():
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


def _prepare_batches(np, seeds, candidates):
    """같은 모델·차원의 출발점이 후보 행렬 하나를 공유한다."""
    queries = defaultdict(list)
    for i, rows in seeds.items():
        vectors = [r for r in rows if r.get('vector') is not None]
        signatures = {_signature(r) for r in vectors}
        if len(signatures) == 1:
            key = next(iter(signatures))
            queries[key].append((i, vectors))
    if not queries:
        return []
    groups = defaultdict(list)
    for row in candidates:
        if row.get('active', True) and not row.get('skip'):
            key = _signature(row) if row.get('vector') is not None else None
            groups[key].append(row)
    batches = []
    positions = getattr(candidates, 'vector_positions', {})
    for key, items in queries.items():
        rows = groups[key]
        if not rows:
            continue
        vectors = []
        columns = []
        ranges = {}
        for i, seed_rows in items:
            vs = [r['vector'] for r in seed_rows]
            key_ids = tuple(map(id, vs))
            if key_ids not in ranges:
                start = len(vectors)
                vectors.extend(vs)
                ranges[key_ids] = start, len(vectors)
            columns.append((i, *ranges[key_ids]))
        try:
            segments = _matrix_segments(np, rows, positions, key[2])
            query_matrix = np.asarray(vectors, dtype=np.float32, order='C')
        except ValueError:
            continue
        seed_norm = _max_saved_norm(positions[id(row)][2] if id(row) in positions else None
                                    for _, seed_rows in items for row in seed_rows)
        missing = [r for signature, group in groups.items() if signature != key for r in group]
        batches.append((rows, segments, query_matrix, seed_norm, columns, missing))
    return batches


def _max_saved_norm(norms):
    largest = 0.
    for norm in norms:
        if not isinstance(norm, (int, float)) or not math.isfinite(norm) or norm <= 0:
            return None
        largest = max(largest, norm)
    return largest


def _matrix_segments(np, rows, positions, dim):
    buffers, vectors, unplaced = {}, [], []
    for i, row in enumerate(rows):
        position = positions.get(id(row))
        if position is None:
            vectors.append(row['vector'])
            unplaced.append(i)
            continue
        data, offset, norm = position
        key = id(data)
        if key not in buffers:
            buffers[key] = data, [], [], []
        _, indices, offsets, norms = buffers[key]
        indices.append(i)
        offsets.append(offset)
        norms.append(norm)
    segments = [(_matrix(np, vectors, dim), np.asarray(unplaced), None, None)] if vectors else []
    for data, indices, offsets, norms in buffers.values():
        matrix = np.frombuffer(data, dtype=np.float32).reshape(-1, dim)
        start, end = min(offsets), max(offsets) + 1
        segments.append((matrix[start:end], np.asarray(indices), np.asarray(offsets) - start,
                         _max_saved_norm(norms)))
    return segments


def _batch_neighbors(np, rows, scores, missing, seeds, content, deadline, k):
    identity = {(r['source'], r['key']) for r in seeds}
    copies = {content(r) for r in seeds}
    possible = np.flatnonzero(scores >= SIMILARITY_THRESHOLD)
    qualified = scores[possible]
    limit = min(len(possible), max(32, k))
    neighbors, seen, seen_text = [], identity.copy(), copies.copy()
    while limit and time.monotonic() < deadline:
        if limit == len(possible):
            shortlist = possible
        else:
            start = len(possible) - limit
            top = np.argpartition(qualified, start)[start:]
            cutoff = qualified[top[0]]
            # 경계 동점은 기존 출처·키·좌표 순서로 고른다.
            shortlist = possible[qualified >= cutoff]
        ranked = sorted(map(int, shortlist), key=lambda i: (-float(scores[i]), rows[i]['source'],
                        rows[i]['key'], rows[i].get('start', 0), i))
        for i in ranked:
            if time.monotonic() >= deadline:
                break
            row = rows[i]
            key = row['source'], row['key']
            if key in seen:
                continue
            h = content(row)
            if h in seen_text:
                continue
            if time.monotonic() >= deadline:
                break
            seen.add(key)
            seen_text.add(h)
            neighbors.append((row, float(scores[i])))
            if len(neighbors) == k:
                break
        if len(neighbors) == k or len(shortlist) == len(possible):
            break
        limit = min(len(possible), limit * 2)
    reason = None
    for i, row in enumerate(missing):
        if i % 64 == 0 and time.monotonic() >= deadline:
            break
        if (row['source'], row['key']) not in identity and content(row) not in copies:
            reason = 'candidate_vector_unavailable'
            break
    # 벡터 k개가 완성되면 그 뒤에 오는 BM25는 순위에 영향을 주지 않는다.
    status = 'display_budget' if time.monotonic() >= deadline or (reason and len(neighbors) < k) else reason
    return ([dict({key: value for key, value in row.items() if key != 'vector'},
                  score=score, via='vec', reason=reason) for row, score in neighbors], status)


def _rank_batches(np, batches, seeds, contents, deadline, k):
    def content(row):
        key = id(row)
        if key not in contents:
            contents[key] = text_hash(clean_body(row['text']).strip())
        return contents[key]

    ranked = {}
    for rows, segments, vectors, seed_norm, columns, missing in batches:
        scores = np.empty((len(columns), len(rows)), dtype=np.float32)
        transposed = vectors.T
        # 반올림 여유를 둔 코시-슈바르츠 상한으로만 저장 노름을 사용한다.
        margin = 1 + 2 * vectors.shape[1] * np.finfo(np.float32).eps
        for matrix, indices, offsets, row_norm in segments:
            if seed_norm is not None and row_norm is not None and seed_norm * row_norm * margin < SIMILARITY_THRESHOLD:
                scores[:, indices] = 0
                continue
            block = max(1, min(32768, 2 ** 28 // max(1, matrix.shape[1] * len(vectors))))
            segment_scores = np.empty((len(columns), len(matrix)), dtype=np.float32)
            for start in range(0, len(matrix), block):
                if time.monotonic() >= deadline:
                    return ranked
                end = min(start + block, len(matrix))
                slab = np.matmul(matrix[start:end], transposed)
                for j, (_, first, last) in enumerate(columns):
                    segment_scores[j, start:end] = (slab[:, first] if last == first + 1
                                                     else slab[:, first:last].max(axis=1))
            scores[:, indices] = segment_scores if offsets is None else segment_scores[:, offsets]
        for (i, _, _), best in zip(columns, scores):
            if time.monotonic() >= deadline:
                return ranked
            ranked[i] = _batch_neighbors(np, rows, best, missing, seeds[i], content, deadline, k)
    return ranked


def annotate(results, cfg=None, candidates=None):
    if not results:
        return []
    errors = []
    if candidates is None:
        sources = getattr(results, 'document_sources', None)
        candidates, errors = load_candidates(cfg, document_sources=sources) if sources else load_candidates(cfg)
    seed_index = _seed_index(candidates, results)
    seeds = {}
    for i, result in enumerate(results):
        try:
            seeds[i] = resolve_seed(result, candidates, seed_index=seed_index)
        except ValueError:
            pass
    try:
        import numpy as np
    except ImportError:
        np = None
    batches = _prepare_batches(np, seeds, candidates) if np is not None else []
    contents = {}
    if not batches:
        contents = {id(row): text_hash(clean_body(row['text']).strip()) for row in candidates
                    if row.get('active', True) and not row.get('skip')}
    lexical_terms = {}
    out = []
    deadline = time.monotonic() + DISPLAY_BUDGET
    ranked = _rank_batches(np, batches, seeds, contents, deadline, 3) if batches else {}
    pending = len(seeds) - sum(reason != 'display_budget' for _, reason in ranked.values())
    for i, result in enumerate(results):
        if i not in seeds:
            out.append(dict(result, related=[], reason='seed_unavailable'))
            continue
        neighbors, reason = ranked.get(i, ([], 'display_budget'))
        if reason == 'display_budget':
            started = time.monotonic()
            remaining = deadline - started
            if remaining > 0:
                try:
                    fallback, why = rank_neighbors(seeds[i], candidates, k=3, return_reason=True,
                                                   budget_sec=remaining / pending, started=started,
                                                   contents=contents, lexical_terms=lexical_terms)
                    if why != 'display_budget':
                        neighbors, reason = fallback, why
                except ValueError:
                    if not neighbors:
                        reason = 'seed_unavailable'
            pending -= 1
        if reason != 'display_budget':
            reason = ';'.join(errors) or reason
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
