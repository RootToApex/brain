"""자동 주입 전용 의미 관문. 정상 기권과 장애 폴백을 구분한다."""
import math
import time
from operator import mul

try:
    import numpy as np
except ImportError:
    np = None

from ..embed import _validate_vectors, normalize, ollama_embed, rrf
from .vectors import (INPUT_VERSION, PROJECTION_VERSION, PROJECTIONS, load_record_store,
                      matching_rows, options, repair_rows, projection_config, projection_rows,
                      projection_inputs, axis_label)


W_DEFAULTS = dict(n_lex=200, n_vec=100, n_ce=40, projection_aggregate='max',
                  ce_threshold=0.0, ce_max_chars=1600, ce_min_gap=0.0, ce_top_k=5,
                  ce_document='legacy', ce_query='raw', shortlist='rrf', ce_axis_label='none')
W_GATE_KEYS = ('ce_threshold', 'ce_min_gap', 'ce_top_k')


def wide_options(cfg):
    return dict(W_DEFAULTS, **cfg.get('record', {}).get('inject_w', {}))


def wide_query(prompt, opt):
    from ..text import record_query
    return record_query(prompt) if opt['ce_query'] == 'record_query' else prompt


def wide_document(row, opt, *, axis_hints=None):
    from .rows import current_search_body, search_sentence
    mode = opt['ce_document']
    label_mode = opt.get('ce_axis_label', 'none')
    hints = axis_hints
    if mode == 'legacy':
        text = '\n'.join(str(x) for x in (row.get('title'),
                        current_search_body(row, row['props']), row.get('axis')) if x)
    elif mode == 'search_text':
        text = search_sentence(row, row['props']) or ''
    else:
        text = projection_inputs(row, ce_axis_label=label_mode, axis_hints=hints)[mode]
    if mode != 'context':
        label = axis_label(row, label_mode, hints)
        if label:
            text = label + '\n' + text
    return text[:opt['ce_max_chars']]


def select_w(scores, opt):
    """절대 하한 이후 질문 단위 격차 관문. 정상 기권은 B로 채우지 않는다."""
    order = sorted(scores, key=lambda i: (-scores[i], i))
    if not order:
        return [], 'no_candidates'
    if scores[order[0]] < opt['ce_threshold']:
        return [], 'below_ce_threshold'
    if opt['ce_min_gap'] > 0:
        if len(order) < 2:
            return [], 'ce_gap_unavailable'
        if scores[order[0]] - scores[order[1]] < opt['ce_min_gap']:
            return [], 'below_ce_gap'
    return [i for i in order if scores[i] >= opt['ce_threshold']][:opt['ce_top_k']], None


def gate_result(result, opt):
    """운영과 격자 재생에서 같은 관문을 사용한다. 장애 폴백은 보존한다."""
    if result['fallback'] or result.get('ce_fallback') or result.get('stage') != 'W':
        return result
    indices, reason = select_w(result.get('ce_scores') or {}, opt)
    return dict(result, indices=indices, abstain_reason=reason,
                reason='selected' if indices else 'abstain')


def final_indices(indices, lexical_indices=()):
    """운영·평가 공통의 낱말 보완과 행 중복 제거."""
    return list(dict.fromkeys(list(indices) + list(lexical_indices)))[:5]


def select_result(bm25, result, setting):
    if result['fallback'] or setting['candidate'] == 'W':
        return result['indices']
    candidate = setting['candidate']
    if candidate == 'BC' and result.get('ce_fallback'):
        candidate = 'B'
    indices = select_candidates(bm25, result['cosines'], candidate, setting['threshold'],
                                ce_scores=result.get('ce_scores'),
                                ce_threshold=setting.get('ce_threshold', -2), ce_topn=setting.get('ce_topn', 20))
    return final_indices(indices, result.get('lexical_indices', []))


def wide_order(bm25, cosines, opt, projection_cosines=None):
    lexical = [i for score, i in bm25 if score > 0][:opt['n_lex']]
    vector = sorted((i for i, score in enumerate(cosines) if math.isfinite(score)),
                    key=lambda i: (-cosines[i], i))[:opt['n_vec']]
    ranks = [lexical, vector]
    if opt['shortlist'] == 'projection_rrf' and projection_cosines:
        ranks = [lexical] + [sorted((i for i, score in enumerate(values) if math.isfinite(score)),
                                    key=lambda i: (-values[i], i))[:opt['n_vec']]
                             for values in projection_cosines.values()]
    return [i for _, i in rrf(ranks, 60, [1] * len(ranks))]


def candidate_order(bm25, cosines, candidate):
    vec = sorted(range(len(cosines)), key=lambda i: (-cosines[i], i))
    lexical = [i for score, i in bm25 if score > 0]
    if candidate == 'V':
        return vec
    if candidate in ('B', 'BC'):
        return sorted(lexical[:50], key=lambda i: (-cosines[i], i))
    if candidate == 'R':
        return [i for _, i in rrf([lexical[:100], vec[:100]], 60, [1, 1])]
    raise ValueError('주입 후보는 V/B/R/BC이어야 함')


def select_candidates(bm25, cosines, candidate='B', threshold=0.55, *,
                      ce_scores=None, ce_threshold=-2, ce_topn=20):
    order = [i for i in candidate_order(bm25, cosines, candidate) if cosines[i] >= threshold]
    if candidate == 'BC' and ce_scores is not None:
        order = [i for i in order[:ce_topn] if ce_scores[i] >= ce_threshold]
        order.sort(key=lambda i: (-ce_scores[i], i))
    return order[:5]


def _ce_scores(prompt, documents, cfg, timeout):
    from ..conv import ce_cfg, _http_json
    rc = ce_cfg(cfg)
    # 훅은 서버를 시작하지 않는다. 상태 확인도 같은 예산을 쓰므로 POST만 한다.
    return _http_json(rc['url'] + '/v1/rerank',
                      dict(query=prompt, documents=documents, top_n=len(documents)),
                      timeout=min(timeout, rc['timeout_sec']))


def _remaining(deadline, clock, reason='deadline'):
    remaining = deadline - clock()
    if remaining <= 0:
        raise TimeoutError(reason)
    return remaining


def rerank_candidates(rows, cfg, prompt, bm25, computed, *, post=None,
                      clock=time.monotonic, deadline=None):
    """코사인 결과를 보존하고 남은 마감 안에서만 CE를 시도한다."""
    from .rows import current_search_body
    rc = cfg.get('record', {})
    threshold = rc.get('inject_threshold', 0.55)
    topn = rc.get('inject_ce_topn', 20)
    cosines = computed['cosines']
    order = [i for i in candidate_order(bm25, cosines, 'B') if cosines[i] >= threshold][:topn]
    result = dict(computed, indices=select_candidates(bm25, cosines, 'B', threshold),
                  stage='B', ce_scores=None, ce_candidates=order, ce_fallback=False, ce_reason=None, ce_sec=0.0)
    start = clock()
    if not order:
        result['stage'] = 'BC'
        return result
    try:
        end = deadline if deadline is not None else start + min(1.0, rc.get('inject_deadline_sec', 1.0))
        _remaining(end, clock, 'ce_deadline')
        documents = [(current_search_body(rows[i], rows[i]['props']) or '')[:600] for i in order]
        body = dict(query=prompt, documents=documents, top_n=len(documents))
        remaining = _remaining(end, clock, 'ce_deadline')
        out = post(body) if post else _ce_scores(prompt, documents, cfg, remaining)
        _remaining(end, clock, 'ce_deadline')
        scores = {int(x['index']): float(x['relevance_score']) for x in out['results']}
        if (len(out['results']) != len(order) or set(scores) != set(range(len(order)))
                or not all(math.isfinite(v) for v in scores.values())):
            raise ValueError('ce_response')
        scores = {order[i]: score for i, score in scores.items()}
        indices = select_candidates(bm25, cosines, 'BC', threshold, ce_scores=scores,
                                    ce_threshold=rc.get('inject_ce_threshold', -2), ce_topn=topn)
        _remaining(end, clock, 'ce_deadline')
        result.update(indices=indices, ce_scores=scores, stage='BC')
    except Exception as exc:
        result.update(ce_fallback=True, ce_reason=type(exc).__name__ + ':' + str(exc))
    result['ce_sec'] = clock() - start
    return result


def _cosine(qvec, store, index):
    dim = store['dim']
    vec = store['vecs'][index * dim:(index + 1) * dim]
    norms = store.get('row_norms')
    # 구 manifest는 다음 쓰기 때 노름을 갖게 된다. 그 전에도 코사인 의미는 보존한다.
    norm = norms[index] if norms is not None else math.sqrt(sum(map(mul, vec, vec)))
    return sum(map(mul, qvec, vec)) / norm


def _compute(rows, cfg, prompt, bm25, store, embed_fn, deadline, clock, *, repair=True):
    _remaining(deadline, clock)
    if store is None:
        try:
            store = load_record_store(cfg)
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except BaseException as exc:
            # 저장소 접근 차단 sentinel도 장애다. 이 경계 밖의 제어 예외는 삼키지 않는다.
            raise RuntimeError('store_open:' + type(exc).__name__ + ':' + str(exc)) from exc
    _remaining(deadline, clock)
    if not store:
        raise ValueError('store_unavailable')
    model = cfg.get('embed', {}).get('model', 'bge-m3')
    model_id = cfg.get('embed', {}).get('model_id', model)
    if (store.get('model') != model or store.get('model_id') != model_id
            or store.get('input_version') != INPUT_VERSION):
        raise ValueError('store_version')
    matched = {r['page_id'] for r in matching_rows(rows, store)}
    missing = [r for r in rows if r['page_id'] not in matched]
    if repair and len(missing) > cfg.get('record', {}).get('inject_repair_max_rows', 64):
        raise ValueError('incomplete_pool')
    _remaining(deadline, clock)
    dim = store['dim']
    if dim <= 0 or len(store['vecs']) != len(store['hashes']) * dim:
        raise ValueError('store_dimension')
    if np is not None:
        matrix = np.asarray(store['vecs'], dtype=np.float64).reshape(-1, dim)
        norms = store.get('row_norms')
        if norms is None:
            norms = np.linalg.norm(matrix, axis=1)
    remaining = _remaining(deadline, clock)
    vectors = embed_fn([prompt]) if embed_fn else ollama_embed([prompt], cfg, timeout=remaining)
    _remaining(deadline, clock)
    if len(vectors) != 1:
        raise ValueError('query_count')
    _validate_vectors(vectors, dim)
    qvec = normalize(vectors[0])
    mapping = {key: i for i, key in enumerate(store['row_keys'])}
    if np is not None:
        scores = np.matmul(matrix, qvec) / norms
        cosines = [float(scores[mapping[row['page_id']]]) if row['page_id'] in matched else -math.inf
                   for row in rows]
    else:
        cosines = []
        for row in rows:
            if row['page_id'] not in matched:
                cosines.append(-math.inf)
                continue
            cosines.append(_cosine(qvec, store, mapping[row['page_id']]))
    _remaining(deadline, clock)
    repair_reason = 'background_sync_pending' if missing and not repair else None
    if missing and repair:
        try:
            def embed_missing(texts):
                return embed_fn(texts) if embed_fn else ollama_embed(texts, cfg, timeout=_remaining(deadline, clock))
            repaired = repair_rows(missing, cfg, embed_missing, deadline=deadline, clock=clock)
            if repaired:
                ready = {r['page_id'] for r in matching_rows(missing, repaired)}
                positions = {key: i for i, key in enumerate(repaired['row_keys'])}
                for i, row in enumerate(rows):
                    if row['page_id'] not in ready:
                        continue
                    cosines[i] = _cosine(qvec, repaired, positions[row['page_id']])
                matched.update(ready)
                store = repaired
        except Exception as exc:
            repair_reason = type(exc).__name__ + ':' + str(exc)
    rc = cfg.get('record', {})
    indices = select_candidates(bm25, cosines, rc.get('inject_candidate', 'B'), rc.get('inject_threshold', 0.55))
    if not missing or not repair:
        _remaining(deadline, clock)
    lexical = [i for score, i in bm25 if rows[i]['page_id'] not in matched and score >= rc.get('inject_min_score', 3.0)]
    return dict(indices=indices, cosines=cosines, generation=store.get('generation'),
                lexical_indices=lexical[:rc.get('inject_max', 5)], repair_reason=repair_reason)


def _projected_cosines(rows, cfg, prompt, store, embed_fn, deadline, clock):
    pcfg = projection_config(cfg)
    store = load_record_store(pcfg) if store is None else store
    if not store or store.get('input_version') != PROJECTION_VERSION:
        raise ValueError('projection_store_unavailable')
    model = cfg.get('embed', {}).get('model', 'bge-m3')
    if store.get('model') != model or store.get('model_id') != cfg.get('embed', {}).get('model_id', model):
        raise ValueError('projection_store_model')
    matched = {r['page_id'] for r in matching_rows(rows, store)}
    missing = [r for r in rows if r['page_id'] not in matched]
    # W 훅은 현재 해시가 맞는 투영만 읽는다. 보완·공개는 백그라운드 회차가 맡는다.
    remaining = _remaining(deadline, clock)
    vectors = embed_fn([prompt]) if embed_fn else ollama_embed([prompt], cfg, timeout=remaining)
    if len(vectors) != 1:
        raise ValueError('query_count')
    _validate_vectors(vectors, store['dim'])
    qvec = normalize(vectors[0])
    positions = {key: i for i, key in enumerate(store['row_keys'])}
    scores = {name: [] for name in PROJECTIONS}
    # 각 투영 해시가 현재 입력과 같은 경우만 사용한다. 오래된 투영은 후보 점수에 섞지 않는다.
    for row in rows:
        for name, p in zip(PROJECTIONS, projection_rows([row])):
            i = positions.get(p['page_id'])
            scores[name].append(_cosine(qvec, store, i) if i is not None and
                                store['hashes'][i] == p['input_hash'] else -math.inf)
    aggregate = wide_options(cfg)['projection_aggregate']
    if aggregate not in ('max', 'mean'):
        raise ValueError('projection_aggregate는 max/mean이어야 함')
    cosines = []
    for i in range(len(rows)):
        values = [scores[name][i] for name in PROJECTIONS if math.isfinite(scores[name][i])]
        cosines.append((max(values) if aggregate == 'max' else sum(values) / len(values)) if values else -math.inf)
    _remaining(deadline, clock)
    return dict(cosines=cosines, projection_cosines=scores, generation=store.get('generation'),
                projection_missing_rows=len(missing))


def _wide_relevant(rows, cfg, prompt, bm25, store, embed_fn, deadline, clock, post):
    """기존 B 0.55를 확보하고, 넓은 합집합 전체를 CE 판정에 보낸다."""
    rc = cfg.get('record', {})
    baseline_cfg = dict(cfg, record=dict(rc, inject_candidate='B', inject_threshold=0.55))
    cached_query = []
    def embed(texts):
        if texts == [prompt] and cached_query:
            return cached_query[0]
        out = embed_fn(texts) if embed_fn else ollama_embed(texts, cfg, timeout=_remaining(deadline, clock))
        if texts == [prompt]:
            cached_query.append(out)
        return out
    # store 인자는 W에서는 투영 저장소다. full-v1 폴백은 별도 경로에서 읽는다.
    baseline = _compute(rows, baseline_cfg, prompt, bm25, None, embed, deadline, clock, repair=False)
    baseline['indices'] = final_indices(baseline['indices'], baseline['lexical_indices'])
    result = dict(baseline, fallback=False, stage='B', ce_fallback=False, ce_reason=None,
                  ce_scores=None, ce_candidates=[], abstain_reason=None, ce_sec=0.0,
                  b055_indices=baseline['indices'])
    ce_start = None
    try:
        computed = _projected_cosines(rows, cfg, prompt, store, embed, deadline, clock)
        result.update(computed)
        opt = wide_options(cfg)
        recruited = wide_order(bm25, computed['cosines'], opt, computed['projection_cosines'])
        order = recruited[:opt['n_ce']]
        result.update(recruited=recruited, ce_candidates=order, lexical_indices=[])
        if not order:
            result.update(indices=[], stage='W', abstain_reason='no_candidates')
            return result
        documents = [wide_document(rows[i], opt, axis_hints=rc.get('axis_hints')) for i in order]
        query = wide_query(prompt, opt)
        result.update(ce_document_chars={i: len(doc) for i, doc in zip(order, documents)}, ce_query=query)
        ce_start = clock()
        remaining = _remaining(deadline, clock, 'ce_deadline')
        out = post(dict(query=query, documents=documents, top_n=len(documents))) if post else \
              _ce_scores(query, documents, cfg, remaining)
        _remaining(deadline, clock, 'ce_deadline')
        scores = {int(x['index']): float(x['relevance_score']) for x in out['results']}
        if (len(out['results']) != len(order) or set(scores) != set(range(len(order))) or
                not all(math.isfinite(v) for v in scores.values())):
            raise ValueError('ce_response')
        scores = {order[i]: score for i, score in scores.items()}
        selected, reason = select_w(scores, opt)
        result.update(indices=selected, ce_scores=scores, stage='W', abstain_reason=reason)
        _remaining(deadline, clock, 'ce_deadline')
    except Exception as exc:
        result.update(indices=baseline['indices'], lexical_indices=baseline['lexical_indices'],
                      stage='B', ce_fallback=True, ce_reason=type(exc).__name__ + ':' + str(exc),
                      abstain_reason='B_0.55_fallback')
    result['ce_sec'] = clock() - ce_start if ce_start is not None else 0.0
    return result


def semantic_relevant(rows, cfg, prompt, bm25, store=None, embed_fn=None,
                      clock=time.monotonic, deadline=None, *, post=None, repair=True):
    """최신 훅 자격 풀을 같은 프로세스에서 계산하고 단계마다 마감을 확인한다."""
    start = clock()
    rc = cfg.get('record', {})
    fallback = [i for score, i in bm25 if score >= rc.get('inject_min_score', 3.0)][:rc.get('inject_max', 5)]
    result = dict(indices=fallback, fallback=True, reason=None, cosines=None, generation=None,
                  stage='bm25', ce_fallback=False, ce_reason=None)
    if rc.get('inject_mode', 'semantic') == 'bm25':
        result.update(fallback=False, reason='bm25')
    elif not rows:
        result.update(indices=[], fallback=False, reason='abstain', cosines=[])
    else:
        try:
            if not options(cfg)['vectors']:
                raise ValueError('vectors_disabled')
            budget = min(1.0, rc.get('inject_deadline_sec', 1.0))
            end = start + budget
            if deadline is not None:
                end = min(end, deadline)
            if rc.get('inject_candidate', 'B') == 'W':
                computed = _wide_relevant(rows, cfg, prompt, bm25, store, embed_fn, end, clock, post)
            else:
                computed = _compute(rows, cfg, prompt, bm25, store, embed_fn, end, clock, repair=repair)
                computed['stage'] = rc.get('inject_candidate', 'B')
                if rc.get('inject_candidate', 'B') == 'BC':
                    computed = rerank_candidates(rows, cfg, prompt, bm25, computed, post=post, clock=clock, deadline=end)
                computed['indices'] = select_result(bm25, dict(computed, fallback=False),
                    dict(candidate=rc.get('inject_candidate', 'B'), threshold=rc.get('inject_threshold', 0.55),
                         ce_threshold=rc.get('inject_ce_threshold', -2), ce_topn=rc.get('inject_ce_topn', 20)))
            result.update(computed, fallback=False, reason='selected' if computed['indices'] else 'abstain')
        except Exception as exc:
            result['reason'] = type(exc).__name__ + ':' + str(exc)
    result['indices'] = result['indices'][:rc.get('inject_max', 5)]
    result['sec'] = clock() - start
    return result
