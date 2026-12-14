"""자동 주입 조정 격자/진단/봉인 평가. 실행 완료와 의미 품질 합격은 별개다."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
from itertools import product

from . import load_config
from .conv import parse_rerank
from .record.hooks import relevant_pool
from .record.inject_vec import (candidate_order, cap_final, select_result, semantic_relevant, rerank_candidates,
                                W_DEFAULTS, W_GATE_KEYS, wide_options, gate_result, wide_document,
                                wide_query, _ce_scores)
from .record.vectors import load_record_store, projection_config
from .search import bm25_rank
from .text import record_query

THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
GRID = dict(candidates=['V', 'B', 'R'], thresholds=THRESHOLDS,
            b_topn=50, r_topn=100, rrf_k=60, weights=[1, 1], max_results=5)
GRID_V2 = dict(GRID, candidates=['V', 'B', 'R', 'BC'],
               cosine_thresholds=[0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
               ce_thresholds=[-3, -2, -1, 0, 1, 2], ce_topn=20, ce_max_chars=600)


def grid_settings(grid):
    if grid.get('version') == 4:
        if (set(grid) != {'version', 'candidates', 'profiles', 'gates'} or grid['candidates'] != ['W'] or
                not isinstance(grid['profiles'], list) or not grid['profiles'] or
                set(grid['gates']) != set(W_GATE_KEYS) or
                any(not isinstance(v, list) or not v for v in grid['gates'].values())):
            raise ValueError('W v4는 입력 profiles와 판정 gates 필요')
        settings = []
        for profile in grid['profiles']:
            if set(profile) - (set(W_DEFAULTS) - set(W_GATE_KEYS)):
                raise ValueError('W profile은 입력 설정만 허용')
            for values in product(*(grid['gates'][k] for k in W_GATE_KEYS)):
                settings.append(validate_setting(dict(candidate='W', **profile, **dict(zip(W_GATE_KEYS, values)))))
        return settings
    if grid.get('version') == 3:
        keys = tuple(k for k in W_DEFAULTS if k in grid)
        required = {'n_lex', 'n_vec', 'n_ce', 'projection_aggregate', 'ce_threshold', 'ce_max_chars'}
        if (not required <= set(keys) or set(grid) != set(keys) | {'version', 'candidates'} or
                grid['candidates'] != ['W']):
            raise ValueError('W 격자 필드 불일치')
        if any(not isinstance(grid[k], list) or not grid[k] for k in keys):
            raise ValueError('W 격자는 비어 있지 않은 값 목록 필요')
        return [validate_setting(dict(candidate='W', **dict(zip(keys, values))))
                for values in product(*(grid[k] for k in keys))]
    if grid not in (GRID, GRID_V2):
        raise ValueError('등록된 v1/v2 격자와 다름')
    settings = [dict(candidate=c, threshold=t) for c in GRID['candidates'] for t in grid['thresholds']]
    if grid == GRID_V2:
        settings.extend(dict(candidate='BC', threshold=t, ce_threshold=ce, ce_topn=grid['ce_topn'])
                        for t in grid['cosine_thresholds'] for ce in grid['ce_thresholds'])
    return settings


def validate_setting(setting):
    if setting.get('candidate') == 'W':
        out = dict(W_DEFAULTS, **{k: setting[k] for k in W_DEFAULTS if k in setting})
        if any(type(out[k]) is not int or out[k] <= 0 for k in ('n_lex', 'n_vec', 'n_ce', 'ce_max_chars')):
            raise ValueError('W 후보수·길이는 양의 정수 필요')
        if out['projection_aggregate'] not in ('max', 'mean') or not math.isfinite(out['ce_threshold']):
            raise ValueError('W 합산·기권값 오류')
        if (not math.isfinite(out['ce_min_gap']) or out['ce_min_gap'] < 0 or
                type(out['ce_top_k']) is not int or not 1 <= out['ce_top_k'] <= 5 or
                out['ce_document'] not in ('legacy', 'title', 'body', 'context', 'search_text') or
                out['ce_axis_label'] not in ('none', 'short', 'full') or
                out['ce_query'] not in ('raw', 'record_query') or
                out['shortlist'] not in ('rrf', 'projection_rrf')):
            raise ValueError('W 상대 관문·입력 설정 오류')
        return dict(candidate='W', **out)
    if setting.get('candidate') == 'BC':
        if (setting.get('threshold') not in GRID_V2['cosine_thresholds'] or
                setting.get('ce_threshold') not in GRID_V2['ce_thresholds'] or
                setting.get('ce_topn') != GRID_V2['ce_topn']):
            raise ValueError('등록 BC 격자 밖 설정')
        return {k: setting[k] for k in ('candidate', 'threshold', 'ce_threshold', 'ce_topn')}
    if setting.get('candidate') not in GRID['candidates'] or setting.get('threshold') not in THRESHOLDS:
        raise ValueError('등록 격자 밖 설정')
    return {k: setting[k] for k in ('candidate', 'threshold')}


def setting_config(cfg, setting):
    rc = dict(cfg.get('record', {}), inject_mode='semantic', inject_candidate=setting['candidate'])
    if setting['candidate'] == 'W':
        rc['inject_w'] = {k: setting[k] for k in W_DEFAULTS}
    else:
        rc['inject_threshold'] = setting['threshold']
        if setting['candidate'] == 'BC':
            rc.update(inject_ce_threshold=setting['ce_threshold'], inject_ce_topn=setting['ce_topn'])
    return dict(cfg, record=rc)


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * fraction) - 1)]


def load_questions(path, record_path=None):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        questions = data
    elif 'questions' in data:
        questions = data['questions']
    else:
        if record_path is None:
            raise ValueError('기존 진단은 --record-questions 필요')
        with open(record_path, encoding='utf-8') as f:
            records = json.load(f)['questions']
        questions = records + [dict(q, label='negative', gold_any=[], allowed_ids=[],
                                    forbidden_ids=[], label_review_pending=True) for q in data['negatives']]
    out = []
    for q in questions:
        q = dict(q)
        if 'gold_any' not in q:
            gold = q['gold_display']
            history = q.get('intent') == 'history'
            q.update(gold_any=[] if history else gold, label='negative' if history else 'positive',
                     allowed_ids=[] if history else gold, forbidden_ids=gold if history else [],
                     label_review_pending=True)
        for field in ('id', 'q', 'label', 'gold_any', 'allowed_ids', 'forbidden_ids'):
            if field not in q:
                raise ValueError('문항 필드 누락: ' + field)
        if q['label'] not in ('positive', 'negative'):
            raise ValueError('unknown 라벨은 평가 불가')
        if q['label'] == 'positive' and (not q['gold_any'] or q.get('intent', 'current') != 'current'):
            raise ValueError('양성은 current gold 필요')
        if q['label'] == 'negative' and q['gold_any']:
            raise ValueError('음성 gold는 빈 집합이어야 함')
        if set(q['gold_any']) - set(q['allowed_ids']):
            raise ValueError('gold가 allowed 밖에 있음')
        out.append(q)
    if len({q['id'] for q in out}) != len(out):
        raise ValueError('중복 문항 ID')
    return out


def _item(q, rows, bm25, result, setting):
    baseline = [rows[i]['display_id'] for score, i in bm25 if score >= result['min_score']][:result['maximum']]
    if setting['candidate'] == 'W' and 'b055_indices' in result:
        baseline = [rows[i]['display_id'] for i in result['b055_indices']]
    cosines = result['cosines']
    ce_scores = result.get('ce_scores') if not result.get('ce_fallback') else None
    ce_order = sorted(ce_scores or {}, key=lambda i: (-ce_scores[i], i))
    ce_positions = {i: n + 1 for n, i in enumerate(ce_order)}
    indices = cap_final(select_result(bm25, result, setting), result['maximum'])
    ids = [rows[i]['display_id'] for i in indices]
    gold = set(q['gold_any'])
    allowed = set(q['allowed_ids'])
    forbidden = q['forbidden_ids']
    forbidden = set(forbidden if not isinstance(forbidden, dict) else forbidden.keys())
    reasons = {}
    wide = setting['candidate'] == 'W'
    ranks = result.get('_ranks', {})
    if not ranks:
        order = (result.get('recruited', []) if wide else candidate_order(bm25, cosines, setting['candidate'])) if cosines is not None else []
        vec_order = sorted(range(len(rows)), key=lambda i: (-cosines[i], i)) if cosines is not None else []
        ranks.update(positions={i: n + 1 for n, i in enumerate(order)},
                     vec_positions={i: n + 1 for n, i in enumerate(vec_order)},
                     by_id={row['display_id']: i for i, row in enumerate(rows)},
                     lexical_positions={i: n + 1 for n, (score, i) in enumerate(bm25) if score > 0},
                     projection_positions={name: {i: n + 1 for n, i in enumerate(sorted(
                         (i for i, score in enumerate(values) if math.isfinite(score)), key=lambda i: (-values[i], i)))}
                         for name, values in result.get('projection_cosines', {}).items()})
    positions, vec_positions, by_id, lexical_positions, projection_positions = (
        ranks[k] for k in ('positions', 'vec_positions', 'by_id', 'lexical_positions', 'projection_positions'))
    for gid in gold:
        i = by_id.get(gid)
        reason = ('pool_excluded' if i is None else 'fallback' if result['fallback'] else
                  'selected' if i in indices else
                  'ce_fallback' if wide and result.get('ce_fallback') else
                  'candidate_cut' if i not in positions else
                  'ce_candidate_cut' if wide and i not in result.get('ce_candidates', []) else
                  'below_ce_threshold' if wide and ce_scores is not None and ce_scores.get(i, -math.inf) < setting['ce_threshold'] else
                  result['abstain_reason'] if wide and result.get('abstain_reason') else
                  'below_threshold' if not wide and cosines[i] < setting['threshold'] else
                  'ce_candidate_cut' if setting['candidate'] == 'BC' and not result.get('ce_fallback') and
                    positions[i] > setting['ce_topn'] else
                  'below_ce_threshold' if setting['candidate'] == 'BC' and ce_scores is not None and
                    ce_scores[i] < setting['ce_threshold'] else
                  'selected' if i in indices else 'outside_ce_top_k' if wide else 'outside_top5')
        reasons[gid] = dict(reason=reason, cosine=None if i is None or cosines is None or not math.isfinite(cosines[i]) else cosines[i],
                            ce_score=ce_scores.get(i) if ce_scores else None,
                            ce_rank=ce_positions.get(i), ce_document_chars=result.get('ce_document_chars', {}).get(i),
                            bm25_rank=lexical_positions.get(i),
                            projection_ranks={name: pos.get(i) for name, pos in projection_positions.items()},
                            projection_cosines={name: values[i] if i is not None and math.isfinite(values[i]) else None
                                                for name, values in result.get('projection_cosines', {}).items()},
                            recruited=i in positions, reranked=i in result.get('ce_candidates', []),
                            vector_rank=vec_positions.get(i), candidate_rank=positions.get(i))
    return dict(id=q['id'], family_id=q.get('family_id'), label='history' if q.get('intent') == 'history' else q['label'],
                ids=ids, baseline_ids=baseline,
                hit=bool(gold.intersection(ids)), baseline_hit=bool(gold.intersection(baseline)),
                allowed_hits=len(allowed.intersection(ids)), outside_allowed=sorted(set(ids) - allowed),
                forbidden=sorted(set(ids).intersection(forbidden)), fallback=result['fallback'],
                ce_fallback=result.get('ce_fallback', False), ce_reason=result.get('ce_reason'),
                abstain_reason=result.get('abstain_reason') or (result['reason'] if not ids else None),
                ce_sec=result.get('ce_sec', 0.0), final_selection=ids,
                ce_query=result.get('ce_query'), ce_top_score=ce_scores[ce_order[0]] if ce_order else None,
                ce_gap=ce_scores[ce_order[0]] - ce_scores[ce_order[1]] if len(ce_order) > 1 else None,
                ce_document_chars={rows[i]['display_id']: n for i, n in result.get('ce_document_chars', {}).items()},
                score_reused=result.get('score_reused', False),
                rerank_scores={rows[i]['display_id']: score for i, score in (ce_scores or {}).items()},
                reason=result['reason'], latency_sec=result['sec'], generation=result['generation'], gold=reasons)


def summarize(items, setting, diagnostic=False):
    positives = [x for x in items if x['label'] == 'positive']
    negatives = [x for x in items if x['label'] == 'negative']
    hits = sum(x['hit'] for x in positives)
    lost = [x['id'] for x in positives if x['baseline_hit'] and not x['hit']]
    latencies = [x['latency_sec'] for x in items]
    count = sum(len(x['ids']) for x in items)
    metrics = dict(setting, split_count=len(items), positive=len(positives), negative=len(negatives),
                   history_count=sum(x['label'] == 'history' for x in items),
                   family_count=len({x['family_id'] for x in items if x['family_id']}),
                   negative_zero_count=sum(not x['ids'] for x in negatives),
                   negative_nonempty=sum(bool(x['ids']) for x in negatives), positive_hit=hits,
                   recall_at_5=hits / len(positives) if positives else 0,
                   precision_at_5=sum(x['allowed_hits'] for x in items) / count if count else 0,
                   lost_baseline_ids=lost, outside_allowed_count=sum(len(x['outside_allowed']) for x in items),
                   forbidden_count=sum(len(x['forbidden']) for x in items),
                   latency_p50=percentile(latencies, 0.5), latency_p95=percentile(latencies, 0.95),
                   fallback_count=sum(x['fallback'] or x['ce_fallback'] for x in items),
                   ce_fallback_count=sum(x['ce_fallback'] for x in items), items=items)
    reasons = []
    wide = setting['candidate'] == 'W'
    if wide:
        negative_max = max((x['ce_top_score'] for x in negatives if x.get('ce_top_score') is not None), default=None)
        metrics.update(negative_ce_max=negative_max,
                       negative_ce_margin=setting['ce_threshold'] - negative_max if negative_max is not None else None,
                       negative_ce_missing=sum(x.get('ce_top_score') is None for x in negatives))
    if not diagnostic and (len(items), len(positives), len(negatives)) != ((40, 30, 10) if wide else (40, 20, 20)):
        reasons.append('split_requires_40_30_10' if wide else 'split_requires_40_20_20')
    if metrics['negative_nonempty']:
        reasons.append('negative_nonempty')
    if not diagnostic and hits < (27 if wide else 18):
        reasons.append('positive_hit_below_27' if wide else 'positive_hit_below_18')
    if wide and (metrics['latency_p95'] is None or metrics['latency_p95'] >= 1.0):
        reasons.append('deadline_p95')
    if lost:
        reasons.append('lost_baseline')
    for key in ('outside_allowed_count', 'forbidden_count', 'fallback_count'):
        if metrics[key]:
            reasons.append(key)
    if diagnostic:
        by_id = {x['id']: x for x in items}
        required = {'N5', 'N6'} if wide else {'N' + str(i) for i in range(1, 11)} | {'X' + str(i) for i in range(1, 5)}
        if not required <= by_id.keys():
            reasons.append('diagnostic_ids_missing')
        if not by_id.get('N5', {}).get('hit'):
            reasons.append('N5_not_recovered')
        if wide and not by_id.get('N6', {}).get('hit'):
            reasons.append('N6_not_recovered')
    metrics.update(passed=not reasons, failure_reasons=reasons)
    return metrics


def evaluate(questions, settings, rows, docs, cfg, store=None, embed_fn=None,
             clock=time.monotonic, diagnostic=False, post=None, probe_ids=()):
    """시험은 명시 rows/docs/store와 fake embed_fn을 주입한다. 질문 벡터는 격자 전체에서 공유."""
    wide = all(s['candidate'] == 'W' for s in settings)
    if any(s['candidate'] == 'W' for s in settings) and not wide:
        raise ValueError('W 격자는 별도로 평가 필요')
    store = load_record_store(projection_config(cfg) if wide else cfg) if store is None else store
    results = [[] for _ in settings]
    rc = cfg.get('record', {})
    bc_settings = [s for s in settings if s['candidate'] == 'BC']
    probes = []
    for q in questions:
        start = clock()
        bm25 = bm25_rank(record_query(q['q']), docs)
        if wide:
            cache = {}
            for setting, items in zip(settings, results):
                key = tuple(setting[k] for k in W_DEFAULTS if k not in W_GATE_KEYS)
                reused = key in cache
                if not reused:
                    cache[key] = semantic_relevant(rows, setting_config(cfg, setting), q['q'], bm25, store,
                                                  embed_fn, clock, post=post, repair=False)
                    cache[key]['_ranks'] = {}
                    if q['id'] in probe_ids:
                        probes.append(probe_gold(q, rows, cfg, setting, cache[key], post=post, clock=clock))
                gate_start = clock()
                result = dict(gate_result(cache[key], setting), score_reused=reused)
                result['sec'] += clock() - gate_start
                result.update(min_score=rc.get('inject_min_score', 3.0), maximum=rc.get('inject_max', 5))
                items.append(_item(q, rows, bm25, result, setting))
            continue
        # 운영 모드가 bm25여도 평가 대상은 의미 관문이다.
        eval_cfg = dict(cfg, record=dict(rc, inject_mode='semantic', inject_candidate='V', inject_threshold=0.40))
        result = semantic_relevant(rows, eval_cfg, q['q'], bm25, store, embed_fn, clock, repair=False)
        result.update(sec=clock() - start, min_score=rc.get('inject_min_score', 3.0), maximum=rc.get('inject_max', 5))
        bc_result = result
        if bc_settings and not result['fallback'] and rows:
            # 사전 하한별 후보는 같은 B 상위20의 부분집합이므로 CE 점수도 공유한다.
            bc_cfg = dict(cfg, record=dict(rc, inject_threshold=min(s['threshold'] for s in bc_settings),
                                          inject_ce_topn=GRID_V2['ce_topn']))
            bc_result = rerank_candidates(rows, bc_cfg, q['q'], bm25, result, post=post, clock=clock,
                                          deadline=start + min(1.0, rc.get('inject_deadline_sec', 1.0)))
            bc_result['sec'] = clock() - start
        for setting, items in zip(settings, results):
            item_start = clock()
            item = _item(q, rows, bm25, bc_result if setting['candidate'] == 'BC' else result, setting)
            item['latency_sec'] += clock() - item_start
            items.append(item)
    metrics = [summarize(items, setting, diagnostic) for items, setting in zip(results, settings)]
    splits = sorted({q.get('split', 'tune') for q in questions})
    if not diagnostic and len(splits) != 1:
        for metric in metrics:
            metric['passed'] = False
            metric['failure_reasons'].append('mixed_splits')
    review_pending = any(q.get('label_review_pending') or
                         q.get('evidence', {}).get('independent_review') == 'pending_hub' for q in questions)
    if review_pending:
        for metric in metrics:
            metric['passed'] = False
            metric['failure_reasons'].append('label_review_pending')
    return dict(metrics=metrics, probes=probes, label_review_pending=review_pending, splits=splits,
                input_version='inject-projections-v2' if wide else 'inject-current-body-v1-full',
                store_input_version='proj-v2' if wide else 'full-v1',
                question_ids=[q['id'] for q in questions],
                role='diagnostic' if diagnostic else 'tune',
                question_set_sha256=hashlib.sha256(json.dumps(questions, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                model=cfg.get('embed', {}).get('model', 'bge-m3'), generation=store.get('generation') if store else None,
                latency_scope='DB 풀 읽기와 store 적재 제외; W 입력별 CE 점수 공유, 판정만 재생; 실제 훅 200회 별도 필요')


def probe_gold(q, rows, cfg, setting, result, *, post=None, clock=time.monotonic):
    """후보 밖 gold만 별도 대조한다. 이 점수는 운영 선택·격자 성적에 절대 합치지 않는다."""
    by_id = {r['display_id']: i for i, r in enumerate(rows)}
    gold = [by_id[g] for g in q['gold_any'] if g in by_id]
    original = result.get('ce_candidates', [])
    excluded = [i for i in gold if i not in original]
    probe = dict(id=q['id'], profile={k: setting[k] for k in W_DEFAULTS if k not in W_GATE_KEYS},
                 diagnostic_only=True, production_gold={rows[i]['display_id']: dict(
                     recruited=i in result.get('recruited', []), reranked=i in original,
                     ce_score=(result.get('ce_scores') or {}).get(i)) for i in gold})
    if not excluded:
        probe['status'] = 'already_reranked' if gold else 'pool_excluded'
        return probe
    order = list(dict.fromkeys(excluded + original))[:setting['n_ce']]
    documents = [wide_document(rows[i], setting, axis_hints=cfg.get('record', {}).get('axis_hints')) for i in order]
    query = wide_query(q['q'], setting)
    start = clock()
    try:
        out = post(dict(query=query, documents=documents, top_n=len(documents))) if post else \
              _ce_scores(query, documents, cfg, min(1.0, cfg.get('record', {}).get('inject_deadline_sec', 1.0)))
        scores = parse_rerank(out, len(order))
        ranked = sorted(scores, key=lambda i: (-scores[i], order[i]))
        probe.update(status='forced_gold_comparison', ce_query=query,
                     comparison_ids=[rows[i]['display_id'] for i in order],
                     forced_scores={rows[order[i]]['display_id']: s for i, s in scores.items()},
                     forced_ranks={rows[order[i]]['display_id']: n + 1 for n, i in enumerate(ranked)},
                     document_chars={rows[i]['display_id']: len(doc) for i, doc in zip(order, documents)})
    except Exception as exc:
        probe.update(status='probe_failed', reason=type(exc).__name__ + ':' + str(exc))
    probe['sec'] = clock() - start
    return probe


def choose(report, diagnostic_report=None):
    """진단 회귀까지 합격한 경우만 선택한다. 진단은 진단 역할로 평가했고 조정 문항과 다른 문항 집합이어야 한다.
    봉인은 이 설정을 고정해 단회 사용한다."""
    valid = []
    diagnostic_report = diagnostic_report or {}
    independent = (diagnostic_report.get('role') == 'diagnostic' and report.get('question_set_sha256')
                   and diagnostic_report.get('question_set_sha256') not in (None, report['question_set_sha256']))
    for metric in report['metrics']:
        setting = validate_setting(metric)
        diag = next((d for d in (diagnostic_report.get('metrics', []) if independent else [])
                     if all(d.get(k) == v for k, v in setting.items())), None)
        if metric['passed'] and diag and diag['passed']:
            valid.append(metric)
    valid.sort(key=lambda m: (-m['recall_at_5'], -m['precision_at_5'], m['latency_p95'],
                              (GRID_V2['candidates'] + ['W']).index(m['candidate']),
                              m.get('threshold', 0), m.get('ce_threshold', -3)))
    return validate_setting(valid[0]) if valid else None


def claim_sealed(path, config_path, ledger_path):
    """문항을 열기 전에 O_EXCL로 단회 열람을 소비한다. 중단/실패도 재열람하지 않는다."""
    ledger = Path(ledger_path).expanduser()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    record = dict(state='claimed_before_read', questions_path=os.path.abspath(path),
                  config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
                  time=time.time())
    with ledger.open('x', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    return ledger, record


def experiment_manifest(cfg, store, rows, docs):
    code = ['inject_eval.py', 'record/inject_vec.py', 'record/hooks.py', 'record/vectors.py',
            'record/rows.py', 'record/search_text.py', 'record/usage.py', 'record/__init__.py', 'search.py', 'text.py', 'embed.py', 'conv.py']
    rc = cfg.get('record', {})
    wide = rc.get('inject_candidate') == 'W'
    return dict(model=cfg.get('embed', {}).get('model', 'bge-m3'),
                model_id=cfg.get('embed', {}).get('model_id', cfg.get('embed', {}).get('model', 'bge-m3')),
                generation=store.get('generation') if store else None,
                snapshot_fingerprint=store.get('snapshot_fingerprint') if store else None,
                hook_pool_sha256=hashlib.sha256(json.dumps([(r['page_id'], r['fingerprint'], doc)
                                                          for r, doc in zip(rows, docs)], ensure_ascii=False).encode()).hexdigest(),
                input_version='inject-projections-v3-search-text' if wide else 'inject-current-body-v1-full',
                projection_vector_dir=rc.get('projection_vector_dir'),
                ce_axis_hints=rc.get('axis_hints'),
                document_split=dict(version=cfg.get('splitter_version', 1), overlap=cfg.get('chunk_overlap', 100)),
                features=dict(vectors=rc.get('vectors', True), semantic_tick=rc.get('semantic_tick', False)),
                baseline=dict(min_score=rc.get('inject_min_score', 3.0), maximum=rc.get('inject_max', 5)),
                deadline_sec=min(1.0, rc.get('inject_deadline_sec', 1.0)),
                rerank=dict(cfg.get('rerank', {}),
                            topn='setting.n_ce' if wide else 20,
                            max_chars='setting.ce_max_chars' if wide else 600, autostart=False),
                code_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in code})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--questions', required=True)
    ap.add_argument('--record-questions')
    ap.add_argument('--projection-dir', help='별도 proj-v2 저장소 경로; 기존 config는 수정하지 않음')
    ap.add_argument('--diagnostic-ids', nargs='+', help='진단 출력 대상 ID; 조정 문항에는 적용하지 않음')
    ap.add_argument('--probe-ids', nargs='+', default=[], help='후보 밖 gold 별도 CE 대조; 운영 선택·성적에는 미사용')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--grid')
    group.add_argument('--config')
    ap.add_argument('--diagnostics', help='진단 문항 JSON')
    ap.add_argument('--diagnostic-result', help='고정 설정의 기존 진단 결과 JSON')
    ap.add_argument('--diagnostic', action='store_true', help='검토된 14개 진단 문항을 별도 판정')
    ap.add_argument('--select-out', help='조정과 진단을 통과한 설정만 이 경로에 배타적으로 고정')
    ap.add_argument('--sealed-once', action='store_true')
    ap.add_argument('--sealed-log', default='~/.local/state/brain/inject_eval/sealed-once.json')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)
    ledger = record = None
    try:
        selected = None
        if args.grid:
            if args.sealed_once:
                raise ValueError('봉인에는 고정 설정 필요')
            settings = grid_settings(json.loads(Path(args.grid).read_text()))
        else:
            selected = json.loads(Path(args.config).read_text())
            settings = [validate_setting(selected)]
        cfg = load_config()
        from .record import cfg as record_cfg
        cfg = dict(cfg, record=record_cfg())
        wide = all(s['candidate'] == 'W' for s in settings)
        if args.projection_dir:
            if args.sealed_once and args.projection_dir != cfg['record'].get('projection_vector_dir'):
                raise ValueError('봉인 실행은 운영 투영 경로 재지정 금지')
            cfg['record']['projection_vector_dir'] = args.projection_dir
        if wide and not args.sealed_once:
            cfg = setting_config(cfg, settings[0])
        con = sqlite3.connect('file:%s?mode=ro' % os.path.expanduser(cfg['record']['db']), uri=True)
        try:
            con.row_factory = sqlite3.Row
            con.execute('BEGIN')
            docs, _, rows = relevant_pool(con)
        finally:
            con.close()
        store = load_record_store(projection_config(cfg) if wide else cfg)
        manifest = experiment_manifest(cfg, store, rows, docs)
        if args.sealed_once:
            if (not selected.get('tune_passed') or not selected.get('diagnostic_passed')
                    or selected.get('experiment') != manifest):
                raise ValueError('봉인 전 조정/진단 합격 및 동일 코드/설정/모델/세대 고정 필요')
            rc = cfg['record']
            if (rc.get('inject_mode', 'semantic') != 'semantic' or
                    rc.get('inject_candidate', 'B') != selected['candidate'] or
                    (selected['candidate'] != 'W' and rc.get('inject_threshold', 0.55) != selected['threshold']) or
                    (selected['candidate'] == 'W' and wide_options(cfg) != {k: selected[k] for k in W_DEFAULTS}) or
                    (selected['candidate'] == 'BC' and
                     (rc.get('inject_ce_threshold', -2) != selected['ce_threshold'] or
                      rc.get('inject_ce_topn', 20) != selected['ce_topn']))):
                raise ValueError('운영 주입 설정을 선택된 후보/하한으로 먼저 고정해야 함')
            ledger, record = claim_sealed(args.questions, args.config, args.sealed_log)
        questions = load_questions(args.questions, args.record_questions)
        if args.sealed_once and (args.diagnostic or args.record_questions or args.diagnostics or args.select_out or args.probe_ids
                                 or any(q.get('split') != 'sealed' for q in questions)):
            raise ValueError('봉인 실행에는 sealed split의 단일 고정 평가만 허용')
        diagnostic = args.diagnostic or bool(args.record_questions)
        report = evaluate(questions, settings, rows, docs, cfg, store, diagnostic=diagnostic, probe_ids=args.probe_ids)
        report['experiment'] = manifest
        diagnostics = None
        if args.diagnostics:
            diagnostic_questions = load_questions(args.diagnostics)
            if args.diagnostic_ids:
                diagnostic_questions = [q for q in diagnostic_questions if q['id'] in args.diagnostic_ids]
                if {q['id'] for q in diagnostic_questions} != set(args.diagnostic_ids):
                    raise ValueError('진단 ID 누락')
            diagnostics = evaluate(diagnostic_questions, settings, rows, docs, cfg, store, diagnostic=True,
                                   probe_ids=args.probe_ids)
            diagnostics['experiment'] = manifest
            report['diagnostics'] = diagnostics
        if args.diagnostic_result:
            diagnostics = json.loads(Path(args.diagnostic_result).read_text())
            if diagnostics.get('experiment') != manifest:
                raise ValueError('진단 코드/설정/코퍼스/모델 불일치')
        report['selected'] = choose(report, diagnostics)
        report['passed'] = all(m['passed'] for m in report['metrics']) if diagnostic else report['selected'] is not None
        if args.sealed_once:
            report['passed'] = all(m['passed'] for m in report['metrics'])
        report['questions_sha256'] = hashlib.sha256(Path(args.questions).read_bytes()).hexdigest()
        report['settings'] = settings
        report['code_sha256'] = manifest['code_sha256']
        if args.select_out:
            report['selected_written'] = False
            if args.grid and not diagnostic and report['selected'] and report['splits'] == ['tune']:
                fixed = dict(report['selected'], tune_passed=True, diagnostic_passed=True,
                             tune_sha256=report['questions_sha256'], experiment=manifest,
                             diagnostic_questions=diagnostics['question_ids'])
                with open(args.select_out, 'x', encoding='utf-8') as f:
                    json.dump(fixed, f, ensure_ascii=False, indent=2)
                report['selected_written'] = True
        if ledger:
            record.update(state='finished', questions_sha256=report['questions_sha256'],
                          passed=report['passed'], generation=report['generation'], code_sha256=report['code_sha256'])
            ledger.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['passed'] else 1
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(json.dumps(dict(error=type(exc).__name__ + ':' + str(exc), passed=False), ensure_ascii=False))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
