import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import time
import unittest
from unittest.mock import patch

from brain.record.inject_vec import candidate_order, select_candidates, semantic_relevant
from tests.semantic_fixtures import SemanticFixture


class InjectMaximumTests(unittest.TestCase):
    def test_semantic_and_lexical_share_one_maximum(self):
        cfg = dict(record=dict(inject_max=3))
        computed = dict(indices=[0, 1], cosines=[1, 1, -float('inf'), -float('inf'), -float('inf')],
                        lexical_indices=[2, 3, 4])
        with patch('brain.record.inject_vec._compute', return_value=computed):
            result = semantic_relevant([{}] * 5, cfg, '질문', [(4, i) for i in range(5)])
        self.assertFalse(result['fallback'])
        self.assertEqual(result['indices'], [0, 1, 2])

    def test_semantic_candidates_respect_configured_maximum(self):
        for candidate in ('B', 'V', 'R'):
            for maximum in (0, 1, 3):
                with self.subTest(candidate=candidate, maximum=maximum):
                    cfg = dict(record=dict(inject_candidate=candidate, inject_max=maximum))
                    computed = dict(indices=list(range(5)), cosines=[1] * 6, lexical_indices=[])
                    with patch('brain.record.inject_vec._compute', return_value=computed):
                        result = semantic_relevant([{}] * 6, cfg, '질문', [(1, i) for i in range(6)])
                    self.assertFalse(result['fallback'])
                    self.assertEqual(result['indices'], list(range(maximum)))

    def test_eval_replay_drops_gold_that_the_hook_would_cut(self):
        from brain.inject_eval import _item
        rows = [dict(display_id='R%d' % i) for i in range(4)]
        bm25 = [(4, i) for i in range(4)]
        cosines = [0.9, 0.8, 0.7, 0.6]
        question = dict(id='q', q='질문', label='positive', gold_any=['R3'], allowed_ids=['R3'], forbidden_ids=[])
        setting = dict(candidate='B', threshold=0.55)
        result = dict(fallback=False, cosines=cosines, indices=[], lexical_indices=[], reason='selected', sec=0.0,
                      generation=1, min_score=3.0, maximum=3)
        item = _item(question, rows, bm25, result, setting)
        self.assertEqual(item['ids'], ['R0', 'R1', 'R2'])
        self.assertFalse(item['hit'])
        # 훅이 실제로 보내는 결과와 같은 행이다.
        cfg = dict(record=dict(inject_max=3, inject_candidate='B', inject_threshold=0.55))
        computed = dict(indices=[], cosines=cosines, lexical_indices=[])
        with patch('brain.record.inject_vec._compute', return_value=computed):
            hook = semantic_relevant(rows, cfg, '질문', bm25)
        self.assertEqual([rows[i]['display_id'] for i in hook['indices']], item['ids'])
        result['maximum'] = 4
        self.assertTrue(_item(question, rows, bm25, result, setting)['hit'])

    def test_w_and_bm25_fallback_respect_maximum(self):
        cfg = dict(record=dict(inject_candidate='W', inject_max=3))
        with patch('brain.record.inject_vec._wide_relevant', return_value=dict(indices=list(range(5)))):
            result = semantic_relevant([{}] * 6, cfg, '질문', [(4, i) for i in range(6)])
        self.assertFalse(result['fallback'])
        self.assertEqual(result['indices'], [0, 1, 2])
        cfg['record']['vectors'] = False
        result = semantic_relevant([{}] * 6, cfg, '질문', [(4, i) for i in range(6)])
        self.assertTrue(result['fallback'])
        self.assertEqual(result['indices'], [0, 1, 2])

    def test_no_semantic_hits_keeps_prompt_output_none(self):
        from brain.record.hooks import on_prompt
        cfg = dict(record=dict(inject_max=3))
        computed = dict(indices=[], cosines=[0], lexical_indices=[])
        with patch('brain.load_config', return_value=cfg), \
             patch('brain.record.hooks.relevant_pool', return_value=(['본문'], [None], [{}])), \
             patch('brain.search.bm25_rank', return_value=[(99, 0)]), \
             patch('brain.record.inject_vec._compute', return_value=computed):
            self.assertIsNone(on_prompt(None, cfg['record'], dict(prompt='질문', isMeta=True)))


class InjectSemanticTests(SemanticFixture, unittest.TestCase):
    def test_w_low_cosine_is_reranked_before_any_cutoff(self):
        from brain.record.vectors import projection_config, sync_records
        self.add(); self.sync()
        self.cfg['record'].update(inject_candidate='W', projection_vector_dir=self.tmp.name + '/projections')
        pcfg = projection_config(self.cfg)
        sync_records(self.con, pcfg, embed_fn=self.fake)
        seen = []
        def post(body):
            seen.append(body)
            return {'results': [{'index': 0, 'relevance_score': 2}]}
        result = semantic_relevant(self.pool()[2], self.cfg, '질문', [(1, 0)],
                                   embed_fn=lambda ts: [[0, 1] for _ in ts], post=post)
        self.assertEqual(result['indices'], [0])
        self.assertEqual(result['cosines'], [0])
        self.assertEqual(set(result['projection_cosines']), {'title', 'body', 'context'})
        self.assertIn('현재 기록 제목\n현재 기록 본문', seen[0]['documents'][0])
        self.assertFalse(result['ce_fallback'])

    def test_7500_by_1024_loading_never_validates_stored_values(self):
        import platform
        from array import array
        from brain import embed
        from brain.record import inject_vec, vectors
        from brain.record.hooks import relevant
        self.con.executemany(
            'INSERT INTO records(page_id,db,display_id,title,status,props,kind) VALUES(?,?,?,?,?,?,?)',
            [(str(i), 'decision', 'DEC-' + str(i), '합성 제목 ' + str(i), '유효',
              json.dumps({'내용': '합성 본문'}), '결정') for i in range(7500)])
        self.con.commit()
        rows = self.pool()[2]
        keys = [r['page_id'] for r in rows]
        hashes = [r['input_hash'] for r in rows]
        fingerprints = [r['fingerprint'] for r in rows]
        vp, mp = vectors.store_paths(self.cfg)
        qvec = [1 / 32] * 1024
        values = array('f', qvec) * 7500
        embed.save_store('fake', 1024, [k + ':0-0' for k in keys], hashes, values, vp, mp,
                         input_version=vectors.INPUT_VERSION,
                         manifest=dict(row_keys=keys, state_fingerprints=fingerprints,
                                       snapshot_fingerprint=embed.text_hash(json.dumps(list(zip(keys, fingerprints, hashes))))))
        vectors._STORE_CACHE = None
        validate = embed._validate_vectors
        with patch.object(inject_vec, 'np', None), \
             patch.object(embed, '_validate_vectors', wraps=validate) as loaded, \
             patch.object(inject_vec, '_validate_vectors', wraps=validate) as query:
            started = time.perf_counter()
            audit = {}
            hits = relevant(self.con, self.cfg['record'], '합성 본문', cfg=self.cfg,
                            embed_fn=lambda texts: [qvec], audit=audit)
            relevant_sec = time.perf_counter() - started
            loaded.assert_not_called()
            query.assert_called_once()
            self.assertEqual(len(query.call_args.args[0]), 1)
        self.assertFalse(audit['fallback'], audit['reason'])
        self.assertEqual(len(hits), 5)
        store = vectors.load_record_store(self.cfg)
        started = time.perf_counter()
        for i in range(7500):
            vec = embed.normalize(values[i * 1024:(i + 1) * 1024])
            sum(a * b for a, b in zip(qvec, vec))
        previous_sec = time.perf_counter() - started
        started = time.perf_counter()
        scores = [inject_vec._cosine(qvec, store, i) for i in range(7500)]
        cosine_sec = time.perf_counter() - started
        self.assertAlmostEqual(scores[0], 1)
        print('BENCH python=%s numpy=off rows=7500 dim=1024 relevant_sec=%.6f previous_cosine_sec=%.6f cosine_sec=%.6f load_value_checks=%d'
              % (platform.python_version(), relevant_sec, previous_sec, cosine_sec, loaded.call_count))

    def test_bc_thresholds_topn_singleton_and_abstention(self):
        self.add(body='본문' * 400); self.sync()
        self.cfg['record'].update(inject_candidate='BC', inject_ce_threshold=-2)
        bodies = []
        def post(body):
            bodies.append(body)
            return {'results': [{'index': 0, 'relevance_score': -1}]}
        result = semantic_relevant(self.pool()[2], self.cfg, '질문 전체', [(1, 0)],
                                   self.store(), self.fake, post=post)
        self.assertEqual(result['indices'], [0])
        self.assertFalse(result['ce_fallback'])
        self.assertEqual(bodies[0], dict(query='질문 전체', documents=[('본문' * 400)[:600]], top_n=1))
        self.cfg['record']['inject_ce_threshold'] = 0
        result = semantic_relevant(self.pool()[2], self.cfg, '질문', [(99, 0)],
                                   self.store(), self.fake, post=post)
        self.assertEqual((result['indices'], result['reason']), ([], 'abstain'))
        scores = [0.8] * 25 + [0.99]
        ce = {i: 3 for i in range(25)}
        self.assertEqual(select_candidates([(1, i) for i in range(25)], scores, 'BC', 0.7,
                                           ce_scores=ce, ce_topn=20), list(range(5)))
        ce[8] = 10
        self.assertEqual(select_candidates([(1, i) for i in range(25)], scores, 'BC', 0.7,
                                           ce_scores=ce, ce_topn=20), [8, 0, 1, 2, 3])
        self.assertEqual(select_candidates([(1, i) for i in range(25)], scores, 'BC', 0.9,
                                           ce_scores=ce), [])

    def test_bc_server_errors_and_deadline_preserve_b_not_bm25(self):
        self.add(); self.add('b'); self.sync()
        rows, store = self.pool()[2], self.store()
        self.cfg['record'].update(inject_candidate='BC', inject_ce_threshold=0)
        rank = [(99, 1), (1, 0)]
        def off(body): raise OSError('off')
        for post in (off, lambda body: {'results': []},
                     lambda body: {'results': [{'index': 0, 'relevance_score': float('nan')}]},
                     lambda body: {'results': [{'index': 0, 'relevance_score': 1}] * 2}):
            result = semantic_relevant(rows, self.cfg, '질문', rank, store, self.fake, post=post)
            self.assertEqual(result['indices'], [0, 1])
            self.assertFalse(result['fallback'])
            self.assertTrue(result['ce_fallback'])
            self.assertEqual(result['stage'], 'B')
            self.assertTrue(result['ce_reason'])
        now = [0.0]
        def late(body):
            now[0] = 2.0
            return {'results': [{'index': i, 'relevance_score': -10} for i in range(2)]}
        result = semantic_relevant(rows, self.cfg, '질문', rank, store, self.fake,
                                   clock=lambda: now[0], post=late)
        self.assertEqual(result['indices'], [0, 1])
        self.assertTrue(result['ce_fallback'])
        self.assertIn('deadline', result['ce_reason'])

    def test_bc_real_path_uses_ce_cfg_and_http_timeout_without_starting_server(self):
        from brain.record.inject_vec import rerank_candidates
        self.add(); self.sync()
        cfg = copy.deepcopy(self.cfg)
        cfg['rerank'] = dict(url='http://fixture.invalid:8091', timeout_sec=30)
        cfg['record'].update(inject_candidate='BC')
        with patch('multiprocessing.get_context', side_effect=AssertionError('자식 context 금지')) as context, \
             patch('multiprocessing.Process', side_effect=AssertionError('자식 process 금지')) as process, \
             patch('multiprocessing.process.BaseProcess.start', side_effect=AssertionError('자식 start 금지')) as start, \
             patch('subprocess.Popen', side_effect=AssertionError('subprocess 금지')) as popen, \
             patch('brain.conv._http_json', return_value={'results': [{'index': 0, 'relevance_score': 1}]}) as http:
            result = rerank_candidates(self.pool()[2], cfg, '질문', [(1, 0)],
                                       dict(indices=[0], cosines=[1], generation='fixture'),
                                       clock=lambda: 10.0, deadline=10.5)
        context.assert_not_called(); process.assert_not_called(); start.assert_not_called(); popen.assert_not_called()
        self.assertEqual(result['indices'], [0])
        self.assertFalse(result['ce_fallback'])
        self.assertEqual(http.call_args.args[0], 'http://fixture.invalid:8091/v1/rerank')
        self.assertEqual(http.call_args.kwargs['timeout'], 0.5)

    def test_bc_hook_audits_b_degradation(self):
        from brain.record.hooks import relevant
        self.add(); self.sync()
        self.cfg['record'].update(inject_candidate='BC')
        def off(body): raise OSError('fixture_off')
        audit = {}
        hits = relevant(self.con, self.cfg['record'], '현재 기록', cfg=self.cfg,
                        store=self.store(), embed_fn=self.fake, audit=audit, post=off)
        self.assertEqual(hits[0][0], 'DEC-a')
        self.assertTrue(audit['ce_fallback'])
        self.assertEqual(audit['stage'], 'B')
        self.assertIn('fixture_off', audit['ce_reason'])
        self.assertIn('pool_read_sec', audit)

    def test_successful_zero_never_refills_bm25(self):
        self.assertEqual(select_candidates([(99, 0)], [0.2], 'B', 0.55), [])
        self.add(); self.sync()
        rows = self.pool()[2]
        result = semantic_relevant(rows, self.cfg, '부정과 숫자 20 전체 질문', [(99, 0)], self.store(), lambda texts: [[0, 1]])
        self.assertEqual((result['indices'], result['fallback'], result['reason']), ([], False, 'abstain'))

    def test_threshold_before_top5_and_stable_ties(self):
        scores = [0.1] * 5 + [0.55, 0.7, 0.55]
        self.assertEqual(select_candidates([(1, i) for i in range(8)], scores, 'R', 0.55), [6, 5, 7])
        self.assertEqual(select_candidates([(1, i) for i in reversed(range(8))], scores, 'B', 0.55), [6, 5, 7])
        self.assertEqual(select_candidates([(1, i) for i in range(8)], [0.55] * 8, 'V', 0.55), list(range(5)))

    def test_v_b_r_keep_distinct_candidate_limits(self):
        bm25 = [(1, i) for i in range(150)]
        scores = [0.1] * 150
        scores[120], scores[70], scores[40] = 0.99, 0.8, 0.6
        self.assertEqual(select_candidates(bm25, scores, 'V'), [120, 70, 40])
        self.assertEqual(select_candidates(bm25, scores, 'B'), [40])
        self.assertEqual(set(select_candidates(bm25, scores, 'R')), {120, 70, 40})
        scores[149] = 1
        self.assertIn(149, select_candidates(bm25[:100], scores, 'R'))
        self.assertNotIn(149, candidate_order(bm25, [0.1] * 150, 'R'))
        self.assertEqual(select_candidates([(0, 0)], [1], 'B'), [])

    def test_failure_returns_exact_old_bm25(self):
        self.add(); self.sync()
        rows, store = self.pool()[2], self.store()
        rank = [(8, 0), (2.99, 0)]
        for bad in ([[0, 0]], [[float('nan'), 1]], [[float('inf'), 1]], [[1, 0, 0]], [], [[1, 0], [1, 0]]):
            result = semantic_relevant(rows, self.cfg, '질문', rank, store, lambda texts: bad)
            self.assertEqual(result['indices'], [0]); self.assertTrue(result['fallback'])
        def off(texts):
            raise OSError('model_off')
        self.assertTrue(semantic_relevant(rows, self.cfg, '질문', rank, store, off)['fallback'])
        for field, value in [('model', 'wrong'), ('input_version', 'wrong'), ('model_id', 'wrong'), ('vecs', [])]:
            corrupt = dict(store, **{field: value})
            self.assertTrue(semantic_relevant(rows, self.cfg, '질문', rank, corrupt, self.fake)['fallback'])
        clock = iter([0, 2, 2]).__next__
        result = semantic_relevant(rows, self.cfg, '질문', rank, store, self.fake, clock=clock)
        self.assertEqual((result['indices'], result['fallback']), ([0], True))
        cfg = copy.deepcopy(self.cfg); cfg['record'].update(inject_min_score=2, inject_max=1)
        self.assertEqual(semantic_relevant(rows, cfg, '질문', [(2.5, 0)], store, off)['indices'], [0])

    def test_many_missing_is_failure_but_unrelated_pending_is_not(self):
        self.add(); self.sync(); self.add('b', body='다른 본문')
        self.cfg['record']['inject_repair_max_rows'] = 0
        result = semantic_relevant(self.pool()[2], self.cfg, '질문', [(8, 0)], self.store(), self.fake)
        self.assertTrue(result['fallback']); self.assertIn('incomplete_pool', result['reason'])
        self.sync()
        result = semantic_relevant(self.pool()[2], self.cfg, '질문', [(8, 0)], dict(self.store(), pending=['c']), self.fake)
        self.assertFalse(result['fallback'])

    def test_7440_rows_repairs_only_12_in_process_and_persists(self):
        import os
        from contextlib import ExitStack
        from brain.record.vectors import matching_rows
        self.cfg['embed']['model'] = 'bge-m3'
        def add_rows(start, end):
            self.con.executemany(
                'INSERT INTO records(page_id,db,title,status,props,kind) VALUES(?,?,?,?,?,?)',
                [(str(i), 'decision' if i % 2 else 'note', '제목 ' + str(i), '유효',
                  json.dumps({'내용': '본문 ' + str(i)}), '결정') for i in range(start, end)])
            self.con.commit()
        add_rows(0, 7428); self.sync(); add_rows(7428, 7440)
        rows = self.pool()[2]
        self.calls.clear()
        pid = os.getpid()
        def local(texts, cfg, timeout):
            self.assertEqual(os.getpid(), pid)
            self.assertEqual(cfg['embed']['model'], 'bge-m3')
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 1)
            return self.fake(texts)
        with ExitStack() as stack:
            sentinels = [stack.enter_context(patch(target, side_effect=AssertionError('자식 금지')))
                         for target in ('os.fork', 'os.posix_spawn', 'multiprocessing.get_context',
                                        'multiprocessing.Process', 'multiprocessing.process.BaseProcess.start',
                                        'subprocess.Popen')]
            stack.enter_context(patch('brain.record.inject_vec.ollama_embed', side_effect=local))
            result = semantic_relevant(rows, self.cfg, '질문', [(1, i) for i in range(7440)],
                                       clock=lambda: 0.0)
        for sentinel in sentinels:
            sentinel.assert_not_called()
        self.assertFalse(result['fallback'])
        self.assertEqual(result['reason'], 'selected')
        self.assertEqual(result['stage'], 'B')
        self.assertEqual(len(self.calls), 13)  # 질문 1 + 누락 행 12
        self.assertEqual(set(self.calls[1:]), {'제목 %d\n본문 %d' % (i, i) for i in range(7428, 7440)})
        self.assertEqual(len(matching_rows(rows, self.store())), 7440)
        self.calls.clear()
        again = semantic_relevant(rows, self.cfg, '질문', [(1, 0)], self.store(), self.fake)
        self.assertFalse(again['fallback'])
        self.assertEqual(self.calls, ['질문'])

    def test_default_repair_limit_64_and_many_missing_fallback(self):
        self.add(); self.sync()
        for i in range(65):
            self.add(str(i), body='새 본문 ' + str(i))
        rows, store = self.pool()[2], self.store()
        self.calls.clear()
        result = semantic_relevant(rows, self.cfg, '질문', [(8, 0)], store, self.fake)
        self.assertTrue(result['fallback'])
        self.assertIn('incomplete_pool', result['reason'])
        self.assertEqual(self.calls, [])
        result = semantic_relevant(rows[:-1], self.cfg, '질문', [(1, 0)], store, self.fake,
                                   clock=lambda: 0.0)
        self.assertFalse(result['fallback'])
        self.assertEqual(len(self.calls), 65)

    def test_failed_repair_is_lexical_only_for_that_row(self):
        self.add(); self.sync()
        self.add('b', body='실패 행'); self.add('c', body='성공 행')
        def partial(texts):
            if '실패 행' in texts[0]:
                raise TimeoutError('row_off')
            return self.fake(texts)
        result = semantic_relevant(self.pool()[2], self.cfg, '질문', [(4, 1), (1, 0), (1, 2)],
                                   self.store(), partial, clock=lambda: 0.0)
        self.assertFalse(result['fallback'])
        self.assertEqual(set(result['indices']), {0, 1, 2})
        self.assertEqual(result['lexical_indices'], [1])
        self.assertEqual(set(self.store()['row_keys']), {'a', 'c'})

    def test_repair_deadline_and_publish_failure_preserve_semantic_scores(self):
        self.add(); self.sync(); self.add('b', body='새 본문')
        rows, store = self.pool()[2], self.store()
        now = [0.0]
        def late(texts):
            if texts != ['질문']:
                now[0] = 2.0
            return self.fake(texts)
        result = semantic_relevant(rows, self.cfg, '질문', [(1, 0), (4, 1)], store, late,
                                   clock=lambda: now[0])
        self.assertFalse(result['fallback'])
        self.assertEqual(set(result['indices']), {0, 1})
        self.assertEqual(self.store()['row_keys'], ['a'])
        with patch('brain.record.vectors.save_store', side_effect=OSError('disk_off')):
            result = semantic_relevant(rows, self.cfg, '질문', [(1, 0), (4, 1)], store, self.fake,
                                       clock=lambda: 0.0)
        self.assertFalse(result['fallback'])
        self.assertEqual(set(result['indices']), {0, 1})
        self.assertEqual(self.store()['row_keys'], ['a'])

    def test_stale_row_uses_only_lexical_and_bc_preserves_it(self):
        from brain.record import inject_vec
        self.add(); self.add('b'); self.sync()
        self.con.execute('UPDATE records SET props=? WHERE page_id=?', (json.dumps({'내용': '새 입력'}), 'b'))
        self.con.commit()
        def off(texts):
            if texts != ['질문']:
                raise OSError('row_off')
            return [[1, 0]]
        def post(body):
            return {'results': [{'index': i, 'relevance_score': 1} for i in range(len(body['documents']))]}
        for backend in (None, inject_vec.np):
            for candidate in ('B', 'V', 'R', 'BC'):
                with self.subTest(candidate=candidate, numpy=backend is not None), patch.object(inject_vec, 'np', backend):
                    self.cfg['record']['inject_candidate'] = candidate
                    rows = self.pool()[2]
                    result = semantic_relevant(rows, self.cfg, '질문', [(4, 1), (1, 0)], self.store(), off, post=post)
                    self.assertFalse(result['fallback'])
                    self.assertEqual(result['indices'], [0, 1])
                    self.assertEqual(result['lexical_indices'], [1])
                    self.assertEqual(result['cosines'][1], -float('inf'))
                    result = semantic_relevant(rows, self.cfg, '질문', [(2, 1), (1, 0)], self.store(), off, post=post)
                    self.assertEqual(result['indices'], [0])

    def test_store_open_failures_including_sentinel_use_bm25(self):
        from brain.record.hooks import relevant
        from tests.semantic_fixtures import ExternalAccess
        for i in range(7):
            self.add(str(i))
        for error in (OSError('off'), PermissionError('blocked'), ValueError('bad'), ExternalAccess('sentinel')):
            with self.subTest(error=type(error).__name__), \
                 patch('brain.record.inject_vec.load_record_store', side_effect=error), \
                 patch('brain.record.inject_vec.ollama_embed') as query, \
                 patch('brain.search.bm25_rank', return_value=[(3.0, i) for i in range(6)] + [(2.99, 6)]):
                audit = {}
                hits = relevant(self.con, self.cfg['record'], '현재 기록', cfg=self.cfg, audit=audit)
                query.assert_not_called()
                self.assertEqual(len(hits), 5)
                self.assertEqual(audit['indices'], list(range(5)))
                self.assertTrue(audit['fallback'])
                self.assertEqual(audit['stage'], 'bm25')
                self.assertIn(type(error).__name__, audit['reason'])

    def test_store_open_does_not_swallow_process_control(self):
        self.add()
        for error in (KeyboardInterrupt(), SystemExit(), GeneratorExit()):
            with self.subTest(error=type(error).__name__), \
                 patch('brain.record.inject_vec.load_record_store', side_effect=error), \
                 self.assertRaises(type(error)):
                semantic_relevant(self.pool()[2], self.cfg, '질문', [(3, 0)])

    def test_deadline_stops_between_stages_and_does_not_retry(self):
        from brain.record.hooks import relevant
        self.add(); self.sync()
        rows, store = self.pool()[2], self.store()
        now = [10.0]
        def load(cfg):
            now[0] = 10.2
            return store
        def late(texts, cfg, timeout):
            self.assertAlmostEqual(timeout, 0.3)
            now[0] = 10.6
            return [[1, 0]]
        with patch('brain.record.inject_vec.load_record_store', side_effect=load), \
             patch('brain.record.inject_vec.ollama_embed', side_effect=late) as query:
            audit = {}
            hits = relevant(self.con, self.cfg['record'], '현재 기록', cfg=self.cfg,
                            clock=lambda: now[0], deadline=10.5, audit=audit)
        query.assert_called_once()
        self.assertEqual(len(hits), len(audit['indices']))
        self.assertEqual((audit['fallback'], audit['reason']), (True, 'TimeoutError:deadline'))
        self.assertIsNone(audit['cosines'])
        now[0] = 10.0
        with patch('brain.record.inject_vec.load_record_store', side_effect=load), \
             patch('brain.record.inject_vec.ollama_embed') as query:
            result = semantic_relevant(rows, self.cfg, '질문', [(8, 0)],
                                       clock=lambda: now[0], deadline=10.1)
        query.assert_not_called()
        self.assertEqual((result['indices'], result['fallback'], result['reason']),
                         ([0], True, 'TimeoutError:deadline'))

    def test_numpy_and_python_cosines_preserve_row_order_and_validation(self):
        from brain.record import inject_vec
        self.add(); self.add('b'); self.sync()
        rows = list(reversed(self.pool()[2]))
        store = dict(self.store(), vecs=[2, 0, -3, 4], row_norms=[2, 5])
        kwargs = dict(store=store, embed_fn=lambda texts: [[3, 4]], clock=lambda: 0.0)
        with patch.object(inject_vec, 'np', None):
            plain = semantic_relevant(rows, self.cfg, '질문', [(1, 0), (1, 1)], **kwargs)
        self.assertFalse(plain['fallback'])
        for actual, expected in zip(plain['cosines'], [0.28, 0.6]):
            self.assertAlmostEqual(actual, expected)
        if inject_vec.np is not None:
            with patch.object(inject_vec.np, 'matmul', wraps=inject_vec.np.matmul) as matmul, \
                 patch.object(inject_vec.np.linalg, 'norm', side_effect=AssertionError('저장 노름 재사용')):
                fast = semantic_relevant(rows, self.cfg, '질문', [(1, 0), (1, 1)], **kwargs)
            matmul.assert_called_once()
            self.assertEqual((fast['indices'], fast['fallback']), (plain['indices'], False))
            for actual, expected in zip(fast['cosines'], plain['cosines']):
                self.assertAlmostEqual(actual, expected)
        # 구 manifest(노름 없음)에서도 비정규화 행의 코사인을 보존한다.
        legacy = dict(store)
        legacy.pop('row_norms')
        with patch.object(inject_vec, 'np', None):
            result = semantic_relevant(rows, self.cfg, '질문', [(1, 0), (1, 1)],
                                       legacy, lambda texts: [[3, 4]], clock=lambda: 0.0)
        self.assertEqual(result['cosines'], plain['cosines'])


class WideInjectTests(SemanticFixture, unittest.TestCase):
    def test_w_missing_rows_never_repair_or_publish_in_hook(self):
        from brain.record.vectors import projection_config, store_paths
        rows = self.prepare()
        paths = [Path(store_paths(cfg)[1]) for cfg in (self.cfg, projection_config(self.cfg))]
        before = [path.read_bytes() for path in paths]
        self.add('new', title='새 제목', body='새 본문')
        rows = self.pool()[2]
        self.calls.clear()
        def post(body):
            return {'results': [{'index': i, 'relevance_score': 1 if '새 제목' in doc else -10}
                                for i, doc in enumerate(body['documents'])]}
        with patch('brain.record.inject_vec.repair_rows', side_effect=AssertionError('훅 repair 금지')) as repair:
            result = semantic_relevant(rows, self.cfg, '질문', [(9, i) for i in range(len(rows))],
                                       embed_fn=self.fake, post=post)
        repair.assert_not_called()
        self.assertEqual(self.calls, ['질문'])
        self.assertEqual([rows[i]['display_id'] for i in result['indices']], ['DEC-new'])
        self.assertEqual(result['projection_missing_rows'], 1)
        self.assertEqual(result['repair_reason'], 'background_sync_pending')
        self.assertFalse(result['ce_fallback'])
        self.assertEqual([path.read_bytes() for path in paths], before)

    def test_w_many_missing_rows_keep_current_scores_and_do_not_repair(self):
        self.prepare()
        for i in range(65):
            self.add('new-' + str(i))
        rows = self.pool()[2]
        self.calls.clear()
        def post(body):
            return {'results': [{'index': i, 'relevance_score': -10}
                                for i in range(len(body['documents']))]}
        with patch('brain.record.inject_vec.repair_rows', side_effect=AssertionError('훅 repair 금지')) as repair:
            result = semantic_relevant(rows, self.cfg, '질문', [(9, i) for i in range(len(rows))],
                                       embed_fn=self.fake, post=post)
        repair.assert_not_called()
        self.assertFalse(result['fallback'])
        self.assertFalse(result['ce_fallback'])
        self.assertEqual(result['stage'], 'W')
        self.assertEqual(result['projection_missing_rows'], 65)
        self.assertEqual(result['indices'], [])
        self.assertEqual(self.calls, ['질문'])

    def test_w_relative_gate_boundary_ties_singleton_and_top_one(self):
        from brain.record.inject_vec import select_w, W_DEFAULTS
        opt = dict(W_DEFAULTS, ce_threshold=-3.5, ce_min_gap=.5, ce_top_k=1)
        self.assertEqual(select_w({0: -3, 1: -3.5}, opt), ([0], None))
        self.assertEqual(select_w({0: -3, 1: -3.49}, opt), ([], 'below_ce_gap'))
        self.assertEqual(select_w({0: -3, 1: -3}, opt), ([], 'below_ce_gap'))
        self.assertEqual(select_w({0: -3}, opt), ([], 'ce_gap_unavailable'))
        self.assertEqual(select_w({0: -3.67, 1: -7}, opt), ([], 'below_ce_threshold'))
        self.assertEqual(select_w({0: -3.5}, dict(opt, ce_min_gap=0)), ([0], None))
        self.assertEqual(select_w({1: -3, 0: -3}, dict(opt, ce_min_gap=0)), ([0], None))

    def test_w_relative_abstention_does_not_refill_b_and_errors_still_fallback(self):
        rows = self.prepare(2)
        self.cfg['record']['inject_w'] = dict(ce_threshold=-3.5, ce_min_gap=.5)
        def post(body):
            return {'results': [{'index': 0, 'relevance_score': -3},
                                {'index': 1, 'relevance_score': -3.1}]}
        result = semantic_relevant(rows, self.cfg, '질문', [(99, 0), (99, 1)],
                                   embed_fn=self.fake, post=post)
        self.assertEqual(result['indices'], [])
        self.assertEqual(result['abstain_reason'], 'below_ce_gap')
        self.assertFalse(result['ce_fallback'])
        def off(body): raise OSError('off')
        result = semantic_relevant(rows, self.cfg, '질문', [(99, 0), (99, 1)],
                                   embed_fn=self.fake, post=off)
        self.assertEqual(result['indices'], [0, 1])
        self.assertTrue(result['ce_fallback'])

    def test_w_documents_keep_metadata_before_truncation_and_current_scope(self):
        from brain.record.inject_vec import wide_document
        row = dict(title='제목', axis='축', kind='종류', status='일부 대체',
                   props={'내용': '폐기본문', '적용 범위': '폐기범위', '남은 범위': '현재범위'})
        text = wide_document(row, dict(ce_document='context', ce_max_chars=100))
        self.assertEqual(text, '축\n종류\n제목\n남은 범위: 현재범위')
        self.assertEqual(wide_document(row, dict(ce_document='title', ce_max_chars=2)), '제목')
        self.assertEqual(wide_document(row, dict(ce_document='body', ce_max_chars=100)), '남은 범위: 현재범위')
        text = wide_document(dict(row, props={'남은 범위': '가' * 100}),
                             dict(ce_document='context', ce_max_chars=12))
        self.assertTrue(text.startswith('축\n종류\n제목\n'))
        self.assertEqual(len(text), 12)

    def test_w_v4_grid_replays_gates_but_not_input_profiles(self):
        from brain.inject_eval import evaluate, grid_settings
        from brain.record.vectors import load_record_store, projection_config
        self.prepare(2)
        docs, _, rows = self.pool()
        grid = dict(version=4, candidates=['W'],
                    profiles=[dict(ce_document='title'), dict(ce_document='body')],
                    gates=dict(ce_threshold=[-3.5, -2.5], ce_min_gap=[0, .5], ce_top_k=[1, 5]))
        settings = grid_settings(grid)
        calls = []
        def post(body):
            calls.append(body)
            return {'results': [{'index': 0, 'relevance_score': -3},
                                {'index': 1, 'relevance_score': -3.1}]}
        q = dict(id='fake', q='현재 기록', label='positive', gold_any=['DEC-0'],
                 allowed_ids=['DEC-0'], forbidden_ids=[])
        report = evaluate([q], settings, rows, docs, self.cfg,
                          load_record_store(projection_config(self.cfg)), self.fake, post=post)
        self.assertEqual(len(settings), 16)
        self.assertEqual(len(calls), 2)
        self.assertEqual(report['metrics'][0]['items'][0]['ids'], ['DEC-0'])
        self.assertEqual(report['metrics'][2]['items'][0]['ids'], [])
        self.assertEqual(report['metrics'][2]['items'][0]['abstain_reason'], 'below_ce_gap')
        self.assertIsNone(report['metrics'][0]['negative_ce_max'])
        from brain.inject_eval import _item
        from brain.record.inject_vec import gate_result
        raw = semantic_relevant(rows, self.cfg, q['q'], [(1, 0), (1, 1)],
                                embed_fn=self.fake, post=post)
        raw.update(min_score=3, maximum=5)
        runner_up = dict(q, gold_any=['DEC-1'], allowed_ids=['DEC-0', 'DEC-1'])
        item = _item(runner_up, rows, [(1, 0), (1, 1)], gate_result(raw, settings[0]), settings[0])
        self.assertEqual(item['gold']['DEC-1']['reason'], 'outside_ce_top_k')

    def test_w_losses_compare_b_055_instead_of_lexical_threshold(self):
        from brain.inject_eval import evaluate, validate_setting
        from brain.record.vectors import load_record_store, projection_config
        self.prepare()
        docs, _, rows = self.pool()
        q = dict(id='fake', q='질문', label='positive', gold_any=['DEC-0'],
                 allowed_ids=['DEC-0'], forbidden_ids=[])
        setting = validate_setting(dict(candidate='W', ce_threshold=-3.5))
        def post(body): return {'results': [{'index': 0, 'relevance_score': -4}]}
        # 어휘 하한 3 미만이지만 B 0.55는 선택하는 합성 사례다.
        with patch('brain.inject_eval.bm25_rank', return_value=[(1, 0)]):
            report = evaluate([q], [setting], rows, docs, self.cfg,
                              load_record_store(projection_config(self.cfg)), self.fake, post=post)
        self.assertEqual(report['metrics'][0]['lost_baseline_ids'], ['fake'])

    def test_w_probe_excluded_gold_is_separate_from_selection_and_metrics(self):
        from brain.inject_eval import evaluate, validate_setting
        from brain.record.vectors import load_record_store, projection_config
        self.prepare(3)
        docs, _, rows = self.pool()
        q = dict(id='probe', q='질문', label='positive', gold_any=['DEC-2'],
                 allowed_ids=['DEC-2'], forbidden_ids=[])
        setting = validate_setting(dict(candidate='W', n_ce=2, ce_threshold=-3.5))
        calls = []
        def post(body):
            calls.append(body)
            return {'results': [{'index': i, 'relevance_score': 3 if '제목 2' in doc else -4}
                                for i, doc in enumerate(body['documents'])]}
        report = evaluate([q], [setting], rows, docs, self.cfg,
                          load_record_store(projection_config(self.cfg)), self.fake, post=post,
                          probe_ids=['probe'])
        item = report['metrics'][0]['items'][0]
        self.assertEqual(len(calls), 2)
        self.assertEqual(item['ids'], [])
        self.assertFalse(item['hit'])
        self.assertNotIn('DEC-2', item['rerank_scores'])
        probe = report['probes'][0]
        self.assertTrue(probe['diagnostic_only'])
        self.assertEqual(probe['forced_ranks']['DEC-2'], 1)
        self.assertEqual(probe['forced_scores']['DEC-2'], 3)

    def test_w_projection_shortlist_can_recruit_single_projection_leader(self):
        from brain.record.inject_vec import wide_order, W_DEFAULTS
        opt = dict(W_DEFAULTS, n_vec=1, shortlist='projection_rrf')
        order = wide_order([(1, 0)], [.9, .8, .1], opt,
                           dict(title=[.1, .2, .9], body=[.9, .2, .1]))
        self.assertEqual(order[0], 0)
        self.assertIn(2, order)
        self.assertNotIn(1, order)

    def test_w_query_projection_and_negative_margin_are_measured(self):
        from brain.inject_eval import evaluate, validate_setting, setting_config
        from brain.record.vectors import load_record_store, projection_config
        from brain.record.hooks import relevant
        self.prepare(2)
        docs, _, rows = self.pool()
        settings = [validate_setting(dict(candidate='W', ce_threshold=-3.5, ce_query=mode,
                                          ce_top_k=1, ce_min_gap=.5)) for mode in ('raw', 'record_query')]
        calls = []
        def post(body):
            calls.append(body['query'])
            return {'results': [{'index': 0, 'relevance_score': -3.67},
                                {'index': 1, 'relevance_score': -7}]}
        q = dict(id='negative', q='현재 기록 어떻게 했지', label='negative', gold_any=[], allowed_ids=[], forbidden_ids=[])
        report = evaluate([q], settings, rows, docs, self.cfg,
                          load_record_store(projection_config(self.cfg)), self.fake, post=post)
        self.assertEqual(calls, [q['q'], '현재 기록'])
        self.assertAlmostEqual(report['metrics'][0]['negative_ce_margin'], .17)
        self.assertEqual(report['metrics'][0]['negative_ce_missing'], 0)
        cfg = setting_config(self.cfg, settings[1])
        audit = {}
        hits = relevant(self.con, cfg['record'], q['q'], cfg=cfg, embed_fn=self.fake, post=post, audit=audit)
        self.assertEqual(hits, [])
        self.assertEqual(report['metrics'][1]['items'][0]['ids'], [h[0] for h in hits])
        self.assertEqual(audit['abstain_reason'], 'below_ce_threshold')

    def test_w_v4_grid_and_options_reject_invalid_gate_settings(self):
        from brain.inject_eval import grid_settings, validate_setting
        for fields in (dict(ce_min_gap=-1), dict(ce_min_gap=float('nan')), dict(ce_top_k=0),
                       dict(ce_top_k=6), dict(ce_top_k=True), dict(ce_document='old_body'),
                       dict(ce_query='llm'), dict(shortlist='oracle')):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate_setting(dict(candidate='W', **fields))
        with self.assertRaises(ValueError):
            grid_settings(dict(version=4, candidates=['W'], profiles=[dict(ce_threshold=-3)],
                               gates=dict(ce_threshold=[-3], ce_min_gap=[0], ce_top_k=[5])))

    def test_w_second_grid_loads_and_retains_first_measured_profile(self):
        from brain.inject_eval import grid_settings
        grid = json.loads((Path(__file__).parent / 'inject_grid_w_v2.json').read_text())
        settings = grid_settings(grid)
        self.assertEqual(len(settings), 952)
        self.assertEqual({s['n_ce'] for s in settings}, {16, 20, 24})
        self.assertEqual({s['ce_document'] for s in settings}, {'legacy', 'title', 'body', 'context'})
        self.assertEqual((min(s['ce_threshold'] for s in settings), max(s['ce_threshold'] for s in settings)), (-5, -1))
        self.assertTrue(any(s['n_ce'] == 20 and s['ce_max_chars'] == 1600 and
                            s['projection_aggregate'] == 'mean' and s['ce_document'] == 'legacy' and
                            s['n_lex'] == s['n_vec'] == 200 for s in settings))

    def test_w_gate_replay_keeps_timeout_and_b_055_fallback_for_all_gates(self):
        from brain.inject_eval import evaluate, validate_setting
        from brain.record.vectors import load_record_store, projection_config
        self.prepare(2)
        docs, _, rows = self.pool()
        q = dict(id='fake', q='질문', label='positive', gold_any=['DEC-0'],
                 allowed_ids=['DEC-0'], forbidden_ids=[])
        settings = [validate_setting(dict(candidate='W', ce_threshold=t, ce_min_gap=.5, ce_top_k=1))
                    for t in (-5, -1)]
        now = [0.0]
        calls = []
        def late(body):
            calls.append(body)
            now[0] = 1.1
            return {'results': [{'index': i, 'relevance_score': -9} for i in range(2)]}
        with patch('brain.inject_eval.bm25_rank', return_value=[(1, 0), (1, 1)]):
            report = evaluate([q], settings, rows, docs, self.cfg,
                              load_record_store(projection_config(self.cfg)), self.fake, post=late,
                              clock=lambda: now[0])
        self.assertEqual(len(calls), 1)
        for metric in report['metrics']:
            self.assertEqual(metric['items'][0]['ids'], ['DEC-0', 'DEC-1'])
            self.assertEqual(metric['ce_fallback_count'], 1)
            self.assertEqual(metric['items'][0]['rerank_scores'], {})

    def test_w_cli_grid_diagnostics_and_synthetic_sealed_once_match_hook_setting(self):
        from brain import inject_eval
        from brain.record.inject_vec import W_DEFAULTS
        from brain.inject_eval import setting_config
        self.prepare()
        directory = Path(self.tmp.name)
        tune, diag, grid, fixed, sealed, ledger = [directory / name for name in
            ('w-tune.json', 'w-diag.json', 'w-grid.json', 'w-fixed.json', 'fake-sealed.json', 'w-ledger.json')]
        questions = [dict(id='F' + str(i), family_id='f' + str(i), q='positive' if i < 30 else 'negative',
                          split='tune', label='positive' if i < 30 else 'negative',
                          gold_any=['DEC-0'] if i < 30 else [], allowed_ids=['DEC-0'] if i < 30 else [],
                          forbidden_ids=[]) for i in range(40)]
        tune.write_text(json.dumps(questions))
        diag.write_text(json.dumps({'questions': [dict(questions[0], id=key) for key in ('N1', 'N5', 'N6')]}))
        grid.write_text(json.dumps(dict(version=3, candidates=['W'], **{k: [v] for k, v in W_DEFAULTS.items()})))
        sealed.write_text(json.dumps([dict(q, split='sealed') for q in questions]))
        real = semantic_relevant
        def fake(texts): return [[1, 0] if texts[0] == 'positive' else [0, 1]]
        def post(body):
            return {'results': [{'index': i, 'relevance_score': 2 if body['query'] == 'positive' else -2}
                                for i in range(len(body['documents']))]}
        def run(rows, cfg, prompt, bm25, store, embed_fn, clock, *, repair, **kwargs):
            self.assertIs(repair, False)
            return real(rows, cfg, prompt, bm25, store, fake, clock, post=post, repair=repair)
        with patch('brain.inject_eval.load_config', side_effect=lambda: self.cfg), \
             patch('brain.record.cfg', side_effect=lambda: self.cfg['record']), \
             patch('brain.inject_eval.semantic_relevant', side_effect=run):
            with redirect_stdout(io.StringIO()) as output:
                rc = inject_eval.main(['--questions', str(tune), '--grid', str(grid), '--diagnostics', str(diag),
                                       '--diagnostic-ids', 'N5', 'N6', '--select-out', str(fixed)])
            self.assertEqual(rc, 0, output.getvalue())
            report = json.loads(output.getvalue())
            self.assertEqual(report['diagnostics']['question_ids'], ['N5', 'N6'])
            self.assertEqual(report['metrics'][0]['positive_hit'], 30)
            self.assertEqual(report['metrics'][0]['negative_nonempty'], 0)
            chosen = json.loads(fixed.read_text())
            self.cfg = setting_config(self.cfg, chosen)
            self.cfg['record']['inject_w']['ce_threshold'] = 99
            args = ['--questions', str(sealed), '--config', str(fixed), '--sealed-once', '--sealed-log', str(ledger)]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(inject_eval.main(args), 1)
            self.assertFalse(ledger.exists())
            self.cfg = setting_config(self.cfg, chosen)
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(inject_eval.main(args), 0, output.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(inject_eval.main(args), 1)
            self.assertEqual(json.loads(ledger.read_text())['state'], 'finished')

    def test_w_keeps_projection_cosines_and_configurable_aggregation(self):
        from brain.record.vectors import projection_config, sync_records, projection_inputs
        rows = self.prepare()
        texts = projection_inputs(rows[0])
        def fake(inputs):
            return [[1, 0] if text == texts['title'] else [0, 1] if text == texts['body'] else [.6, .8]
                    for text in inputs]
        # 새 모델 출력으로 재생성하도록 기존 합성 저장소와 다른 경로를 쓴다.
        self.cfg['record']['projection_vector_dir'] = self.tmp.name + '/aggregate'
        sync_records(self.con, projection_config(self.cfg), embed_fn=fake)
        def post(body): return {'results': [{'index': 0, 'relevance_score': 2}]}
        for aggregate, expected in (('max', 1.0), ('mean', 1.6 / 3)):
            self.cfg['record']['inject_w'] = dict(projection_aggregate=aggregate)
            result = semantic_relevant(rows, self.cfg, '질문', [(1, 0)], embed_fn=self.fake, post=post)
            self.assertAlmostEqual(result['cosines'][0], expected)
            self.assertAlmostEqual(result['projection_cosines']['title'][0], 1)
            self.assertAlmostEqual(result['projection_cosines']['body'][0], 0)
            self.assertAlmostEqual(result['projection_cosines']['context'][0], .6)

    def test_hub_build_uses_readonly_db_and_only_projection_store(self):
        from brain import inject_hub
        from brain.record.vectors import store_paths, load_record_store, projection_config
        self.add(); self.sync()
        original = Path(store_paths(self.cfg)[1]).read_bytes()
        before_db = Path(self.cfg['record']['db']).read_bytes()
        cfg = copy.deepcopy(self.cfg)
        cfg['embed']['model'] = 'bge-m3'
        with patch('brain.inject_hub.load_config', return_value=cfg), \
             patch('brain.inject_hub.record_cfg', return_value=cfg['record']), \
             patch('brain.record.vectors.record_cfg', return_value=cfg['record']), \
             patch('brain.embed.ollama_embed', side_effect=lambda ts, cfg: self.fake(ts)), \
             patch('sqlite3.connect', wraps=sqlite3.connect) as connect, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(inject_hub.main(['build', '--projection-dir', self.tmp.name + '/proj']), 0)
        self.assertTrue(connect.call_args.args[0].endswith('?mode=ro'))
        self.assertEqual(json.loads(output.getvalue())['chunks'], 3)
        self.assertEqual(Path(store_paths(self.cfg)[1]).read_bytes(), original)
        self.assertEqual(Path(self.cfg['record']['db']).read_bytes(), before_db)

    def test_hub_latency_calls_relevant_with_full_budget_and_fake_services(self):
        from brain.inject_hub import measure
        self.prepare()
        def post(body):
            return {'results': [{'index': 0, 'relevance_score': 1}]}
        result = measure(self.cfg, [dict(id='fake', q='현재 기록')], 3, embed_fn=self.fake, post=post)
        self.assertEqual(result['count'], 3)
        self.assertEqual(result['fallback_count'], 0)
        self.assertIsNotNone(result['p50'])
        self.assertIsNotNone(result['p95'])
        self.assertEqual(result['samples'][0]['ids'], ['DEC-0'])

    def prepare(self, count=1):
        from brain.record.vectors import projection_config, sync_records
        for i in range(count):
            self.add(str(i), title='제목 ' + str(i))
        self.sync()
        self.cfg['record'].update(inject_candidate='W', projection_vector_dir=self.tmp.name + '/proj')
        sync_records(self.con, projection_config(self.cfg), embed_fn=self.fake)
        return self.pool()[2]

    def test_w_does_not_limit_to_five_before_ce_and_can_abstain(self):
        rows = self.prepare(8)
        def post(body):
            self.assertEqual(len(body['documents']), 8)
            return {'results': [{'index': i, 'relevance_score': 10 if i == 7 else -10} for i in range(8)]}
        result = semantic_relevant(rows, self.cfg, '질문', [(1, i) for i in range(8)],
                                   embed_fn=lambda ts: [[0, 1] for _ in ts], post=post)
        self.assertEqual(result['indices'], [7])
        def abstain(body):
            return {'results': [{'index': i, 'relevance_score': -10} for i in range(8)]}
        result = semantic_relevant(rows, self.cfg, '질문', [(99, i) for i in range(8)],
                                   embed_fn=self.fake, post=abstain)
        self.assertEqual(result['indices'], [])
        self.assertEqual(result['abstain_reason'], 'below_ce_threshold')

    def test_w_union_has_positive_lexical_200_and_vector_100_without_floor(self):
        from brain.record.inject_vec import wide_order, W_DEFAULTS
        scores = [.01] * 300
        scores[299] = .02
        order = wide_order([(1, i) for i in range(250)] + [(0, 298)], scores, W_DEFAULTS)
        self.assertIn(199, order)
        self.assertIn(299, order)
        self.assertNotIn(200, order)
        self.assertNotIn(298, order)
        self.assertEqual(len(set(order)), len(order))

    def test_w_ce_failure_and_deadline_return_configured_b(self):
        rows = self.prepare(2)
        query = lambda ts: [[.6, .8] for _ in ts]
        def off(body): raise OSError('fixture_ce_off')
        now = [0.0]
        def late(body):
            now[0] = 1.01
            return {'results': [{'index': i, 'relevance_score': -10} for i in range(2)]}
        for threshold, expected in ((.55, [0, 1]), (.99, [])):
            self.cfg['record']['inject_threshold'] = threshold
            for post in (off, lambda b: {'results': []}, late):
                now[0] = 0.0
                result = semantic_relevant(rows, self.cfg, '질문', [(1, 1), (1, 0)],
                                           embed_fn=query, clock=lambda: now[0], post=post)
                self.assertEqual(result['indices'], expected)
                self.assertEqual(result['stage'], 'B')
                self.assertTrue(result['ce_fallback'])
                self.assertTrue(result['ce_reason'])

    def test_w_projection_failure_keeps_b_and_document_scope_is_current(self):
        rows = self.prepare()
        self.con.execute('UPDATE records SET status=?, props=?',
                         ('일부 대체', json.dumps({'내용': '폐기본문', '적용 범위': '옛범위', '남은 범위': '현재범위'})))
        self.con.commit()
        from brain.record.vectors import projection_inputs
        row = self.pool()[2][0]
        for text in projection_inputs(row).values():
            self.assertNotIn('폐기본문', text)
            self.assertNotIn('옛범위', text)
        with patch('brain.record.inject_vec._projected_cosines', side_effect=ValueError('broken_projection')):
            result = semantic_relevant(rows, self.cfg, '질문', [(1, 0)], embed_fn=self.fake)
        self.assertEqual(result['indices'], [0])
        self.assertTrue(result['ce_fallback'])

    def test_w_eval_and_hook_share_selection_and_projection_diagnostics(self):
        from brain.inject_eval import evaluate, validate_setting, setting_config, grid_settings
        from brain.record.hooks import relevant
        from brain.record.vectors import load_record_store, projection_config
        self.prepare(2)
        docs, _, rows = self.pool()
        setting = validate_setting(dict(candidate='W', n_lex=200, n_vec=100, n_ce=40,
                                        projection_aggregate='mean', ce_threshold=1))
        self.cfg = setting_config(self.cfg, setting)
        def post(body):
            return {'results': [{'index': i, 'relevance_score': 2 if i == 1 else -2}
                                for i in range(len(body['documents']))]}
        q = dict(id='fake', q='현재 기록', label='positive', gold_any=['DEC-1'], allowed_ids=['DEC-1'], forbidden_ids=[])
        store = load_record_store(projection_config(self.cfg))
        report = evaluate([q], [setting], rows, docs, self.cfg, store, self.fake, post=post)
        audit = {}
        hits = relevant(self.con, self.cfg['record'], q['q'], cfg=self.cfg, store=store,
                        embed_fn=self.fake, post=post, audit=audit)
        item = report['metrics'][0]['items'][0]
        self.assertEqual(item['ids'], [hit[0] for hit in hits])
        self.assertEqual(set(item['gold']['DEC-1']['projection_ranks']), {'title', 'body', 'context'})
        self.assertTrue(item['gold']['DEC-1']['reranked'])
        grid = json.loads((Path(__file__).parent / 'inject_grid_w.json').read_text())
        self.assertEqual(len(grid_settings(grid)), 48)
        with self.assertRaises(ValueError): validate_setting(dict(candidate='W', n_ce=0))

    def test_eval_keeps_runtime_lexical_supplement_for_all_legacy_modes(self):
        from brain.inject_eval import evaluate
        self.add(); self.sync(); self.add('b', title='신규', body='신규')
        docs, _, rows = self.pool()
        def fake(texts):
            if texts != ['신규']:
                raise OSError('repair_off')
            return [[1, 0]]
        def post(body):
            return {'results': [{'index': i, 'relevance_score': 1} for i in range(len(body['documents']))]}
        q = dict(id='fake', q='신규', label='positive', gold_any=['DEC-b'], allowed_ids=['DEC-b'], forbidden_ids=[])
        for candidate in ('V', 'B', 'R', 'BC'):
            setting = dict(candidate=candidate, threshold=.55)
            if candidate == 'BC': setting.update(ce_threshold=0, ce_topn=20)
            cfg = copy.deepcopy(self.cfg)
            cfg['record'].update(inject_min_score=0, inject_candidate=candidate, inject_ce_threshold=0)
            report = evaluate([q], [setting], rows, docs, cfg, self.store(), fake, post=post)
            from brain.search import bm25_rank
            from brain.text import record_query
            result = semantic_relevant(rows, cfg, q['q'], bm25_rank(record_query(q['q']), docs),
                                       self.store(), fake, post=post)
            self.assertIn(1, result['lexical_indices'])
            self.assertEqual(report['metrics'][0]['items'][0]['ids'], [rows[i]['display_id'] for i in result['indices']])


class InjectEvalTests(SemanticFixture, unittest.TestCase):
    def test_v2_grid_shares_query_and_ce_scores_and_rejects_ce_fallback(self):
        from brain.inject_eval import evaluate, grid_settings, GRID_V2, validate_setting, choose
        self.add(); self.sync()
        docs, _, rows = self.pool()
        settings = grid_settings(GRID_V2)
        bc = [s for s in settings if s['candidate'] == 'BC']
        self.assertEqual(len(bc), len(GRID_V2['cosine_thresholds']) * 6)
        calls, embeds = [], []
        def post(body):
            calls.append(body)
            return {'results': [{'index': 0, 'relevance_score': -1.5}]}
        def fake(texts):
            embeds.extend(texts)
            return [[1, 0]]
        report = evaluate(self.questions(2), settings, rows, docs, self.cfg, self.store(), fake, post=post)
        self.assertEqual(len(embeds), 2)
        self.assertEqual(len(calls), 2)
        below = next(m for m in report['metrics'] if m['candidate'] == 'BC' and m['ce_threshold'] == -2)
        above = next(m for m in report['metrics'] if m['candidate'] == 'BC' and m['ce_threshold'] == -1)
        self.assertEqual(below['items'][0]['ids'], ['DEC-a'])
        self.assertEqual(above['items'][0]['ids'], [])
        self.assertEqual(next(iter(above['items'][0]['gold'].values()))['reason'], 'below_ce_threshold')
        selected = dict(candidate='BC', threshold=0.4, ce_threshold=-2, ce_topn=20)
        self.assertEqual(validate_setting(selected), selected)
        m = dict(selected, passed=True, recall_at_5=1, precision_at_5=1, latency_p95=0.1)
        tune = dict(metrics=[m], role='tune', question_set_sha256='tune')
        diag = dict(role='diagnostic', question_set_sha256='diag')
        self.assertIsNone(choose(tune, dict(diag, metrics=[dict(m, ce_threshold=-1)])))
        self.assertEqual(choose(tune, dict(diag, metrics=[m])), selected)
        def off(body): raise OSError('off')
        report = evaluate(self.questions(2), [selected], rows, docs, self.cfg, self.store(), fake, post=off)
        self.assertEqual(report['metrics'][0]['fallback_count'], 2)
        self.assertEqual(report['metrics'][0]['ce_fallback_count'], 2)
        self.assertEqual(json.loads((Path(__file__).parent / 'inject_grid_v2.json').read_text()), GRID_V2)

    def questions(self, n=40):
        return [dict(id=str(i), family_id='f' + str(i), q='현재 기록', label='positive' if i < n // 2 else 'negative',
                     gold_any=['DEC-a'] if i < n // 2 else [], allowed_ids=['DEC-a'] if i < n // 2 else [],
                     forbidden_ids=[] if i < n // 2 else ['DEC-a']) for i in range(n)]

    def test_candidates_share_one_query_vector_and_metrics(self):
        from brain.inject_eval import evaluate, grid_settings, GRID
        self.add(); self.sync()
        docs, _, rows = self.pool()
        calls = []
        def fake(texts):
            calls.extend(texts)
            return [[1, 0] if len(calls) <= 20 else [0, 1]]
        report = evaluate(self.questions(), grid_settings(GRID), rows, docs, self.cfg, self.store(), fake)
        self.assertEqual(len(calls), 40)
        self.assertEqual(len(report['metrics']), 21)
        metric = report['metrics'][0]
        self.assertEqual((metric['negative_zero_count'], metric['positive_hit'], metric['recall_at_5']), (20, 20, 1))
        self.assertEqual((metric['forbidden_count'], metric['outside_allowed_count'], metric['fallback_count']), (0, 0, 0))
        self.assertEqual(metric['lost_baseline_ids'], [])
        self.assertTrue(metric['passed'])
        self.assertIsNotNone(metric['latency_p50']); self.assertIsNotNone(metric['latency_p95'])

    def test_quality_rejects_fallback_losses_and_unreviewed_labels(self):
        from brain.inject_eval import evaluate
        self.add(); self.sync(); docs, _, rows = self.pool()
        q = self.questions(2)
        q[0]['evidence'] = {'independent_review': 'pending_hub'}
        def off(texts): raise OSError('off')
        r = evaluate(q, [dict(candidate='V', threshold=0.7)], rows, docs, self.cfg, self.store(), off)
        m = r['metrics'][0]
        self.assertEqual(m['fallback_count'], 2); self.assertFalse(m['passed'])
        self.assertIn('label_review_pending', m['failure_reasons'])
        # BM25가 맞힌 문항의 기권은 개별 손실이다.
        for i in range(20): self.add(str(i), title='무관어', body='무관어')
        self.sync(); docs, _, rows = self.pool()
        q[0]['q'] = '현재 기록 제목 현재 기록 본문'
        r = evaluate(q, [dict(candidate='V', threshold=0.7)], rows, docs, self.cfg, self.store(), lambda texts: [[0, 1]])
        self.assertEqual(r['metrics'][0]['lost_baseline_ids'], ['0'])

    def test_sealed_claim_precedes_read_and_is_once_even_after_failure(self):
        from brain.inject_eval import claim_sealed
        config = Path(self.tmp.name) / 'selected.json'; config.write_text('{}')
        ledger = Path(self.tmp.name) / 'ledger.json'
        sealed = Path(self.tmp.name) / 'does-not-exist.json'
        claim_sealed(str(sealed), str(config), str(ledger))
        self.assertEqual(json.loads(ledger.read_text())['state'], 'claimed_before_read')
        with self.assertRaises(FileExistsError):
            claim_sealed(str(sealed), str(config), str(ledger))

    def test_evaluate_marks_role_and_question_set_so_tune_report_is_not_a_diagnostic(self):
        from brain.inject_eval import evaluate, choose
        self.add(); self.sync(); docs, _, rows = self.pool()
        settings = [dict(candidate='V', threshold=0.7)]
        embed = lambda texts: [[1, 0]]
        tune = evaluate(self.questions(2), settings, rows, docs, self.cfg, self.store(), embed)
        again = evaluate(self.questions(2), settings, rows, docs, self.cfg, self.store(), embed, diagnostic=True)
        self.assertEqual((tune['role'], again['role']), ('tune', 'diagnostic'))
        self.assertEqual(tune['question_set_sha256'], again['question_set_sha256'])
        self.assertIsNone(choose(tune, again))

    def test_selection_requires_diagnostics_and_registered_grid(self):
        from brain.inject_eval import choose, grid_settings, GRID
        with self.assertRaises(ValueError): grid_settings(dict(GRID, max_results=6))
        metric = dict(candidate='B', threshold=0.55, passed=True, recall_at_5=1, precision_at_5=1, latency_p95=0.1)
        report = dict(metrics=[metric], role='tune', question_set_sha256='tune')
        diag = dict(metrics=[metric], role='diagnostic', question_set_sha256='diag')
        self.assertIsNone(choose(report))
        self.assertEqual(choose(report, diag), dict(candidate='B', threshold=0.55))
        self.assertIsNone(choose(report, dict(diag, metrics=[dict(metric, passed=False)])))
        # 같은 보고서를 진단으로 지정하거나, 진단 역할·문항 집합이 아니면 선택하지 않는다.
        self.assertIsNone(choose(report, report))
        self.assertIsNone(choose(report, dict(diag, question_set_sha256='tune')))
        self.assertIsNone(choose(report, dict(diag, role='tune')))
        self.assertIsNone(choose(report, dict(metrics=[metric])))

    def test_cli_operating_store_freeze_and_sealed_once_use_no_real_model(self):
        from brain import inject_eval
        self.add(); self.sync()
        questions = self.questions()
        for q in questions:
            q.update(q='positive' if q['label'] == 'positive' else 'negative', split='tune')
        diagnostics = []
        for i in range(1, 11):
            history = i in (8, 9)
            diagnostics.append(dict(id='N' + str(i), q='negative' if history else 'positive',
                                    label='negative' if history else 'positive', intent='history' if history else 'current',
                                    gold_any=[] if history else ['DEC-a'], allowed_ids=[] if history else ['DEC-a'],
                                    forbidden_ids=['DEC-a'] if history else []))
        diagnostics.extend(dict(id='X' + str(i), q='negative', label='negative', gold_any=[],
                                allowed_ids=[], forbidden_ids=['DEC-a']) for i in range(1, 5))
        directory = Path(self.tmp.name)
        tune, diag, grid, fixed, sealed, ledger = [directory / name for name in
                                                  ('tune.json', 'diag.json', 'grid.json', 'fixed.json', 'sealed.json', 'ledger.json')]
        tune.write_text(json.dumps(questions)); diag.write_text(json.dumps(diagnostics)); grid.write_text(json.dumps(inject_eval.GRID))
        sealed.write_text(json.dumps([dict(q, split='sealed') for q in questions]))
        real = semantic_relevant
        calls = []
        def fake(texts):
            calls.extend(texts)
            return [[1, 0] if texts[0] == 'positive' else [0, 1]]
        def select(rows, cfg, prompt, bm25, store, embed_fn, clock, *, repair):
            self.assertIs(repair, False)
            return real(rows, cfg, prompt, bm25, store, fake, clock, repair=repair)
        with patch('brain.inject_eval.load_config', return_value=self.cfg), \
             patch('brain.record.cfg', return_value=self.cfg['record']), \
             patch('brain.inject_eval.semantic_relevant', side_effect=select):
            with redirect_stdout(io.StringIO()) as output:
                rc = inject_eval.main(['--questions', str(tune), '--grid', str(grid), '--diagnostics', str(diag),
                                       '--select-out', str(fixed), '--json'])
            self.assertEqual(rc, 0)
            report = json.loads(output.getvalue())
            self.assertTrue(report['selected_written']); self.assertEqual(len(calls), 54)
            self.assertEqual(json.loads(fixed.read_text())['experiment']['generation'], self.store()['generation'])
            chosen = json.loads(fixed.read_text())
            self.cfg['record'].update(inject_candidate=chosen['candidate'], inject_threshold=chosen['threshold'])
            with redirect_stdout(io.StringIO()) as output:
                rc = inject_eval.main(['--questions', str(sealed), '--config', str(fixed), '--sealed-once',
                                       '--sealed-log', str(ledger), '--json'])
            self.assertEqual(rc, 0); self.assertEqual(len(calls), 94)
            self.assertEqual(json.loads(ledger.read_text())['state'], 'finished')
            with redirect_stdout(io.StringIO()):
                rc = inject_eval.main(['--questions', str(sealed), '--config', str(fixed), '--sealed-once',
                                       '--sealed-log', str(ledger), '--json'])
            self.assertEqual(rc, 1); self.assertEqual(len(calls), 94)
        self.assertFalse((directory / 'record_vectors').exists())

    def test_tuning_copy_is_exact_registered_input(self):
        root = Path(__file__).resolve().parent.parent
        original = root / 'data/t4/evalset/tune40.json'
        if not original.is_file() or not Path(__file__).with_name('t4_inject_tune40.json').is_file():
            self.skipTest('비교할 파일이나 등록 원본 data/t4/evalset/tune40.json이 없는 사본')
        self.assertEqual(Path(__file__).with_name('t4_inject_tune40.json').read_bytes(), original.read_bytes())

    def test_grid_is_exact_registered_input(self):
        from brain.inject_eval import GRID
        self.assertEqual(json.loads(Path(__file__).with_name('inject_grid.json').read_text()), GRID)


class InjectPoolCacheTests(SemanticFixture, unittest.TestCase):
    def test_5600_semantic_path_never_starts_process(self):
        import os
        from array import array
        from brain.record import hooks, inject_vec, vectors
        self.con.executemany('INSERT INTO records(page_id,db,display_id,title,status,props,kind) VALUES(?,?,?,?,?,?,?)',
                             [(str(i), 'decision' if i % 2 else 'note', 'DEC-' + str(i),
                               '현재 기록 ' + str(i), '유효', json.dumps({'내용': '현재 기록 본문'}), '결정') for i in range(5600)])
        self.con.commit()
        docs, _, rows = self.pool()
        store = dict(model='fake', model_id='fake', input_version=vectors.INPUT_VERSION, dim=1024,
                     row_keys=[r['page_id'] for r in rows], hashes=[r['input_hash'] for r in rows],
                     state_fingerprints=[r['fingerprint'] for r in rows],
                     vecs=array('f', [2] + [0] * 1023) * 5600, generation='synthetic-5600')
        pid = os.getpid()
        def embed(texts, cfg, timeout):
            self.assertEqual(os.getpid(), pid)
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 1)
            return [[3] + [0] * 1023]
        audit = {}
        with patch('multiprocessing.get_context', side_effect=AssertionError('자식 context 금지')) as context, \
             patch('multiprocessing.Process', side_effect=AssertionError('자식 process 금지')) as process, \
             patch('multiprocessing.process.BaseProcess.start', side_effect=AssertionError('자식 start 금지')) as start, \
             patch('os.fork', side_effect=AssertionError('fork 금지')) as fork, \
             patch('subprocess.Popen', side_effect=AssertionError('subprocess 금지')) as popen, \
             patch('brain.record.inject_vec.ollama_embed', side_effect=embed) as query:
            started = time.perf_counter()
            hits = hooks.relevant(self.con, self.cfg['record'], '현재 기록', cfg=self.cfg,
                                  store=store, clock=lambda: 0.0, audit=audit)
            elapsed = time.perf_counter() - started
        context.assert_not_called(); process.assert_not_called(); start.assert_not_called(); popen.assert_not_called()
        fork.assert_not_called()
        query.assert_called_once()
        self.assertEqual(len(docs), 5600)
        self.assertEqual(len(audit['cosines']), 5600)
        self.assertEqual(len(hits), 5)
        self.assertFalse(audit['fallback'])
        self.assertEqual((audit['reason'], audit['generation']), ('selected', 'synthetic-5600'))
        print('\nSEMANTIC_PROFILE ' + json.dumps(dict(rows=5600, dim=1024, wall_sec=elapsed,
                                                      numpy_version=getattr(inject_vec.np, '__version__', None),
                                                      fallback=audit['fallback'], reason=audit['reason'])))

    def test_5600_pool_profile_and_cross_process_cache(self):
        from brain.record import hooks, vectors
        from brain.record.usage import retro_unconfirmed_ids
        from brain import text
        body = '현재 결정 기록의 적용 범위와 시행 조건을 확인한다. ' * 20
        self.con.executemany('INSERT INTO records(page_id,db,display_id,title,status,props,kind) VALUES(?,?,?,?,?,?,?)',
                             [(str(i), 'decision' if i % 2 else 'note', 'DEC-' + str(i),
                               '현재 기록 ' + str(i), '유효', json.dumps({'내용': body}), '결정') for i in range(5600)])
        self.con.commit()
        start = time.perf_counter()
        skip = retro_unconfirmed_ids(self.con)
        raw = [dict(r) for r in self.con.execute("SELECT * FROM records WHERE db='decision'") if r['page_id'] not in skip]
        raw += [dict(r) for r in self.con.execute("SELECT * FROM records WHERE db='note'")]
        db_sec = time.perf_counter() - start
        self.assertEqual(len(raw), 5600)
        del raw
        stages = dict(tokenize=0.0, project_row=0.0, record_vector_rows=0.0, store=0.0)
        def timed(name, fn):
            def call(*args, **kwargs):
                start = time.perf_counter()
                try: return fn(*args, **kwargs)
                finally: stages[name] += time.perf_counter() - start
            return call
        with patch('brain.text.tokenize', side_effect=timed('tokenize', text.tokenize)) as tokenize, \
             patch('brain.record.vectors.project_row', side_effect=timed('project_row', vectors.project_row)) as project, \
             patch('brain.record.vectors.record_vector_rows', side_effect=timed('record_vector_rows', vectors.record_vector_rows)) as record_rows:
            start = time.perf_counter(); cold = hooks.relevant_pool(self.con); cold_sec = time.perf_counter() - start
            cold_calls = (tokenize.call_count, project.call_count, record_rows.call_count)
            warm_audit = {}
            start = time.perf_counter(); warm = hooks.relevant_pool(self.con, audit=warm_audit); warm_sec = time.perf_counter() - start
        print('\nPOOL_PROFILE ' + json.dumps(dict(rows=5600, db_sec=db_sec, cold_sec=cold_sec, warm_sec=warm_sec, **stages)))
        self.assertEqual(len(cold[0]), 5600)
        self.assertTrue(cold is warm, '질문마다 토큰화/투영을 반복하면 안 됨')
        self.assertEqual((tokenize.call_count, project.call_count, record_rows.call_count), cold_calls,
                         '메모리 적중 시 토큰화/투영을 반복하면 안 됨')
        self.assertEqual(warm_audit['pool_cache'], 'memory')
        self.assertEqual([len(part) for part in cold], [5600, 5600, 5600])
        cache_dir = str(Path(self.tmp.name) / 'pool-cache')
        start = time.perf_counter()
        hooks.relevant_pool(self.con, cache_dir=cache_dir)
        build_sec = time.perf_counter() - start
        with patch.object(hooks, '_POOL_CACHE', None), \
             patch('brain.text.tokenize', side_effect=AssertionError('재토큰화')), \
             patch('brain.record.vectors.project_row', side_effect=AssertionError('재투영')):
            audit = {}
            start = time.perf_counter()
            disk = hooks.relevant_pool(self.con, cache_dir=cache_dir, audit=audit)
            disk_sec = time.perf_counter() - start
        self.assertTrue(disk == cold)
        self.assertEqual(audit['pool_cache'], 'disk')
        print('POOL_DISK_PROFILE ' + json.dumps(dict(sec=disk_sec, build_sec=build_sec, **audit)))

    def test_pool_cache_invalidates_local_external_and_rollback_changes(self):
        from brain.record.hooks import relevant_pool
        self.add(); old = self.pool()
        self.con.execute("UPDATE records SET status='철회됨'")
        self.assertEqual(self.pool()[2], [])
        self.con.rollback()
        self.assertEqual(self.pool(), old)
        other = sqlite3.connect(self.tmp.name + '/fixture.db')
        try:
            other.execute("UPDATE records SET props=?", (json.dumps({'내용': '수정된 본문'}),))
            other.commit()
        finally:
            other.close()
        self.assertIn('수정된 본문', self.pool()[2][0]['props']['내용'])
        self.con.execute("UPDATE records SET kind='설정 변경', status='미확정'"); self.con.commit()
        self.assertEqual(self.pool()[2], [])

    def test_5600_store_and_record_rows_profile(self):
        from brain.record import vectors
        from brain.embed import load_store
        body = '현재 결정 기록의 적용 범위와 시행 조건을 확인한다. ' * 20
        self.con.executemany('INSERT INTO records(page_id,db,display_id,title,status,props,kind) VALUES(?,?,?,?,?,?,?)',
                             [(str(i), 'decision' if i % 2 else 'note', 'DEC-' + str(i),
                               '현재 기록 ' + str(i), '유효', json.dumps({'내용': body}), '결정') for i in range(5600)])
        self.con.commit()
        start = time.perf_counter(); vectors.record_vector_rows(self.con); row_sec = time.perf_counter() - start
        vectors.sync_records(self.con, self.cfg, embed_fn=lambda texts: [[1] + [0] * 1023 for _ in texts])
        vp, mp = vectors.store_paths(self.cfg)
        start = time.perf_counter(); uncached = load_store(vp, mp); uncached_sec = time.perf_counter() - start
        with patch.object(vectors, '_STORE_CACHE', None):
            start = time.perf_counter(); cold = self.store(); cold_sec = time.perf_counter() - start
            start = time.perf_counter(); warm = self.store(); warm_sec = time.perf_counter() - start
        self.assertTrue(cold is warm)
        self.assertEqual((len(uncached['row_keys']), uncached['dim']), (5600, 1024))
        print('\nSTORE_PROFILE ' + json.dumps(dict(rows=5600, dim=1024, record_vector_rows_sec=row_sec,
                                                   uncached_sec=uncached_sec, cold_sec=cold_sec, warm_sec=warm_sec)))
    def test_store_cache_avoids_reload_and_invalidates_generation_and_corruption(self):
        from brain.record import vectors
        self.add(); self.sync()
        with patch('brain.record.vectors.load_store', wraps=vectors.load_store) as load:
            first = self.store(); second = self.store()
            self.assertIs(first, second)
            self.assertEqual(load.call_count, 1)
        self.add('b', body='변경'); self.sync()
        current = self.store()
        self.assertNotEqual(first['generation'], current['generation'])
        vector_path = Path(self.cfg['record']['vector_dir']) / current['file']
        vector_path.write_bytes(b'broken')
        self.assertIsNone(self.store())
