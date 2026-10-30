import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import importlib.util
import unittest
from unittest.mock import patch

from brain import embed


class RelatedTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('brain.related'), '관련 보기 구현 필요')
        from brain import related
        self.mod = related
        self.rows = [self.row('decision', 'DEC-4', '출발 본문', [1, 0]),
                     self.row('decision', 'DEC-9', '관련 결정', [.8, .6]),
                     self.row('docs', 'fixtures/docs/캐릭터.md', '캐릭터 그림', [.9, .43589]),
                     self.row('conv', 'conv-positive-1', '그림 분담 대화', [.7, .71414]),
                     self.row('docs', 'fixtures/docs/분담.md', '문서 출발', [1, 0])]

    def row(self, source, key, text, vector, **kw):
        return dict(source=source, key=key, path=key, text=text, heading=key, start=1, end=1,
                    vector=vector, model='fake', model_id='fake', dim=2, **kw)

    def test_decision_and_document_seed_rank_three_sources(self):
        for seed in ('DEC-4', 'fixtures/docs/분담.md'):
            rs = self.mod.related(seed, candidates=self.rows)
            self.assertTrue({'decision', 'docs', 'conv'} <= {r['source'] for r in rs})
            self.assertEqual([r['score'] for r in rs], sorted([r['score'] for r in rs], reverse=True))
            self.assertTrue(all(r['via'] == 'vec' for r in rs))

    def test_self_copy_uuid_and_inactive_are_excluded(self):
        self.rows += [self.row('docs', 'copy', '출발 본문', [1, 0]),
                      self.row('decision', 'closed', '철회', [1, 0], active=False),
                      self.row('conv', 'conv-positive-1', '다른 조각', [1, 0]),
                      self.row('conv', 'skip', '요약', [1, 0], skip=True)]
        rs = self.mod.related('DEC-4', candidates=self.rows)
        self.assertFalse({'DEC-4', 'copy', 'closed', 'skip'} & {r['key'] for r in rs})
        self.assertEqual(sum(r['key'] == 'conv-positive-1' for r in rs), 1)

    def test_document_uses_all_chunks_in_blocks(self):
        rows = [self.row('docs', 'seed', '앞', [0, 1]),
                self.row('docs', 'seed', '뒤', [1, 0]),
                self.row('docs', 'answer', '정답', [1, 0])]
        rs = self.mod.related('seed', candidates=rows, block_size=1)
        self.assertEqual((rs[0]['key'], rs[0]['score']), ('answer', 1))
        self.assertEqual(len(rs), 1)

    def test_search_annotation_keeps_main_results_and_calls_no_model(self):
        results = [dict(self.rows[0], score=4.2), dict(self.rows[-1], score=2.3)]
        with patch.object(embed, 'ollama_embed', side_effect=AssertionError), \
             patch.object(embed, 'query_vector', side_effect=AssertionError):
            rs = self.mod.annotate(results, candidates=self.rows)
        for old, new in zip(results, rs):
            self.assertEqual(old, {k: v for k, v in new.items() if k not in ('related', 'reason')})
            self.assertLessEqual(len(new['related']), 3)
        self.assertNotIn('related', results[0])
        # 실제 search의 key는 본문 해시다. seed 해석은 그 해시가 아닌 색인 경로를 쓴다.
        result = dict(self.rows[-1], key='본문해시', score=2.3)
        result.pop('source')
        annotated = self.mod.annotate([result], candidates=self.rows)
        self.assertTrue(annotated[0]['related'])
        from brain.__main__ import main
        import io
        import json
        from contextlib import redirect_stdout
        with patch('brain.search.search', return_value=[result]), \
             patch.object(self.mod, 'load_candidates', return_value=(self.rows, [])), \
             patch.object(embed, 'ollama_embed', side_effect=AssertionError):
            with redirect_stdout(io.StringIO()) as output:
                main(['search', '그림', '--json'])
            with_related = json.loads(output.getvalue())
            with redirect_stdout(io.StringIO()) as output:
                main(['search', '그림', '--json', '--no-related'])
            without = json.loads(output.getvalue())
            self.assertEqual(without, [{k: v for k, v in r.items() if k not in ('related', 'reason')} for r in with_related])

    def test_missing_vector_uses_labelled_bm25_and_unknown_seed_errors(self):
        for r in self.rows:
            r['vector'] = None
        self.rows[0]['text'] = '캐릭터 그림'
        rs = self.mod.related('DEC-4', candidates=self.rows)
        self.assertTrue(rs)
        self.assertTrue(all(r['via'] == 'bm25' for r in rs))
        with patch('builtins.open', side_effect=AssertionError('임의 파일 읽기 금지')):
            with self.assertRaisesRegex(ValueError, '출발점'):
                self.mod.related('/unknown/path', candidates=self.rows)
        for row in self.rows:
            row['text'] = ''
        annotated = self.mod.annotate([self.rows[0]], candidates=self.rows)
        self.assertEqual(annotated[0]['related'], [])
        self.assertEqual(annotated[0]['reason'], 'seed_vector_unavailable')

    def test_expired_budget_keeps_vectors_without_full_bm25(self):
        # 한 블록을 계산한 직후 예산 소진: 이미 찾은 뜻 비교 결과를 버리지 않는다.
        clock = iter([0, 0, 1, 1, 1, 1, 1, 1])
        with patch.object(self.mod.time, 'monotonic', side_effect=lambda: next(clock, 1)), \
             patch('brain.search.bm25_rank', side_effect=AssertionError('예산 소진 뒤 전체 BM25 금지')):
            rs, reason = self.mod.related('DEC-4', candidates=self.rows, block_size=1, return_reason=True)
        self.assertTrue(rs)
        self.assertTrue(all(r['via'] == 'vec' for r in rs))
        self.assertEqual(reason, 'display_budget')

    def test_large_vector_pool_uses_blocks_without_python_dot_products(self):
        import time
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy 없는 환경은 허브에서 성능 확인')
        # 기본 모델과 같은 1024차원. 벡터가 있을 때 문자열 매칭은 필요 없다.
        vector = np.zeros(1024, dtype=np.float32)
        vector[0] = 1
        rows = [dict(self.rows[0], vector=vector, dim=1024)]
        rows.extend(self.row(('decision', 'docs', 'conv')[i % 3], str(i), '후보 ' + str(i),
                             vector) for i in range(8192))
        for row in rows:
            row['dim'] = 1024
        started = time.monotonic()
        with patch('brain.search.bm25_rank', side_effect=AssertionError('정상 벡터는 BM25 금지')):
            rs = self.mod.related('DEC-4', candidates=rows)
        elapsed = time.monotonic() - started
        self.assertEqual(len(rs), 6)
        self.assertTrue(all(r['via'] == 'vec' for r in rs))
        self.assertLess(elapsed, .2)
        print('합성 related: 8192행×1024차원, %.6f초, 결과 %d개 vec' % (elapsed, len(rs)))

    def test_semantic_candidate_load_does_not_build_bm25_index(self):
        import os
        import tempfile
        from brain import conv, search
        with tempfile.TemporaryDirectory() as directory:
            state = conv.load_semantic_state(directory)
            state['delta'] = [dict(uuid='app', source='claude_app', title='앱', file='fixture.json',
                                   role='user', text='합성 대화', start=0, end=5)]
            conv.publish_semantic_state(directory, state)
            cfg = dict(embed=dict(model='fake'), record=dict(semantic_dir=directory,
                       db=os.path.join(directory, 'missing.db')))
            with patch.object(search, 'load_chunks', return_value=[]), \
                 patch.object(self.mod, '_cached_store', return_value=None), \
                 patch.object(conv, 'piece_index', side_effect=AssertionError('관련 보기는 BM25 색인 불필요')):
                rows, errors = self.mod.load_candidates(cfg)
            self.assertEqual([r['key'] for r in rows], ['app'])

    def test_three_persisted_vector_stores_load_without_model_calls(self):
        import json
        import os
        import sqlite3
        import tempfile
        from brain import search
        from brain.record import semantic, vectors
        from brain.record.db import SCHEMA
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(embed=dict(model='fake', model_id='fixture', max_chars=2000), record=dict(
                db=os.path.join(directory, 'fixture.db'), vector_dir=os.path.join(directory, 'records'),
                semantic_dir=os.path.join(directory, 'conv'), vectors=True))
            con = sqlite3.connect(cfg['record']['db'])
            try:
                con.row_factory = sqlite3.Row
                con.executescript(SCHEMA)
                for key in ('DEC-4', 'DEC-5'):
                    con.execute('INSERT INTO records(page_id,db,title,status,props) VALUES(?,?,?,?,?)',
                                (key, 'decision', key, '유효', json.dumps({'내용': '뜻이 비슷한 ' + key})))
                con.commit()
                fake = lambda texts: [[1, 0] for _ in texts]
                vectors.sync_records(con, cfg, embed_fn=fake)
            finally:
                con.close()
            doc = dict(path='fixture.md', text='다른 어휘의 문서', heading='문서', start=1, end=1)
            with open(os.path.join(directory, 'chunks.jsonl'), 'w') as f:
                f.write(json.dumps(doc) + '\n')
            vp, mp = os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json')
            embed.sync([doc], cfg, embed_fn=fake, vec_path=vp, meta_path=mp, input_version='docs-v1')
            message = dict(uuid='app', text='또 다른 어휘의 대화', title='앱', file='fixture.json', role='user')
            semantic.tick(cfg, messages=[message], out_dir=cfg['record']['semantic_dir'], embed_fn=fake, now=1000)
            with patch.object(search, 'DATA', directory), \
                 patch.object(embed, 'VEC_PATH', vp), patch.object(embed, 'META_PATH', mp), \
                 patch.object(embed, 'ollama_embed', side_effect=AssertionError('표시 중 모델 금지')), \
                 patch.object(embed, 'query_vector', side_effect=AssertionError('질의 벡터 재계산 금지')):
                candidates, errors = self.mod.load_candidates(cfg)
                self.assertEqual(errors, [])
                rs, reason = self.mod.related('DEC-4', candidates=candidates, return_reason=True)
            self.assertIsNone(reason)
            self.assertEqual({r['source'] for r in rs}, {'decision', 'docs', 'conv'})
            self.assertTrue(all(r['via'] == 'vec' for r in rs))

    def test_missing_and_incompatible_candidates_do_not_replace_vector_results(self):
        self.rows[1]['vector'] = None
        self.rows[1]['text'] = '출발 본문 낱말'
        self.rows[2]['model_id'] = 'other-model'
        self.rows[2]['text'] = '출발 본문 다른 모델'
        rs, reason = self.mod.related('DEC-4', candidates=self.rows, return_reason=True)
        self.assertEqual(reason, 'candidate_vector_unavailable')
        self.assertEqual(rs[0]['via'], 'vec')
        self.assertEqual({r['via'] for r in rs}, {'vec', 'bm25'})

    def test_vectors_still_work_without_numpy(self):
        with patch.dict('sys.modules', {'numpy': None}):
            rs = self.mod.related('DEC-4', candidates=self.rows)
        self.assertEqual({r['source'] for r in rs}, {'decision', 'docs', 'conv'})
        self.assertTrue(all(r['via'] == 'vec' for r in rs))
