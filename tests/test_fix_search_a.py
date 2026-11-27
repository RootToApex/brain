"""검색과 임베딩 첫 묶음의 회귀 시험."""
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

from tests import TEST_ROOT
from brain import conv, embed, indexer, related, search
from brain.record import semantic, status


class SearchFixTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(embed={'model': 'fake', 'keep_alive': '45m'}, record={'vectors': False},
                        recency_days=30, recency_boost=0)

    def doc(self, i, body):
        return dict(path='fixture-%s.md' % i, heading='제목', text=body, start=1, end=1,
                    axis='문서', mtime=0, input_version='docs-v2')

    def message(self, i, body):
        return dict(uuid=str(i), text=body, session_id='s', file='fixture.jsonl', line=1,
                    ts='2000-01-01', role='user')

    def model(self, texts):
        return [[1, 0] for _ in texts]

    def tick(self, messages, now, pressure=None):
        return semantic.tick(self.cfg, str(self.root), messages=messages, embed_fn=self.model,
                             now=now, clock=lambda: 0, pressure=pressure)

    def test_document_fifo_stale_vector_and_night_resume(self):
        vp, mp = self.root / 'vectors.f32', self.root / 'vectors_meta.json'
        seen = []
        def model(ts):
            seen.extend(ts)
            return self.model(ts)
        def sync(chunks, limit, now):
            return embed.sync(chunks, self.cfg, model, str(vp), str(mp), input_version='docs-v2',
                              max_new=limit, keep_stale=True, now=now)
        sync([self.doc(0, '옛 본문')], None, 10)
        edited, waiting, fresh = (self.doc(0, '새 본문'), self.doc(1, '먼저 대기'), self.doc(2, '나중 대기'))
        sync([waiting, edited], 0, 20)
        store = embed.load_store(str(vp), str(mp))
        rs = search.search('다른 어휘', chunks=[edited], cfg=self.cfg, store=store, qvec=[1, 0], mode='vec')
        self.assertEqual((rs[0]['text'], rs[0]['score']), ('새 본문', 1))
        self.assertIn('2개 · 최장 1분', status._embedding_backlog_lines(
            {}, now=80, document_dir=str(self.root), conversation_dir=str(self.root))[0])
        seen.clear()
        self.assertEqual(sync([fresh, edited, waiting], 1, 90)['pending'], 2)
        self.assertEqual(sync([fresh, edited, waiting], None, 100)['pending'], 0)
        self.assertEqual(seen, [embed.embed_text(c, self.cfg) for c in (waiting, edited, fresh)])

    def test_conversation_night_resumes_and_keeps_old_row(self):
        directory = str(self.root)
        messages = [self.message(i, '기존 내용 %d' % i) for i in range(20)]
        self.assertEqual(self.tick(messages, 100)['pending'], 4)
        messages[0] = self.message(0, '수정한 내용 0')
        self.assertEqual(self.tick(messages, 130, lambda: 'critical')['pending'], 5)
        rs = conv.search('임의', mode='vec', corpus=conv.Corpus(directory), cfg=self.cfg,
                         qvec=[1, 0], fresh=False, k=20)
        self.assertIn(('0', '수정한 내용 0'), [(r['uuid'], r['text']) for r in rs])
        self.assertIn('5개 · 최장 1분', status._embedding_backlog_lines(
            {}, now=160, document_dir=directory, conversation_dir=directory)[-1])
        self.assertEqual(semantic.drain_night(self.cfg, directory, deadline=0, clock=lambda: 0,
                                             embed_fn=self.model)['pending'], 5)
        seen = []
        def night_model(ts):
            seen.extend(ts)
            return self.model(ts)
        self.assertEqual(semantic.drain_night(self.cfg, directory, deadline=10, clock=lambda: 0,
                                             embed_fn=night_model)['pending'], 0)
        self.assertIn('기존 내용 16', seen[0])
        self.assertIn('수정한 내용 0', seen[-1])

    def test_document_night_keeps_completed_batches_at_deadline(self):
        directory = str(self.root)
        cfg = dict(self.cfg, index_md_max_lines=30)
        chunks = [self.doc(i, '문서 내용 %d' % i) for i in range(35)]
        seen = []
        clock = [1]
        def request(ts, cfg, timeout=None):
            seen.extend(ts)
            clock[0] += 2
            return self.model(ts)
        with patch.object(indexer, 'DATA', directory), patch.object(semantic, '_request', side_effect=request), \
             patch.object(indexer.time, 'monotonic', side_effect=lambda: clock[0]):
            indexer._publish_v2([], chunks, [], cfg, False, None, 0)
            day = indexer.embed_documents(cfg)
            self.assertEqual((day['new'], day['pending']), (16, 19))
            first_night = indexer.embed_documents(cfg, all_pending=True, deadline=clock[0] + 2)
            self.assertEqual((first_night['new'], first_night['pending']), (8, 11))
            next_night = indexer.embed_documents(cfg, all_pending=True, deadline=clock[0] + 10)
            self.assertEqual((next_night['new'], next_night['pending']), (11, 0))
        self.assertEqual(seen, [embed.embed_text(c, cfg) for c in chunks])

    def test_idle_tick_loads_one_snapshot_without_copying_rows(self):
        messages = [self.message(i, '본문 %d' % i) for i in range(8)]
        self.tick(messages, 100)
        conv.compact(str(self.root), self.cfg)
        class CountedArray(array):
            rows_read = 0
            def __getitem__(self, key):
                if isinstance(key, slice):
                    type(self).rows_read += 1
                return super().__getitem__(key)
        real_load = embed.load_store
        def load(*args, **kwargs):
            store = real_load(*args, **kwargs)
            if store:
                store['vecs'] = CountedArray('f', store['vecs'])
            return store
        with patch.object(conv, 'semantic_snapshot', wraps=conv.semantic_snapshot) as snapshot, \
             patch.object(embed, 'load_store', side_effect=load) as load_store:
            self.assertEqual(self.tick(messages, 130)['new'], 0)
        self.assertEqual(snapshot.call_count, 1)
        self.assertEqual(load_store.call_count, 1)
        self.assertEqual(CountedArray.rows_read, 0)

    def test_background_requests_use_hook_keep_alive(self):
        seen = []
        def request(texts, cfg, timeout=None):
            seen.append(cfg['embed']['keep_alive'])
            return self.model(texts)
        with patch.object(semantic, '_request', side_effect=request):
            indexer._embed_document_vectors([self.doc(0, '문서')], self.cfg, str(self.root), None)
            semantic.tick(self.cfg, str(self.root), messages=[self.message(0, '대화')],
                          now=100, clock=lambda: 0)
        self.assertEqual(seen, ['45m', '45m'])

    def test_bm25_uses_saved_base_and_preserves_replacement_order(self):
        directory = str(self.root)
        msgs = [self.message(i, '공통 낱말 %d' % i) for i in range(4)]
        self.tick(msgs, 100)
        conv.compact(directory, self.cfg)
        msgs[1] = self.message(1, '공통 교체 낱말')
        self.tick(msgs, 130)
        with patch.object(conv, 'tokenize', wraps=conv.tokenize) as tokens:
            cached = conv.Corpus(directory)
        self.assertEqual(tokens.call_count, 1)
        expected = conv.Corpus(directory, with_bm25=False)
        expected.post, expected.dl = conv.piece_index(expected.pieces)
        expected.avg = sum(expected.dl) / len(expected.dl)
        self.assertEqual(cached.bm25('공통 낱말'), expected.bm25('공통 낱말'))
        options = dict(cfg=self.cfg, mode='hybrid', qvec=[1, 0], fresh=False)
        self.assertEqual(conv.search('공통 낱말', corpus=cached, **options),
                         conv.search('공통 낱말', corpus=expected, **options))
        index = Path(conv.load_semantic_state(directory)['base_dir']) / 'bm25.pkl'
        os.utime(index, ns=(0, 0))
        with patch.object(conv, 'tokenize', wraps=conv.tokenize) as tokens:
            rebuilt = conv.Corpus(directory)
        self.assertEqual(tokens.call_count, len(expected.pieces))
        self.assertEqual(rebuilt.bm25('공통 낱말'), expected.bm25('공통 낱말'))

    def test_related_reuses_main_search_chunks_and_document_store(self):
        generation = self.root / 'documents-fixture'
        generation.mkdir()
        chunks = [dict(self.doc(i, body), document_generation=str(generation))
                  for i, body in enumerate(('사과 배', '사과 딸기'))]
        (self.root / 'documents.json').write_text(json.dumps({'generation': generation.name}), encoding='utf-8')
        (generation / 'chunks.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in chunks), encoding='utf-8')
        hashes = [embed.text_hash(embed.embed_text(c, self.cfg)) for c in chunks]
        vp, mp = str(generation / 'vectors.f32'), str(generation / 'vectors_meta.json')
        embed.save_store('fake', 2, [embed.chunk_id(c) for c in chunks], hashes,
                         array('f', [1, 0, 1, 0]), vp, mp)
        cfg = dict(self.cfg, record=dict(self.cfg['record'], db=str(self.root / 'missing.db'),
                                         semantic_dir=str(self.root)))
        with patch.object(search, 'DATA', str(self.root)), \
             patch.object(search, 'load_chunks', wraps=search.load_chunks) as load_chunks, \
             patch.object(embed, 'load_store', wraps=embed.load_store) as load_store, \
             patch.dict(related._STORE_CACHE, clear=True), patch.dict(related._DOCUMENT_CACHE, clear=True):
            results = search.search('사과', axis='문서', cfg=cfg, qvec=[1, 0])
            self.assertEqual(load_chunks.call_count, 1)
            self.assertEqual(load_store.call_count, 1)
            for ticks, sizes in [([0] * 10, [1, 1]), ([0, 0, 0, 0, 0, 1, 1, 2], [1, 0])]:
                load_chunks.reset_mock()
                load_store.reset_mock()
                with patch.dict('sys.modules', {'numpy': None}), \
                     patch.object(related.time, 'monotonic', side_effect=iter(ticks + [2] * 10)):
                    expected = related.annotate(list(results), cfg)
                self.assertEqual(load_chunks.call_count, 1)
                self.assertEqual(load_store.call_count, 1)
                load_chunks.reset_mock()
                load_store.reset_mock()
                related._STORE_CACHE.clear()
                related._DOCUMENT_CACHE.clear()
                with patch.dict('sys.modules', {'numpy': None}), \
                     patch.object(related.time, 'monotonic', side_effect=iter(ticks + [2] * 10)):
                    self.assertEqual(related.annotate(results, cfg), expected)
                load_chunks.assert_not_called()
                load_store.assert_not_called()
                self.assertEqual([len(r['related']) for r in expected], sizes)
                self.assertEqual((expected[0]['related'][0]['path'], expected[0]['related'][0]['score']),
                                 (chunks[1]['path'], 1))

    def test_related_budget_bounds_vectorless_bm25(self):
        docs = [dict(self.doc(i, '공통 내용 %d' % i), source='docs', key=str(i)) for i in range(8)]
        tokenize = related.tokenize
        q = docs[0]['heading'] + ' ' + docs[0]['text']
        old_scores = search.bm25_rank(q, [tokenize(c['heading'] + ' ' + c['text']) for c in docs[1:]])
        with patch.object(related.time, 'monotonic', return_value=0):
            rows, reason = related.rank_neighbors(docs[:1], docs, budget_sec=.000001, return_reason=True)
        self.assertEqual(reason, 'seed_vector_unavailable')
        self.assertEqual([(r['key'], r['score'], r['via']) for r in rows],
                         [(docs[i + 1]['key'], score, 'bm25') for score, i in old_scores[:6]])
        clock = [0]
        def slow_tokenize(text):
            clock[0] = 1
            return tokenize(text)
        with patch.object(related.time, 'monotonic', side_effect=lambda: clock[0]), \
             patch.object(related, 'tokenize', side_effect=slow_tokenize) as tok:
            rows, reason = related.rank_neighbors(docs[:1], docs, budget_sec=.000001, return_reason=True)
        self.assertEqual((rows, reason, tok.call_count), ([], 'display_budget', 1))
        self.assertIn('시간 초과', related.fmt_related(rows, reason))

    def test_record_axis_does_not_read_legacy_document_store(self):
        row = dict(self.doc(1, '기록'), path='rec:decision/1', axis='기록')
        with patch.object(embed, 'load_store') as load_store:
            search.search('기록', axis='기록', chunks=[row], cfg=self.cfg, qvec=[1, 0])
        load_store.assert_not_called()

    def test_v2_skips_unreadable_file_and_counts_it(self):
        doc = self.root / 'present.md'
        doc.write_text('합성 문서', encoding='utf-8')
        cfg = dict(self.cfg, splitter_version=2, max_file_bytes=1000, chunk_max_lines=80, index_md_max_lines=20)
        with patch.object(indexer, 'DATA', str(self.root)), patch.object(indexer, 'record_chunks', return_value=[]), \
             patch.object(indexer, 'collect', return_value=[(self.root / 'gone.md', '문서'), (str(doc), '문서')]):
            result = indexer.build(cfg)
        self.assertEqual((result['files'], result['unreadable_files']), (1, 1))

    def test_evaluation_does_not_repair_operating_store(self):
        from brain import inject_eval
        from brain.record import inject_vec, vectors
        from brain.record.db import SCHEMA
        cfg = dict(self.cfg, record={'vectors': True, 'vector_dir': str(self.root)})
        con = sqlite3.connect(':memory:')
        self.addCleanup(con.close)
        con.row_factory = sqlite3.Row
        con.executescript(SCHEMA)
        insert = ("INSERT INTO records(page_id,db,display_id,title,status,props) "
                  "VALUES(?, 'decision', ?, ?, '유효', '{}')")
        con.execute(insert, ('a', 'DEC-A', '저장된 기록'))
        con.commit()
        vectors.sync_records(con, cfg, self.model)
        con.execute(insert, ('b', 'DEC-B', '빠진 기록'))
        rows = vectors.record_vector_rows(con, cfg)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(vectors.matching_rows(rows, vectors.load_record_store(cfg))), 1)
        snapshot = {p.name: p.read_bytes() for p in self.root.iterdir()}
        from unittest.mock import Mock
        model = Mock(wraps=self.model)
        with patch.object(inject_vec, 'repair_rows', wraps=vectors.repair_rows) as repair:
            inject_eval.evaluate([dict(id='test', q='검색', label='negative', gold_any=[],
                                       allowed_ids=[], forbidden_ids=[])],
                                 [dict(candidate='V', threshold=.4)], rows, [[], []], cfg,
                                 embed_fn=model, clock=lambda: 0)
        model.assert_called_once_with(['검색'])
        repair.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, snapshot)

    def test_search_and_hook_scores_without_numpy(self):
        from brain.record import inject_vec
        from brain.record.vectors import project_row
        cfg = dict(self.cfg, record={'vectors': True, 'inject_candidate': 'V', 'inject_threshold': .55})
        chunks = [self.doc(1, '사과 후보'), self.doc(2, '사과 출발')]
        hashes = [embed.text_hash(embed.embed_text(c, cfg)) for c in chunks]
        docs = dict(model='fake', dim=2, hashes=hashes, vecs=array('f', [0, 1, 1, 0]))
        rows = [project_row(dict(page_id=k, db='decision', title='기록 ' + k, props={}, status='유효'))
                for k in ('a', 'b')]
        records = dict(model='fake', model_id='fake', input_version='full-v1', dim=2,
                       hashes=[row['input_hash'] for row in rows], row_keys=['a', 'b'], row_norms=[1, 1],
                       vecs=array('f', [1, 0, 0, 1]))
        messages = [self.message(1, '사과 후보'), self.message(2, '사과 출발')]
        self.tick(messages, 100)
        candidates = [dict(c, source='docs', key=c['path'], vector=[1, 0], model='fake', dim=2) for c in chunks]
        with patch.dict(sys.modules, {'numpy': None}), patch.object(inject_vec, 'np', None):
            result = search.search('사과', chunks=chunks, cfg=cfg, mode='vec', store=docs, qvec=[1, 0])
            self.assertEqual([(r['path'], r['score']) for r in result], [(chunks[1]['path'], 1), (chunks[0]['path'], 0)])
            result = conv.search('사과', corpus=conv.Corpus(str(self.root)), cfg=self.cfg,
                                 mode='vec', qvec=[1, 0], fresh=False)
            self.assertEqual([(r['uuid'], r['score']) for r in result], [('1', 1.3), ('2', 1.3)])
            result = related.rank_neighbors(candidates[:1], candidates)
            self.assertEqual([(r['path'], r['score']) for r in result], [(chunks[1]['path'], 1)])
            args = (rows, cfg, '질문', [], records, self.model)
            hook = inject_vec.semantic_relevant(*args, clock=lambda: 0)
            self.assertEqual((hook['indices'], hook['cosines'], hook['fallback']), ([0], [1, 0], False))
            self.assertEqual(hook, inject_vec.semantic_relevant(*args, clock=lambda: 0, repair=False))
        print('합성 검색 호환성: Python %s, numpy import 차단' % sys.version.split()[0])

    def test_pending_uses_hash_membership_and_preserves_fifo(self):
        class Hash(str):
            comparisons = 0
            __hash__ = str.__hash__
            def __eq__(self, other):
                Hash.comparisons += 1
                return super().__eq__(other)
        wanted = [Hash(str(i)) for i in range(80)]
        queued = list(reversed(wanted[::2]))
        self.assertEqual(semantic.pending_hashes(queued, wanted, set(wanted[1::2])), queued)
        self.assertLess(Hash.comparisons, 80)

    def test_related_timeout_has_its_own_label(self):
        self.assertIn('시간 초과', related.fmt_related([], 'display_budget'))
        self.assertNotIn('bm25', related.fmt_related([], 'display_budget'))
