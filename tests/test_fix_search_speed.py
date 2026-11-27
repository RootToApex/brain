"""문서 검색의 낱말 저장분과 관련 보기 회귀 시험."""
from array import array
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from tests import TEST_ROOT
from brain import conv, embed, evalset, indexer, related, search, text
from brain.__main__ import main


class SearchSpeedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / 'data'
        self.cfg = dict(splitter_version=1, max_file_bytes=1000, chunk_max_lines=80, index_md_max_lines=20,
                        recency_days=1, recency_boost=.25, embed={'model': 'fake'},
                        record={'vectors': False, 'db': str(self.root / 'missing.db'),
                                'semantic_dir': str(self.root / 'conv')})
        self.docs = []
        for i, body in enumerate(('사과 사과 배', '사과 감귤', '사과 감귤!', '포도 자두', '다른 축 사과')):
            path = self.root / ('doc%d.md' % i)
            path.write_text(body, encoding='utf-8')
            self.docs.append((str(path), '문서' if i < 4 else '다른축'))
        for mod in (search, indexer, evalset):
            self.start_patch(patch.object(mod, 'DATA', str(self.data)))
        self.start_patch(patch.object(indexer, 'collect', return_value=self.docs))
        self.start_patch(patch.object(indexer, 'record_chunks', return_value=[]))
        self.start_patch(patch('brain.record.cfg', return_value=self.cfg['record']))

    def start_patch(self, context):
        value = context.start()
        self.addCleanup(context.stop)
        return value

    def query(self):
        return search.search('사과 사과 감귤 doc1', axis='문서', mode='bm25', cfg=self.cfg)

    def cli(self, args):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_saved_terms_tokenize_only_the_query(self):
        for version in (1, 2):
            with self.subTest(version=version):
                indexer.build(dict(self.cfg, splitter_version=version))
                tokenize = text.tokenize
                with patch.object(text, 'tokenize', wraps=tokenize) as tokens, \
                     patch.object(search, 'tokenize', wraps=tokenize, create=True) as old_tokens:
                    self.assertTrue(self.query())
                self.assertEqual(tokens.call_args_list + old_tokens.call_args_list,
                                 [call('사과 사과 감귤 doc1')])

    def test_live_record_terms_are_reused_only_for_matching_search_text(self):
        row = dict(path='rec:decision/one', heading='DEC-1 합성 결정', text='옛 기록 본문',
                   axis='기록', mtime=0, start=0, end=0)
        other = dict(row, path='rec:decision/two', heading='DEC-2 두번째', text='두 번째 본문')
        with patch.object(indexer, 'record_chunks', return_value=[row, other]):
            indexer.build(self.cfg)
        current = [dict(row, text='새로운 기록 본문'), other]
        kwargs = dict(axis='기록', mode='bm25', cfg=self.cfg, now=1)
        expected = search.search('본문', chunks=current, **kwargs)
        with patch.object(indexer, 'record_chunks', return_value=current), \
             patch.object(text, 'term_counts', wraps=text.term_counts) as counts:
            self.assertEqual(search.search('본문', **kwargs), expected)
        self.assertEqual(counts.call_count, 1)
        self.assertIn('새로운 기록 본문', counts.call_args.args[0])

    def test_missing_stale_and_invalid_terms_match_current_results(self):
        indexer.build(self.cfg)
        terms = self.data / text.TERMS_FILE
        saved = terms.read_bytes()
        current = self.query()
        terms.unlink()
        self.assertEqual(self.query(), current)
        terms.write_text('잘린 파일', encoding='utf-8')
        self.assertEqual(self.query(), current)
        path = Path(self.docs[0][0])
        path.write_text('완전히 바뀐 첫 행', encoding='utf-8')
        indexer.build(self.cfg)
        rebuilt = self.query()
        self.assertNotEqual(rebuilt, current)
        terms.write_bytes(saved)
        with patch.object(text, 'tokenize', wraps=text.tokenize) as tokens:
            self.assertEqual(self.query(), rebuilt)
        self.assertGreater(tokens.call_count, 1)

    def test_legacy_json_terms_still_supply_the_same_ranking(self):
        indexer.build(self.cfg)
        expected = self.query()
        (self.data / text.TERMS_FILE).unlink()
        digest = hashlib.sha256((self.data / 'chunks.jsonl').read_bytes()).hexdigest()
        saved = dict(version=1, chunks_sha256=digest, rows=[text.chunk_terms(c) for c in search.load_chunks()])
        (self.data / text.LEGACY_TERMS_FILE).write_text(json.dumps(saved), encoding='utf-8')
        with patch.object(text, 'term_counts', side_effect=AssertionError('유효한 옛 저장분 재계산')):
            self.assertEqual(self.query(), expected)

    def test_semantic_conversation_bulk_read_matches_existing_snapshot(self):
        directory = self.root / 'conv'
        directory.mkdir()
        piece = dict(uuid='a', source='claude_code', session_id='s', file='fixtures.jsonl',
                     text='합성 대화', role='user', start=0, end=5)
        (directory / 'pieces.jsonl').write_text(json.dumps(piece) + '\n\n', encoding='utf-8')
        state = conv.load_semantic_state(str(directory))
        state['delta'] = [dict(piece, uuid='b', text='새 조각')]
        conv.publish_semantic_state(str(directory), state)
        expected = conv.Corpus(str(directory), with_bm25=False, segmented=True)
        with patch.object(conv, 'load_base_pieces', side_effect=AssertionError('줄별 파싱 경로')), \
             patch.object(text, 'read_jsonl', wraps=text.read_jsonl) as bulk:
            rows, store, _ = related._conversation_snapshot(conv, str(directory))
        bulk.assert_called_once()
        self.assertEqual((rows, store), (expected.pieces, None))

    def test_annotation_uses_saved_body_and_heading_terms(self):
        indexer.build(self.cfg)
        doc = search.load_chunks()[0]
        store = dict(model='fake', dim=2, vecs=array('f', [1, 0]),
                     hashes=[embed.text_hash(embed.embed_text(doc, self.cfg))])
        with patch.object(conv, 'Corpus', return_value=type('Corpus', (), {'pieces': []})()), \
             patch.object(conv, '_load_store', return_value=None), \
             patch.object(related, '_cached_store', return_value=store), \
             patch.object(related.time, 'monotonic', return_value=0):
            results = self.query()
            with patch.object(related, 'tokenize', side_effect=AssertionError('저장된 문서 낱말 재계산')), \
                 patch.object(related, '_canonical', wraps=related._canonical) as canonical, \
                 patch.object(related, 'text_hash', wraps=related.text_hash) as hashes:
                cached = related.annotate(results, self.cfg)
            self.assertEqual(canonical.call_count, len(self.docs))
            self.assertEqual(hashes.call_count, len(self.docs))
            (self.data / text.TERMS_FILE).unlink()
            self.assertEqual(related.annotate(self.query(), self.cfg), cached)
        self.assertTrue(all(row['related'] for row in cached))
        reasons = {neighbor['reason'] for row in cached for neighbor in row['related']}
        self.assertEqual(reasons, {'candidate_vector_unavailable', 'seed_vector_unavailable'})

    def test_saved_ranking_matches_original_formula_and_ties(self):
        indexer.build(self.cfg)
        rows = search.load_chunks()
        now = max(r['mtime'] for r in rows)
        # 기존 입력은 제목 두 번, 파일 이름, 본문 순이다. 검색 축 밖의 행은 BM25 모집단에서 빠진다.
        words = list(dict.fromkeys(text.tokenize('사과 사과 감귤 doc1')))
        docs = [text.tokenize('%s %s %s %s' % (r['heading'], r['heading'], Path(r['path']).name, r['text']))
                for r in rows[:4]]
        avg = sum(map(len, docs)) / len(docs)
        ranks = []
        for r, tokens in zip(rows, docs):
            score = 0.0
            for word in words:
                freq = tokens.count(word)
                if freq:
                    df = sum(word in doc for doc in docs)
                    score += math.log(1 + (len(docs) - df + .5) / (df + .5)) * freq * 2.5 / (
                        freq + 1.5 * (1 - .75 + .75 * len(tokens) / avg))
            if score:
                ranks.append((r['path'], score * 1.25))
        expected = sorted(ranks, key=lambda row: -row[1])
        for query in ('사과 사과 감귤 doc1', '감귤'):
            with self.subTest(query=query):
                kwargs = dict(axis='문서', cfg=self.cfg, now=now)
                for mode in ('bm25', 'vec', 'hybrid'):
                    with patch.object(search, '_vec_ranked', return_value=[(.8, 2), (.7, 0)]):
                        before = search.search(query, chunks=rows, mode=mode, **kwargs)
                        after = search.search(query, mode=mode, **kwargs)
                    self.assertEqual(after, before)
                    if query == '사과 사과 감귤 doc1' and mode == 'bm25':
                        self.assertEqual([(r['path'], r['score']) for r in after], expected)
                    if query == '감귤' and mode == 'bm25':
                        self.assertEqual([(r['path'], r['score']) for r in after],
                                         [(rows[1]['path'], after[0]['score']), (rows[2]['path'], after[0]['score'])])

    def test_existing_commands_keep_output_and_exit_code_with_terms(self):
        indexer.build(self.cfg)
        terms = self.data / text.TERMS_FILE
        saved = terms.read_bytes()
        chunks = search.load_chunks()
        q = dict(path=chunks[0]['path'], keys=[embed.content_key(chunks[0])], q='사과')
        cfg = self.cfg
        with patch('brain.__main__.load_config', return_value=cfg), \
             patch('brain.load_config', return_value=cfg), \
             patch.object(search, 'load_config', return_value=cfg), \
             patch.object(embed, 'sync', return_value=dict(new=0, reused=5, dim=2, sec=0)) as sync, \
             patch.object(embed, 'load_store', return_value=None), \
             patch.object(conv, 'Corpus', return_value=type('Corpus', (), {'pieces': []})()), \
             patch.object(conv, '_load_store', return_value=None), \
             patch.object(conv, 'build', return_value=dict(files=0, messages=0, pieces=0, sec=0, built_at='fixture')), \
             patch.object(conv, 'estimate', return_value=dict(need=0, pieces=0, rate=5, sec=0)), \
             patch.object(evalset, 'load_or_generate', return_value=[q]), \
             patch.object(evalset, 'load_config', return_value=cfg), \
             patch.object(evalset, 'query_vector', return_value=None), \
             patch.object(related.time, 'monotonic', return_value=0):
            for args in (['embed'], ['conv-index'], ['related', chunks[0]['path']], ['eval']):
                with self.subTest(args=args), patch.dict(related._DOCUMENT_CACHE, clear=True):
                    terms.unlink()
                    before = self.cli(args)
                    terms.write_bytes(saved)
                    self.assertEqual(self.cli(args), before)
                    self.assertEqual((before[0], before[2]), (0, ''))
            self.assertEqual(sync.call_args.args[0], chunks)

    def test_cli_timeout_changes_only_the_slow_related_line(self):
        indexer.build(self.cfg)
        docs = search.load_chunks()
        candidates = [dict(doc, source='docs', key=doc['path'], model='fake', dim=2,
                           vector=[1.0 if i == 1 else .75, 0]) for i, doc in enumerate(docs)]
        clock = [0.0]

        def mul(left, right):
            if left == 1.0:
                clock[0] = .11
            return left * right

        args = ['search', 'doc0 doc1', '--axis', '문서', '--mode', 'bm25', '-k', '2']
        with patch.object(search, 'load_config', return_value=self.cfg), \
             patch.object(related, 'load_candidates', return_value=(candidates, [])), \
             patch.dict('sys.modules', {'numpy': None}), \
             patch.object(related, 'mul', side_effect=mul), \
             patch.object(related.time, 'monotonic', side_effect=lambda: clock[0]):
            baseline = self.cli(args + ['--no-related'])
            self.assertEqual(len(baseline[1].splitlines()), 4)
            self.assertIn('doc1.md', baseline[1].splitlines()[1])
            code, output, errors = self.cli(args)
        lines = output.splitlines()
        self.assertEqual((code, errors, lines[:2] + lines[3:4] + lines[5:]),
                         (baseline[0], baseline[2], baseline[1].splitlines()))
        self.assertEqual(lines[2], '  관련: 시간 초과')
        self.assertTrue(lines[4].startswith('  관련: 문서 '), lines[4])


class RelatedSpeedTests(unittest.TestCase):
    def candidates(self):
        return [dict(path='fixtures/doc%d.md' % i, key='fixtures/doc%d.md' % i, source='docs',
                     text='본문 %d' % i, heading='제목', vector=[.75, 0], model='fake', dim=2)
                for i in range(12)]

    def test_numpy_annotates_many_seeds_in_one_contraction(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy 없음')
        rows = self.candidates()
        rows[3]['text'] = rows[0]['text']
        rows[10]['vector'] = None
        rows[6]['vector'] = [.95, 0]
        rows[7]['vector'] = [.95, 0]
        with patch.object(related.time, 'monotonic', return_value=0):
            expected = [related.related(row, k=3, candidates=rows, return_reason=True) for row in rows[:8]]
            with patch.object(np, 'einsum', side_effect=AssertionError('묶음 경로에서 einsum 금지')), \
                 patch.object(np, 'matmul', wraps=np.matmul) as dot:
                actual = related.annotate(rows[:8], candidates=rows)
        self.assertEqual([(r['related'], r['reason']) for r in actual], expected)
        self.assertTrue(all(r['related'] for r in actual))
        self.assertEqual(dot.call_count, 1)

    def test_numpy_annotation_keeps_selected_prefix_at_deadline(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest('numpy 없음')
        rows = self.candidates()
        clock = [0.]
        text_hash = related.text_hash

        def hash_at_deadline(value):
            if value == '본문 10':
                clock[0] = related.DISPLAY_BUDGET
            return text_hash(value)

        with patch.object(related.time, 'monotonic', side_effect=lambda: clock[0]), \
             patch.object(related, 'text_hash', side_effect=hash_at_deadline):
            first, second = related.annotate(rows[:2], candidates=rows)
        self.assertEqual([row['key'] for row in first['related']], ['fixtures/doc1.md'])
        self.assertEqual(first['reason'], 'display_budget')
        self.assertTrue(related.fmt_related(first['related'], first['reason']).startswith('  관련: 문서 '))
        self.assertEqual((second['related'], second['reason']), ([], 'display_budget'))

    def test_numpy_uses_persisted_vector_segments_without_repacking(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy 없음')
        candidates = related._CandidateRows()
        rows = self.candidates()
        buffers = []
        for part in (rows[:6], rows[6:]):
            data = array('f', [value for row in part for value in row['vector'] + [.5, 0] * 3])
            buffers.append(np.frombuffer(data, dtype=np.float32))
            hashes = [h for row in part for h in (row['key'], row['key'] + 'a', row['key'] + 'b', row['key'] + 'c')]
            store = dict(model='fake', dim=2, vecs=data, hashes=hashes, row_norms=[.75, .5, .5, .5] * len(part))
            vectors = related._vectors(store, {'embed': {'model': 'fake'}})
            for row in part:
                candidates.add(row, vectors[row['key']])
        with patch.object(related.time, 'monotonic', return_value=0):
            expected = [related.related(row, k=3, candidates=candidates, return_reason=True) for row in rows[:3]]
            with patch.object(related, '_matrix', side_effect=AssertionError('저장 벡터 재복사')), \
                 patch.object(np, 'einsum', side_effect=AssertionError('묶음 경로에서 einsum 금지')), \
                 patch.object(np, 'matmul', wraps=np.matmul) as dot:
                actual = related.annotate(rows[:3], candidates=candidates)
        self.assertEqual([(r['related'], r['reason']) for r in actual], expected)
        self.assertEqual(dot.call_count, 2)
        for invocation, backing in zip(dot.call_args_list, buffers):
            matrix, seeds = invocation.args
            self.assertTrue(np.shares_memory(matrix, backing))
            self.assertEqual((matrix.dtype, seeds.dtype), (np.float32, np.float32))
            self.assertTrue(matrix.flags.c_contiguous and seeds.flags.f_contiguous)

    def test_numpy_uses_saved_norm_bound_without_rescaling(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy 없음')
        candidates = related._CandidateRows()
        rows = self.candidates()
        store = dict(model='fake', dim=2, vecs=array('f', [.25, 0] * len(rows)),
                     hashes=[r['key'] for r in rows], row_norms=[.25] * len(rows))
        vectors = related._vectors(store, {'embed': {'model': 'fake'}})
        for row in rows:
            candidates.add(row, vectors[row['key']])
        with patch.object(related.time, 'monotonic', return_value=0):
            expected = related.related(rows[0], k=3, candidates=candidates, return_reason=True)
            with patch.object(np, 'matmul', side_effect=AssertionError('노름 상한이 문턱보다 낮음')):
                result = related.annotate(rows[:1], candidates=candidates)[0]
        self.assertEqual((result['related'], result['reason']), expected)

    def test_numpy_keeps_einsum_order_and_output_with_float32_vectors(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy 없음')
        rng = np.random.default_rng(42)
        matrix = rng.normal(0, .002, (80, 1024)).astype(np.float32)
        matrix[:, 0] = np.linspace(.62, 1, len(matrix), dtype=np.float32)
        matrix[-2] = matrix[-1]
        rows = [dict(self.candidates()[0], key='doc%02d' % i, path='doc%02d' % i, text='본문 %d' % i,
                     dim=matrix.shape[1], vector=vector) for i, vector in enumerate(matrix)]
        seeds = rows[20:28]

        def ordering(rows):
            return [(r['source'], r['key'], r['text'], r['via']) for r in rows]

        with patch.object(related.time, 'monotonic', return_value=0):
            expected = [related.related(row, k=3, candidates=rows, return_reason=True) for row in seeds]
            with patch.object(np, 'argpartition', wraps=np.argpartition) as select:
                actual = related.annotate(seeds, candidates=rows)
        self.assertGreater(select.call_count, 0)
        for result, (reference, reason) in zip(actual, expected):
            matches = result['related']
            self.assertEqual(ordering(matches), ordering(reference))
            self.assertEqual(related.fmt_related(matches, result['reason']), related.fmt_related(reference, reason))
            np.testing.assert_allclose([r['score'] for r in matches], [r['score'] for r in reference], rtol=2e-6)

    def test_prepares_path_and_content_once_per_candidate(self):
        rows = self.candidates()
        seeds = [dict(path='fixtures/./doc%d.md' % i) for i in range(4)]
        with patch.object(related, '_canonical', wraps=related._canonical) as canonical, \
             patch.object(related, 'text_hash', wraps=related.text_hash) as hashes, \
             patch.object(related.time, 'monotonic', return_value=0):
            results = related.annotate(seeds, candidates=rows)
        self.assertTrue(all(r['related'] for r in results))
        self.assertLessEqual(canonical.call_count, len(rows) + len(seeds))
        self.assertLessEqual(hashes.call_count, len(rows))

    def test_early_timeout_reserves_positive_budget_for_remaining_results(self):
        ticks = [0.0]
        budgets = []

        def rank(seeds, candidates, *, budget_sec, **kwargs):
            budgets.append(budget_sec)
            if len(budgets) == 1:
                ticks[0] = .08
                return [], 'display_budget'
            ticks[0] += budget_sec
            return [{'key': seeds[0]['key']}], None

        rows = self.candidates()
        with patch.dict('sys.modules', {'numpy': None}), \
             patch.object(related.time, 'monotonic', side_effect=lambda: ticks[0]), \
             patch.object(related, 'rank_neighbors', side_effect=rank):
            results = related.annotate(rows[:3], candidates=rows)
        self.assertEqual([r['reason'] for r in results], ['display_budget', None, None])
        self.assertEqual(len(budgets), 3)
        self.assertTrue(all(0 < b < .2 for b in budgets), budgets)
        self.assertLessEqual(.08 + sum(budgets[1:]), .2)

    def test_expired_total_budget_does_not_call_rank_with_zero(self):
        ticks = iter([0, 0, .2, .3])
        rows = self.candidates()
        with patch.dict('sys.modules', {'numpy': None}), \
             patch.object(related.time, 'monotonic', side_effect=ticks), \
             patch.object(related, 'rank_neighbors', return_value=([], 'display_budget')) as rank:
            results = related.annotate(rows[:3], candidates=rows)
        rank.assert_called_once()
        self.assertGreater(rank.call_args.kwargs['budget_sec'], 0)
        self.assertEqual([r['reason'] for r in results], ['display_budget'] * 3)
