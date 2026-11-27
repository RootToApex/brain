import io
import json
import runpy
import sys
import tempfile
import unittest
from array import array
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import TEST_ROOT
from brain import conv, embed, evalset, search, t4
from brain.__main__ import main
from brain.record import search_text_hub as hub


class SearchFixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def stdout(self, argv):
        output = io.StringIO()
        with redirect_stdout(output):
            main(argv)
        return output.getvalue()

    def test_hub_script_uses_repository_path_from_another_directory(self):
        script = Path(hub.__file__).resolve()
        with patch.object(Path, 'cwd', return_value=self.root), patch.object(sys, 'path', sys.path.copy()):
            runpy.run_path(str(script))
            self.assertEqual(Path(sys.path[0]), script.parents[2])

    def test_hub_fill_rejects_live_db_and_symlink_before_connect(self):
        live = self.root / 'live.db'
        live.touch()
        alias = self.root / 'alias.db'
        alias.symlink_to(live)
        with patch.object(hub, 'record_cfg', return_value={'db': str(live)}), \
             patch.object(hub, 'connect', side_effect=AssertionError('운영 DB 연결 금지')), \
             patch.object(hub, 'fill') as fill, patch.object(hub, 'prepare') as prepare:
            for path in (live, alias):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    hub.main(['fill', '--db', str(path), '--out', str(self.root)])
                self.assertEqual(error.exception.code, 2)
                self.assertIn('운영 기록 DB', stderr.getvalue())
            copy = self.root / 'copy.db'
            copy.touch()
            with patch.object(hub, 'connect', return_value=Mock()) as connect:
                hub.main(['fill', '--db', str(copy), '--out', str(self.root)])
                connect.assert_called_once_with(str(copy.resolve()))
                fill.assert_called_once()
                hub.main(['prepare', '--db', str(live), '--out', str(self.root)])
                prepare.assert_called_once()

    def test_hub_score_uses_shared_strict_parser_in_document_order(self):
        valid = dict(results=[dict(index=1, relevance_score='0.6'), dict(index=0, relevance_score='0.2')])
        with patch('brain.record.inject_vec._ce_scores', return_value=valid), \
             patch.object(conv, 'parse_rerank', wraps=conv.parse_rerank) as parser:
            self.assertEqual(hub.score('질문', ['문서 1', '문서 2'], {}), [.2, .6])
            parser.assert_called_once_with(valid, 2, error='재정렬 응답 수/점수 오류')
        for invalid in (valid['results'] + valid['results'][:1], valid['results'][:1],
                        [dict(index=0, relevance_score='nan')], [dict(index=1, relevance_score=1)]):
            with self.subTest(invalid=invalid), patch('brain.record.inject_vec._ce_scores', return_value={'results': invalid}):
                with self.assertRaisesRegex(ValueError, '재정렬 응답 수/점수 오류'):
                    hub.score('질문', ['문서'] * (2 if len(invalid) > 1 else 1), {})

    def test_saved_reranker_only_signals_start_identity(self):
        log = self.root / 'reranker.log'
        model = self.root / 'fixture.gguf'
        model.touch()
        state = log.with_suffix('.json')
        cfg = {'rerank': {'model': str(model)}}
        proc = Mock(pid=1234)
        clock = {1234: '12.000501'}
        with patch.object(conv, 'CE_LOG', str(log)), patch('brain.__main__.load_config', return_value=cfg), \
             patch.object(conv, 'ce_alive', side_effect=[True, False, True]), \
             patch.object(conv, '_ce_start_time', side_effect=clock.get), \
             patch.object(conv, '_CE_PROCESSES', set()), \
             patch.object(conv.subprocess, 'Popen', return_value=proc) as launch, \
             patch.object(conv.os, 'kill') as kill:
            self.assertIn('준비됨', self.stdout(['reranker', 'start']))
            self.assertFalse(state.exists())
            self.assertIn('중단하지 않음', self.stdout(['reranker', 'stop']))
            kill.assert_not_called()
            self.assertIn('준비됨', self.stdout(['reranker', 'start']))
            self.assertEqual(json.loads(state.read_text()), {'pid': 1234, 'started_at': '12.000501'})
            launch.assert_called_once()
            conv._CE_PROCESSES.clear()  # 다음 CLI 호출에서는 Popen 객체가 없다.
            clock[1234] = '12.000502'
            self.assertIn('중단하지 않음', self.stdout(['reranker', 'stop']))
            kill.assert_not_called()
            clock[1234] = '12.000501'
            self.assertIn('종료 신호 보냄', self.stdout(['reranker', 'stop']))
            kill.assert_called_once_with(1234, conv.signal.SIGTERM)

    def test_hybrid_boosts_only_missing_vectors_including_below_topn(self):
        cfg = dict(recency_days=0, recency_boost=0, record={'vectors': False}, embed={'topn': 3, 'weights': [.5, 1]})
        docs = [dict(path=path, text=path, heading=path, axis='문서', start=1, end=1, mtime=0)
                for path in ('rec:todo/task', 'below.md', 'first.md', 'second.md', 'third.md')]
        docs[0].update(axis='기록', record={'status': '진행 중'}, heading='TODO-1 할 일')
        store = dict(dim=2, hashes=[embed.text_hash(embed.embed_text(c, cfg)) for c in docs[1:]],
                     vecs=array('f', [0, 1, 1, 0, .875, 0, .75, 0]))
        bm25 = [(3, 0), (2, 1), (1, 2)]
        vr = [(1, 2), (.875, 3), (.75, 4)]
        expected = embed.rrf([[i for _, i in bm25], [i for _, i in vr]], 60, [.5, 1])
        with patch.object(search, 'bm25_rank', return_value=bm25):
            rows = search.search('질문', chunks=docs, cfg=cfg, store=store, qvec=[1, 0])
            semantic = search.search('질문', mode='vec', chunks=docs, cfg=cfg, store=store, qvec=[1, 0])
        self.assertEqual([(r['path'], r['score']) for r in rows if r['path'] != docs[0]['path']],
                         [(docs[i]['path'], score) for score, i in expected if i != 0])
        self.assertEqual((rows[1]['path'], rows[1]['score']), (docs[0]['path'], 1 / 61))
        self.assertEqual([(r['path'], r['score']) for r in semantic],
                         [(docs[i]['path'], score) for score, i in vr + bm25[:1]])

    def test_hybrid_keeps_vector_score_when_a_lexical_only_copy_matches(self):
        cfg = dict(recency_days=0, recency_boost=0, record={'vectors': False}, embed={'weights': [.5, 1]})
        doc = dict(path='old.md', text='공통 본문', heading='문서', axis='문서', start=1, end=1, mtime=0)
        newest = dict(doc, path='new.md', mtime=1)
        other = dict(doc, path='other.md', text='다른 본문')
        store = dict(dim=2, hashes=[embed.text_hash(embed.embed_text(c, cfg)) for c in (newest, other)],
                     vecs=array('f', [.5, 0, 1, 0]))
        with patch.object(search, 'bm25_rank', return_value=[(1, 0)]):
            rows = search.search('질문', chunks=[doc, newest, other], cfg=cfg, store=store, qvec=[1, 0])
        self.assertEqual([(r['path'], r['score'], r['dups']) for r in rows],
                         [('other.md', 1 / 61, 0), ('new.md', 1 / 62, 1)])

    def test_plain_search_shows_via_and_low_similarity_without_json_changes(self):
        for source, module in (('docs', search), ('conv', conv)):
            with self.subTest(source=source), patch.object(module, 'search') as find, \
                 patch.object(module, 'fmt', return_value='기존 결과 줄'), patch.object(search, 'index_time', return_value='시험'):
                row = dict(via='vec', score=.52, path='fixture.md', role='user', key='기존 키', dups=0)
                if source == 'conv':
                    row['score'] *= conv.OWNER_BOOST
                find.return_value = [row]
                args = ['search', '질문', '--source', source, '--mode', 'vec', '--no-related']
                self.assertEqual(self.stdout(args).splitlines()[-3:], ['기존 결과 줄', '(유사도 낮음)', '(via: vec)'])
                self.assertEqual(json.loads(self.stdout(args + ['--json'])), [row])
                row['score'] = .55 * (conv.OWNER_BOOST if source == 'conv' else 1)
                self.assertNotIn('유사도 낮음', self.stdout(args))
                row.update(via='bm25', score=.1)
                self.assertEqual(self.stdout(args).splitlines()[-2:], ['기존 결과 줄', '(via: bm25)'])

    def test_eval_reports_hash_and_file_recall_for_rechunked_document(self):
        questions = [dict(path='/found.md', keys=['old-hash'], q='첫 질문'),
                     dict(path='/missing.md', keys=['other-hash'], q='다른 질문')]
        with patch.object(evalset, 'load_or_generate', return_value=questions), \
             patch.object(evalset, 'load_config', return_value={}), patch.object(evalset, 'load_chunks', return_value=[]), \
             patch.object(evalset, 'query_vector', return_value=[1, 0]), \
             patch.object(evalset, 'search', return_value=[dict(path='/found.md', key='new-hash')]):
            report, n = evalset.evaluate(log=lambda _: None)
        self.assertEqual(n, 2)
        self.assertIn('| 해시 recall@5 | 파일 recall@5 | MRR |', report)
        self.assertIn('| bm25 | 0.000 | 0.500 | 0.000 |', report)

    def test_t4_defaults_to_both_sets_and_explicit_path_runs_only_one(self):
        holdout = self.root / 't4_holdout.json'
        question = dict(src='record', when='recent', style='keyword', q='합성 질문', gold_display=['DEC-1'])
        holdout.write_text(json.dumps({'questions': [dict(question, id='held')]}))
        corpus = SimpleNamespace(pieces=[], meta=dict(built_at='시험', days=30, pieces=0))
        read = t4.load_questions

        def questions(path):
            return [dict(question, id='tuned')] if path == t4.QPATH else read(path)

        with patch.object(t4, 'HOLDOUT_PATH', str(holdout)), patch.object(t4, 'load_questions', side_effect=questions), \
             patch('brain.indexer.record_chunks', return_value=[]) as chunks, \
             patch.object(t4, 'record_search', side_effect=[[{'heading': 'DEC-1 정답'}], [], [], []]):
            kwargs = dict(modes=('bm25',), with_all=False, out_dir=str(self.root), corpus=corpus)
            report, markdown = t4.run(tag='both', **kwargs)
            chunks.assert_called_once()
            explicit, _ = t4.run(qpath=str(holdout), tag='explicit', **kwargs)
            holdout.unlink()
            no_holdout, _ = t4.run(tag='no-holdout', **kwargs)
        self.assertEqual([r['id'] for r in report['rows']], ['tuned'])
        self.assertEqual([r['id'] for r in report['holdout']['rows']], ['held'])
        self.assertIn('| 전체 | bm25 | 1/1 (창 1 · 답 문구까지 1) | 0/1 (창 0 · 답 문구까지 0) |', markdown)
        self.assertEqual(json.loads(next(self.root.glob('*-both.json')).read_text()), report)
        self.assertEqual([r['id'] for r in explicit['rows']], ['held'])
        self.assertNotIn('holdout', explicit)
        self.assertNotIn('holdout', no_holdout)
