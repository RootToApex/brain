"""검색 진입점은 합성 자료만 읽고 언어 모델 호출은 즉시 실패한다."""
import tests
from contextlib import nullcontext, redirect_stdout
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from brain import conv, inject_eval, related, search, t4
from brain.__main__ import main
from brain.record import hooks
from tests.semantic_fixtures import SemanticFixture


class LanguageModelCall(BaseException):
    """운영 코드의 Exception 폴백으로 숨길 수 없는 sentinel."""


class ConvNoLanguageModelTests(SemanticFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.add()
        self.sync()
        self.store_fixture = self.store()
        self.piece = dict(uuid='fixture', session_id='s', ts='2026-10-26T00:00:00Z',
                          role='user', text='현재 기록 본문', file='fixture.jsonl', line=1, start=0, end=8)
        self.corpus = SimpleNamespace(pieces=[self.piece, dict(self.piece, uuid='second', text='기록 둘째')],
                                      meta={'built_at': 'fixture', 'pieces': 2},
                                      bm25=Mock(return_value=[(1, 0), (.5, 1)]))
        self.sentinels = []
        for target in ('brain.llm.run_claude', 'brain.llm.call_claude',
                       'brain.record.claude.run_extract', 'brain.record.claude.run_notion',
                       'brain.record.claude.run_notion_multi', 'brain.record.claude._run',
                       'subprocess.run', 'subprocess.Popen'):
            blocker = patch(target, side_effect=LanguageModelCall(target))
            self.sentinels.append(blocker.start())
            self.addCleanup(blocker.stop)
        for target, value in (('brain.conv.Corpus', self.corpus),
                              ('brain.conv.load_config', self.cfg),
                              ('brain.search.load_config', self.cfg),
                              ('brain.record.cfg', self.cfg['record']),
                              ('brain.conv._load_store', None),
                              ('brain.conv.fresh_results', [])):
            blocker = patch(target, return_value=value)
            blocker.start(); self.addCleanup(blocker.stop)
        # 삭제 전 넓히기가 사용량 관문에서 먼저 막혀 sentinel을 숨기지 않게 한다.
        blocker = patch('brain.record.usage.guard_cfg', side_effect=lambda c: nullcontext())
        blocker.start(); self.addCleanup(blocker.stop)
        self.addCleanup(self.assert_no_language_model_calls)

    def assert_no_language_model_calls(self):
        for sentinel in self.sentinels:
            sentinel.assert_not_called()

    def test_brain_search_conv_default_and_ce(self):
        with redirect_stdout(io.StringIO()):
            main(['search', '--source', 'conv', '--json', '현재 기록'])
        def launch(_cfg, *, started):
            started.append(process)
            return True
        process = Mock()
        with patch.object(conv, 'ce_alive', return_value=False), \
                patch.object(conv, 'ce_server_start', side_effect=launch) as start, \
                patch.object(conv, 'ce_server_stop') as stop, \
                patch.object(conv, '_http_json', return_value={'results': [
                    {'index': 0, 'relevance_score': 1}, {'index': 1, 'relevance_score': 0}]}) as http, \
                redirect_stdout(io.StringIO()):
            main(['search', '--source', 'conv', '--ce', '--json', '현재 기록'])
        start.assert_called_once()
        http.assert_called_once()
        self.assertTrue(http.call_args.args[0].endswith('/v1/rerank'))
        stop.assert_called_once_with(processes=[process])

    def test_brain_search_docs_and_related(self):
        chunks = [dict(path='/fixture/doc.md', heading='현재 기록', text='현재 기록 본문',
                       axis='문서', start=1, end=1, mtime=0)]
        candidates = [dict(chunks[0], source='docs', key='/fixture/doc.md')]
        with patch.object(search, 'load_chunks', return_value=chunks), \
                patch.object(related, 'load_candidates', return_value=(candidates, [])), \
                redirect_stdout(io.StringIO()):
            main(['search', '--mode', 'bm25', '--json', '현재 기록'])
            main(['related', '/fixture/doc.md', '--json'])

    def test_hooks_automatic_injection_and_inject_eval(self):
        relevant = hooks.relevant
        def fixture_relevant(con, c, prompt, **kw):
            return relevant(con, c, prompt, cfg=self.cfg, store=self.store_fixture,
                            embed_fn=self.fake, **kw)
        with patch.object(hooks, 'relevant', side_effect=fixture_relevant), \
                patch.object(hooks, 'load_signals', return_value=[]):
            self.cfg['record'].update(approval_signals='fixture', approval_max_chars=100)
            context = hooks.on_prompt(self.con, self.cfg['record'], {'prompt': '현재 기록'})
        self.assertIn('DEC-a', context)
        docs, _, rows = self.pool()
        question = dict(id='fixture', q='현재 기록', label='positive', gold_any=['DEC-a'],
                        allowed_ids=['DEC-a'], forbidden_ids=[])
        rep = inject_eval.evaluate([question], [dict(candidate='B', threshold=.55)], rows, docs,
                                   self.cfg, store=self.store_fixture, embed_fn=self.fake)
        self.assertEqual(rep['metrics'][0]['items'][0]['ids'], ['DEC-a'])

    def test_t4_runs_hybrid_without_language_model(self):
        question = dict(id='fixture', q='현재 기록', src='conv', when='recent', style='keyword', gold=['fixture'])
        with patch.object(t4, 'load_questions', return_value=[question]), \
                patch('brain.indexer.record_chunks', return_value=[]), \
                patch('brain.load_config', return_value=self.cfg), \
                patch.object(conv, 'ce_alive', return_value=True), \
                patch.object(conv, '_http_json', return_value={'results': [
                    {'index': 0, 'relevance_score': 1}, {'index': 1, 'relevance_score': 0}]}), \
                patch.object(conv, 'ce_server_stop') as stop:
            rep, _ = t4.run(modes=('bm25', 'hybrid', 'ce'), with_all=False, corpus=self.corpus,
                            out_dir=os.path.join(self.tmp.name, 't4'))
        self.assertEqual(rep['rows'][0]['res']['hybrid']['pos'], 1)
        self.assertEqual(rep['rows'][0]['res']['ce']['pos'], 1)
        stop.assert_called_once()

    def test_removed_model_modes_and_options_are_rejected(self):
        for mode in ('mq', 'mqce', 'rerank'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                t4.conv_mode(mode, '현재 기록', 5, self.corpus)
        for argv in (['search', 'q', '--rerank'], ['search', 'q', '--no-expand'], ['t4', '--no-cache']):
            with self.subTest(argv=argv), redirect_stdout(io.StringIO()), \
                    patch('sys.stderr', new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
                main(argv)
            self.assertEqual(error.exception.code, 2)

    def test_deep_search_uses_hybrid_without_ce_by_default(self):
        original = conv.search
        with patch.object(conv, 'search', wraps=original) as local_search, \
                patch.object(conv, 'ce_rerank', side_effect=LanguageModelCall('기본 CE 금지')):
            result = conv.deep_search('현재 기록', corpus=self.corpus, cfg=self.cfg, fresh=False)
        self.assertEqual(result[0]['uuid'], 'fixture')
        self.assertEqual(local_search.call_args.kwargs['mode'], 'hybrid')
