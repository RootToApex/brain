import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from brain import conv, embed, related, search, text
from brain.record import hooks, semantic, vectors, worker
from tests.semantic_fixtures import SemanticFixture


class SemanticIntegrationTests(SemanticFixture, unittest.TestCase):
    def message(self, body='낮 대화 현재 기록', uuid='day'):
        return dict(uuid=uuid, text=body, session_id='s', file='fixture.jsonl', line=1,
                    ts='2000-01-01', role='user')

    def tick(self, messages, now):
        return semantic.tick(self.cfg, out_dir=self.cfg['record']['semantic_dir'], messages=messages,
                             embed_fn=self.fake, now=now)

    def test_retired_row_never_reappears_any_path(self):
        self.add(); self.add('b', body='다른 활성 현재 기록'); self.sync()
        old = self.store()
        self.tick([self.message()], 1000)
        self.con.execute("UPDATE records SET status='철회됨' WHERE page_id='a'"); self.con.commit()
        # 기록 벡터를 읽는 쪽은 worker 갱신 전에도 최신 상태를 적용한다.
        current = vectors.record_vector_rows(self.con, self.cfg)
        self.assertEqual([r['page_id'] for r in vectors.matching_rows(current, old)], ['b'])
        for mode in ('semantic', 'bm25'):
            rc = dict(self.cfg['record'], inject_mode=mode)
            hits = hooks.relevant(self.con, rc, '현재 기록 제목 현재 기록 본문', cfg=self.cfg,
                                  store=old, embed_fn=self.fake)
            self.assertNotIn('DEC-a', [hit[0] for hit in hits])
        # 낮 갱신의 merge/compaction과 문서 분할 전환을 겹친 뒤 관련 보기도 같은 최신 DB를 읽는다.
        self.tick([self.message('낮 대화 수정')], 1030)
        conv.compact(self.cfg['record']['semantic_dir'], self.cfg)
        doc = dict(path='fixture.md', heading='문서', text='문서 현재 기록 ' * 500, start=1, end=1, axis='문서', mtime=0)
        chunks = text.split_to_budget(doc, self.cfg)
        def cached(vp, mp, cfg, loader=None): return loader() if loader else None
        with patch('brain.record.cfg', return_value=self.cfg['record']), \
             patch.object(search, 'load_chunks', return_value=chunks), \
             patch.object(related, '_cached_store', side_effect=cached):
            candidates, errors = related.load_candidates(self.cfg)
        self.assertNotIn('DEC-a', [row['key'] for row in candidates])
        result = related.related('DEC-b', candidates=candidates)
        self.assertNotIn('DEC-a', [row['key'] for row in result])
        # 일반 검색에서도 현재 닫힌 상태의 기록은 BM25/vec 모두 제외한다.
        rec = dict(path='rec:decision/a', heading='DEC-a', text='현재 기록 본문', axis='기록', mtime=0,
                   record=dict(raw_db='decision', status='철회됨', props={'내용': '현재 기록 본문'}))
        for mode in ('bm25', 'vec'):
            store = dict(model='fake', model_id='fake', hashes=[], ids=[], vecs=[], dim=2)
            self.assertEqual(search.search('현재 기록', chunks=[rec], cfg=self.cfg, mode=mode, qvec=[1, 0], store=store), [])

    def test_empty_abstention_differs_from_model_failure(self):
        self.add()
        for i in range(20): self.add(str(i), title='무관어', body='무관어')
        self.sync()
        audits = []
        def off(texts): raise OSError('합성 장애')
        for fn in (lambda texts: [[0, 1]], off):
            audit = {}
            hits = hooks.relevant(self.con, self.cfg['record'], '현재 기록 제목 현재 기록 본문',
                                  cfg=self.cfg, store=self.store(), embed_fn=fn, audit=audit)
            audits.append((hits, audit))
        self.assertEqual(audits[0][0], [])
        self.assertEqual((audits[0][1]['reason'], audits[0][1]['fallback']), ('abstain', False))
        self.assertTrue(audits[1][1]['fallback'])
        old = hooks.relevant(self.con, dict(self.cfg['record'], inject_mode='bm25'), '현재 기록 제목 현재 기록 본문')
        self.assertTrue(old)
        self.assertEqual(audits[1][0], old)

    def test_interruption_restarts_without_reembedding_unchanged(self):
        self.add(); self.sync()
        self.add('b', body='새 본문')
        # 실패 전 공개 세대를 보존하고 재시작 후 기존 해시의 호출은 0이다.
        with patch.object(embed, 'save_store', side_effect=OSError('공개 중단')):
            with self.assertRaises(OSError): self.sync()
        self.calls.clear(); self.sync()
        self.assertEqual(self.calls, ['현재 기록 제목\n새 본문'])
        self.calls.clear(); self.assertEqual(self.sync()['new'], 0); self.assertEqual(self.calls, [])
        self.tick([self.message()], 1000)
        self.calls.clear()
        with patch.object(semantic, 'publish_vectors', side_effect=OSError('세대 전환 중단')):
            self.tick([self.message(), self.message('새 대화', 'next')], 1030)
        self.calls.clear()
        # 잠자기/재시작: 디스크 상태를 다시 읽고 공개된 day 해시는 재변환하지 않는다.
        self.tick([self.message(), self.message('새 대화', 'next')], 2000)
        self.assertEqual(self.calls, ['새 대화'])
        self.calls.clear()
        self.assertEqual(self.tick([self.message(), self.message('새 대화', 'next')], 2030)['new'], 0)
        self.assertEqual(self.calls, [])
        self.assertEqual({p['uuid'] for p in conv.Corpus(self.cfg['record']['semantic_dir']).pieces}, {'day', 'next'})

    def test_each_feature_can_be_disabled_independently(self):
        self.add(); self.sync(); before = Path(self.cfg['record']['db']).read_bytes()
        # 의미 주입만 끄면 기록 벡터와 낮 갱신은 그대로 재사용된다.
        cfg = copy.deepcopy(self.cfg); cfg['record']['inject_mode'] = 'bm25'
        with patch('brain.record.inject_vec.semantic_relevant', side_effect=AssertionError('의미 주입 꺼짐')):
            hooks.relevant(self.con, cfg['record'], '현재 기록', cfg=cfg)
        self.assertEqual(vectors.sync_records(self.con, cfg, embed_fn=self.fake)['new'], 0)
        self.assertEqual(semantic.tick(cfg, out_dir=cfg['record']['semantic_dir'], messages=[self.message()],
                                       embed_fn=self.fake, now=1000)['new'], 1)
        # 기록 벡터만 끄면 의미 주입은 장애 폴백, 낮 갱신의 대화는 계속 증분 변환한다.
        cfg = copy.deepcopy(self.cfg); cfg['record']['vectors'] = False
        self.assertTrue(vectors.sync_records(self.con, cfg, embed_fn=self.fake)['disabled'])
        audit = {}
        hooks.relevant(self.con, cfg['record'], '현재 기록', cfg=cfg, store=self.store(), embed_fn=self.fake, audit=audit)
        self.assertTrue(audit['fallback']); self.assertIn('vectors_disabled', audit['reason'])
        self.assertEqual(semantic.tick(cfg, out_dir=cfg['record']['semantic_dir'], messages=[self.message('새 대화')],
                                       embed_fn=self.fake, now=1030)['new'], 1)
        # 낮 갱신을 끄면 worker에서만 낮 tick을 막고 기록 벡터 갱신은 유지한다.
        cfg = copy.deepcopy(self.cfg); cfg['record']['semantic_tick'] = False
        with patch('brain.load_config', return_value=cfg), patch.object(semantic, 'tick', side_effect=AssertionError('낮 갱신 꺼짐')):
            result = {}; worker._sync_vectors(self.con, cfg['record'], result)
        self.assertEqual(result['record_vectors']['new'], 0)
        # 관련 보기의 --no-related는 주 검색 결과를 보존한다.
        from brain.__main__ import main
        hit = dict(path='fixture.md', text='본문', heading='문서', score=1)
        with patch.object(search, 'search', return_value=[hit]), \
             patch.object(related, 'annotate', side_effect=AssertionError('관련 보기 꺼짐')), redirect_stdout(io.StringIO()) as output:
            main(['search', '현재 기록', '--no-related', '--json'])
        self.assertEqual(json.loads(output.getvalue()), [hit])
        # 문서 분할만 v1으로 돌리면 기록 벡터·의미 주입·낮 갱신의 입력 해시와 저장소는 변하지 않는다.
        original = self.store()['generation']
        cfg = copy.deepcopy(self.cfg); cfg['splitter_version'] = 1
        source = Path(self.tmp.name) / 'doc.md'; source.write_text('긴 본문' * 1000)
        with patch('brain.indexer.DATA', self.tmp.name + '/docs-index'), \
             patch('brain.indexer.collect', return_value=[(str(source), '문서')]), \
             patch('brain.indexer.record_chunks', return_value=[]), \
             patch('brain.indexer.split_to_budget', side_effect=AssertionError('새 문서 분할 꺼짐')):
            from brain import indexer
            cfg.update(max_file_bytes=10000, chunk_max_lines=80, index_md_max_lines=300)
            indexer._build(cfg)
        self.assertEqual(self.store()['generation'], original)
        self.assertEqual(Path(self.cfg['record']['db']).read_bytes(), before)
