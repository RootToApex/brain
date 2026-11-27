import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import os
import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from unittest.mock import patch

from brain import embed, text


class EmbedAllTests(unittest.TestCase):
    def setUp(self):
        from brain import indexer, search
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.cfg = dict(splitter_version=2, embed={'model': 'fake', 'max_chars': 2000},
                        roots=[], files=[], exclude_dirs=[], memory_glob='', chunk_max_lines=80,
                        max_file_bytes=61440, index_md_max_lines=300)
        self.chunks = [text.split_to_budget(dict(path='fixture-%d.md' % i, heading='제목',
                       text='고유 입력 %d' % i, start=1, end=1), self.cfg)[0] for i in range(40)]
        for module in (indexer, search):
            stack.enter_context(patch.object(module, 'DATA', self.tmp.name))
        stack.enter_context(patch.object(indexer, 'record_chunks', return_value=[]))
        indexer._publish_v2([], self.chunks, [], self.cfg, False, None, 0)
        self.directory = indexer.document_generation()
        self.vp = os.path.join(self.directory, 'vectors.f32')
        self.mp = os.path.join(self.directory, 'vectors_meta.json')
        self.batches = []
        stack.enter_context(patch.object(embed, 'ollama_embed', side_effect=self.fake))
        stack.enter_context(patch('brain.record.semantic._request', side_effect=lambda ts, cfg, timeout: self.fake(ts, cfg)))

    def fake(self, texts, cfg):
        self.batches.append(len(texts))
        return [[1, 0] for _ in texts]

    def cli(self, *args):
        from brain.__main__ import main
        output = io.StringIO()
        with patch('brain.__main__.load_config', return_value=self.cfg), \
             patch('brain.record.vectors.options', return_value={'vectors': False}), redirect_stdout(output):
            self.assertEqual(main(['embed', *args]), 0)
        return output.getvalue()

    def test_all_drains_40_in_batches_of_16_without_document_copy(self):
        from brain import indexer
        output = self.cli('--all')
        self.assertEqual(self.batches, [16, 16, 8])
        self.assertIn('40/40', output)
        store = embed.load_store(self.vp, self.mp)
        self.assertEqual(len(store['hashes']), 40)
        self.assertEqual(store.get('pending_hashes', []), [])
        self.assertEqual(indexer.document_generation(), self.directory)
        self.batches.clear()
        self.cli('--all')
        self.assertEqual(self.batches, [])
        self.assertEqual(indexer.document_generation(), self.directory)
        self.assertEqual(len([p for p in os.listdir(self.tmp.name) if p.startswith('documents-')]), 1)

    def test_default_only_converts_16_and_keeps_document_generation(self):
        from brain import indexer
        output = self.cli()
        store = embed.load_store(self.vp, self.mp)
        self.assertEqual(sum(self.batches), 16)
        self.assertEqual(len(store['hashes']), 16)
        self.assertEqual(len(store['pending_hashes']), 24)
        self.assertIn('24', output)
        self.assertEqual(indexer.document_generation(), self.directory)
        self.cli()
        self.assertEqual(indexer.document_generation(), self.directory)

    def test_middle_batch_failure_preserves_published_store_and_documents(self):
        from brain import indexer, search
        self.cli()
        documents = search.load_chunks()
        with open(self.mp, 'rb') as f:
            previous_meta = f.read()
        previous = embed.load_store(self.vp, self.mp)
        with patch.object(embed, 'ollama_embed', side_effect=[[[1, 0]] * 16, RuntimeError('중간 실패')]):
            with self.assertRaisesRegex(RuntimeError, '중간 실패'):
                self.cli('--all')
        with open(self.mp, 'rb') as f:
            self.assertEqual(f.read(), previous_meta)
        self.assertEqual(embed.load_store(self.vp, self.mp), previous)
        self.assertEqual(search.load_chunks(), documents)
        self.assertEqual(indexer.document_generation(), self.directory)
        self.batches.clear()
        self.cli('--all')
        self.assertEqual(self.batches, [16, 8])
        self.assertEqual(len(embed.load_store(self.vp, self.mp)['hashes']), 40)

    def test_index_embed_keeps_daytime_limit(self):
        from brain import indexer
        result = indexer._publish_v2([], self.chunks, [], self.cfg, True, None, 0)
        self.assertEqual((result['embed']['new'], result['embed']['pending']), (16, 24))


class ChunkBudgetTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(text, 'split_to_budget'), '문자 예산 분할 구현 필요')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = {'embed': {'model': 'fake', 'max_chars': 2000}, 'splitter_version': 2}
        self.vp = os.path.join(self.tmp.name, 'vectors.f32')
        self.mp = os.path.join(self.tmp.name, 'manifest.json')
        self.calls = []

    def chunk(self, body, **kw):
        return dict(path='fixture.md', heading='제목', text=body, start=1, end=1, **kw)

    def split(self, c, **kw):
        return text.split_to_budget(c, self.cfg, **kw)

    def fake(self, ts):
        self.calls.extend(ts)
        return [[1, 0] if '꼬리정답' in t else [0, 1] for t in ts]

    def sync(self, cs):
        return embed.sync(cs, self.cfg, embed_fn=self.fake, vec_path=self.vp, meta_path=self.mp,
                          input_version='docs-v2', retain_previous=True)

    def test_tail_after_2000_is_semantically_retrievable(self):
        c = self.chunk('가' * 5996 + '꼬리정답')
        self.assertNotIn('꼬리정답', embed.embed_text(c, self.cfg))
        cs = self.split(c); self.sync(cs)
        st = embed.load_store(self.vp, self.mp)
        rs = embed.vec_rank([1, 0], st, [(i, embed.text_hash(embed.embed_text(p, self.cfg))) for i, p in enumerate(cs)], 5)
        self.assertIn('꼬리정답', cs[rs[0][1]]['text'])
        from brain.search import search
        cfg = dict(self.cfg, recency_days=30, recency_boost=0)
        chunks = [dict(p, axis='fixture', mtime=1) for p in cs]
        result = search('의미 질문', chunks=chunks, cfg=cfg, mode='vec', store=st, qvec=[1, 0])
        self.assertIn('꼬리정답', result[0]['text'])

    def test_prefix_budget_long_line_overlap_and_complete_coverage(self):
        for heading, limit in [('제목', 2000), ('제목' * 1000, 2000), ('긴제목' * 100, 64)]:
            self.cfg['embed']['max_chars'] = limit
            c = self.chunk('가' * 6000); c['heading'] = heading
            cs = self.split(c)
            self.assertTrue(all(len(embed.embed_text(p, self.cfg)) <= limit for p in cs))
            covered = set()
            for p in cs:
                covered.update(range(p['start_char'], p['end_char']))
                self.assertEqual(p['heading'], heading)
                self.assertLessEqual(len(p['embed_prefix']), min(256, limit - 1))
            self.assertEqual(covered, set(range(6000)))
            for a, b in zip(cs, cs[1:]):
                self.assertGreater(b['start_char'], a['start_char'])
                self.assertLessEqual(b['start_char'], a['end_char'])

    def test_same_line_chunks_have_unique_ids_and_source_lines(self):
        cs = self.split(self.chunk('가' * 6000))
        self.assertEqual(len(cs), len({embed.chunk_id(p) for p in cs}))
        self.assertTrue(all((p['start'], p['end']) == (1, 1) for p in cs))
        c = self.chunk('---\nname: sample\ndescription: 설명\n---\n' + '가' * 6000)
        cs = self.split(c)
        cleaned = embed.clean_body(c['text'])
        covered = set()
        for p in cs:
            covered.update(range(p['body_start_char'], p['body_end_char']))
            self.assertIn(p['text'], cleaned)
            self.assertEqual(p['start'], c['text'][:p['start_char']].count('\n') + 1)
        self.assertEqual(covered, set(range(len(cleaned))))

    def test_fitting_input_hash_is_unchanged_and_reused(self):
        c = self.chunk('짧은 본문')
        legacy = embed.embed_text(c, self.cfg)
        embed.sync([c], self.cfg, self.fake, self.vp, self.mp)
        cs = self.split(c)
        self.assertEqual(embed.embed_text(cs[0], self.cfg), legacy)
        cs[0]['start'] = cs[0]['end'] = 5
        self.assertEqual(self.sync(cs)['new'], 0)
        self.assertEqual(len(self.calls), 1)

    def test_changed_subchunk_only_and_duplicate_hash_once(self):
        cs = self.split(self.chunk('가' * 6000))
        self.sync(cs)
        self.calls.clear()
        cs[-1] = dict(cs[-1], text=cs[-1]['text'][:-1] + '나')
        self.assertEqual(self.sync(cs + [dict(cs[-1], path='fixture.md', start=2, end=2)])['new'], 1)
        self.assertEqual(len(self.calls), 1)
        many = [self.split(self.chunk('서로 다른 입력 %d' % i))[0] for i in range(17)]
        def bounded():
            return embed.sync(many, self.cfg, self.fake, self.vp, self.mp,
                              input_version='docs-v2', batch=8, max_new=16)
        r = bounded()
        self.assertEqual((r['new'], r['pending']), (16, 1))
        r = bounded()
        self.assertEqual((r['new'], r['pending']), (1, 0))

    def test_bad_split_or_publish_rolls_back_whole_generation(self):
        from brain import indexer, search
        import json
        cfg = dict(self.cfg, roots=[], files=[], exclude_dirs=[], memory_glob='', chunk_max_lines=80,
                   max_file_bytes=61440, index_md_max_lines=300)
        source = os.path.join(self.tmp.name, 'doc.md')
        with open(source, 'w') as f:
            f.write('가' * 6000)
        cfg['files'] = [{'path': source, 'axis': 'test'}]
        with patch.object(indexer, 'DATA', self.tmp.name), patch.object(search, 'DATA', self.tmp.name), \
             patch.object(indexer, 'record_chunks', return_value=[]), patch.object(embed, 'ollama_embed', side_effect=lambda ts, cfg: self.fake(ts)):
            indexer._build(cfg, embed=True)
            pointer = os.path.join(self.tmp.name, 'documents.json')
            with open(pointer) as f:
                old = json.load(f)
            expected = search.load_chunks()
            with patch.object(indexer, 'split_to_budget', return_value=[]):
                with self.assertRaises(ValueError):
                    indexer._build(cfg, embed=True)
            with patch.object(indexer, 'publish_documents', side_effect=OSError('공개 실패')):
                with self.assertRaises(OSError):
                    indexer._build(cfg, embed=True)
            with open(pointer) as f:
                self.assertEqual(json.load(f), old)
            self.assertEqual(search.load_chunks(), expected)
            cfg['splitter_version'] = 1
            indexer._build(cfg, embed=False)
            self.assertTrue(all(c.get('input_version') != 'docs-v2' for c in search.load_chunks()))
