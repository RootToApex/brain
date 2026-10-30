import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import hashlib
import importlib.util
import os
import tempfile
import unittest
import io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from brain import embed


class ChunkAuditTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('brain.chunk_audit'), '읽기 전용 audit 구현 필요')

    def test_exact_prefix_included_in_truncation(self):
        from brain.chunk_audit import measure
        c = dict(path='/x/a.md', heading='제목', text='가' * 2000, start=1, end=1)
        r = measure([c], {'embed': {'max_chars': 2000}})
        self.assertEqual(r['truncated'], 1)
        self.assertEqual(r['lost_chars'], 8)
        self.assertEqual(r['body_lost_chars'], 8)
        self.assertEqual(r['truncation_rate'], 1)
        self.assertEqual(r['char_loss_rate'], 8 / 2008)
        self.assertGreater(r['estimated_chunks'], 1)

    def test_audit_never_writes_or_embeds(self):
        from brain.chunk_audit import dry_run
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'a.md')
            with open(p, 'w') as f:
                f.write('# 제목\n본문')
            before = hashlib.sha256(Path(p).read_bytes()).hexdigest()
            cfg = dict(chunk_max_lines=80, embed={}, roots=[], files=[], exclude_dirs=[], memory_glob='', rules_dir='')
            with patch('brain.indexer.build', side_effect=AssertionError), patch('brain.embed.save_store', side_effect=AssertionError), patch('brain.embed.ollama_embed', side_effect=AssertionError):
                self.assertEqual(dry_run(cfg, paths=[p])['chunks'], 1)
                from brain.__main__ import main
                with patch('brain.chunk_audit.load_config', return_value=cfg), redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(['chunk-audit', '--json', '--paths', p]), 0)
                self.assertIn('"chunks": 1', output.getvalue())
            self.assertEqual(hashlib.sha256(Path(p).read_bytes()).hexdigest(), before)
            with self.assertRaises(OSError):
                dry_run(cfg, paths=[p + '.missing.md'])

    def test_unique_need_uses_model_and_exact_hash(self):
        from brain.chunk_audit import measure
        c = dict(path='/x/a.md', heading='t', text='body', start=1, end=1)
        cfg = {'embed': {'model': 't'}}
        st = dict(model='t', hashes=[embed.text_hash(embed.embed_text(c, cfg))])
        self.assertEqual(measure([c, c], cfg, st)['unique_reused'], 1)
        st['model'] = 'other'
        self.assertEqual(measure([c, c], cfg, st)['unique_new'], 1)
