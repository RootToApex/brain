import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import json
import inspect
import os
import tempfile
import threading
from pathlib import Path
import unittest
from unittest.mock import patch

from brain import embed


class SemanticStoreTests(unittest.TestCase):
    def setUp(self):
        self.assertIn('retain_previous', inspect.signature(embed.sync).parameters, '선택적 세대 보존 구현 필요')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.vp = os.path.join(self.tmp.name, 'v.f32')
        self.mp = os.path.join(self.tmp.name, 'm.json')
        self.cfg = {'embed': {'model': 'fake', 'model_id': 'digest'}}
        self.ch = [dict(path='/a/%d' % i, start=1, end=1, heading='', text=str(i)) for i in range(3)]
        self.calls = []

    def fake(self, ts):
        self.calls.extend(ts)
        return [[1, 0] for _ in ts]

    def sync(self, chunks=None, fn=None, **kw):
        return embed.sync(self.ch if chunks is None else chunks, self.cfg, fn or self.fake,
                          self.vp, self.mp, retain_previous=True, input_version='test-v1', **kw)

    def test_partial_embed_failure_keeps_published_generation(self):
        self.sync()
        before = Path(self.mp).read_bytes()
        for c in self.ch:
            c['text'] += 'changed'
        n = []
        def fail(ts):
            n.append(ts)
            if len(n) == 2:
                raise RuntimeError('synthetic')
            return [[0, 1] for _ in ts]
        with self.assertRaises(RuntimeError):
            self.sync(fn=fail, batch=1)
        self.assertEqual(Path(self.mp).read_bytes(), before)
        self.assertIsNotNone(embed.load_store(self.vp, self.mp))

    def test_changed_one_hash_calls_once(self):
        self.assertEqual(self.sync()['new'], 3)
        self.assertEqual(self.sync()['new'], 0)
        self.ch[0]['text'] += 'changed'
        self.assertEqual(self.sync()['new'], 1)
        self.assertEqual(self.sync([self.ch[0], dict(self.ch[0], path='/copy/0')])['new'], 0)
        self.assertEqual(len(embed.load_store(self.vp, self.mp)['ids']), 2)
        self.assertEqual(len(self.calls), 4)

    def test_rejects_nan_zero_bad_dimension_and_count(self):
        self.sync()
        before = Path(self.mp).read_bytes()
        c = [dict(self.ch[0], text='new')]
        for bad in ([], [[1, 0], [1, 0]], [[float('nan'), 1]], [[float('inf'), 1]], [[0, 0]], [[1, 0, 0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.sync(c, fn=lambda ts: bad)
            self.assertEqual(Path(self.mp).read_bytes(), before)

    def test_checksum_and_model_mismatch_are_unavailable(self):
        self.sync()
        self.assertIsNone(embed.load_store(self.vp, self.mp, model='wrong'))
        self.assertIsNone(embed.load_store(self.vp, self.mp, model_id='wrong'))
        m = json.loads(Path(self.mp).read_text())
        with open(os.path.join(self.tmp.name, m['file']), 'r+b') as f:
            f.write(b'xxxx')
        self.assertIsNone(embed.load_store(self.vp, self.mp))

    def test_loading_checks_manifest_without_scanning_values(self):
        self.sync()
        with patch.object(embed, '_validate_vectors', side_effect=AssertionError('적재 값 검사 금지')) as validate:
            self.assertIsNotNone(embed.load_store(self.vp, self.mp))
        validate.assert_not_called()
        original = json.loads(Path(self.mp).read_text())
        for field, value in [('byte_length', 1), ('dim', 3), ('ids', []), ('hashes', [])]:
            with self.subTest(field=field):
                Path(self.mp).write_text(json.dumps(dict(original, **{field: value})))
                self.assertIsNone(embed.load_store(self.vp, self.mp))

    def test_save_rejects_invalid_float32_before_publication(self):
        from array import array
        self.sync()
        before = Path(self.mp).read_bytes()
        for row in ([0, 0], [float('nan'), 1], [float('inf'), 1]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                embed.save_store('fake', 2, ['a'], ['h'], array('f', row), self.vp, self.mp,
                                 input_version='test-v1')
            self.assertEqual(Path(self.mp).read_bytes(), before)

    def test_reader_and_rollback_use_complete_generation(self):
        self.sync()
        old = Path(self.mp).read_bytes()
        oldgen = json.loads(old)['generation']
        original = os.replace
        seen = []
        def replace(a, b):
            seen.append(embed.load_store(self.vp, self.mp)['generation'])
            original(a, b)
            seen.append(embed.load_store(self.vp, self.mp)['generation'])
        self.ch[0]['text'] += 'new'
        with patch('brain.embed.os.replace', side_effect=replace):
            self.sync()
        self.assertEqual(seen[0], oldgen)
        self.assertNotEqual(seen[-1], oldgen)
        self.assertEqual(json.loads(Path(self.mp + '.previous').read_text())['generation'], oldgen)
        with open(self.mp + '.rollback', 'wb') as f:
            f.write(old)
        os.replace(self.mp + '.rollback', self.mp)
        self.assertEqual(embed.load_store(self.vp, self.mp)['generation'], oldgen)
        done, broken = threading.Event(), []
        def reader():
            while not done.is_set():
                st = embed.load_store(self.vp, self.mp)
                if st is not None and len(st['vecs']) != len(st['ids']) * st['dim']:
                    broken.append(st['generation'])
        thread = threading.Thread(target=reader)
        thread.start()
        try:
            for i in range(5):
                self.ch[0]['text'] += str(i)
                self.sync()
        finally:
            done.set()
            thread.join()
        self.assertEqual(broken, [])
