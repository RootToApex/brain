"""검색 둘째 묶음의 합성 회귀 시험."""
import json
import math
import os
import stat
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import Mock, patch

from tests import TEST_ROOT
from brain import conv, embed, indexer, search
from brain.record import semantic
from brain.text import split_to_budget


class SearchFixBTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(embed={'model': 'fake'}, record={'vectors': False},
                        recency_days=30, recency_boost=0)

    def test_delta_pointer_rejects_parent_path(self):
        directory = self.root / 'conv'
        directory.mkdir()
        raw = b'{}'
        (self.root / 'outside.json').write_bytes(raw)
        (directory / 'semantic.json').write_text(json.dumps(
            dict(file='../outside.json', checksum=conv.hashlib.sha256(raw).hexdigest())))
        with self.assertRaises(ValueError):
            conv.load_semantic_state(directory)

    def test_reader_retries_pruned_delta(self):
        directory = str(self.root)
        state = conv.load_semantic_state(directory)
        message = dict(uuid='today', session_id='s', file='fixture.jsonl', line=1,
                       role='user', ts='2000-01-01', text='오늘 대화')
        state['delta'] = conv.message_pieces(message, self.cfg)
        conv.publish_semantic_state(directory, state)
        stale = json.loads((self.root / 'semantic.json').read_text())['file']
        real_open = open
        raced = False

        def racing_open(path, *args, **kw):
            nonlocal raced
            if not raced and os.path.basename(path) == stale:
                raced = True
                conv.publish_semantic_state(directory, state)
                conv.publish_semantic_state(directory, state)
            return real_open(path, *args, **kw)

        with patch.object(conv, 'open', side_effect=racing_open, create=True):
            corpus = conv.Corpus(directory)
        self.assertEqual([p['uuid'] for p in corpus.pieces], ['today'])

    def test_reader_retries_pruned_base_after_opening_delta(self):
        directory = str(self.root)
        msg = dict(uuid='today', session_id='s', file='fixture.jsonl', line=1,
                   role='user', ts='2000-01-01', text='오늘 대화')
        semantic.tick(self.cfg, directory, [msg], pressure=lambda: 'serious')
        conv.compact(directory, self.cfg)
        first = conv.load_semantic_state(directory)['base_dir']
        load_base = conv.load_base_pieces
        raced = False

        def racing_load(path):
            nonlocal raced
            if not raced and path == first:
                raced = True
                conv.compact(directory, self.cfg)
                conv.compact(directory, self.cfg)
                self.assertFalse(Path(first).exists())
            return load_base(path)

        with patch.object(conv, 'load_base_pieces', side_effect=racing_load):
            corpus = conv.Corpus(directory)
        self.assertEqual([p['uuid'] for p in corpus.pieces], ['today'])

    def test_deleted_resume_copy_keeps_original_uuid_and_location(self):
        original, copy = self.root / 'z.jsonl', self.root / 'a.jsonl'
        row = dict(type='user', uuid='same', sessionId='s', timestamp='2000-01-01',
                   message={'role': 'user', 'content': '원본 메시지'})
        for path in (original, copy):
            path.write_text(json.dumps(row) + '\n')
            os.utime(path, (10, 10))
        self.cfg['record'].update(db=str(self.root / 'record.db'),
                                  projects_glob=str(self.root / '*.jsonl'))
        directory = str(self.root / 'conv')

        def tick(now):
            semantic.tick(self.cfg, directory, now=now, embed_fn=lambda ts: [[1, 0] for _ in ts])
            return conv.Corpus(directory).pieces

        self.assertEqual([p['file'] for p in tick(100)], [str(copy)])
        copy.unlink()
        self.assertEqual([(p['uuid'], p['file']) for p in tick(130)], [('same', str(original))])
        original.unlink()
        self.assertEqual(tick(160), [])

    def test_description_coordinates_keep_text_hash_and_vector_id(self):
        raw = '---\nname: "설명"\n  description : "설명"\n---\n' + '긴 본문 ' * 10
        chunk = dict(path='t.md', heading='제목', start=1, end=5, text=raw)
        cfg = dict(embed={'max_chars': 24})
        part = split_to_budget(chunk, cfg)[0]
        self.assertEqual((part['start'], part['start_char']), (3, raw.rindex('설명')))
        self.assertEqual(part['text'], embed.clean_body(raw)[:part['body_end_char']])
        self.assertEqual(embed.content_key(part), embed.text_hash(part['text'].strip()))
        legacy = dict(part, start=2, start_char=raw.index('설명'))
        legacy.pop('vector_id', None)
        self.assertEqual(embed.chunk_id(part), embed.chunk_id(legacy))

    def test_v2_removes_one_missing_document(self):
        data = self.root / 'data'
        paths = [self.root / name for name in ('keep.md', 'gone.md')]
        for path in paths:
            path.write_text(path.stem)
        cfg = dict(self.cfg, splitter_version=2, chunk_max_lines=80, max_file_bytes=1000,
                   index_md_max_lines=300)
        with patch.object(indexer, 'DATA', str(data)), patch.object(indexer, 'record_chunks', return_value=[]), \
                patch.object(indexer, 'collect', side_effect=lambda _, outside=None: [(str(p), '문서') for p in paths if p.exists()]):
            indexer.build(cfg)
            paths[1].unlink()
            indexer.build(cfg)
            chunks = search.load_chunks(indexer.document_generation())
        self.assertEqual([c['path'] for c in chunks], [str(paths[0])])

    def test_store_keeps_bytes_and_norms_and_rejects_invalid_rows(self):
        directory = self.root / 'vectors'
        vp, mp = directory / 'vectors.f32', directory / 'vectors_meta.json'
        matrix = array('f', [0.1, -0.0, 2 ** -149, 3, 4, 2 ** 127])
        with patch.object(embed, '_validate_vectors', side_effect=AssertionError('행렬을 별도로 다시 순회')):
            embed.save_store('fake', 3, ['a', 'b'], ['ha', 'hb'], matrix, str(vp), str(mp))
        store = embed.load_store(str(vp), str(mp))
        self.assertEqual((directory / store['file']).read_bytes(), matrix.tobytes())
        self.assertEqual(store['row_norms'],
                         [math.sqrt(sum(x * x for x in matrix[i:i + 3])) for i in (0, 3)])
        for row in ([0, -0.0, 0], [1, math.inf, 0], [1, math.nan, 0]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                embed.save_store('fake', 3, ['a'], ['ha'], array('f', row), str(vp), str(mp))

    def test_search_closes_only_the_reranker_it_launched(self):
        model = self.root / 'fixture.gguf'
        model.touch()
        cfg = dict(self.cfg, rerank={'model': str(model)})
        own, unowned = Mock(), Mock()
        own.poll.return_value = None
        response = dict(results=[dict(index=0, relevance_score=1), dict(index=1, relevance_score=0)])
        rows = [dict(text='첫째'), dict(text='둘째')]
        with patch.object(conv, '_CE_PROCESSES', set()), \
                patch.object(conv, 'CE_LOG', str(self.root / 'ce.log')), \
                patch.object(conv, 'search', return_value=rows), \
                patch.object(conv, 'ce_alive', side_effect=[False, False, True, True]), \
                patch.object(conv, '_http_json', return_value=response), \
                patch.object(conv.subprocess, 'Popen', return_value=own) as spawn, \
                patch.object(conv.subprocess, 'run', side_effect=AssertionError('프로세스 이름으로 종료')) as run:
            conv.deep_search('질문', cfg=cfg, ce=True)
            conv.deep_search('질문', cfg=cfg, ce=True)
            self.assertFalse(conv.ce_server_stop(processes=[unowned]))
            run.assert_not_called()
        spawn.assert_called_once()
        own.terminate.assert_called_once()
        unowned.terminate.assert_not_called()

    def test_rerank_parser_keeps_index_order_and_validation_differences(self):
        def response(*pairs):
            return dict(results=[dict(index=i, relevance_score=s) for i, s in pairs])

        good = response(('1', '0.5'), ('0', '-1'))
        self.assertEqual(list(conv.parse_rerank(good, 2).items()), [(1, .5), (0, -1.)])
        duplicate = response((0, 1), (1, 2), (0, 3))
        self.assertEqual(conv.parse_rerank(duplicate, 2, strict=False), {0: 3., 1: 2.})
        self.assertTrue(math.isnan(conv.parse_rerank(response((0, 'nan')), 1, strict=False)[0]))
        for bad, n in ((duplicate, 2), (response((0, 'nan')), 1), (response((1, 1)), 1)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'ce_response'):
                conv.parse_rerank(bad, n)

    def test_document_store_injection_does_not_gate_record_store(self):
        from brain.record import vectors
        self.cfg['record']['vectors'] = True
        doc = dict(path='doc.md', heading='검색', text='문서', start=1, end=1, axis='문서', mtime=0)
        record = dict(doc, path='rec:decision/one', heading='DEC-1 검색', axis='기록', text='기록',
                      record=dict(id='DEC-1', status='유효', props={'내용': '기록'}))
        store = dict(ids=[embed.chunk_id(doc)], hashes=[embed.text_hash(embed.embed_text(doc, self.cfg))],
                     vecs=array('f', [0.5, 0]), dim=2)
        record_store = dict(hashes=['rh'], vecs=array('f', [1, 0]), dim=2)
        with patch.object(vectors, 'load_record_store', return_value=record_store) as reader, \
                patch.object(vectors, 'matching_rows', side_effect=lambda rows, _: [dict(rows[0], input_hash='rh')]):
            rows = search.search('검색', chunks=[doc, record], cfg=self.cfg, mode='vec',
                                 store=store, qvec=[1, 0])
        reader.assert_called_once_with(self.cfg)
        self.assertEqual([(r['path'], r['score'], r['via']) for r in rows],
                         [('rec:decision/one', 1., 'vec'), ('doc.md', .5, 'vec')])

    def test_index_permissions_on_new_and_retained_generations(self):
        data = self.root / 'data'
        cfg = dict(self.cfg, splitter_version=2, index_md_max_lines=300)
        with patch.object(indexer, 'DATA', str(data)), patch.object(indexer, 'collect', return_value=[]), \
                patch.object(indexer, 'record_chunks', return_value=[]):
            first = data / indexer.build(cfg)['generation']
            os.chmod(first, 0o755)
            os.chmod(first / 'chunks.jsonl', 0o644)
            second = data / indexer.build(cfg)['generation']
        for directory in (data, first, second):
            self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        for path in (first / 'chunks.jsonl', second / 'chunks.jsonl', data / 'documents.json'):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_conversation_index_restricts_retained_delta_and_vector_files(self):
        directory = self.root / 'conv'
        message = dict(uuid='today', file='fixture.jsonl', line=1, session_id='s',
                       ts='2000-01-01', role='user', text='오늘 대화')
        semantic.tick(self.cfg, str(directory), [message], embed_fn=lambda ts: [[1, 0] for _ in ts], now=100)
        pointer = directory / 'semantic.json'
        delta = directory / json.loads(pointer.read_text())['file']
        vectors = Path(conv.load_semantic_state(directory)['vector_dir'])
        kept_files = list(vectors.iterdir())
        for path in [delta, *kept_files]:
            os.chmod(path, 0o644)
        os.chmod(vectors, 0o755)
        semantic.tick(self.cfg, str(directory), [message], now=130, pressure=lambda: 'serious')
        self.assertEqual(stat.S_IMODE(vectors.stat().st_mode), 0o700)
        for path in [delta, *kept_files, pointer, directory / 'semantic.json.previous']:
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
