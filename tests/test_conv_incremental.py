import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from brain import conv, embed


class ConvIncrementalTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('brain.record.semantic'), '낮 전용 tick 구현 필요')
        from brain.record import semantic
        self.semantic = semantic
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = {'embed': {'model': 'fake', 'max_chars': 2000, 'keep_alive': '30m'}, 'record': {'vectors': False}}
        self.calls = []
        self.now = 1000.0

    def msg(self, uuid='day-new-1', text='배포 중단은 사용자가 고른다', **kw):
        return dict(uuid=uuid, text=text, session_id='s', file='fixture.jsonl', line=1,
                    ts='2000-01-01', role='user', **kw)

    def fake(self, texts):
        self.calls.append(list(texts))
        return [[1, 0] for _ in texts]

    def tick(self, messages, **kw):
        return self.semantic.tick(self.cfg, out_dir=self.tmp.name, messages=messages,
                                  embed_fn=self.fake, now=self.now, **kw)

    def corpus(self):
        return conv.Corpus(self.tmp.name)

    def test_noon_message_gets_vector_without_night_build(self):
        with patch.object(conv, 'build', side_effect=AssertionError('전체 재구축 금지')):
            r = self.tick([self.msg()])
        self.assertEqual((r['new'], r['pending']), (1, 0))
        rs = conv.search('전혀 다른 어휘', mode='vec', corpus=self.corpus(), cfg=self.cfg,
                         qvec=[1, 0], fresh=False)
        self.assertEqual((rs[0]['uuid'], rs[0]['via']), ('day-new-1', 'vec'))

    def test_repeat_edit_late_arrival_and_delete(self):
        self.tick([self.msg()]); self.now += 30
        self.assertEqual(self.tick([self.msg()])['new'], 0)
        self.now += 30
        self.assertEqual(self.tick([self.msg(text='수정한 현재 본문'), self.msg('late')])['new'], 1)
        self.now += 30
        self.tick([self.msg(text='')])
        self.assertEqual(self.corpus().pieces, [])
        # 실제 수집 어댑터도 합성 파일/DB만 사용한다. timestamp보다 commit/fingerprint가 우선한다.
        from brain.record import DEFAULTS
        import copy
        import time
        rc = copy.deepcopy(DEFAULTS)
        path = os.path.join(self.tmp.name, 'local.jsonl')
        rc.update(db=os.path.join(self.tmp.name, 'record.db'), projects_glob=path, vectors=False)
        cfg = dict(self.cfg, record=rc)
        directory = os.path.join(self.tmp.name, 'local')
        def write(body):
            with open(path, 'w') as f:
                f.write(json.dumps(dict(type='user', uuid='late', sessionId='s', timestamp='2000-01-01',
                                        message={'role': 'user', 'content': body})) + '\n')
            os.utime(path, (time.time()-10, time.time()-10))
        write('과거시각 새 메시지')
        r = self.semantic.tick(cfg, out_dir=directory, embed_fn=self.fake)
        self.assertEqual(r['new'], 1)
        stamp = time.time() + 30
        # 내용 없이 mtime만 변경해도 기존 UUID가 없어지지 않는다.
        os.utime(path, (stamp-10, stamp-10))
        self.semantic.tick(cfg, out_dir=directory, embed_fn=self.fake, now=stamp)
        self.assertEqual(len(conv.Corpus(directory).pieces), 1)
        write('바뀐 본문')
        self.assertEqual(self.semantic.tick(cfg, out_dir=directory, embed_fn=self.fake, now=stamp+30)['new'], 1)
        os.remove(path)
        self.semantic.tick(cfg, out_dir=directory, embed_fn=self.fake, now=stamp+60)
        self.assertEqual(conv.Corpus(directory).pieces, [])

    def test_batch8_two_batches_30sec_and_keepalive(self):
        messages = [self.msg(str(i), '본문 ' + str(i)) for i in range(17)]
        seen = []
        def fake(ts, cfg, timeout=None):
            seen.append((len(ts), cfg['embed']['keep_alive'], timeout))
            return [[1, 0] for _ in ts]
        with patch.object(self.semantic, '_request', side_effect=fake):
            r = self.semantic.tick(self.cfg, out_dir=self.tmp.name, messages=messages, now=self.now)
            self.assertEqual((r['new'], r['pending']), (16, 1))
            self.assertEqual(self.semantic.tick(self.cfg, out_dir=self.tmp.name, messages=messages, now=self.now + 29)['new'], 0)
            r = self.semantic.tick(self.cfg, out_dir=self.tmp.name, messages=messages, now=self.now + 30)
        self.assertEqual(r['new'], 1)
        self.assertEqual([v[:2] for v in seen], [(8, '30m'), (8, '30m'), (1, '30m')])
        self.assertTrue(all(0 < v[2] <= 10 for v in seen))
        with self.semantic.writer_lock(self.tmp.name) as got:
            self.assertTrue(got)
            self.assertEqual(self.tick(messages)['reason'], 'locked')
        # 현재 기록이 먼저 같은 2배치 예산을 소비한다. 대화용 세 번째 요청은 없다.
        import sqlite3
        from brain.record.db import SCHEMA
        con = sqlite3.connect(':memory:'); con.row_factory = sqlite3.Row
        self.addCleanup(con.close); con.executescript(SCHEMA)
        for i in range(9):
            con.execute('INSERT INTO records(page_id,db,title,status,props) VALUES(?,?,?,?,?)',
                        (str(i), 'decision', '기록 ' + str(i), '유효', json.dumps({'내용': str(i)})))
        con.commit()
        cfg = dict(self.cfg, record={'vectors': True, 'vector_dir': os.path.join(self.tmp.name, 'records')})
        self.calls.clear()
        result = self.semantic.tick(cfg, out_dir=os.path.join(self.tmp.name, 'priority'), messages=messages,
                                    embed_fn=self.fake, record_con=con, now=self.now)
        self.assertEqual([len(ts) for ts in self.calls], [8, 1])
        self.assertEqual((result['records']['new'], result['new'], result['pending']), (9, 0, 17))

    def test_deadline_backoff_and_cursor_after_publish(self):
        def fail(ts):
            raise OSError('합성 모델 장애')
        for delay in (60, 120, 240, 600):
            r = self.semantic.tick(self.cfg, out_dir=self.tmp.name, messages=[self.msg()], embed_fn=fail, now=self.now)
            self.assertEqual(r['retry_at'], self.now + delay)
            self.assertEqual(r['cursor'], 0)
            self.assertEqual(len(self.corpus().pieces), 1)  # BM25는 먼저 공개
            self.now += delay
        with patch.object(self.semantic, 'publish_vectors', side_effect=OSError('공개 실패')):
            self.assertEqual(self.tick([self.msg()])['cursor'], 0)
        self.now += 600
        self.assertEqual(self.tick([self.msg()])['new'], 1)
        self.assertEqual(self.corpus().semantic_state['cursor'], 1)
        self.now += 30
        clock = iter([0.0, 0.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0])
        r = self.tick([self.msg(str(i), str(i)) for i in range(17)], clock=lambda: next(clock, 11.0))
        self.assertLessEqual(r['new'], 8)
        self.assertGreater(r['pending'], 0)

    def test_tick_http_stays_in_process_without_fork(self):
        stamp = [0.0]
        pid = os.getpid()
        timeouts = []
        def request(texts, cfg, timeout):
            self.assertEqual(os.getpid(), pid)
            self.assertEqual(cfg['embed']['keep_alive'], '30m')
            timeouts.append(timeout)
            stamp[0] += .25
            return self.fake(texts)
        messages = [self.msg(str(i), '본문 ' + str(i)) for i in range(17)]
        with patch('multiprocessing.get_context', side_effect=AssertionError('fork context 금지')) as context, \
             patch('os.fork', side_effect=AssertionError('fork 금지')) as fork, \
             patch.object(embed, 'ollama_embed', side_effect=request) as http:
            result = self.semantic.tick(self.cfg, out_dir=self.tmp.name, messages=messages,
                                        now=self.now, clock=lambda: stamp[0])
        context.assert_not_called(); fork.assert_not_called()
        self.assertEqual((result['new'], result['pending'], result['cursor']), (16, 1, 16))
        self.assertEqual(http.call_count, 2)
        self.assertTrue(0 < timeouts[1] < timeouts[0] <= 10)

    def test_late_http_result_preserves_cursor_and_retries(self):
        stamp = [0.0]
        def late(texts, cfg, timeout):
            self.assertTrue(0 < timeout < 10)
            stamp[0] = 11.0
            return self.fake(texts)
        with patch.object(embed, 'ollama_embed', side_effect=late) as http:
            result = self.semantic.tick(self.cfg, out_dir=self.tmp.name, messages=[self.msg()],
                                        now=self.now, clock=lambda: stamp[0])
        http.assert_called_once()
        self.assertEqual((result['error'], result['new'], result['pending'], result['cursor']),
                         ('TimeoutError', 0, 1, 0))
        self.assertEqual(result['retry_at'], self.now + 60)
        self.assertIsNone(self.corpus().semantic_state.get('vector_dir'))
        self.now += 60
        self.assertEqual(self.tick([self.msg()])['cursor'], 1)

    def test_base_delta_merge_and_compaction_are_atomic(self):
        self.tick([self.msg()]); old = self.corpus()
        self.now += 30
        with patch.object(conv, 'publish_semantic_state', side_effect=OSError('중단')):
            with self.assertRaises(OSError):
                self.tick([self.msg(text='새 본문')])
        self.assertEqual(self.corpus().pieces, old.pieces)
        self.tick([self.msg(text='새 본문')])
        before = len(self.calls)
        conv.compact(self.tmp.name, self.cfg)
        self.assertEqual(len(self.calls), before)
        self.assertEqual(self.corpus().pieces[0]['text'], '새 본문')
        self.assertEqual(self.corpus().semantic_state['delta'], [])
        self.now += 30
        self.tick([])
        self.assertEqual(self.corpus().pieces, [])
        self.now += 30
        many = [self.msg(str(i), str(i)) for i in range(1025)]
        self.tick(many)
        corpus = self.corpus()
        self.assertLessEqual(len(corpus.semantic_state['delta']), 1024)
        self.assertEqual(len(corpus.pieces), 1025)
        self.assertEqual(len({(p['uuid'], p['start']) for p in corpus.pieces}), 1025)
        with patch.object(embed, 'ollama_embed', side_effect=lambda ts, cfg: self.fake(ts)):
            conv.embed_sync(corpus, self.cfg)
        self.assertEqual(conv.estimate(self.corpus())['need'], 0)
        # 벡터 손상은 BM25로 돌아가며 delta 본문 손상은 완성 base로 돌아간다.
        corpus = self.corpus()
        manifest = os.path.join(corpus.semantic_state['vector_dir'], 'vectors_meta.json')
        with open(manifest) as f:
            meta = json.load(f)
        with open(os.path.join(os.path.dirname(manifest), meta['file']), 'wb') as f:
            f.write(b'broken')
        rs = conv.search('1024', corpus=self.corpus(), cfg=self.cfg, mode='vec', fresh=False)
        self.assertEqual(rs[0]['via'], 'bm25')
        with open(os.path.join(self.tmp.name, 'semantic.json')) as f:
            pointer = json.load(f)
        with open(os.path.join(self.tmp.name, pointer['file']), 'w') as f:
            f.write('broken')
        self.assertEqual(len(self.corpus().pieces), 1025)

    def test_location_units_and_app_bonus_stay_correct(self):
        path = os.path.join(self.tmp.name, 'source.jsonl')
        with open(path, 'wb') as f:
            f.write('가나다\n둘째\n'.encode())
        a = self.msg(); a.update(file=path, line=len('가나다\n'.encode()), location_kind='byte')
        b = self.msg('app', source='claude_app', title='앱 대화', location_kind='message')
        self.tick([a, b])
        pcs = self.corpus().pieces
        self.assertEqual(pcs[0]['line'], 2)
        self.assertEqual(pcs[1]['source'], 'claude_app')
        rs = conv.search('질문', mode='vec', corpus=self.corpus(), cfg=self.cfg, qvec=[1, 0], fresh=False)
        self.assertEqual(next(r['score'] for r in rs if r['uuid'] == 'app'), 1.0)

    def test_app_uuid_is_unique_through_tick_rebuild_and_compaction(self):
        from brain.claude_app import iter_export_messages
        export = os.path.join(self.tmp.name, 'export')
        os.mkdir(export)
        path = os.path.join(export, 'conversations.json')
        os.mkdir(os.path.join(export, 'design_chats'))
        duplicate = os.path.join(export, 'design_chats', 'same-chat.json')
        def write(text):
            with open(path, 'w') as f:
                json.dump([dict(uuid='chat', name='앱 대화', chat_messages=[
                    dict(uuid='app', sender='human', text=text)])], f)
            os.utime(path, (self.now-10, self.now-10))
            with open(duplicate, 'w') as f:
                json.dump(dict(uuid='chat', title='앱 대화', messages=[
                    dict(uuid='app', role='user', content=text)]), f)
            os.utime(duplicate, (self.now-10, self.now-10))
        write('가' * 2100)
        directory = os.path.join(self.tmp.name, 'corpus')
        cfg = dict(self.cfg, claude_app_export=export, record=dict(
            vectors=False, db=os.path.join(self.tmp.name, 'record.db'),
            projects_glob=os.path.join(self.tmp.name, '*.jsonl')))
        conv.build(days=0, out_dir=directory, files=[], app_export=export)

        def unique(expected):
            pieces = conv.Corpus(directory).pieces
            keys = [(p['uuid'], p['start'], p['end']) for p in pieces]
            self.assertEqual(len(keys), len(set(keys)), keys)
            self.assertEqual(''.join(p['text'] for p in pieces), expected)
            self.assertTrue(all(p['source'] == 'claude_app' for p in pieces))

        for stage in ('first_tick', 'repeat', 'edit', 'compact', 'rebuild', 'after_rebuild', 'delete'):
            with self.subTest(stage=stage):
                if stage == 'compact':
                    conv.compact(directory, cfg)
                elif stage == 'rebuild':
                    conv.build(days=0, out_dir=directory, files=[], app_export=export)
                else:
                    if stage == 'edit':
                        write('나' * 2100)
                    elif stage == 'delete':
                        os.remove(path)
                        os.remove(duplicate)
                    self.semantic.tick(cfg, out_dir=directory, embed_fn=self.fake, now=self.now)
                unique('' if stage == 'delete' else ('가' if stage in ('first_tick', 'repeat') else '나') * 2100)
                self.now += 30
        write('합성 앱 메시지')
        message = next(iter_export_messages(export))
        self.assertEqual(conv.message_key(message), conv.message_key(conv.message_pieces(message, cfg)[0]))

    def test_compaction_removes_existing_duplicate_app_piece_keys(self):
        message = self.msg('app', '합성 앱 대화', source='claude_app', title='앱')
        self.tick([message])
        state = conv.load_semantic_state(self.tmp.name)
        state['delta'] *= 2
        conv.publish_semantic_state(self.tmp.name, state)
        conv.compact(self.tmp.name, self.cfg)
        corpus = self.corpus()
        self.assertEqual(len(corpus.pieces), 1)
        with open(os.path.join(corpus.semantic_state['base_dir'], 'pieces.jsonl')) as f:
            self.assertEqual(len(f.readlines()), 1)

    def test_tick_never_runs_git_send_or_extraction(self):
        from brain.record.__main__ import main
        fixture = os.path.join(self.tmp.name, 'fixture')
        os.mkdir(fixture)
        with open(os.path.join(fixture, 'messages.json'), 'w') as f:
            json.dump([self.msg()], f)
        with patch('brain.record.worker.run', side_effect=AssertionError), \
             patch('brain.record.cfggit.run', side_effect=AssertionError), \
             patch('brain.record.extract.extract_segment', side_effect=AssertionError, create=True), \
             patch.object(embed, 'ollama_embed', side_effect=AssertionError), redirect_stdout(io.StringIO()):
            self.assertEqual(main(['semantic-tick', '--fixture', fixture, '--json']), 0)
