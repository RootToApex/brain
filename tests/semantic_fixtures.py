"""의미 통합 시험의 합성 DB/벡터와 실제 서비스 호출 차단."""
import json
import sqlite3
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from unittest.mock import patch

from brain.record.db import SCHEMA


class ExternalAccess(BaseException):
    pass


class SemanticFixture:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.con = sqlite3.connect(self.tmp.name + '/fixture.db')
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)
        self.addCleanup(self.con.close)
        self.cfg = dict(embed={'model': 'fake', 'max_chars': 2000}, recency_days=30, recency_boost=0,
                        record=dict(vector_dir=self.tmp.name + '/records', vectors=True, db=self.tmp.name + '/fixture.db',
                                    semantic_dir=self.tmp.name + '/conv',
                                    inject_mode='semantic', inject_candidate='B', inject_threshold=0.55,
                                    inject_deadline_sec=1.0, inject_min_score=3.0, inject_max=5))
        self.calls = []
        for target in ('brain.record.db.connect', 'brain.embed.ollama_embed',
                       'brain.record.inject_vec.ollama_embed', 'multiprocessing.get_context',
                       'subprocess.Popen', 'urllib.request.urlopen', 'brain.load_config',
                       'brain.record.load_config', 'brain.embed.load_config', 'brain.conv.load_config',
                       'brain.record.vectors.load_config', 'brain.record.semantic.load_config'):
            blocker = patch(target, side_effect=ExternalAccess(target))
            blocker.start()
            self.addCleanup(blocker.stop)
        connect = sqlite3.connect
        def fixture_connect(path, *args, **kwargs):
            if str(path) != ':memory:':
                value = str(path)
                if value.startswith('file:'):
                    uri = urlsplit(value)
                    if uri.netloc:
                        raise ExternalAccess('시험 폴더 밖 SQLite')
                    value = unquote(uri.path)
                root = Path(self.tmp.name).resolve()
                if root not in Path(value).resolve().parents:
                    raise ExternalAccess('시험 폴더 밖 SQLite')
            return connect(path, *args, **kwargs)
        blocker = patch('sqlite3.connect', side_effect=fixture_connect)
        blocker.start(); self.addCleanup(blocker.stop)
        from brain import embed
        load_store = embed.load_store
        def fixture_store(vec_path=None, meta_path=None, **kwargs):
            if not all(path and str(path).startswith(self.tmp.name + '/') for path in (vec_path, meta_path)):
                raise ExternalAccess('시험 폴더 밖 벡터')
            return load_store(vec_path, meta_path, **kwargs)
        for target in ('brain.embed.load_store', 'brain.record.vectors.load_store'):
            blocker = patch(target, side_effect=fixture_store)
            blocker.start(); self.addCleanup(blocker.stop)

    def add(self, key='a', status='유효', body='현재 기록 본문', title='현재 기록 제목', db='decision'):
        self.con.execute('INSERT INTO records(page_id,db,display_id,title,status,props,body,kind) VALUES(?,?,?,?,?,?,?,?)',
                         (key, db, 'DEC-' + key, title, status, json.dumps({'내용': body}), '옛 원문', '결정'))
        self.con.commit()

    def fake(self, texts):
        self.calls.extend(texts)
        return [[1, 0] for _ in texts]

    def sync(self, **kwargs):
        from brain.record.vectors import sync_records
        return sync_records(self.con, self.cfg, embed_fn=self.fake, **kwargs)

    def store(self):
        from brain.record.vectors import load_record_store
        return load_record_store(self.cfg)

    def pool(self):
        from brain.record.hooks import relevant_pool
        return relevant_pool(self.con)
