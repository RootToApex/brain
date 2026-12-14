"""대화 수집·대화 색인이 새 발화를 잃거나 사라진 발화를 남기지 않는지 본다."""
import tests
import json
import os
import sqlite3
from unittest import mock

from brain import conv
from brain.record import collect, hooks, rows, semantic, usage, worker
from brain.record.db import connect, meta_set
from tests.test_record import Base, SINCE, line, write_tr


class CollectOnce(Base):
    def test_worker_collects_with_start_time_and_error_count_when_semantic_tick_is_on(self):
        write_tr(self.tmp, "a.jsonl", [line("old", "user", "기준보다 옛 말", ts="2026-09-01T00:00:00Z"),
                                       "깨진 줄\n", line("new", "user", "기준 뒤의 말")])
        c = dict(self.c, since=SINCE, retro_run={"enabled": False}, semantic_tick=True, night_hours=[0, 0],
                 semantic_dir=os.path.join(self.tmp, "conv"))
        with mock.patch("brain.load_config", return_value={"embed": {"model": "fake"}}), \
                mock.patch("brain.embed.ollama_embed", side_effect=lambda ts, *a, **k: [[1, 0] for _ in ts]):
            res = worker.run(c, send=False)
        self.assertNotIn("record_vectors_error", res)
        self.assertEqual((res["new_messages"], res["parse_errors"]), (1, 1))
        self.assertEqual([r["uuid"] for r in self.con.execute("SELECT uuid FROM messages")], ["new"])


class BadLineStaysInItsLine(Base):
    def test_wrong_field_types_are_counted_and_do_not_stop_other_lines_or_files(self):
        def ask(**block):
            return [dict({"type": "tool_use", "name": "AskUserQuestion", "id": "t"}, **block)]
        bad = {"출처": line("b1", "user", "말", origin="human"), "시각": line("b2", "user", "말", ts=3),
               "세션": line("b3", "user", "말", sid={"id": "S"}), "메시지 번호": line(["b4"], "user", "말"),
               "본문 조각": line("b5", "user", [{"type": "text", "text": 3}]),
               "질문 입력": line("b6", "assistant", ask(input="질문")),
               "질문 목록": line("b7", "assistant", ask(input={"questions": ["질문"]})),
               "선택지": line("b8", "assistant", ask(input={"questions": [{"question": "q", "options": ["가"]}]})),
               "선택지 이름": line("b9", "assistant", ask(input={"questions": [{"question": "q", "options": [{"label": 1}]}]})),
               "도구 번호": line("b10", "assistant", ask(id=["t"], input={}))}
        for n, (name, raw) in enumerate(bad.items()):
            with self.subTest(name):
                path = write_tr(self.tmp, "%02d-a.jsonl" % n, [line("before%d" % n, "user", "앞말"), raw,
                                                              line("after%d" % n, "user", "뒷말")])
                write_tr(self.tmp, "%02d-b.jsonl" % n, [line("next%d" % n, "user", "다음 파일")])
                try:
                    self.assertEqual(collect.collect(self.con, self.c, SINCE), (3, 1, [(path, 1)]))
                finally:
                    os.remove(path)

    def test_broken_surrogate_is_replaced_and_kept(self):
        write_tr(self.tmp, "a.jsonl", [line("u", "user", "잘린 X 그림").replace("X", "\\ud83d")])
        self.assertEqual(collect.collect(self.con, self.c, SINCE), (1, 0, []))
        self.assertEqual(self.con.execute("SELECT text FROM messages").fetchone()[0], "잘린 ? 그림")

    def test_unreadable_file_is_reported_and_next_file_is_collected(self):
        path = write_tr(self.tmp, "a.jsonl", [line("a", "user", "못 읽는 말")])
        write_tr(self.tmp, "b.jsonl", [line("b", "user", "다음 파일")])

        def deny(p, *args, **kw):
            if p == path:
                raise PermissionError(13, "거부", p)
            return open(p, *args, **kw)
        with mock.patch.object(collect, "open", side_effect=deny, create=True):
            self.assertEqual(collect.collect(self.con, self.c, SINCE), (1, 1, [(path, "PermissionError")]))
        self.assertEqual(collect.collect(self.con, self.c, SINCE), (1, 0, []))

    def test_database_error_is_not_hidden_as_a_bad_line(self):
        write_tr(self.tmp, "a.jsonl", [line("a", "user", "말")])
        with mock.patch.object(collect, "link_captures", side_effect=sqlite3.OperationalError("disk I/O error")), \
                self.assertRaises(sqlite3.OperationalError):
            collect.collect(self.con, self.c, SINCE)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM files").fetchone()[0], 0)


class ReplacedFile(Base):
    def uuids(self):
        return {r["uuid"] for r in self.con.execute("SELECT uuid FROM messages")}

    def collect(self):
        """수집 한 회차 → (새 메시지 수, 파서 실패 수, 대화 파일에서 읽은 바이트 수)."""
        size = [0]

        def counting(path, *args, **kw):
            f = open(path, *args, **kw)
            reader = mock.Mock(wraps=f)
            reader.read.side_effect = lambda *n: (lambda data: size.__setitem__(0, size[0] + len(data)) or data)(f.read(*n))
            reader.__enter__ = lambda _: reader
            reader.__exit__ = lambda *a: f.close()
            return reader
        with mock.patch.object(collect, "open", side_effect=counting, create=True):
            n, errs, _ = collect.collect(self.con, self.c, SINCE)
        return n, errs, size[0]

    def forget_fingerprint(self):
        self.con.execute("UPDATE files SET ident=NULL, tail_hash=NULL")

    def test_replaced_file_is_read_from_the_start(self):
        for name, after in (("same", ["c", "d"]), ("longer", ["c", "d", "e", "f"])):
            for in_place in (True, False):
                with self.subTest(name, in_place=in_place):
                    tag = "%s%d" % (name, in_place)
                    path = write_tr(self.tmp, tag + ".jsonl", ["깨진 줄\n"] + [line(tag + u, "user", "말") for u in "ab"])
                    self.assertEqual(self.collect()[:2], (2, 1))
                    new = path if in_place else path + ".new"
                    with open(new, "w", encoding="utf-8") as f:
                        f.write("깨진 줄\n" + "".join(line(tag + u, "user", "말") for u in after))
                    os.replace(new, path)
                    self.assertEqual(self.collect()[:2], (len(after), 1))
                    self.assertLessEqual({tag + u for u in after}, self.uuids())
                    self.assertEqual(self.con.execute("SELECT parse_errors FROM files WHERE path=?", (path,)).fetchone()[0], 1)
                    self.assertEqual(self.collect(), (0, 0, 0))

    def test_append_reads_only_new_lines_and_a_short_tail(self):
        path = write_tr(self.tmp, "a.jsonl", [line("a%d" % i, "user", "긴 말 " * 500) for i in range(50)])
        self.collect()
        added = line("new", "user", "덧붙인 말")
        write_tr(self.tmp, "a.jsonl", [added])
        n, _, size = self.collect()
        self.assertEqual((n, size), (1, collect.TAIL_BYTES + len(added.encode())))
        os.utime(path, (1, 1))  # 시각만 바뀐 파일은 다시 읽지 않는다
        self.assertEqual(self.collect(), (0, 0, collect.TAIL_BYTES))
        self.assertEqual(self.collect(), (0, 0, 0))

    def test_rows_without_fingerprint_are_not_reread_but_are_guarded_afterwards(self):
        path = write_tr(self.tmp, "a.jsonl", [line("a%d" % i, "user", "긴 말 " * 500) for i in range(50)])
        self.collect()
        self.con.execute("DELETE FROM messages")  # 처음부터 다시 읽으면 되살아난다
        self.forget_fingerprint()
        self.assertEqual(self.collect(), (0, 0, collect.TAIL_BYTES))
        self.forget_fingerprint()
        write_tr(self.tmp, "a.jsonl", [line("new", "user", "덧붙인 말")])
        self.assertEqual(self.collect()[0], 1)
        with open(path, "w", encoding="utf-8") as f:
            f.write(line("other", "user", "다른 대화"))
        self.assertEqual(self.collect()[0], 1)
        self.assertEqual(self.uuids(), {"new", "other"})

    def test_file_older_than_start_time_is_skipped_once_and_read_after_replacement(self):
        path = write_tr(self.tmp, "a.jsonl", [line("old", "user", "옛 파일")])
        os.utime(path, (1, 1))
        self.assertEqual(self.collect()[0], 0)
        with open(path, "w", encoding="utf-8") as f:
            f.write(line("new", "user", "새 파일 앞말") + line("new2", "user", "새 파일 뒷말"))
        self.assertEqual(self.collect()[0], 2)

    def test_existing_database_gets_fingerprint_columns(self):
        path = os.path.join(self.tmp, "old.db")
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE files(path TEXT PRIMARY KEY, offset INTEGER, last_uuid TEXT, size INTEGER, "
                    "parse_errors INTEGER DEFAULT 0, updated_at TEXT)")
        con.execute("INSERT INTO files(path,offset) VALUES('a.jsonl',7)")
        con.commit()
        con.close()
        con = connect(path)
        self.addCleanup(con.close)
        self.assertEqual(tuple(con.execute("SELECT offset, ident, tail_hash FROM files").fetchone()), (7, None, None))


class ExcludedProject(Base):
    ASK = {"tool_input": {"questions": [{"question": "어디로?", "options": [{"label": "가"}]}]},
           "tool_response": {"answers": {"어디로?": "가"}}, "tool_use_id": "t"}

    def setUp(self):
        super().setUp()
        self.kept = write_tr(self.tmp, "S1.jsonl", [line("p1", "assistant", "이렇게 할까요"), line("u1", "user", "그렇게 하자")])
        self.hidden = write_tr(self.tmp, "S2.jsonl", [line("p2", "assistant", "이렇게 할까요", sid="S2"),
                                                     line("u2", "user", "그렇게 하자", sid="S2")], proj="-private-tmp-x")

    def test_hooks_store_nothing_from_an_excluded_project(self):
        with mock.patch.object(hooks, "relevant", return_value=[]) as relevant:
            for sid, path in (("S1", self.kept), ("S2", self.hidden)):
                hooks.on_prompt(self.con, self.c, {"prompt": "해", "session_id": sid, "transcript_path": path})
                hooks.on_ask_answer(self.con, self.c, dict(self.ASK, session_id=sid, transcript_path=path))
        self.assertEqual(relevant.call_count, 2)  # 관련 결정 주입은 저장이 아니라 그대로 한다
        self.assertEqual([r["k"] for r in self.con.execute("SELECT k FROM meta WHERE k LIKE 'prompt:%'")], ["prompt:S1"])
        self.assertEqual([(r["path"], r["session_id"]) for r in self.con.execute("SELECT path, session_id FROM captures ORDER BY id")],
                         [("승인 신호", "S1"), ("선택지 답", "S1")])

    def test_quote_lookup_does_not_open_an_excluded_project(self):
        for sid, path in (("S1", self.kept), ("S2", self.hidden)):  # 예전 훅이 남긴 경로도 열지 않는다
            meta_set(self.con, "prompt:" + sid, json.dumps({"ts": "2026-10-12T01:00:00Z", "transcript": path, "text": "그렇게 하자"}))
        self.assertTrue(rows.verify_owner_quote(self.con, self.c, "그렇게 하자", session="S1")["ok"])
        res = rows.verify_owner_quote(self.con, self.c, "그렇게 하자", session="S2")
        self.assertFalse(res["ok"])
        self.assertIn("수집 제외", res["why"])
        self.assertIsNone(rows.rec_proposal(self.con, self.c, "S2", "u2"))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM meta WHERE k LIKE 'prompt:%'").fetchone()[0], 2)

    def test_collector_and_conversation_index_use_the_same_list(self):
        self.assertEqual(collect.list_files(self.c), [self.kept])
        self.assertEqual(conv.list_files(rc=self.c), [self.kept])


class RetroBoundary(Base):
    def test_segment_across_start_time_keeps_its_live_message_waiting(self):
        since = "2026-10-12T00:00:00Z"
        proj = "-Users-dev-Developer--archive-testDemo"
        write_tr(self.tmp, "a.jsonl", [line("before", "user", "기준 직전", ts="2026-10-11T23:59:00Z", sid="A"),
                                       line("after", "user", "기준 직후 결정", ts="2026-10-12T00:01:00Z", sid="A")], proj=proj)
        write_tr(self.tmp, "b.jsonl", [line("old1", "user", "옛말", ts="2026-10-10T00:00:00Z", sid="B"),
                                       line("old2", "user", "옛말 둘", ts="2026-10-10T00:01:00Z", sid="B")], proj=proj)
        self.collect_all()
        self.assertEqual(usage.skip_retro_segments(self.con, self.c, since), 1)
        self.assertEqual([tuple(r) for r in self.con.execute("SELECT session_id, status FROM segments ORDER BY session_id")],
                         [("A", "대기"), ("B", "성공")])


class ConversationFiles(Base):
    """실제 파일을 읽는 낮 갱신·재색인. 모델은 합성 벡터다."""

    def setUp(self):
        super().setUp()
        self.dir = os.path.join(self.tmp, "conv")
        self.cfg = {"embed": {"model": "fake", "max_chars": 2000}, "record": dict(self.c, semantic_dir=self.dir)}
        self.now = 1000
        self.denied = set()
        patcher = mock.patch.object(conv, "open", side_effect=self.open, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def open(self, path, *args, **kw):
        if path in self.denied:
            raise PermissionError(13, "거부", path)
        return open(path, *args, **kw)

    def write(self, name, *lines):
        path = write_tr(self.tmp, name, lines)
        os.utime(path, (self.now - 10, self.now - 10))
        return path

    def tick(self):
        self.now += 30
        return semantic.tick(self.cfg, now=self.now, embed_fn=lambda ts: [[1, 0] for _ in ts])

    def build(self, files=None):
        return conv.build(days=None, out_dir=self.dir, files=collect.list_files(self.c) if files is None else files)

    def found(self):
        return sorted(p["uuid"] for p in conv.Corpus(self.dir).pieces)

    def test_unreadable_file_keeps_its_messages_and_is_read_again(self):
        path = self.write("a.jsonl", line("a", "user", "읽던 말"))
        self.write("b.jsonl", line("b", "user", "다른 말"))
        self.assertNotIn("unreadable", self.tick())
        os.utime(path, (self.now - 5, self.now - 5))  # 크기는 같고 시각만 바뀐다
        self.denied.add(path)
        self.assertEqual(self.tick()["unreadable"], 1)
        self.assertEqual(self.found(), ["a", "b"])
        with open(path, "w", encoding="utf-8") as f:
            f.write(line("a2", "user", "바뀐 말"))
        os.utime(path, (self.now - 5, self.now - 5))
        self.tick()
        self.assertEqual(self.found(), ["a", "b"])
        self.denied.clear()
        self.assertNotIn("unreadable", self.tick())
        self.assertEqual(self.found(), ["a2", "b"])

    def test_file_that_fails_midway_adds_nothing(self):
        path = self.write("a.jsonl", line("a", "user", "앞말"), line("b", "user", "뒷말"))
        self.write("b.jsonl", line("a", "user", "앞말"))

        def broken(p, *args, **kw):
            f = open(p, *args, **kw)
            if p != path:
                return f
            first = f.readline()
            reader = mock.MagicMock(wraps=f)
            reader.__enter__.return_value = reader
            reader.__exit__.side_effect = lambda *a: f.close()
            reader.__iter__.side_effect = lambda: (x() for x in (lambda: first, mock.Mock(side_effect=OSError(5, "입출력"))))
            return reader
        with mock.patch.object(conv, "open", side_effect=broken, create=True):
            inventory = {}
            self.assertEqual([(m["uuid"], os.path.basename(m["file"])) for m in conv.iter_messages(
                collect.list_files(self.c), inventory=inventory)], [("a", "b.jsonl")])
            self.assertNotIn(path, inventory)
