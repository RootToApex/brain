"""대화 수집·대화 색인이 새 발화를 잃거나 사라진 발화를 남기지 않는지 본다."""
import tests
import json
import os
import sqlite3
from unittest import mock

from brain import conv
from brain.record import collect, worker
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
