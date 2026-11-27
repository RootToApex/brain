"""전송·검토 회귀 시험."""
import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from tests import TEST_ROOT
from tests.test_record import Base, line, write_tr
from brain import __main__ as cli, conv, related, search
from brain.record import __main__ as rec_cli, local, notion, now_iso, send
from brain.record.db import meta_get, meta_set


def run_cli(main, *args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            rc = main(list(args))
        except SystemExit as error:
            if not isinstance(error.code, int):
                raise
            rc = error.code
    return rc, stdout.getvalue(), stderr.getvalue()


class QueueReviewTests(Base):
    def enqueue(self, key, status="결과 미확인", op="create", axis="전역"):
        payload = json.dumps({"props": {"축": axis}, "content": "본문"})
        return self.con.execute(
            """INSERT INTO queue(req_key,op,db,payload,status,last_error,attempts,sent_at)
               VALUES(?,?,'knowledge',?,?,'원래 상태 사유',1,'시각')""",
            (key, op, payload, status)).lastrowid

    def queue(self, queue_id):
        return self.con.execute("SELECT * FROM queue WHERE id=?", (queue_id,)).fetchone()

    def command(self, name, queue_id):
        with mock.patch.object(rec_cli, "cfg", return_value=self.c):
            return run_cli(rec_cli.main, name, str(queue_id), "--reason", "검토")

    def test_lookup_errors_do_not_count_but_complete_miss_does(self):
        queue_id = self.enqueue("key")
        counter = send.UNCERTAIN_ROUNDS + str(queue_id)
        self.c["uncertain_max_rounds"] = 2
        error = notion.NotionError("일시 오류", "합성 503")
        with mock.patch.object(send, "rows_by_keys", side_effect=[error, [], error, [], []]) as lookup:
            for _ in range(2):
                with self.assertRaises(notion.NotionError):
                    send.resolve_uncertain(self.con, self.c, [], wait=0)
                self.assertEqual(int(meta_get(self.con, counter, 0)), 0)
            send.resolve_uncertain(self.con, self.c, [], wait=0)
        self.assertEqual(lookup.call_count, 5)
        self.assertEqual(int(meta_get(self.con, counter)), 1)
        self.assertEqual(self.queue(queue_id)["status"], "결과 미확인")

    def test_recheck_resets_rounds_without_resending(self):
        queue_id = self.enqueue("key")
        counter = send.UNCERTAIN_ROUNDS + str(queue_id)
        meta_set(self.con, counter, 6)
        with mock.patch.object(send, "rows_by_keys", return_value=[]) as lookup, \
                mock.patch.object(send, "create_pages") as create:
            send.resolve_uncertain(self.con, self.c, [], wait=0)
            self.assertEqual(self.command("recheck-queue", queue_id),
                             (0, "대기열 %d · 자동 확인 횟수 초기화 (재전송 없음)\n" % queue_id, ""))
            lookup.assert_not_called()
            self.assertEqual(int(meta_get(self.con, counter, 0)), 0)
            row = self.queue(queue_id)
            self.assertEqual((row["status"], row["attempts"], row["sent_at"], row["last_error"]),
                             ("결과 미확인", 1, "시각", "원래 상태 사유"))
            send.resolve_uncertain(self.con, self.c, [], wait=0)
            self.assertEqual(send.retry_failed(self.con, self.c), 0)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        self.assertEqual(lookup.call_count, 2)
        create.assert_not_called()
        event = self.con.execute("SELECT detail FROM changelog WHERE page_id=?", ("queue:%d" % queue_id,)).fetchone()
        self.assertEqual(json.loads(event["detail"])["사유"], "검토")

    def test_recheck_rejects_other_states_and_operations(self):
        for status, op in (("차단", "create"), ("노션 제외", "create"), ("대기", "create"),
                           ("완료", "create"), ("결과 미확인", "update")):
            with self.subTest(status=status, op=op):
                queue_id = self.enqueue(status + op, status=status, op=op)
                counter = send.UNCERTAIN_ROUNDS + str(queue_id)
                meta_set(self.con, counter, 6)
                rc, out, err = self.command("recheck-queue", queue_id)
                self.assertEqual((rc, out), (1, ""))
                self.assertIn("결과 미확인", err)
                self.assertEqual(int(meta_get(self.con, counter)), 6)
                self.assertEqual(self.queue(queue_id)["status"], status)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM changelog").fetchone()[0], 0)

    def test_retry_accepts_exclusions_only_after_axis_is_removed(self):
        did, _ = local.create(self.con, "knowledge", {"제목": "지식", "종류": "TIL", "검증": "검증됨",
                                                     "근거": "시험", "축": "testDemo"})
        self.c["notion_skip_axes"] = ["testDemo"]
        self.assertEqual(send.publish_verified(self.con, self.c)["노션 제외"], 1)
        published = self.con.execute("SELECT id FROM queue WHERE req_key=?", ("pub:" + did,)).fetchone()[0]
        queued = self.enqueue("key", status="노션 제외", axis="testDemo")
        for queue_id in (published, queued):
            with self.subTest(queue_id=queue_id):
                self.assertEqual(self.command("retry-queue", queue_id),
                                 (1, "", "대기열 %d · 노션 제외 축: testDemo\n" % queue_id))
                self.assertEqual(self.queue(queue_id)["status"], "노션 제외")
        self.c["notion_skip_axes"] = []
        for queue_id in (published, queued):
            with self.subTest(queue_id=queue_id):
                self.assertEqual(self.command("retry-queue", queue_id),
                                 (0, "대기열 %d · 대기로 변경\n" % queue_id, ""))
                row = self.queue(queue_id)
                self.assertEqual((row["status"], row["attempts"], row["last_error"], row["sent_at"]),
                                 ("대기", 0, None, None))


class OwnerQuoteReviewTests(Base):
    quote = "운영 규칙을 적용해"

    def message(self, uuid, session, text):
        ts = now_iso()
        self.con.execute("INSERT INTO messages(uuid,session_id,text,ts,role) VALUES(?,?,?,?,'user')",
                         (uuid, session, text, ts))
        meta_set(self.con, "prompt:" + session, json.dumps({"ts": ts}))

    def rec(self, session=None, *flags):
        env = {} if session is None else {"CLAUDE_CODE_SESSION_ID": session}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(rec_cli, "cfg", return_value=self.c):
            return run_cli(rec_cli.main, "rec", "결정", "--title", "합성 결정", "--content", "합성 본문",
                           "--evidence", "합성 근거", "--axis", "전역", "--decider", "오너", "--quote",
                           self.quote, "--no-wake", *flags)

    def test_rec_uses_only_the_invoking_session_by_default(self):
        self.message("here", "current", self.quote)
        self.message("elsewhere", "other", self.quote)
        rc, out, err = self.rec("current")
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("(기록, 상태 유효)", out)
        row = self.con.execute("SELECT session_id,src_uuid FROM candidates").fetchone()
        self.assertEqual(tuple(row), ("current", "here"))

    def test_rec_rejects_quotes_from_another_session_even_in_the_same_jsonl(self):
        self.message("here", "current", "다른 내용")
        self.message("elsewhere", "other", self.quote)
        write_tr(self.tmp, "current.jsonl", [line("foreign", "user", self.quote, sid="other")])
        rc, out, err = self.rec("current")
        self.assertEqual(rc, 0)
        self.assertIn("(기록, 상태 미확정)", out)
        self.assertIn("오너 원문 대조 실패: 인용이 최근 오너 메시지 1개에 없음", err)
        row = self.con.execute("SELECT session_id,src_uuid FROM candidates").fetchone()
        self.assertEqual(tuple(row), ("current", None))

    def test_rec_warns_with_confirm_and_keeps_original_warning(self):
        self.message("elsewhere", "other", self.quote)
        rc, out, err = self.rec()
        self.assertEqual(rc, 0)
        self.assertIn("등록: DEC-1 ", out)
        self.assertIn("(기록, 상태 미확정)", out)
        first, *rest = err.splitlines()
        self.assertEqual(first, "주의: 유효로 넣지 못함(미확정) — 오너 원문 대조 실패: --session 또는 --message-uuid 가 필요")
        self.assertIn('brain-rec confirm DEC-1 --quote "오너 원문 인용" --message-uuid <답 UUID>', "\n".join(rest))
        with mock.patch.object(rec_cli, "cfg", return_value=self.c):
            self.assertEqual(run_cli(rec_cli.main, "confirm", "DEC-1", "--quote", self.quote,
                                     "--message-uuid", "elsewhere")[0], 0)
        self.assertEqual(self.con.execute("SELECT display_id,status FROM records").fetchall()[0][:], ("DEC-1", "유효"))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 1)
        rc, help_text, err = run_cli(rec_cli.main, "rec", "--help")
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("CLAUDE_CODE_SESSION_ID", help_text)
        self.assertIn("brain-rec confirm", help_text)

    def test_explicit_session_or_uuid_overrides_caller(self):
        self.message("selected", "another", self.quote)
        for flags in (("--session", "another"), ("--message-uuid", "selected")):
            with self.subTest(flags=flags):
                rc, out, err = self.rec("current", *flags)
                self.assertEqual((rc, err), (0, ""))
                self.assertIn("상태 유효)", out)

    def test_non_owner_rec_keeps_sessionless_request_key(self):
        self.message("here", "current", self.quote)
        rc, first, err = self.rec(None, "--decider", "허브")
        self.assertEqual((rc, err), (0, ""))
        rc, second, err = self.rec("current", "--decider", "허브")
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(second, first.replace("(기록,", "(중복 요청,"))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 1)

    def test_rec_rolls_back_and_closes_connection_on_error(self):
        con = rec_cli.connect(self.c["db"])
        self.addCleanup(con.close)
        with mock.patch.object(rec_cli, "connect", return_value=con), \
                mock.patch("brain.record.rows.write_local_row", side_effect=RuntimeError("합성 기록 실패")), \
                self.assertRaisesRegex(RuntimeError, "합성 기록 실패"):
            self.rec("current")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 0)
        with self.assertRaises(sqlite3.ProgrammingError):
            con.execute("SELECT 1")


class ConversationReviewTests(unittest.TestCase):
    def test_missing_delta_searches_intact_base(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as directory:
            root = Path(directory)
            base = root / "base"
            base.mkdir()
            piece = dict(uuid="base", text="synthetic apple", role="user", session_id="s",
                         file="fixture.jsonl", line=1, start=0, end=15, ts="2000-01-01")
            pieces = base / "pieces.jsonl"
            pieces.write_text(json.dumps(piece) + "\n", encoding="utf-8")
            (root / "semantic.json").write_text(json.dumps(
                dict(file="missing.json", checksum="unused", base_dir=str(base))), encoding="utf-8")
            corpus = conv.Corpus(directory)
            results = conv.search("apple", mode="bm25", corpus=corpus, cfg={"embed": {}}, fresh=False)
            self.assertEqual([(r["uuid"], r["via"]) for r in results], [("base", "bm25")])
            self.assertEqual(corpus.meta["semantic_error"], "delta_unavailable")
            pieces.unlink()
            with self.assertRaisesRegex(RuntimeError, "대화 세대를 읽지 못함"):
                conv.Corpus(directory)

    def test_related_failure_keeps_document_stdout_and_exit_code(self):
        hit = dict(path="sample.md", heading="sample", text="evidence", start=1, end=1,
                   via="bm25", score=1.0, dups=0)
        with mock.patch.object(search, "search", return_value=[hit]), \
                mock.patch.object(search, "index_time", return_value="synthetic"), \
                mock.patch.object(related, "annotate", side_effect=RuntimeError("대화 읽기 오류\n합성 원인")):
            for mode in ((), ("--json",)):
                with self.subTest(mode=mode):
                    rc, out, err = run_cli(cli.main, "search", "query", "--no-related", *mode)
                    self.assertEqual((rc, err), (0, ""))
                    related_rc, related_out, warning = run_cli(cli.main, "search", "query", *mode)
                    self.assertEqual((related_rc, related_out), (rc, out))
                    self.assertIn("RuntimeError · 대화 읽기 오류 합성 원인", warning)
                    self.assertEqual(len(warning.splitlines()), 1)
