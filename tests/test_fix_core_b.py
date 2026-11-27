import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from tests import TEST_ROOT
from tests.test_record import mk_cfg
from brain.record import __main__ as cli, db, local, now_iso, rows, send, status


class CoreRowFixes(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        self.c = mk_cfg(temporary.name)
        self.con = db.connect(self.c["db"])
        self.addCleanup(self.con.close)

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "cfg", return_value=self.c), redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def decision(self, title, **props):
        return local.create(self.con, "decision", {"제목": title, "상태": "유효", **props})[0]

    def todo(self, title, **props):
        return local.create(self.con, "todo", {"제목": title, "상태": "기다림", **props})[0]

    def test_self_supersede_cli_preserves_decision(self):
        did = self.decision("현재 규칙")
        before = local.get(self.con, did)
        code, out, _ = self.run_cli("supersede", did, "--by", did, "--reason", "같은 행")
        self.assertEqual(code, 1)
        self.assertIn("자기 자신", out)
        self.assertEqual(local.get(self.con, did), before)

    def test_self_transition_preserves_decision(self):
        did = self.decision("현재 규칙", **{"기록 키": "self"})
        self.con.execute("INSERT INTO candidates(req_key,ts) VALUES(?,?)", ("self", now_iso()))
        before = local.get(self.con, did)
        with db.tx(self.con):
            self.assertIsNone(rows.apply_transition(self.con, "번복", {}, did, before))
        self.assertEqual(local.get(self.con, did), before)

    def test_retract_refuses_a_replacement(self):
        old = self.decision("옛 규칙")
        new = self.decision("새 규칙")
        with db.tx(self.con):
            self.assertTrue(rows.supersede(self.con, old, new, "규칙 변경")[0])
        before = [local.get(self.con, did) for did in (old, new)]
        code, out, _ = self.run_cli("retract", new, "--reason", "원복")
        self.assertEqual(code, 1)
        self.assertIn(old, out)
        self.assertIn("먼저", out)
        self.assertEqual([local.get(self.con, did) for did in (old, new)], before)

    def test_target_matches_standalone_decision_references(self):
        local.create(self.con, "decision", {"제목": "파일 상한 규칙"}, display_id="DEC-12",
                     notion_page_id="12345678-1234-1234-1234-1234abcd1234")
        local.create(self.con, "decision", {"제목": "화면 규칙"}, display_id="DEC-3")
        for reference in ("DEC-12", "D-12", " 12 ", "(DEC-12)", "DEC- 12", "DEC-12를 바꿈", "P-abcd1234", "파일 상한"):
            with self.subTest(reference=reference):
                self.assertEqual(rows.find_target(self.con, reference)["page_id"], "DEC-12")
        for reference in ("ID 12 바꾸기", "BGD 3 화면", "TSKD-3", "BGD-3", "DEC12", "DEC--12", "DEC-12x", "12 바꿈"):
            with self.subTest(reference=reference):
                self.assertIsNone(rows.find_target(self.con, reference))

    def test_waiting_without_ready_rows_only_reads_under_lock(self):
        self.todo("이른 날짜", **{"시작 날짜": "2999-01-01"})
        self.todo("조건 대기", **{"시작 조건": "승인"})
        locker = db.connect(self.c["db"])
        self.addCleanup(locker.close)
        self.con.execute("PRAGMA busy_timeout=0")
        with db.tx(locker):
            lines = rows.waiting_lines(self.con)
        self.assertIn("기다리는 일 1건(조건형)", lines)

    def test_waiting_rechecks_date_after_getting_write_lock(self):
        did = self.todo("날짜 변경", **{"시작 날짜": "2000-01-01", "근거": "요청",
                                      "다음 행동": "확인", "끝남 기준": "확인 완료"})
        other = db.connect(self.c["db"])
        self.addCleanup(other.close)

        def move_date(con):
            local.update(other, did, {"시작 날짜": "2999-01-01"})
            return db.tx(con)

        with mock.patch.object(rows, "tx", side_effect=move_date) as transaction:
            self.assertFalse(any(line.startswith("때가 된 일") for line in rows.waiting_lines(self.con)))
        transaction.assert_called_once()
        self.assertEqual(local.get(self.con, did)["status"], "기다림")

    def test_unscoped_rec_quote_stays_unconfirmed_and_scoped_quote_works(self):
        stamp = now_iso()
        quote = "배포는 매주 금요일에 한다"
        self.con.execute("INSERT INTO messages(uuid,session_id,ts,role,text) VALUES(?,?,?,?,?)",
                         ("msg-other", "other", stamp, "user", quote))
        db.meta_set(self.con, "prompt:other", json.dumps({"ts": stamp}))
        args = ("rec", "결정", "--content", quote, "--evidence", "오너 인용", "--quote", quote,
                "--decider", "오너", "--no-wake")
        code, out, err = self.run_cli(*args, "--title", "출처 세션 미지정", "--status", "유효")
        self.assertEqual(code, 0)
        self.assertIn("상태 미확정", out)
        self.assertIn("--session", err)
        self.assertIn("--message-uuid", err)
        record = local.get(self.con, "DEC-1")
        self.assertEqual(record["status"], "미확정")
        self.assertIn("--session", json.loads(record["props"])["검토 사유"])
        candidate = self.con.execute("SELECT session_id,src_uuid FROM candidates WHERE req_key=?",
                                     (record["record_key"],)).fetchone()
        self.assertFalse(candidate["session_id"])
        self.assertIsNone(candidate["src_uuid"])
        for option, value in (("--session", "other"), ("--message-uuid", "msg-other")):
            with self.subTest(option=option):
                code, out, err = self.run_cli(*args, "--title", option + " 시험", option, value)
                self.assertEqual(code, 0, err)
                self.assertIn("상태 유효", out)

    def test_waiting_todo_accepts_drop_but_refuses_done(self):
        did = self.todo("조건 대기", **{"시작 조건": "승인"})
        code, _, _ = self.run_cli("done", did, "--evidence", "완료")
        self.assertEqual(code, 1)
        code, _, _ = self.run_cli("drop", did, "--reason", "취소")
        self.assertEqual(code, 0)
        record = local.get(self.con, did)
        self.assertEqual(record["status"], "미실행 종결")
        self.assertEqual(json.loads(record["props"])["종결 사유"], "취소")

    def test_update_keeps_key_and_source_columns_in_sync(self):
        did = self.decision("규칙", **{"기록 키": "old", "출처": "정산"})
        local.update(self.con, did, {"기록 키": "new", "출처": "즉시"})
        record = local.get(self.con, did)
        self.assertEqual((record["record_key"], record["source"]), ("new", "즉시"))
        local.update(self.con, did, {"기록 키": None, "출처": None})
        record = local.get(self.con, did)
        self.assertEqual((record["record_key"], record["source"]), (None, None))

    def test_unrelated_update_preserves_imported_duplicate_key(self):
        self.decision("기존 규칙", **{"기록 키": "duplicate"})
        did = self.decision("가져온 규칙")
        record = local.get(self.con, did)
        props = dict(json.loads(record["props"]), **{"기록 키": "duplicate"})
        self.con.execute("UPDATE records SET props=? WHERE page_id=?", (json.dumps(props), did))
        local.update(self.con, did, {"제목": "제목 보완"})
        self.assertIsNone(local.get(self.con, did)["record_key"])

    def test_rec_does_not_read_publish_allowlist(self):
        with mock.patch.object(send, "allow_ids", return_value=set()) as allow:
            code, _, err = self.run_cli("rec", "결정", "--title", "새 규칙", "--content", "본문",
                                        "--evidence", "근거", "--no-wake")
        self.assertEqual(code, 0, err)
        self.assertEqual(allow.call_count, 0)

    def test_plan_rows_does_not_fetch_unused_source_text(self):
        self.con.execute("INSERT INTO candidates(req_key,kind,quote,src_uuid,data,status) VALUES(?,?,?,?,?,?)",
                         ("draft", "결정", "인용", "source", '{"title": "초안"}', "대기"))
        sql = []
        self.con.set_trace_callback(sql.append)
        try:
            self.assertEqual(rows.plan_rows(self.con, self.c, set())["기록"], 1)
        finally:
            self.con.set_trace_callback(None)
        self.assertFalse(any(statement.startswith("SELECT text FROM messages") for statement in sql))

    def test_unused_record_symbols_are_removed(self):
        for module, name in ((cli, "RECALL_TODO"), (rows, "LOCAL_DBS"), (local, "norm_id")):
            with self.subTest(name=name):
                self.assertFalse(hasattr(module, name))

    def test_status_reports_overdue_rows_missing_required_fields(self):
        did = self.todo("옛 기다림", **{"시작 날짜": "2000-01-01"})
        self.todo("미래 기다림", **{"시작 날짜": "2999-01-01"})
        self.todo("거둔 기다림", **{"시작 날짜": "2000-01-01", rows.RETRACT_MARK: True})
        ready = self.todo("시작 가능", **{"시작 날짜": "2000-01-01", "근거": "요청",
                                       "다음 행동": "확인", "끝남 기준": "확인 완료"})
        with mock.patch("brain.maintain.index_refresh_warning", return_value=None):
            lines = status.summary_lines(self.con, self.c)
        self.assertIn("날짜 지났으나 조건 부족 1건", lines)
        self.assertEqual(local.get(self.con, did)["status"], "기다림")
        self.assertEqual(local.get(self.con, ready)["status"], "열림")
        self.assertIn("때가 된 일: %s·시작 가능" % ready, lines)

    def test_connection_uses_one_sub_five_second_timeout(self):
        with mock.patch.object(db.sqlite3, "connect", wraps=sqlite3.connect) as raw_connect:
            con = db.connect(self.c["db"])
        self.addCleanup(con.close)
        timeout = raw_connect.call_args.kwargs["timeout"]
        self.assertGreater(timeout, 0)
        self.assertLess(timeout, 5)
        self.assertEqual(con.execute("PRAGMA busy_timeout").fetchone()[0], timeout * 1000)
