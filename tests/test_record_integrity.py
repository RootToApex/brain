"""기록 원본을 잘못 바꾸거나 잘못 확정하는 입력. 임시 DB·임시 설정만 쓴다."""
import hashlib
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import brain
from brain import record
from brain.record import __main__ as cli, backup, extract, github, history, importer, local, notion, rows, search_text
from brain.record.db import tx
from tests.test_record import Base, line, mkdec, write_tr


class CliBase(Base):
    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "cfg", return_value=self.c), redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()


class BrokenConfig(Base):
    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(brain, "ROOT", self.tmp), mock.patch.dict(os.environ, {"BRAIN_REC_CONFIG": ""})):
            patch.start()
            self.addCleanup(patch.stop)
        self.path = Path(self.tmp, "config.json")

    def test_missing_config_uses_defaults(self):
        self.assertEqual(record.cfg()["budget"], record.DEFAULTS["budget"])
        with mock.patch.dict(os.environ, {"BRAIN_REC_CONFIG": os.path.join(self.tmp, "없음.json")}):
            self.assertEqual(record.cfg()["budget"], record.DEFAULTS["budget"])

    def test_unreadable_config_is_an_error(self):
        for data in (b'{"record": {"policy": {"enabled": false}', b"\xff\xfe", b"[]", b'{"record": []}'):
            with self.subTest(data=data):
                self.path.write_bytes(data)
                with self.assertRaises(brain.ConfigError) as caught:
                    record.cfg()
                self.assertIn("config.json", str(caught.exception))
        self.path.unlink()
        self.path.mkdir()
        with self.assertRaises(brain.ConfigError):
            record.cfg()

    def test_broken_override_is_an_error(self):
        override = Path(self.tmp, "override.json")
        override.write_text("{", encoding="utf-8")
        with mock.patch.dict(os.environ, {"BRAIN_REC_CONFIG": str(override)}), \
                self.assertRaises(brain.ConfigError) as caught:
            record.cfg()
        self.assertIn(str(override), str(caught.exception))

    def test_commands_stop_before_db_and_worker(self):
        self.path.write_text("{", encoding="utf-8")
        for args in (["status"], ["worker"], ["done", "TSK-1", "--evidence", "확인"]):
            err = io.StringIO()
            with self.subTest(args=args), redirect_stderr(err), \
                    mock.patch.object(cli, "connect", side_effect=AssertionError("DB 열기")), \
                    mock.patch("brain.record.worker.run", side_effect=AssertionError("작업자 실행")):
                self.assertEqual(cli.main(args), 1)
            self.assertIn("설정 오류", err.getvalue())
            self.assertIn(str(self.path), err.getvalue())

    def test_hook_stays_silent_and_leaves_marker(self):
        source = Path(__file__).resolve().parents[1] / "brain"
        shutil.copytree(source, Path(self.tmp, "brain"), ignore=shutil.ignore_patterns("__pycache__"))
        self.path.write_text("{", encoding="utf-8")
        home = Path(self.tmp, "home")
        home.mkdir()
        marker = Path(self.tmp, "hook-fail.txt")
        env = dict(os.environ, HOME=str(home), BRAIN_HOOK_FAIL_FILE=str(marker), PYTHONDONTWRITEBYTECODE="1")
        for event in ("session-start", "prompt"):
            proc = subprocess.run([sys.executable, "-m", "brain.record.hooks", event], input='{"prompt": "배포"}',
                                  capture_output=True, text=True, env=env, cwd=self.tmp, timeout=20)
            self.assertEqual((proc.returncode, proc.stdout, proc.stderr), (0, "", ""))
        lines = marker.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("설정", lines[0])
        self.assertIn("config.json", lines[0])
        self.assertEqual(list(home.iterdir()), [])


class SourceTimes(CliBase):
    def test_fraction_and_offset_are_kept(self):
        base = record.parse_ts("2026-10-12T01:00:00Z")
        for text, seconds in (("2026-10-12T01:00:00", 0), ("2026-10-12T01:00:00.100Z", 0.1),
                              ("2026-10-12T01:00:00.123456789Z", 0.123456), ("2026-10-12T10:00:00.5+09:00", 0.5),
                              ("2026-10-12T10:00:00+0900", 0), ("2026-10-11T20:30:00-04:30", 0)):
            with self.subTest(text=text):
                self.assertAlmostEqual((record.parse_ts(text) - base).total_seconds(), seconds, places=6)
        for text in ("", None, "2026-10-12", "2026-10-12 01:00:00", "2026-13-12T01:00:00Z", "2026-10-12T01:00:00 어제"):
            with self.subTest(text=text):
                self.assertIsNone(record.parse_ts(text))

    def test_later_decision_in_same_second_is_not_replaced(self):
        for did, ts in (("DEC-1", "2026-10-12T01:00:00.900Z"), ("DEC-2", "2026-10-12T01:00:00.100Z")):
            mkdec(self.con, did, {"제목": did, "상태": "유효", "기록 키": did})
            self.con.execute("INSERT INTO candidates(req_key,ts) VALUES(?,?)", (did, ts))
        self.assertEqual(rows.time_order(self.con, "DEC-1", "DEC-2"), "역전")
        self.assertEqual(rows.time_order(self.con, "DEC-2", "DEC-1"), "앞")
        self.assertEqual(self.cli("supersede", "DEC-1", "--by", "DEC-2", "--reason", "새 규칙")[0], 1)
        self.assertEqual(local.get(self.con, "DEC-1")["status"], "유효")


def page(n):
    return "%08d-1111-1111-1111-111111111111" % n


def notion_row(n, did, **props):
    return dict({"url": "https://app.notion.com/p/" + page(n).replace("-", ""), "표시 ID": did, "제목": "노션 %d" % n}, **props)


class ImportKeepsOriginal(CliBase):
    def run_import(self, rows_, *args, complete=True, fetched=None):
        data = {"decision": (rows_, complete), "todo": ([], True), "knowledge": ([], True)}
        with mock.patch.object(importer, "read_all", return_value=data), \
                mock.patch.object(importer, "fetch_many", side_effect=fetched or AssertionError("본문 조회")), \
                mock.patch.object(brain, "DATA", self.tmp):
            return self.cli("import-notion", *args)

    def snapshot(self):
        return [tuple(r) for r in self.con.execute("SELECT * FROM records ORDER BY page_id")]

    def refused(self, *args, expect, **kwargs):
        before = self.snapshot()
        code, _, err = self.run_import(*args, **kwargs)
        self.assertEqual(code, 1)
        self.assertIn(expect, err)
        self.assertEqual(self.snapshot(), before)

    def test_partial_read_changes_nothing_and_can_be_retried(self):
        self.refused([notion_row(1, "1")], complete=False, expect="끝까지")
        ok = lambda c, ids, cost: {pid: ("<content>\n본문\n</content>", "t") for pid in ids}
        self.assertEqual(self.run_import([notion_row(1, "1")], fetched=ok)[0], 0)
        self.assertEqual(local.get(self.con, "DEC-1")["body"], "본문")
        self.refused([notion_row(1, "1", 내용="바뀜")], "--overwrite", complete=False, expect="끝까지")

    def test_pages_sharing_a_display_id_are_refused(self):
        self.refused([notion_row(1, "1"), notion_row(2, "DEC-1")], expect="DEC-1")

    def test_missing_body_is_refused_but_requested_omission_is_not(self):
        local.create(self.con, "decision", {"제목": "로컬"}, body="로컬 본문")
        pages = [notion_row(1, "1"), notion_row(2, "2")]
        for failed in (notion.NotionError("시간 초과", "응답 없음"), ("", None)):
            with self.subTest(failed=failed):
                fetched = lambda c, ids, cost: {page(1): failed, page(2): ("<content>\n둘\n</content>", "t")}
                self.refused(pages, "--overwrite", fetched=fetched, expect=page(1))
        self.assertEqual(self.run_import(pages, "--overwrite", "--no-bodies")[0], 0)
        self.assertIsNone(local.get(self.con, "DEC-1")["body"])

    def test_verification_failure_rolls_back(self):
        local.create(self.con, "decision", {"제목": "로컬"}, body="로컬 본문", display_id="DEC-1")
        real = importer.verify
        with mock.patch.object(importer, "verify", side_effect=lambda *a: dict(real(*a), ok=False, props_diff=["DEC-1"])):
            self.refused([notion_row(1, "1")], "--overwrite", "--no-bodies", expect="속성 차이 ['DEC-1']")

    def test_local_only_rows_are_refused_before_bodies_and_backup(self):
        local.create(self.con, "decision", {"제목": "로컬에만 있는 결정"}, display_id="DEC-9")
        self.refused([notion_row(1, "1")], "--overwrite", expect="DEC-9")  # 본문을 부르면 시험이 실패한다
        self.assertFalse(os.path.exists(backup.bdir(self.c)))

    def test_local_row_added_while_fetching_is_refused_before_backup(self):
        local.create(self.con, "decision", {"제목": "로컬"}, body="로컬 본문", display_id="DEC-1")

        def fetched(c, ids, cost):
            local.create(self.con, "decision", {"제목": "그사이 추가"}, display_id="DEC-9")
            return {pid: ("<content>\n본문\n</content>", "t") for pid in ids}
        code, _, err = self.run_import([notion_row(1, "1")], "--overwrite", fetched=fetched)
        self.assertEqual(code, 1)
        self.assertIn("DEC-9", err)
        self.assertEqual(local.get(self.con, "DEC-1")["body"], "로컬 본문")
        self.assertFalse(os.path.exists(backup.bdir(self.c)))


class OwnerQuoteSession(CliBase):
    QUOTE = "배포는 금요일에 한다"

    def setUp(self):
        super().setUp()
        for name in ("A.jsonl", "B.jsonl"):  # A 의 파일에 B 의 메시지가 섞여 있어도 B 의 말이다
            write_tr(self.tmp, name, [line("b1", "user", self.QUOTE, sid="B")])

    def rec(self, session):
        code, _, err = self.cli("rec", "결정", "--title", "배포 요일", "--content", "금요일", "--evidence", "오너 말", "--quote",
                                self.QUOTE, "--decider", "오너", "--session", session, "--message-uuid", "b1", "--no-wake")
        self.assertEqual(code, 0, err)
        return local.get(self.con, "DEC-1")

    def test_message_of_another_session_does_not_confirm(self):
        for collected in (False, True):
            with self.subTest(collected=collected):
                if collected:
                    self.collect_all()
                self.con.execute("DELETE FROM records")
                self.con.execute("DELETE FROM candidates")
                row = self.rec("A")
                self.assertEqual(row["status"], "미확정")
                self.assertIn("세션 A", json.loads(row["props"])["검토 사유"])

    def test_resumed_session_copy_of_the_message_confirms(self):
        self.collect_all()  # 같은 UUID 는 먼저 본 세션 B 로만 저장된다
        write_tr(self.tmp, "C.jsonl", [line("b1", "user", self.QUOTE, sid="C")])
        self.assertEqual(self.rec("C")["status"], "유효")


class ExplicitTarget(CliBase):
    def setUp(self):
        super().setUp()
        mkdec(self.con, "DEC-1", {"제목": "DEC-900 관련 조사", "상태": "유효", "축": "ACME", "date:날짜:start": "2026-10-01",
                                  "기록 키": "k1"})
        self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,data,status) VALUES('k1','결정','m1','{}','행됨')")

    def test_missing_id_does_not_fall_back_to_title(self):
        write_tr(self.tmp, "S1.jsonl", [line("u1", "user", "새 방식으로 간다")])
        code, _, _ = self.cli("rec", "결정", "--title", "새 방식", "--content", "새 방식", "--evidence", "오너 말", "--axis", "ACME",
                              "--quote", "새 방식으로 간다", "--decider", "오너", "--session", "S1", "--supersedes", "DEC-900", "--no-wake")
        self.assertEqual(code, 0)
        old, new = local.get(self.con, "DEC-1"), local.get(self.con, "DEC-2")
        self.assertEqual((old["status"], new["status"]), ("유효", "미확정"))
        self.assertIn("DEC-900", json.loads(new["props"])["검토 사유"])
        self.assertNotIn("대체한 결정", json.loads(new["props"]))

    def test_missing_id_is_not_replaced_by_message_reference(self):
        for related, expected in (("DEC-900 (m1)", None), ("P-abcd1234", None), ("900", None), ("m1", "DEC-1"), ("관련 조사", "DEC-1")):
            with self.subTest(related=related):
                props = {}
                target = rows.resolve_target(self.con, "번복", {"related": related, "_related_uuid": "m1"}, props)
                self.assertEqual(target and target["page_id"], expected)
                if not expected:
                    self.assertIn(related, props["검토 사유"])


class TodoDoneSignal(CliBase):
    def signal(self, role, quote, data=None, speaker="오너"):
        for table in ("records", "candidates", "messages"):
            self.con.execute("DELETE FROM " + table)
        local.create(self.con, "todo", {"제목": "배포", "상태": "열림", "근거": "x"}, display_id="TSK-5")
        self.con.execute("INSERT INTO messages(uuid,session_id,ts,role,text) VALUES('m1','S1','2026-10-12T01:00:00Z',?,'배포 끝났어')", (role,))
        self.con.execute("""INSERT INTO candidates(req_key,kind,quote,src_uuid,speaker,certainty,data,paths,session_id,ts,status)
          VALUES('k','할 일 끝남',?,'m1',?,'승인',?,'["정산"]','S1','2026-10-12T01:00:00Z','대기')""",
                         (quote, speaker, json.dumps(dict({"related": "TSK-5", "content": "배포함"}, **(data or {})))))
        rows.plan_rows(self.con, self.c, set())
        return local.get(self.con, "TSK-5")

    def test_only_a_matching_owner_message_closes_the_todo(self):
        self.assertEqual(self.signal("user", "배포 끝났어")["status"], "끝남")
        for label, args in (("도우미 보고", ("assistant", "배포 끝났어")), ("다른 말", ("user", "배포 다 했어")),
                            ("불일치 표시", ("user", "배포 끝났어", {"_quote_mismatch": True})),
                            ("허브 발화", ("user", "배포 끝났어", None, "허브"))):
            with self.subTest(label=label):
                row = self.signal(*args)
                self.assertEqual((row["status"], row["review"], row["review_owner"]), ("열림", "확인 필요", "허브"))
                self.assertEqual(self.con.execute("SELECT status,note FROM candidates").fetchone()[:], ("끝남 검토", "TSK-5"))


class RecRequestKey(CliBase):
    def rec(self, title, content, *extra):
        code, out, err = self.cli("rec", "결정", "--title", title, "--content", content, "--evidence", "시험", "--axis", "ACME",
                                  "--session", "S1", "--no-wake", *extra)
        self.assertEqual(code, 0, err)
        return out

    def titles(self):
        return sorted(r["title"] for r in local.rows(self.con, "decision"))

    def old_key(self, title, content):
        """콜론으로 이어 붙이던 예전 키로 저장된 상태."""
        raw = "rec:결정:ACME:S1::0-0:%s:%s" % (title, content)
        key = hashlib.sha1(raw.encode()).hexdigest()[:20]
        self.con.execute("UPDATE candidates SET req_key=?", (key,))
        row = local.rows(self.con, "decision")[0]
        local.update(self.con, row["page_id"], {"기록 키": key})
        return key

    def test_colon_in_title_or_content_keeps_records_apart(self):
        self.rec("배포:점검", "승인")
        self.rec("배포", "점검:승인")
        self.assertEqual(self.titles(), ["배포", "배포:점검"])
        self.assertIn("중복 요청", self.rec("배포", "점검:승인"))
        self.assertEqual(len(self.titles()), 2)

    def test_replacement_target_is_part_of_the_key(self):
        for did in ("DEC-1", "DEC-2"):
            mkdec(self.con, did, {"제목": did, "상태": "유효"})
        for did in ("DEC-1", "DEC-2", "DEC-2"):
            self.rec("새 방식", "내용", "--supersedes", did)
        self.assertEqual(self.titles().count("새 방식"), 2)

    def test_record_saved_under_old_key_is_still_a_duplicate(self):
        self.rec("배포:점검", "승인")
        key = self.old_key("배포:점검", "승인")
        self.assertIn("중복 요청", self.rec("배포:점검", "승인"))
        self.con.execute("DELETE FROM candidates")  # 행만 복원한 백업
        self.assertIn(key, self.rec("배포:점검", "승인"))
        self.rec("배포", "점검:승인")
        self.assertEqual(self.titles(), ["배포", "배포:점검"])


class RetractRestores(CliBase):
    """구간 1 = 옛 결정·할 일을 바꾸는 결정 B(오너 b)와 끝남 신호(오너 d), 구간 2 = 그 뒤의 결정 C(오너 e)."""

    def setUp(self):
        super().setUp()
        self.keys = itertools.count()
        self.reset()
        for seg, uuid, text in ((1, "b", "새 규칙으로 바꾼다"), (1, "d", "배포 끝났어"), (2, "e", "다시 바꾼다")):
            self.con.execute("INSERT OR IGNORE INTO segments(id,session_id,units,status) VALUES(?,'S1','[]','성공')", (seg,))
            self.con.execute("INSERT INTO messages(uuid,session_id,ts,role,text,seg_id) VALUES(?,'S1','2026-10-12T01:00:00Z','user',?,?)",
                             (uuid, text, seg))

    def reset(self):
        for table in ("records", "candidates", "changelog"):
            self.con.execute("DELETE FROM " + table)
        mkdec(self.con, "DEC-1", {"제목": "옛 규칙", "상태": "유효", "축": "ACME", "date:날짜:start": "2026-10-01"})
        local.create(self.con, "todo", {"제목": "배포", "상태": "진행", "근거": "x"}, display_id="TSK-5")

    def cand(self, seg, uuid, kind, related, speaker="오너", **data):
        quote = self.con.execute("SELECT text FROM messages WHERE uuid=?", (uuid,)).fetchone()[0]
        self.con.execute("""INSERT INTO candidates(seg_id,req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,axis,
          data,paths,session_id,ts,status) VALUES(?,?,?,?,?,0,?,?,'오너','승인','ACME',?,'["정산"]','S1','2026-10-12T01:00:00Z','대기')""",
                         (seg, "k%d" % next(self.keys), kind, quote, uuid, len(quote), speaker,
                          json.dumps(dict({"title": quote, "content": quote, "related": related}, **data))))
        rows.plan_rows(self.con, self.c, set())

    def props(self, did):
        return local.props(local.get(self.con, did))

    def retract(self, *segs):
        return extract.retract_segments(self.con, list(segs), "계약 개정")

    def test_replaced_decision_and_closed_todo_come_back(self):
        before = self.props("DEC-1"), self.props("TSK-5")
        for kind, data in (("번복", {}), ("철회", {}), ("번복", {"partial": True, "remaining_scope": "일부"})):
            with self.subTest(kind=kind, data=data):
                self.con.execute("DELETE FROM candidates")
                self.cand(1, "b", kind, "DEC-1", **data)
                self.cand(1, "d", "할 일 끝남", "TSK-5")
                self.assertNotEqual(self.props("DEC-1")["상태"], "유효")
                self.assertEqual(self.props("TSK-5")["상태"], "끝남")
                new = self.props("DEC-1")["대체된 결정"][-1]
                st = self.retract(1)
                self.assertEqual((self.props("DEC-1"), self.props("TSK-5")), before)
                self.assertEqual((st["되돌림"], st["확인 필요"]), (2, 0))
                self.assertEqual(self.props(new)["상태"], "철회됨")
                self.assertTrue(history.is_current(self.con, local.get(self.con, "DEC-1")))
                self.assertNotIn(("DEC-1", new), history.relations(self.con)[1])

    def test_automatic_edit_in_between_does_not_block(self):
        self.cand(1, "b", "번복", "DEC-1")
        with tx(self.con):
            rows.link_dup(self.con, "DEC-1", "DEC-2")
        self.retract(1)
        self.assertEqual((self.props("DEC-1")["상태"], self.props("DEC-1")["중복 의심 행"]), ("유효", ["DEC-2"]))

    def test_hand_edited_rows_are_left_for_review(self):
        self.cand(1, "b", "번복", "DEC-1")
        self.cand(1, "d", "할 일 끝남", "TSK-5")
        self.assertEqual(self.cli("set-axis", "DEC-1", "backend")[0], 0)
        local.update(self.con, "TSK-5", {"끝남 근거": "직접 확인"})
        before = self.props("DEC-1")["상태"], self.props("TSK-5")["상태"]
        st = self.retract(1)
        self.assertEqual((self.props("DEC-1")["상태"], self.props("TSK-5")["상태"]), before)
        self.assertEqual((st["되돌림"], st["확인 필요"]), (0, 2))
        for did in ("DEC-1", "TSK-5"):
            row = local.get(self.con, did)
            self.assertEqual((row["review"], row["review_owner"]), ("확인 필요", "허브"))
            self.assertIn("되돌리지 않음", self.props(did)["검토 사유"])
        self.assertEqual(self.props("DEC-2")["대체한 결정"], ["DEC-1"])

    def test_manual_supersede_is_left_for_review(self):
        self.cand(1, "b", "결정", "")
        self.assertEqual(self.cli("supersede", "DEC-1", "--by", "DEC-2", "--reason", "손으로")[0], 0)
        self.assertEqual(self.retract(1)["확인 필요"], 1)
        self.assertEqual(self.props("DEC-1")["상태"], "대체됨")

    def unconfirmed(self):
        """정산이 미확정으로 둔 번복(발화를 허브로 봄) → DEC-2."""
        self.cand(1, "b", "번복", "DEC-1", speaker="허브")
        self.assertEqual((self.props("DEC-1")["상태"], self.props("DEC-2")["상태"]), ("유효", "미확정"))

    def assert_held(self, did, status, why):
        self.assertEqual(self.retract(1)["확인 필요"], 1)
        self.assertEqual(self.props(did)["상태"], status)
        self.assertEqual(local.get(self.con, did)["review_owner"], "허브")
        self.assertIn(why, self.props(did)["검토 사유"])

    def test_confirmed_by_hand_is_left_for_review(self):
        evidence = "세션 S1 · 메시지 b · 2026-10-12 · “새 규칙으로 바꾼다”"  # 정산이 쓰는 근거와 글자까지 같아도 손으로 한 확정이다
        for args in (["--quote", "새 규칙으로 바꾼다"], ["--quote", "새 규칙으로 바꾼다", "--evidence", evidence],
                     ["--decider", "허브", "--evidence", "허브 확인"]):
            with self.subTest(args=args):
                self.reset()
                self.unconfirmed()
                self.assertEqual(self.cli("confirm", "DEC-2", *args)[0], 0)
                self.assert_held("DEC-1", "대체됨", "자동 정산이 한 전이가 아님")

    def test_confirmed_after_automatic_attempt_failed_is_left_for_review(self):
        with mock.patch.object(rows, "verify_owner_quote", return_value={"ok": False, "why": "원문 없음"}):
            self.cand(1, "b", "번복", "DEC-1")
        self.assertEqual(self.cli("confirm", "DEC-2", "--quote", "새 규칙으로 바꾼다")[0], 0)
        self.assert_held("DEC-1", "대체됨", "자동 정산이 한 전이가 아님")

    def test_transition_logged_by_older_version_comes_back(self):
        self.cand(1, "b", "번복", "DEC-1")
        self.con.execute("UPDATE changelog SET kind='로컬 행 대체됨(정산)' WHERE kind='로컬 행 대체됨(확정)'")
        self.con.execute("DELETE FROM changelog WHERE kind LIKE '로컬 행 유효(%'")
        self.retract(1)
        self.assertEqual(self.props("DEC-1")["상태"], "유효")

    def test_todo_finished_by_hand_is_left_for_review(self):
        self.cand(1, "d", "할 일 끝남", "TSK-5")
        evidence = self.props("TSK-5")["끝남 근거"]
        local.update(self.con, "TSK-5", {"상태": "열림"}, "갱신(gh:재열림)")
        self.assertEqual(self.cli("done", "TSK-5", "--evidence", evidence)[0], 0)
        self.assert_held("TSK-5", "끝남", "자동 정산이 한 전이가 아님")

    def test_review_names_the_actual_reason(self):
        self.cand(1, "b", "번복", "DEC-1")
        self.con.execute("DELETE FROM changelog WHERE page_id='DEC-1'")
        self.assert_held("DEC-1", "대체됨", "변경 이력에 그 전이가 없음")
        self.reset()
        self.cand(1, "b", "번복", "DEC-1")
        self.cand(2, "e", "번복", "DEC-2")
        self.assert_held("DEC-1", "대체됨", "DEC-3 이(가) 다시 대체함")
        self.reset()
        self.cand(1, "b", "번복", "DEC-1")
        self.assertEqual(self.cli("set-axis", "DEC-1", "backend")[0], 0)
        self.assert_held("DEC-1", "대체됨", "그 뒤 고친 행")

    def test_search_sentence_is_current_again(self):
        row = local.get(self.con, "DEC-1")
        local.update(self.con, "DEC-1", search_text.properties(dict(row, props=local.props(row)), "옛 규칙 문장"), "검색 문장 채움")
        before = self.props("DEC-1")
        self.cand(1, "b", "번복", "DEC-1")
        self.assertEqual(self.props("DEC-1")["검색 문장 상태"], "갱신 필요")
        self.retract(1)
        self.assertEqual(self.props("DEC-1"), before)

    def test_outdated_search_sentence_stays_outdated(self):
        row = local.get(self.con, "DEC-1")
        local.update(self.con, "DEC-1", search_text.properties(dict(row, props=local.props(row)), "옛 규칙 문장"), "검색 문장 채움")
        local.update(self.con, "DEC-1", {"내용": "고친 내용"})
        self.cand(1, "b", "번복", "DEC-1")
        self.retract(1)
        self.assertEqual((self.props("DEC-1")["상태"], self.props("DEC-1")["검색 문장 상태"]), ("유효", "갱신 필요"))

    def test_chain(self):
        for segs in ((1,), (1, 2), (2, 1), None):
            with self.subTest(segs=segs):
                self.reset()
                self.cand(1, "b", "번복", "DEC-1")
                self.cand(2, "e", "번복", "DEC-2")
                if segs:
                    self.retract(*segs)
                else:  # 나눠 거둬도 같다
                    self.retract(2)
                    self.assertEqual(self.props("DEC-2")["상태"], "유효")
                    self.retract(1)
                # B 만 거두면 C 가 아직 유효하므로 옛 규칙을 되살리지 않는다
                self.assertEqual(self.props("DEC-1")["상태"], "대체됨" if segs == (1,) else "유효")
                self.assertEqual(local.get(self.con, "DEC-1")["review"], "확인 필요" if segs == (1,) else None)

    def test_two_replacements_of_the_same_row_unwind_across_calls(self):
        self.cand(1, "b", "번복", "DEC-1", partial=True, remaining_scope="일부")
        self.cand(2, "e", "번복", "DEC-1")
        self.assertEqual(self.props("DEC-1")["대체된 결정"], ["DEC-2", "DEC-3"])
        self.retract(2)
        self.assertEqual((self.props("DEC-1")["상태"], self.props("DEC-1")["대체된 결정"]), ("일부 대체", ["DEC-2"]))
        self.retract(1)
        self.assertEqual(self.props("DEC-1")["상태"], "유효")
        self.assertNotIn("대체된 결정", self.props("DEC-1"))


class GithubLookupRace(CliBase):
    def sync(self, edit):
        """조회 응답이 오기 전에 edit 를 한다."""
        local.create(self.con, "todo", {"제목": "배포", "상태": "열림", "근거": "x", "끝남 기준": "PR #7 머지",
                                        "GitHub 이슈·PR": "https://github.com/o/r/pull/7"}, display_id="TSK-5")

        def runner(cmd):
            edit()
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"state": "MERGED", "closed": True, "mergedAt": "t"}), "")
        return github.sync_github(self.con, self.c, runner=runner)

    def test_edit_during_lookup_is_kept_and_rechecked_next_time(self):
        edits = []

        def edit():
            if not edits:
                edits.append(local.update(self.con, "TSK-5", {"끝남 기준": "PR #8 머지"}))
        st = self.sync(edit)
        row = local.get(self.con, "TSK-5")
        self.assertEqual((row["status"], local.props(row)["끝남 기준"]), ("열림", "PR #8 머지"))
        self.assertNotIn("끝남 근거", local.props(row))
        self.assertEqual((st["갱신"], st["바뀐 행 건너뜀"]), (0, 1))
        st = github.sync_github(self.con, self.c, runner=lambda cmd: subprocess.CompletedProcess(
            cmd, 0, json.dumps({"state": "MERGED", "closed": True, "mergedAt": "t"}), ""))
        self.assertEqual(st["갱신"], 1)
        self.assertIn("pull/8", local.props(local.get(self.con, "TSK-5"))["끝남 근거"])

    def test_unchanged_row_is_updated(self):
        self.assertEqual(self.sync(lambda: None)["갱신"], 1)
        self.assertEqual(local.get(self.con, "TSK-5")["status"], "끝남")
