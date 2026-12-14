import io
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from unittest import mock

from tests import TEST_ROOT
from tests.test_record import mk_cfg
from brain.record import __main__ as cli, backup, check, importer, local, notion, policy, rows, send, status
from brain.record.db import connect, meta_set, tx

PAGE = "11111111-1111-1111-1111-111111111111"
URL = "https://app.notion.com/p/" + PAGE.replace("-", "")
EDITED = "2000-01-01T00:00:00.000Z"  # 작업자 쓰기보다 이른 노션 편집 시각


class CoreFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.c = mk_cfg(self.tmp.name)
        self.con = connect(self.c["db"])
        self.addCleanup(self.con.close)

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "cfg", return_value=self.c), redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_import_refuses_existing_rows_before_fetch(self):
        local.create(self.con, "knowledge", {"제목": "로컬 지식"}, body="로컬 본문")
        data = {"decision": ([], True), "todo": ([], True), "knowledge": ([], True)}
        with mock.patch.object(importer, "read_all", return_value=data) as read:
            code, _, err = self.run_cli("import-notion", "--no-bodies")
        self.assertEqual(code, 1)
        self.assertEqual(read.call_count, 0)
        self.assertIn("--overwrite", err)

    def test_import_overwrites_only_after_backup(self):
        local.create(self.con, "decision", {"제목": "로컬 결정"}, body="로컬 본문")
        row = {"url": URL, "표시 ID": "1", "제목": "노션 결정"}
        data = {"decision": ([row], True), "todo": ([], True), "knowledge": ([], True)}
        with mock.patch.object(importer, "read_all", return_value=data):
            with mock.patch.object(backup, "make", side_effect=OSError("disk full")):
                code, _, err = self.run_cli("import-notion", "--overwrite", "--no-bodies")
            self.assertEqual(code, 1)
            self.assertIn("disk full", err)
            self.assertEqual(local.get(self.con, "DEC-1")["body"], "로컬 본문")
            code, out, _ = self.run_cli("import-notion", "--overwrite", "--no-bodies")
        self.assertEqual(code, 0, out)
        self.assertIsNone(local.get(self.con, "DEC-1")["body"])
        root = backup.bdir(self.c)
        snapshots = os.listdir(root)
        self.assertEqual(len(snapshots), 1)
        saved = os.path.join(root, snapshots[0])
        self.assertIn(saved, out)
        snap = backup.load(saved)
        self.assertEqual(snap["dbs"]["decision"][0]["body"], "로컬 본문")
        with closing(sqlite3.connect(os.path.join(saved, "record.db"))) as snapshot_db:
            self.assertEqual(snapshot_db.execute("SELECT body FROM records WHERE page_id='DEC-1'").fetchone()[0],
                             "로컬 본문")

    def test_import_rechecks_rows_at_write(self):
        row = {"url": URL, "표시 ID": "1", "제목": "노션 결정"}
        data = {"decision": ([row], True), "todo": ([], True), "knowledge": ([], True)}

        def read(*args, **kwargs):
            local.create(self.con, "decision", {"제목": "가져오는 중 추가된 결정"}, body="로컬 본문")
            return data

        with mock.patch.object(importer, "read_all", side_effect=read):
            code, _, err = self.run_cli("import-notion", "--no-bodies")
        self.assertEqual(code, 1)
        self.assertIn("--overwrite", err)
        self.assertEqual(local.get(self.con, "DEC-1")["body"], "로컬 본문")

    def policy_source(self, name="POLICY.md"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write("# 원본\n본문\n")
        self.c["policy"].update(enabled=True, path=path)
        return path

    def test_copy_recovers_uncertain_create_by_record_key(self):
        path = self.policy_source("글.md")
        self.c["blog"] = {"enabled": True, "globs": [path]}
        for spec in policy.specs(self.c):
            key = spec["record_key"]
            with self.subTest(key=key), \
                    mock.patch.object(policy, "create_pages", side_effect=[
                        notion.NotionError("시간 초과", "결과 미확인", uncertain=True), [{"id": PAGE}]]) as create, \
                    mock.patch.object(notion, "rows_by_keys", side_effect=[[], [{"기록 키": key, "url": URL}]]) as lookup, \
                    mock.patch.object(notion, "fetch_page", return_value={"edited": EDITED}), \
                    mock.patch.object(policy, "update_content") as content, mock.patch.object(policy, "update_page"):
                ids = send.allow_ids(self.con, self.c)
                with self.assertRaises(notion.NotionError):
                    policy.run(self.con, self.c, ids, [], spec=spec)
                result = policy.run(self.con, self.c, ids, [], spec=spec)
                self.assertEqual(result["page_id"], PAGE)
                self.assertEqual(create.call_count, 1)
                self.assertEqual(lookup.call_count, 2)
                self.assertEqual(lookup.call_args.args[1:3], ("knowledge", [key]))
                content.assert_called_once()
                self.assertEqual(content.call_args.args[1:3], (PAGE, "replace_content"))

    def test_copy_retries_create_only_after_two_complete_misses(self):
        self.policy_source()
        ids = send.allow_ids(self.con, self.c)
        with mock.patch.object(policy, "create_pages", side_effect=[
                    notion.NotionError("시간 초과", "결과 미확인", uncertain=True), [{"id": PAGE}]]) as create, \
                mock.patch.object(notion, "rows_by_keys", side_effect=[
                    notion.NotionError("부분 응답", "미완료"), [], []]) as lookup, \
                mock.patch.object(policy, "update_page"):
            with self.assertRaises(notion.NotionError):
                policy.run(self.con, self.c, ids, [])
            with self.assertRaisesRegex(notion.NotionError, "부분 응답"):
                policy.run(self.con, self.c, ids, [])
            create.assert_called_once()
            result = policy.run(self.con, self.c, ids, [])
        self.assertEqual(result["page_id"], PAGE)
        self.assertEqual((create.call_count, lookup.call_count), (2, 3))

    def test_copy_skips_rejected_hash_until_source_changes(self):
        path = self.policy_source()
        meta_set(self.con, "policy_page_id", PAGE)
        meta_set(self.con, "policy_last_write", cli.now_iso())
        ids = send.allow_ids(self.con, self.c) | {PAGE.replace("-", "")}
        with mock.patch.object(policy, "build", return_value=(False, {}, [], {}, ["검사 거부"])) as build, \
                mock.patch.object(notion, "fetch_page", return_value={"edited": EDITED}) as fetch:
            policy.run_all(self.con, self.c, ids, [])
            policy.run_all(self.con, self.c, ids, [])
            self.assertEqual((build.call_count, fetch.call_count), (1, 1))
            self.assertEqual(self.con.execute("SELECT COUNT(*) FROM changelog").fetchone()[0], 1)
            self.assertEqual(policy.pending(self.con, self.c), [])
            with open(path, "a", encoding="utf-8") as f:
                f.write("바뀐 본문\n")
            policy.run_all(self.con, self.c, ids, [])
        self.assertEqual((build.call_count, fetch.call_count), (2, 2))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM changelog").fetchone()[0], 2)

    def test_copy_waiting_review_polls_once_per_interval(self):
        self.policy_source()
        meta_set(self.con, "policy_page_id", PAGE)
        ids = send.allow_ids(self.con, self.c) | {PAGE.replace("-", "")}
        meta_set(self.con, "policy_review_sent", cli.now_iso())
        with mock.patch.object(notion, "fetch_page", return_value={"edited": EDITED, "props": {"검토": "확인 필요"}}) as fetch:
            policy.run_all(self.con, self.c, ids, [])
            self.assertEqual(fetch.call_count, 0)
            meta_set(self.con, "policy_review_sent", "2000-01-01T00:00:00.000Z")
            policy.run_all(self.con, self.c, ids, [])
            policy.run_all(self.con, self.c, ids, [])
        self.assertEqual(fetch.call_count, 1)

    def test_word_rule_preserves_record_key_and_summarizes_text(self):
        key = "blog:codex-리뷰"
        props = {"제목": "검토 글", "근거": "로컬 원문", "기록 키": key}
        ok, stored, _, flags, miss = check.check_payload("knowledge", props, "본문", "원본")
        self.assertTrue(ok, miss)
        self.assertEqual(stored["기록 키"], key)
        self.assertFalse(flags["word"])
        self.assertNotIn("원문 생략", stored)
        ok, stored, body, flags, miss = check.check_payload("knowledge", props, "코덱스 검토", "원본")
        self.assertTrue(ok, miss)
        self.assertEqual(stored["기록 키"], key)
        self.assertTrue(flags["word"])
        self.assertIn("(요약)", body)
        self.assertNotIn("코덱스", body)

    def test_status_keeps_summary_and_skips_transition_under_lock(self):
        did, _ = local.create(self.con, "todo", {"제목": "기다린 일", "상태": "기다림", "근거": "기록",
                                               "다음 행동": "확인", "끝남 기준": "확인함", "시작 날짜": "2000-01-01"})
        locker = connect(self.c["db"])
        self.addCleanup(locker.close)
        with tx(locker):
            code, out, _ = self.run_cli("status")
            self.assertEqual(code, 0)
            self.assertIn("작업자:", out)
            self.assertIn("기다림 날짜 전환", out)
            self.assertEqual(local.get(self.con, did)["status"], "기다림")
        self.assertTrue(any("때가 된 일" in line for line in status.summary_lines(self.con, self.c)))
        self.assertEqual(local.get(self.con, did)["status"], "열림")

    def test_recall_prints_before_lookup_write_under_lock(self):
        did, _ = local.create(self.con, "decision", {"제목": "찾을 결정", "축": "ACME", "상태": "유효"})
        locker = connect(self.c["db"])
        self.addCleanup(locker.close)
        def observe(con):
            self.assertIn(did, sys.stdout.getvalue())
            return tx(con)

        with tx(locker), mock.patch.object(cli, "tx", side_effect=observe) as attempted:
            code, out, _ = self.run_cli("recall", "ACME")
        self.assertEqual(code, 0)
        self.assertIn(did, out)
        attempted.assert_called_once()
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM lookups").fetchone()[0], 0)

    def test_status_propagates_other_operational_errors(self):
        with mock.patch.object(rows, "waiting_lines", side_effect=sqlite3.OperationalError("no such table")):
            with self.assertRaisesRegex(sqlite3.OperationalError, "no such table"):
                status.summary_lines(self.con, self.c)

    def test_recall_kind_knowledge_without_note(self):
        local.create(self.con, "decision", {"제목": "배포 결정", "축": "ACME", "상태": "유효"})
        did, _ = local.create(self.con, "knowledge", {"제목": "배포 지식", "축": "ACME", "검증": "검증됨"})
        code, out, _ = self.run_cli("recall", "ACME", "배포", "--kind", "지식")
        self.assertEqual(code, 0)
        self.assertIn(did, out)
        self.assertNotIn("## 결정", out)
        self.assertNotIn("## 할 일", out)

    def test_recall_rejects_unknown_kind(self):
        with mock.patch.object(cli, "connect", wraps=cli.connect) as opened:
            code, out, err = self.run_cli("recall", "ACME", "--kind", "오타")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("오타", err)
        opened.assert_not_called()
