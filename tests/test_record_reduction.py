"""기록 축소: 임시 DB와 가짜 호출기만 사용하는 회귀 시험."""
import tests
import json
import io
import os
import time
from contextlib import ExitStack
from unittest import mock

from tests.test_record import Base, SINCE, fake_extract, line, mkdec, write_tr
from tests.test_record_fix3_x import quiet, rec_ns
from brain import audit, llm, maintain
from brain.record import DEFAULTS, claude, extract, hooks, local, review, rows, status, usage, worker
from brain.record import __main__ as cli
from brain.record.db import meta_get, meta_set


def message(con, uuid, role, text, ts="2026-10-12T01:00:00Z", sid="S1"):
    # 파일 경로 단어 마스킹과 독립적으로 근거 계약을 시험한다.
    con.execute("INSERT INTO messages(uuid,file,line,session_id,ts,role,text) VALUES(?, '/fixture/S.jsonl',1,?,?,?,?)",
                (uuid, sid, ts, role, text))


class TRecEvidence(Base):
    def rec(self, **kw):
        return quiet(cli.cmd_rec, rec_ns(session="S1", message_uuid="u", quote="해", decider="오너", **kw), self.c)

    def test_short_approval_preserves_proposal_and_document_pending(self):
        message(self.con, "p", "assistant", "정책 문서를 폴더에 둘까요?")
        message(self.con, "u", "user", "해", "2026-10-12T01:01:00Z")
        self.assertEqual(self.rec(doc=["docs/정책.md"]), 0)
        cd = dict(self.con.execute("SELECT * FROM candidates").fetchone())
        self.assertEqual((cd["proposal_uuid"], cd["proposal_quote"]), ("p", "정책 문서를 폴더에 둘까요?"))
        self.assertEqual((cd["quote"], cd["src_start"], cd["src_end"]), ("해", 0, 1))
        r = self.con.execute("SELECT * FROM records").fetchone()
        self.assertEqual(r["status"], "유효")
        docs = [{"path": "docs/정책.md", "status": "미반영", "evidence": ""}]
        self.assertEqual(json.loads(cd["data"])["documents"], docs)
        self.assertEqual(json.loads(r["props"])["문서 반영"], docs)
        self.assertIn("정책 문서를 폴더에 둘까요?", r["body"])
        self.assertIn("문서 반영 대기 1건", "\n".join(status.summary_lines(self.con, self.c)))

    def test_explicit_proposal_can_select_earlier_hub_message(self):
        message(self.con, "p", "assistant", "첫 제안")
        message(self.con, "p2", "assistant", "다른 제안", "2026-10-12T01:00:30Z")
        message(self.con, "u", "user", "해", "2026-10-12T01:01:00Z")
        self.assertEqual(self.rec(proposal_uuid="p"), 0)
        self.assertEqual(self.con.execute("SELECT proposal_quote FROM candidates").fetchone()[0], "첫 제안")

    def test_no_proposal_and_multiple_decisions_from_one_message(self):
        message(self.con, "u", "user", "해")
        self.assertEqual(self.rec(title="문서 위치"), 0)
        self.assertEqual(self.rec(title="문서 검토"), 0)
        self.assertEqual(self.rec(title="문서 위치"), 0)  # 같은 요청 재시도
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 2)
        self.assertTrue(all(r[0] is None for r in self.con.execute("SELECT proposal_uuid FROM candidates")))

    def test_exact_quote_span_with_original_whitespace(self):
        text = "앞부분. 문서는\n  폴더에 둔다. 뒷부분"
        message(self.con, "u", "user", text)
        a = rec_ns(session="S1", message_uuid="u", quote="문서는 폴더에 둔다", decider="오너")
        self.assertEqual(quiet(cli.cmd_rec, a, self.c), 0)
        cd = self.con.execute("SELECT quote,src_start,src_end FROM candidates").fetchone()
        self.assertEqual(cd["quote"], "문서는\n  폴더에 둔다")
        self.assertEqual(text[cd["src_start"]:cd["src_end"]], cd["quote"])
        self.assertGreater(cd["src_start"], 0)

    def test_document_applied_is_explicit_with_evidence(self):
        message(self.con, "u", "user", "해")
        self.assertEqual(self.rec(doc=["docs/정책.md"], doc_applied=True, doc_evidence="docs/정책.md:3"), 0)
        doc = json.loads(self.con.execute("SELECT props FROM records").fetchone()[0])["문서 반영"][0]
        self.assertEqual(doc, {"path": "docs/정책.md", "status": "반영", "evidence": "docs/정책.md:3"})

    def test_uncollected_proposal_is_found_in_session_transcript(self):
        tr = write_tr(self.tmp, "S.jsonl", [line("p", "assistant", "원문 제안"),
                                           line("u", "user", "해", ts="2026-10-12T01:01:00Z")])
        meta_set(self.con, "prompt:S1", json.dumps({"transcript": tr}))
        got = rows.rec_proposal(self.con, self.c, "S1", "u")
        self.assertEqual((got["uuid"], got["text"]), ("p", "원문 제안"))

    def test_wrong_session_or_future_proposal_is_rejected(self):
        message(self.con, "p", "assistant", "다른 세션", sid="OTHER")
        message(self.con, "u", "user", "해")
        self.assertEqual(self.rec(proposal_uuid="p"), 1)
        message(self.con, "future", "assistant", "나중 제안", "2026-10-12T01:02:00Z")
        self.assertEqual(self.rec(proposal_uuid="future"), 1)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 0)


class TCaptureWithoutExtraction(Base):
    def test_pending_segment_capture_is_processed(self):
        write_tr(self.tmp, "S.jsonl", [line("p", "assistant", "문서를 고칠까요?"),
                                       line("u", "user", "해")])
        self.collect_all()
        self.con.execute("INSERT INTO captures(path,session_id,ts,answer_uuid,answer_text,status,created_at) "
                         "VALUES('승인 신호','S1','x','u','해','대기','x')")
        self.assertEqual(rows.merge_captures(self.con, self.c), 1)
        self.assertEqual(self.con.execute("SELECT status FROM captures").fetchone()[0], "포착만")
        self.assertEqual(self.con.execute("SELECT status FROM segments").fetchone()[0], "대기")

    def test_no_collected_uuid_stays_pending(self):
        self.con.execute("INSERT INTO captures(path,session_id,answer_uuid,answer_text,status) "
                         "VALUES('승인 신호','S1','missing','해','대기')")
        self.assertEqual(rows.merge_captures(self.con, self.c), 0)
        self.assertEqual(self.con.execute("SELECT status FROM captures").fetchone()[0], "대기")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 0)

    def test_rec_candidates_on_same_answer_are_grouped_once(self):
        message(self.con, "u", "user", "해")
        for title in ("첫 결정", "둘째 결정"):
            self.assertEqual(quiet(cli.cmd_rec, rec_ns(title=title, session="S1", message_uuid="u", quote="해"), self.c), 0)
        self.con.execute("INSERT INTO captures(path,session_id,answer_uuid,answer_text,status) "
                         "VALUES('승인 신호','S1','u','해','대기')")
        self.assertEqual(rows.merge_captures(self.con, self.c), 1)
        self.assertEqual(rows.merge_captures(self.con, self.c), 0)
        self.assertEqual(self.con.execute("SELECT status FROM captures").fetchone()[0], "묶음")
        cds = list(self.con.execute("SELECT paths FROM candidates"))
        self.assertEqual(len(cds), 2)
        self.assertTrue(all("승인 신호" in json.loads(r[0]) for r in cds))

    def test_same_proposal_other_answer_is_not_grouped(self):
        message(self.con, "p", "assistant", "제안")
        message(self.con, "old", "user", "해")
        message(self.con, "u", "user", "해", "2026-10-12T01:01:00Z")
        quiet(cli.cmd_rec, rec_ns(session="S1", message_uuid="old", quote="해", proposal_uuid="p"), self.c)
        self.con.execute("INSERT INTO captures(path,session_id,proposal_uuid,answer_uuid,answer_text,status) "
                         "VALUES('승인 신호','S1','p','u','해','대기')")
        self.assertEqual(rows.merge_captures(self.con, self.c), 1)
        self.assertEqual(self.con.execute("SELECT status FROM captures").fetchone()[0], "포착만")

    def test_rec_todo_on_answer_is_also_grouped(self):
        message(self.con, "u", "user", "해")
        self.assertEqual(quiet(cli.cmd_rec, rec_ns(kind="할일", session="S1", message_uuid="u", quote="해", next="실행", done="완료"), self.c), 0)
        self.con.execute("INSERT INTO captures(path,session_id,answer_uuid,answer_text,status) "
                         "VALUES('승인 신호','S1','u','해','대기')")
        self.assertEqual(rows.merge_captures(self.con, self.c), 1)
        self.assertEqual(self.con.execute("SELECT status FROM captures").fetchone()[0], "묶음")


class TExtractionSetting(Base):
    def setUp(self):
        super().setUp()
        self.c.update(llm_extract=False, since=SINCE, vectors=True)

    def test_default_is_off_in_persistent_and_fallback_config(self):
        self.assertFalse(DEFAULTS["llm_extract"])
        with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")) as f:
            self.assertFalse(json.load(f)["record"]["llm_extract"])

    def test_schedule_rec_and_session_end_wakes_make_no_claude_calls(self):
        p = write_tr(self.tmp, "S.jsonl", [line("retro", "user", "옛 결정 " * 100, ts="2026-06-26T01:00:00Z"),
                                           line("u", "user", "새 결정 " * 100)])
        os.utime(p, (time.time() - 3600,) * 2)
        self.c["retro_run"] = {"enabled": True, "since": "2026-06-25T00:00:00Z"}
        with ExitStack() as stack:
            calls = stack.enter_context(mock.patch.object(claude, "_run", side_effect=AssertionError("Claude 호출")))
            ex = stack.enter_context(mock.patch.object(extract, "run_extract", side_effect=AssertionError("추출 호출")))
            probe = stack.enter_context(mock.patch.object(usage, "probe", side_effect=AssertionError("probe 호출")))
            auth = stack.enter_context(mock.patch.object(claude, "auth_method", side_effect=AssertionError("인증 호출")))
            stack.enter_context(mock.patch("brain.record.cfggit.run", return_value={}))
            stack.enter_context(mock.patch.object(worker, "_night_date", return_value="2026-11-25"))
            gh = stack.enter_context(mock.patch("brain.record.github.sync_github", return_value={"실패": 0}))
            conv = stack.enter_context(mock.patch("brain.conv.build", return_value={"pieces": 2, "messages": 2}))
            vec = stack.enter_context(mock.patch("brain.record.vectors.sync_records", return_value={"pending": 0}))
            stack.enter_context(mock.patch("brain.record.vectors.repair_rows", return_value={"pending": 0}))
            stack.enter_context(mock.patch("brain.record.vectors.projection_enabled", return_value=False))
            r = worker.run(self.c)  # 기본 스케줄
            self.assertEqual(r["new_messages"], 2)
            self.assertIn("backup", r)
            self.assertEqual(r["record_vectors"]["pending"], 0)
            gh.assert_called_once()
            conv.assert_called_once()
            self.assertGreaterEqual(vec.call_count, 2)
            before = [tuple(x) for x in self.con.execute("SELECT id,status,attempts,reason FROM segments")]
            self.assertTrue(before)
            self.assertTrue(all(x[1] == "대기" for x in before))
            # 실제 launchctl/프로세스 생성 대신 가짜 깨우기가 같은 작업자를 실행한다.
            def wake(c):
                return worker.run(c)
            with mock.patch.object(hooks, "wake_worker", side_effect=wake) as waking:
                message(self.con, "rec-u", "user", "해", sid="REC")
                self.assertEqual(quiet(cli.cmd_rec, rec_ns(session="REC", message_uuid="rec-u", quote="해", no_wake=False), self.c), 0)
                with mock.patch.object(hooks, "cfg", return_value=self.c), mock.patch("sys.stdin", io.StringIO("{}")):
                    self.assertEqual(hooks.main(["session-end"]), 0)
                self.assertEqual(waking.call_count, 2)
            after = {x[0]: tuple(x) for x in self.con.execute("SELECT id,status,attempts,reason FROM segments")}
            self.assertEqual([after[x[0]] for x in before], before)
            self.assertTrue(all(x[1] == "대기" for x in after.values()))
            for f in (calls, ex, probe, auth):
                f.assert_not_called()

    def test_disabled_review_and_direct_model_entries_preserve_state(self):
        message(self.con, "u", "user", "문서 정책을 정하자")
        mkdec(self.con, "DEC-90", {"제목": "기존", "축": "미정", "상태": "미확정"})
        meta_set(self.con, review.MISSED_CURSOR, "2026-01-01T00:00:00Z")
        before = [tuple(r) for r in self.con.execute("SELECT * FROM records")]
        with mock.patch.object(review, "run_extract") as call, mock.patch.object(usage, "gate") as gate:
            self.assertIn("skip", review.run(self.con, self.c))
            for fn in (review.judge_notes, review.judge_pending, review.judge_dups, review.judge_axes, review.find_missed):
                self.assertIn("skip", fn(self.con, self.c, []))
            call.assert_not_called()
            gate.assert_not_called()
        self.assertEqual([tuple(r) for r in self.con.execute("SELECT * FROM records")], before)
        self.assertEqual(meta_get(self.con, review.MISSED_CURSOR), "2026-01-01T00:00:00Z")
        with mock.patch.object(claude, "_run") as call:
            with self.assertRaises(claude.ClaudeError):
                review.run_extract("p", {}, "sonnet", 1, c=self.c)
            with self.assertRaises(llm.BudgetBlocked):
                llm.call_claude("p", kind="maintain", c=self.c)
            call.assert_not_called()

    def test_audit_disabled_before_transcript_read_or_runner(self):
        runner = mock.Mock(side_effect=AssertionError("모델 호출"))
        with mock.patch.object(audit, "load_config", return_value={"record": {"llm_extract": False}}), \
                mock.patch.object(audit, "parse_transcript") as parse, mock.patch("sys.stdout"):
            self.assertEqual(audit.run("/unused", runner=runner), 0)
        runner.assert_not_called()
        parse.assert_not_called()

    def test_maintain_disabled_keeps_mechanical_report_without_runner(self):
        runner = mock.Mock(side_effect=AssertionError("모델 호출"))
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(maintain, "load_config", return_value={"record": {"llm_extract": False}, "dupe_jaccard": 0.5}))
            for name in ("ensure_index", "save_state"):
                stack.enter_context(mock.patch.object(maintain, name))
            stack.enter_context(mock.patch.object(maintain, "load_state", return_value={"done": {}}))
            for name in ("load_memory_docs", "active_memory_dirs", "broken_ref_proposals"):
                stack.enter_context(mock.patch.object(maintain, name, return_value=[]))
            stack.enter_context(mock.patch.object(maintain, "handoff_proposals", return_value=([], 0)))
            stack.enter_context(mock.patch.object(maintain, "write_archive_scripts", return_value=0))
            promote = stack.enter_context(mock.patch.object(maintain, "run_promote"))
            merges = stack.enter_context(mock.patch.object(maintain, "run_merges"))
            stack.enter_context(mock.patch("sys.stdout"))
            result, stats, out = maintain.run(runner=runner)
            self.assertTrue(os.path.isfile(os.path.join(out, "report.md")))
            self.assertEqual(stats["calls"], 0)
            promote.assert_not_called()
            merges.assert_not_called()
        runner.assert_not_called()

    def test_disabled_worker_preserves_existing_inventory_and_cursors(self):
        for state in ("대기", "실패", "추출 중", "차단", "성공"):
            self.con.execute("INSERT INTO segments(file,session_id,units,context,status,reason,attempts,updated_at) "
                             "VALUES('/fixture','S','[]','[]',?,'기존 사유',5,'x')", (state,))
        self.con.execute("INSERT INTO candidates(req_key,status,paths) VALUES('old','행됨','[\"rec\"]')")
        self.con.execute("INSERT INTO captures(answer_text,status) VALUES('해','대기')")
        self.con.execute("INSERT INTO queue(req_key,status,attempts) VALUES('old','결과 미확인',3)")
        mkdec(self.con, "DEC-99", {"제목": "보존", "상태": "미확정"})
        meta_set(self.con, review.MISSED_CURSOR, "2026-01-01T00:00:00Z")
        meta_set(self.con, worker.REORDER_KEY + "5", '{"earlier": []}')
        tables = ("segments", "candidates", "captures", "records", "queue")
        before = {t: [tuple(r) for r in self.con.execute("SELECT * FROM " + t)] for t in tables}
        with mock.patch("brain.record.cfggit.run", return_value={}), mock.patch.object(claude, "_run") as call:
            worker.run(self.c, no_sync=True, send=False)
        for t in tables:
            self.assertEqual([tuple(r) for r in self.con.execute("SELECT * FROM " + t)], before[t], t)
        self.assertEqual(meta_get(self.con, review.MISSED_CURSOR), "2026-01-01T00:00:00Z")
        self.assertIsNotNone(meta_get(self.con, worker.REORDER_KEY + "5"))
        call.assert_not_called()

    def test_kickstart_and_detached_wake_keep_persistent_setting(self):
        message(self.con, "u", "user", "새 결정 " * 100)
        from brain.record import collect
        collect.segment(self.con, self.c, settle_sec=0, min_chars=0)
        def run_worker(*args, **kw):
            worker.run(self.c, no_sync=True, send=False)
            return mock.Mock(returncode=0)
        with mock.patch("brain.record.cfggit.run", return_value={}), \
                mock.patch.object(extract, "run_extract") as ex, mock.patch.object(claude, "_run") as call:
            with mock.patch.object(hooks.subprocess, "run", side_effect=run_worker):
                self.assertEqual(hooks.wake_worker(self.c), "kickstart")
            with mock.patch.object(hooks.subprocess, "run", side_effect=OSError("launchctl 없음")), \
                    mock.patch.object(hooks.subprocess, "Popen", side_effect=run_worker) as spawn:
                self.assertEqual(hooks.wake_worker(self.c), "detached")
                self.assertEqual(spawn.call_args.args[0][-1], "worker")
            ex.assert_not_called()
            call.assert_not_called()

    def test_disabled_status_and_missing_review_import_keep_start_context(self):
        message(self.con, "u", "user", "검토 대기")
        text = hooks.start_context(self.con, self.c)
        self.assertIn("전체 추출 꺼짐(설정)", text)
        self.assertIn("아직 못 본 오너 메시지 1개", text)
        self.assertNotIn("주 1회", text)
        self.assertNotIn("주당 최대", text)
        real_import = __import__
        def missing(name, *args, **kw):
            if name == "review":
                raise ImportError("선택 검토 모듈 없음")
            return real_import(name, *args, **kw)
        with mock.patch("builtins.__import__", side_effect=missing):
            self.assertIn("전체 추출 꺼짐(설정)", hooks.start_context(self.con, self.c))

    def test_reenable_full_sonnet_and_budget_gate(self):
        write_tr(self.tmp, "S.jsonl", [line("u", "user", "전체 추출 규칙 " * 100)])
        self.collect_all()
        self.c["vectors"] = False
        with mock.patch.object(extract, "run_extract", side_effect=fake_extract([])) as call, \
                mock.patch.object(usage, "gate", return_value=(True, "허용")) as gate:
            worker.run(self.c, no_sync=True, send=False)
            call.assert_not_called()
            gate.assert_not_called()
            self.c["llm_extract"] = True
            worker.run(self.c, no_sync=True, send=False)
            self.assertGreater(call.call_count, 0)
            self.assertTrue(all(x.args[2] == "sonnet" and x.args[1] is extract.SCHEMA for x in call.call_args_list))
            gate.assert_called()
        write_tr(self.tmp, "S2.jsonl", [line("v", "user", "다른 추출 규칙 " * 100, sid="S2")])
        self.collect_all()
        with mock.patch.object(usage, "gate", return_value=(False, "예산 차단")), mock.patch.object(extract, "run_extract") as call:
            r = worker.run(self.c, no_sync=True, send=False)
            self.assertIn("예산 차단", r["backlog"])
            call.assert_not_called()

    def test_disabled_direct_extract_and_reextract_do_not_mutate_segments(self):
        write_tr(self.tmp, "S.jsonl", [line("u", "user", "구간 본문 " * 100)])
        self.collect_all()
        seg = dict(self.con.execute("SELECT * FROM segments LIMIT 1").fetchone())
        with mock.patch.object(extract, "run_extract") as call, mock.patch.object(usage, "gate") as gate:
            with self.assertRaises(claude.ClaudeError):
                extract.extract_segment(self.con, self.c, seg)
            self.assertEqual(quiet(cli.cmd_reextract, mock.Mock(), self.c), 1)
            call.assert_not_called()
            gate.assert_not_called()
        self.assertEqual(dict(self.con.execute("SELECT * FROM segments WHERE id=?", (seg["id"],)).fetchone()), seg)
