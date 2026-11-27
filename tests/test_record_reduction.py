"""기록 축소: 임시 DB와 가짜 호출기만 사용하는 회귀 시험."""
import tests
import json
import io
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from tests.test_record import Base, SINCE, fake_extract, line, mkdec, write_tr
from tests.test_record_fix3_x import quiet, rec_ns
from brain import audit, claude_app, indexer, llm, maintain, search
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
            stack.enter_context(mock.patch.object(maintain, "ensure_index"))
            for name in ("load_memory_docs", "broken_ref_proposals"):
                stack.enter_context(mock.patch.object(maintain, name, return_value=[]))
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


class TMiscAudit(Base):
    def run_audit(self, runner=None, **settings):
        root = Path(self.tmp)
        (root / "chunks.jsonl").write_text("", encoding="utf-8")
        tr = write_tr(self.tmp, "audit.jsonl", [line("u", "user", "정해진 항목을 확인한다")])
        cfg = {"record": {"llm_extract": True}, "roots": [], "rules_doc": str(root / "rules.md"),
               "claude_model": "sonnet", "claude_timeout_sec": 30, "audit": settings}
        with mock.patch.object(audit, "DATA", self.tmp), mock.patch.object(audit, "load_config", return_value=cfg), \
                mock.patch.object(audit, "load_chunks", return_value=[]), \
                mock.patch.object(audit, "GrepCorpus", return_value=mock.Mock(docs=[], hits=lambda *a: [])), \
                mock.patch.object(audit, "candidates", return_value=([], [], [], {})), \
                mock.patch.object(audit.time, "strftime", return_value="20261012-010000"), mock.patch("sys.stdout"):
            rc = audit.run(tr, runner=runner)
        path = root / "audit-20261012-010000"
        return rc, json.loads(path.with_suffix(".json").read_text(encoding="utf-8")), path.with_suffix(".md").read_text(encoding="utf-8")

    def test_audit_call_limit_marks_unjudged_with_parallel_batches(self):
        def fake(prompt):
            if prompt.startswith("아래는 Claude Code"):
                return json.dumps([{"kind": "결정", "content": word} for word in ("사과", "호두", "버섯", "오이")]), 0
            return '[{"id":0,"verdict":"반영됨"}]', 0
        runner = mock.Mock(side_effect=fake)
        rc, report, md = self.run_audit(runner, max_llm_calls=2, judge_batch=1, workers=4)
        self.assertEqual(runner.call_count, 2)
        self.assertEqual((rc, report["calls"]), (1, 2))
        self.assertEqual([r["verdict"]["verdict"] for r in report["results"]].count("미판정"), 3)
        self.assertIn("호출 상한", md)
        self.assertIn("미판정 3", md)

    def test_audit_batch_call_error_is_not_retried_and_counts(self):
        runner = mock.Mock(side_effect=TimeoutError("시험 시간 초과"))
        meter = audit.Meter(runner)
        result = audit.judge_batch([({"content": word}, []) for word in ("첫 항목", "다음 항목")], [], "", meter)
        self.assertEqual((runner.call_count, meter.calls), (1, 1))
        self.assertTrue(all(v.get("failed") and "시간 초과" in v["reason"] for v in result))

    def test_audit_invalid_ids_are_discarded_and_reported(self):
        def fake(prompt):
            if prompt.startswith("아래는 Claude Code"):
                return '[{"kind":"결정","content":"시험"}]', 0
            return ('[{"id":0,"verdict":"반영됨"},{"verdict":"불필요"},{"id":3,"verdict":"불필요"},'
                    '{"id":false,"verdict":"불필요"},{"id":0.5,"verdict":"불필요"}]'), 0
        _, report, md = self.run_audit(fake)
        self.assertEqual(report["results"][0]["verdict"]["verdict"], "반영됨")
        self.assertEqual(report["invalid_verdict_ids"], 4)
        self.assertIn("판정 ID 오류 4", md)

    def test_audit_usage_uses_its_own_kind(self):
        with mock.patch.object(llm, "call_claude", return_value=("[]", 0.25)) as call:
            _, report, _ = self.run_audit()
        self.assertEqual(report["cost_usd"], 0.25)
        self.assertEqual(call.call_args.kwargs["kind"], "audit")

    def test_audit_target_must_be_in_prompt_allowlist(self):
        root = Path(self.tmp)
        allowed, outside = root / "기록.md", root / "소스.py"
        for path in (allowed, outside):
            path.touch()
        self.assertTrue(audit.resolve_target(str(allowed), [str(allowed)])[1])
        self.assertFalse(audit.resolve_target(str(outside), [str(allowed)])[1])


class TMiscAppIndex(Base):
    def test_app_index_excludes_stale_copies_and_reads_existing_index(self):
        root = Path(self.tmp)
        raw, docs = root / "raw", root / "docs_md"
        projects, memories = raw / "projects", raw / "memories"
        projects.mkdir(parents=True)
        memories.mkdir()
        project, memory = projects / "p.json", memories / "m.json"
        project.write_text('{"name":"이전 제목"}', encoding="utf-8")
        memory.write_text('{"memory_files":[{"path":"예전 기억","content":"보존"}]}', encoding="utf-8")
        stale = Path(claude_app.export_docs(raw, docs)[0])
        stale_memory = next(docs.glob("memory-예전-기억-*.md"))
        old_chunks = [{"path": str(stale), "text": "기존 색인"}]
        (root / "chunks.jsonl").write_text(json.dumps(old_chunks[0]), encoding="utf-8")
        project.write_text('{"name":"현행 제목"}', encoding="utf-8")
        memory.write_text('{"memory_files":[]}', encoding="utf-8")
        live = {Path(p) for p in claude_app.export_docs(raw, docs)}
        manual = docs / "수동.md"
        manual.touch()
        unrelated = root / stale.name
        unrelated.touch()
        cfg = {"claude_app_export": str(raw), "roots": [{"path": str(docs), "axis": "global"}],
               "files": [{"path": str(p), "axis": "global"} for p in (stale, unrelated)], "exclude_dirs": [], "memory_glob": ""}
        originals = {p: p.read_bytes() for p in (stale, stale_memory)}
        self.assertEqual({Path(p) for p, _ in indexer.collect(cfg)}, live | {manual, unrelated})
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)
        self.assertEqual(search.load_chunks(self.tmp), old_chunks)


class TMiscRecord(Base):
    def test_missed_review_visits_late_message_older_than_cursor(self):
        message(self.con, "first", "user", "먼저 수집된 메시지")
        answer = {"results": [{"msg": "o1", "missed": False}]}, {"cost": 0}
        with mock.patch.object(review, "run_extract", return_value=answer) as call:
            self.assertEqual(review.find_missed(self.con, self.c, [])["backlog_after"], 0)
            message(self.con, "late", "user", "나중에 들어온 옛 메시지", ts="2026-09-01T01:00:00Z")
            self.assertEqual(review.missed_backlog(self.con)[0], 1)
            self.assertEqual(review.find_missed(self.con, self.c, [])["backlog_after"], 0)
        self.assertEqual(call.call_count, 2)
        self.assertIn("나중에 들어온 옛 메시지", call.call_args.args[0])

    def test_missed_review_advances_after_repeated_missing_piece(self):
        message(self.con, "stuck", "user", "앞부분 뒷부분")
        message(self.con, "later", "user", "뒤쪽도 처리", ts="2026-10-12T02:00:00Z")
        c = dict(self.c, review_missed_piece_chars=4, review_missed_batch=1)
        def respond(prompt, *args, **kw):
            results = [] if "뒷부분" in prompt else [{"msg": "o1", "missed": False}]
            return {"results": results}, {"cost": 0}
        with mock.patch.object(review, "run_extract", side_effect=respond):
            self.assertEqual(review.find_missed(self.con, c, [])["backlog_after"], 2)
            self.assertEqual(review.find_missed(self.con, c, [])["backlog_after"], 2)
            self.assertEqual(review.find_missed(self.con, c, [])["backlog_after"], 0)
        event = self.con.execute("SELECT page_id, detail FROM changelog WHERE kind='주간 검토 응답 누락'").fetchone()
        self.assertEqual((event["page_id"], json.loads(event["detail"])["piece"]), ("stuck", 2))

    def test_slim_hub_only_segment_preserves_unresolved_context(self):
        text = "오류가 났다. 원인은 입력값이다. 입력을 고쳤다."
        message(self.con, "hub", "assistant", text)
        units = [{"uuid": "hub", "role": "assistant", "start": 0, "end": len(text), "ts": "2026-10-12T01:00:00Z"}]
        self.con.execute("INSERT INTO segments(id, session_id, file, units, context) VALUES(1,'S1','/fixture/S.jsonl',?,'[]')", (json.dumps(units),))
        self.con.execute("INSERT INTO unresolved VALUES('S1','[{\"text\":\"직전 제안\"}]','고정')")
        seg = dict(self.con.execute("SELECT * FROM segments").fetchone())
        with mock.patch.object(extract, "run_extract", return_value=({"items": []}, {"cost": 0})) as call:
            extract.extract_segment(self.con, self.c, seg, mode="slim")
        self.assertIs(call.call_args.args[1], extract.SCHEMA_TS)
        self.assertEqual(tuple(self.con.execute("SELECT items, updated_at FROM unresolved").fetchone()),
                         ('[{"text":"직전 제안"}]', "고정"))

    def test_full_status_shows_backup_log_and_prompt_meta_sizes(self):
        root = Path(self.tmp)
        self.c["log"] = str(root / "record.log")
        backup = root / "backup" / "2026-10-12"
        backup.mkdir(parents=True)
        (backup / "record.db").write_bytes(b"12345")
        (root / "record.log").write_bytes(b"123")
        (root / "launchd-record.log").write_bytes(b"12")
        (root / "reranker.log").write_bytes(b"1234")
        meta_set(self.con, "prompt:S1", "말")
        meta_set(self.con, "other", "제외된다")
        with mock.patch.object(maintain, "index_refresh_warning", return_value=None), \
                mock.patch.object(status, "_embedding_backlog_lines", return_value=[]):
            lines = status.summary_lines(self.con, self.c)
            short = status.summary_lines(self.con, self.c, short=True)
        size = next((entry for entry in lines if entry.startswith("저장 크기")), "")
        for part in ("백업 5 B", "record.log 3 B", "launchd-record.log 2 B", "reranker.log 4 B", "prompt: 1건 12 B"):
            self.assertIn(part, size)
        self.assertFalse(any(entry.startswith("저장 크기") for entry in short))
