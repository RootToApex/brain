import io
import json
import os
import subprocess
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tests.test_record import Base, line, mkdec, write_tr
from brain.record import claude, history, hooks, notion, review, send, status, usage
from brain.record.db import tx


PAGE = "11111111-1111-1111-1111-111111111111"
OTHER = "22222222-2222-2222-2222-222222222222"


class PipelineFixes(Base):
    def enqueue(self, key):
        ds = self.c["notion"]["knowledge_ds"]
        payload = json.dumps({"props": {"기록 키": key, "제목": key}, "content": "본문"})
        self.con.execute("""INSERT INTO queue(req_key,op,db,target,payload,status,created_at,updated_at)
          VALUES(?,'create','knowledge',?,?,'대기','t','t')""", (key, ds, payload))

    def queue(self):
        return [tuple(r) for r in self.con.execute("SELECT req_key,status,attempts FROM queue ORDER BY id")]

    def test_ambiguous_create_never_recreates_after_two_misses(self):
        missing = os.path.join(self.tmp, "missing.txt")
        responses = (
            ("changed args", "{}", False, True),
            ("unreadable output", "<persisted-output>\nsaved to: " + missing, False, False),
            ("invalid JSON", "broken", False, False),
            ("invalid shape", "[]", False, False),
            ("missing ID", '{"pages":[{"properties":{"기록 키":"key"}}]}', False, False),
            ("ambiguous MCP error", "Validation service timed out", True, False),
            ("empty result", "", False, False),
        )
        for label, result, is_error, changed in responses:
            with self.subTest(label=label):
                self.con.execute("DELETE FROM queue")
                self.enqueue("key")

                def run(tool, args, *unused, **kwargs):
                    inp = dict(args, allow_async=True) if changed else args
                    return {"calls": [{"name": tool, "input": inp, "result": result, "is_error": is_error}],
                            "cost": 0, "denials": []}

                with mock.patch.object(notion, "run_notion", side_effect=run) as relay, \
                        mock.patch.object(send, "rows_by_keys", return_value=[]) as lookup:
                    send.send_creates(self.con, self.c, [])
                    self.assertEqual(self.queue(), [("key", "결과 미확인", 1)])
                    send.resolve_uncertain(self.con, self.c, [], wait=0)
                    self.assertEqual(lookup.call_count, 2)
                    send.retry_failed(self.con, self.c)
                    send.send_creates(self.con, self.c, [])
                    self.assertEqual(self.queue(), [("key", "결과 미확인", 1)])
                    relay.assert_called_once()

    def test_relay_distinguishes_unfinished_write_from_no_tool_use(self):
        fin = {"type": "result", "is_error": False}
        args = {"page_id": PAGE, "command": "update_properties", "properties": {}, "allow_async": False}
        use = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "one", "name": notion.T_UPDATE, "input": args}]}}
        result = {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "one", "content": '{"page":"updated"}'}]}}
        for events, uncertain, success in (([fin], False, False), ([use, fin], True, False),
                                            ([use, result, use, fin], True, False),
                                            ([use, result, fin], False, True)):
            with self.subTest(events=events), mock.patch.object(claude, "_guard"), \
                    mock.patch.object(claude, "_note"), mock.patch.object(claude, "_run") as run:
                run.return_value = mock.Mock(stdout="\n".join(map(json.dumps, events)), stderr="", returncode=0)
                if success:
                    self.assertIn("updated", notion.update_page(self.c, PAGE, {}))
                else:
                    with self.assertRaises(notion.NotionError) as err:
                        notion.update_page(self.c, PAGE, {})
                    self.assertEqual(err.exception.uncertain, uncertain)
                run.assert_called_once()

    def test_legacy_ambiguous_failures_cannot_reenter_the_send_queue(self):
        self.enqueue("failed")
        self.enqueue("waiting")
        self.con.execute("UPDATE queue SET status='실패' WHERE req_key='failed'")
        self.con.execute("UPDATE queue SET attempts=1, last_error=?",
                         ("결과 파싱 실패: 결과 파싱 실패: broken",))
        with mock.patch.object(notion, "run_notion", side_effect=notion.ClaudeError("사용량 예산", "시험")) as relay:
            self.assertEqual(send.retry_failed(self.con, self.c), 0)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        self.assertEqual(self.queue(), [("failed", "결과 미확인", 1), ("waiting", "결과 미확인", 1)])
        relay.assert_not_called()

    def test_validation_rejection_isolates_pages_and_blocks_exhausted_retries(self):
        self.c["max_attempts"] = 1
        self.enqueue("bad")
        self.enqueue("good")
        attempted = []

        def run(tool, args, *unused, **kwargs):
            keys = [p["properties"]["기록 키"] for p in args["pages"]]
            attempted.append(keys)
            rejected = "bad" in keys
            result = ("InputValidationError: 잘못된 속성" if rejected else
                      json.dumps({"pages": [{"id": PAGE, "properties": {"기록 키": "good"}}]}))
            return {"calls": [{"name": tool, "input": args, "result": result, "is_error": rejected}],
                    "cost": 0, "denials": []}

        with mock.patch.object(notion, "run_notion", side_effect=run):
            self.assertEqual(send.send_creates(self.con, self.c, []), (1, 1))
            self.assertEqual(send.retry_failed(self.con, self.c), 0)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        self.assertEqual(attempted, [["bad", "good"], ["bad"], ["good"]])
        self.assertEqual(self.queue(), [("bad", "차단", 1), ("good", "완료", 1)])
        error = self.con.execute("SELECT last_error FROM queue WHERE req_key='bad'").fetchone()[0]
        self.assertIn("재시도 소진", error)
        self.assertIn("InputValidationError", error)

    def test_allowlist_note_stays_on_one_line_and_normalized_ids_are_unique(self):
        send.add_allowed(self.con, self.c, PAGE, "제목\r\n" + OTHER + "\u2028끝")
        send.add_allowed(self.con, self.c, PAGE.replace("-", ""), "중복")
        content = Path(self.c["allowlist"]).read_text(encoding="utf-8")
        self.assertNotIn(OTHER.replace("-", ""), send.allow_ids(self.con, self.c))
        self.assertEqual(sum(ln.startswith((PAGE, PAGE.replace("-", ""))) for ln in content.splitlines()), 1)
        self.assertIn(PAGE + " # 작업자 행 제목 " + OTHER + " 끝", content)

    def test_cached_usage_needs_at_least_one_valid_window_with_probe_disabled(self):
        c = dict(self.c, budget={"enabled": True, "probe_stale": False})
        for f, w, allowed in ((None, 0, True), (0, None, True), (-1, 0, True), (0, -1, True),
                              (float("nan"), 0, True), (True, 0, True), (0, 0, True),
                              (None, None, False), (-1, float("nan"), False), (True, None, False)):
            with self.subTest(f=f, w=w), mock.patch.object(usage, "_load", return_value={
                    "f_pct": f, "w_pct": w, "saved_at": int(time.time())}), \
                    mock.patch.object(usage, "probe") as probe:
                self.assertEqual(usage.gate(c)[0], allowed)
                probe.assert_not_called()

    def test_missing_window_remains_none_in_saved_rate_and_probe(self):
        rate_path = os.path.join(self.tmp, "rate.json")
        rate = {"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.0}}}
        proc = mock.Mock(stdout=json.dumps({"type": "rate_limit_event", "rate_limit_info": rate}))
        with mock.patch.object(claude, "RATE_FILE", rate_path), mock.patch.object(usage, "CWD", self.tmp), \
                mock.patch.object(usage.subprocess, "run", return_value=proc):
            result = usage.probe()
        data = json.loads(Path(rate_path).read_text())
        self.assertEqual((data["f_pct"], data["w_pct"]), (0, None))
        self.assertEqual((result["f_pct"], result["w_pct"]), (0, None))

    def test_send_and_review_gate_log_probe_calls(self):
        self.enqueue("key")
        self.c["budget"] = {"enabled": True}
        with mock.patch.object(usage, "current", return_value=None), mock.patch.object(usage, "probe", return_value=None) as probe:
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
            self.assertIn("사용량 확인 실패", review.run(self.con, self.c, lock=False)["budget"])
        self.assertEqual(probe.call_count, 2)
        self.assertEqual([r[0] for r in self.con.execute("SELECT kind FROM usage_log ORDER BY id")],
                         ["probe-실패", "probe-실패"])

    def test_locked_prompt_shell_injects_and_records_failed_capture(self):
        self.c.update(inject_mode="bm25", inject_min_score=0.0, approval_max_chars=60)
        signal = Path(self.tmp, "signals.txt")
        signal.write_text("배포 적용\n", encoding="utf-8")
        self.c["approval_signals"] = str(signal)
        mkdec(self.con, "DEC-7", {"제목": "배포 적용", "상태": "유효", "축": "전역", "내용": "배포 적용 규칙"})
        override = Path(self.tmp, "config.json")
        override.write_text(json.dumps(self.c), encoding="utf-8")
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, BRAIN_ROOT=str(root), BRAIN_REC_CONFIG=str(override),
                   BRAIN_HOOK_FAIL_FILE=self.c["hook_fail_file"], PYTHONDONTWRITEBYTECODE="1")
        payload = json.dumps({"session_id": "S1", "prompt": "배포 적용"})
        with tx(self.con):
            proc = subprocess.run([str(root / "ops/hooks/rec-hook.sh"), "prompt"], input=payload,
                                  text=True, capture_output=True, cwd=self.tmp, env=env, timeout=4)
        self.assertEqual(proc.returncode, 0)
        out = json.loads(proc.stdout)["hookSpecificOutput"]
        self.assertIn("DEC-7", out["additionalContext"])
        self.assertIn("prompt", status.hook_fail_line(self.c))
        self.assertIn("locked", status.hook_fail_line(self.c))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM captures").fetchone()[0], 0)
        self.assertIsNone(self.con.execute("SELECT v FROM meta WHERE k='prompt:S1'").fetchone())

    def test_hook_uses_inject_deadline_and_reads_legacy_setting(self):
        for settings, expected in (({"inject_deadline_sec": 2.0}, 11.95),
                                   ({"inject_deadline_sec": 1.0, "hook_deadline_sec": 0.5}, 10.45)):
            c = dict(self.c, **settings)
            with self.subTest(settings=settings), mock.patch.object(hooks, "cfg", return_value=c), \
                    mock.patch.object(hooks.sys, "stdin", io.StringIO("{}")), redirect_stdout(io.StringIO()), \
                    mock.patch.object(hooks.time, "monotonic", return_value=10), \
                    mock.patch.object(hooks, "on_prompt", return_value="주입") as prompt:
                self.assertEqual(hooks.main(["prompt"]), 0)
            self.assertAlmostEqual(prompt.call_args.kwargs["deadline"], expected)

    def test_source_window_skips_non_object_json_lines(self):
        preceding = line("before", "assistant", "제안")
        junk = "[]\nfalse\nnull\n42\n\"값\"\n"
        tr = write_tr(self.tmp, "s.jsonl", [preceding, junk, line("anchor", "user", "실제 원문"), junk,
                                            line("after", "assistant", "뒤 응답")])
        out = history.source_window({"file": tr, "line": len((preceding + junk).encode("utf-8")),
                                     "session_id": "S1", "uuid": "anchor"}, 1, False)
        for text in ("제안", "실제 원문", "뒤 응답"):
            self.assertIn(text, out)
