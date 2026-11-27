import io
import json
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from tests.test_record import Base
from brain.record import local, notion, send, status
from brain.record.__main__ import main
from brain.record.db import connect


PAGE = "11111111-1111-1111-1111-111111111111"
INVALID_AXIS = 'Invalid select value for property "축": "research". Value must be one of the following: ' + ', '.join(
    '"%s"' % axis for axis in ("전역", "ACME", "미정", "backend", "frontend",
                              "blog", "tools", "notes", "testDemo"))


def api_error(status_code, code, message=INVALID_AXIS):
    body = json.dumps({"object": "error", "status": status_code, "code": code, "message": message},
                      ensure_ascii=False, separators=(",", ":"))
    return json.dumps({"name": "APIResponseError", "code": code, "status": status_code, "headers": {}, "body": body},
                      ensure_ascii=False, separators=(",", ":"))


def result(tool, args, response, is_error=True, **kwargs):
    return dict({"calls": [{"name": tool, "input": args, "result": response, "is_error": is_error}],
                 "cost": 0, "denials": []}, **kwargs)


class TNotionReject(Base):
    def enqueue(self, key, axis="전역"):
        props = {"기록 키": key, "제목": key, "축": axis}
        payload = json.dumps({"props": props, "content": "본문"})
        cur = self.con.execute("""INSERT INTO queue(req_key,op,db,payload,status)
          VALUES(?,'create','knowledge',?,'대기')""", (key, payload))
        return cur.lastrowid

    def queue(self, key):
        return self.con.execute("SELECT * FROM queue WHERE req_key=?", (key,)).fetchone()

    def test_three_page_batch_isolates_actual_notion_validation_error(self):
        for key, axis in (("good1", "전역"), ("pub:KNW-2", "research"), ("good2", "ACME")):
            self.enqueue(key, axis)
        attempted = []

        def run(tool, args, *unused, **kwargs):
            props = [p["properties"] for p in args["pages"]]
            attempted.append([p["기록 키"] for p in props])
            if any(p["축"] == "research" for p in props):
                return result(tool, args, api_error(400, "validation_error"))
            pid = PAGE if props[0]["기록 키"] == "good1" else PAGE.replace("1", "2")
            return result(tool, args, json.dumps({"pages": [{"id": pid, "properties": props[0]}]}), False)

        with mock.patch.object(notion, "run_notion", side_effect=run), mock.patch.object(send, "rows_by_keys") as lookup:
            self.assertEqual(send.send_creates(self.con, self.c, []), (2, 1))
            self.assertEqual(send.retry_failed(self.con, self.c), 0)
            send.resolve_uncertain(self.con, self.c, [], wait=0)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        lookup.assert_not_called()
        self.assertEqual(attempted, [["good1", "pub:KNW-2", "good2"], ["good1"], ["pub:KNW-2"], ["good2"]])
        self.assertEqual([self.queue(k)["status"] for k in ("good1", "pub:KNW-2", "good2")], ["완료", "차단", "완료"])
        self.assertEqual(self.queue("pub:KNW-2")["attempts"], 1)
        self.assertIn('property "축": "research"', self.queue("pub:KNW-2")["last_error"])

    def test_write_error_classes(self):
        cases = [
            (api_error(400, "validation_error"), True, {}, False, "입력 검증 거부"),
            (api_error(400, "missing_version"), True, {}, False, "노션 요청 거부"),
            (api_error(404, "object_not_found"), True, {}, False, "노션 대상 없음"),
            (api_error(500, "internal_server_error"), True, {}, True, "노션 쓰기 결과 미확인"),
            ("", False, {}, True, "노션 쓰기 결과 미확인"),
            (api_error(400, "validation_error"), True, {"incomplete": True}, True, "쓰기 중계 미완료"),
            (api_error(400, "validation_error")[:300], True, {}, True, "노션 쓰기 결과 미확인"),
            ("InputValidationError: 잘못된 속성", True, {}, False, "입력 검증 거부"),
        ]
        for code, name in ((409, "conflict_error"), (429, "rate_limited"), (401, "unauthorized"),
                           (403, "restricted_resource")):
            cases.append((api_error(code, name), True, {}, False, "노션 API 거부"))
        for response, is_error, extra, uncertain, kind in cases:
            with self.subTest(kind=kind, response=response[:100]), mock.patch.object(
                    notion, "run_notion", side_effect=lambda t, a, *x, **kw: result(t, a, response, is_error, **extra)) as relay:
                with self.assertRaises(notion.NotionError) as caught:
                    notion.create_pages(self.c, "ds", [{"properties": {"기록 키": "key"}}])
                self.assertEqual((caught.exception.uncertain, caught.exception.kind), (uncertain, kind))
                relay.assert_called_once()

    def test_ambiguous_creates_stay_unconfirmed_after_the_next_round(self):
        responses = {
            "server": (api_error(500, "internal_server_error"), True, {}),
            "empty": ("", False, {}),
            "incomplete": (api_error(400, "validation_error"), True, {"incomplete": True}),
            "truncated": (api_error(400, "validation_error")[:300], True, {}),
        }
        self.c["notion_batch"] = 1
        for key in responses:
            self.enqueue(key)

        def run(tool, args, *unused, **kwargs):
            key = args["pages"][0]["properties"]["기록 키"]
            response, is_error, extra = responses[key]
            return result(tool, args, response, is_error, **extra)

        with mock.patch.object(notion, "run_notion", side_effect=run) as relay, \
                mock.patch.object(send, "rows_by_keys", return_value=[]) as lookup:
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 4))
            send.resolve_uncertain(self.con, self.c, [], wait=0)
            self.assertEqual(send.retry_failed(self.con, self.c), 0)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        self.assertEqual(relay.call_count, 4)
        self.assertEqual(lookup.call_count, 2)
        for key in responses:
            self.assertEqual((self.queue(key)["status"], self.queue(key)["attempts"]), ("결과 미확인", 1))

    def test_retryable_api_rejections_use_failure_delay_and_attempt_limit(self):
        codes = {401: "unauthorized", 403: "restricted_resource", 409: "conflict_error", 429: "rate_limited"}
        self.c.update(notion_batch=1, max_attempts=2)
        for code in codes:
            self.enqueue(str(code))

        def run(tool, args, *unused, **kwargs):
            code = int(args["pages"][0]["properties"]["기록 키"])
            return result(tool, args, api_error(code, codes[code]))

        with mock.patch.object(notion, "run_notion", side_effect=run) as relay, \
                mock.patch.object(send, "rows_by_keys") as lookup:
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 4))
            for code in codes:
                self.assertEqual((self.queue(str(code))["status"], self.queue(str(code))["attempts"]), ("실패", 1))
            self.assertEqual(send.retry_failed(self.con, self.c), 0)
            self.con.execute("UPDATE queue SET updated_at='2000-01-01T00:00:00Z'")
            self.assertEqual(send.retry_failed(self.con, self.c), 4)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 4))
            send.resolve_uncertain(self.con, self.c, [], wait=0)
        self.assertEqual(relay.call_count, 8)
        lookup.assert_not_called()
        for code in codes:
            row = self.queue(str(code))
            self.assertEqual((row["status"], row["attempts"]), ("차단", 2))
            self.assertIn("재시도 소진", row["last_error"])

    def test_legacy_truncated_rejection_stops_without_lookup_and_shows_reason(self):
        self.enqueue("pub:KNW-2", "research")
        error = ("노션 쓰기 결과 미확인: " + api_error(400, "validation_error"))[:300]
        self.con.execute("UPDATE queue SET status='결과 미확인', last_error=?", (error,))
        with mock.patch.object(send, "rows_by_keys") as lookup:
            send.resolve_uncertain(self.con, self.c, [], wait=0)
        lookup.assert_not_called()
        self.assertEqual(self.queue("pub:KNW-2")["status"], "차단")
        with mock.patch("brain.maintain.index_refresh_warning", return_value=None), \
                mock.patch.object(status, "_embedding_backlog_lines", return_value=[]):
            lines = "\n".join(status.summary_lines(self.con, self.c, short=True))
        self.assertIn("노션 전송 차단 1건", lines)
        self.assertIn("research", lines)

    def test_new_uncertain_state_does_not_inherit_lookup_rounds(self):
        error = "결과 파싱 실패: 결과 파싱 실패: broken"
        for entry in ("오래된 보냄", "이전 실패", "이전 대기", "생성 오류", "생성 응답 누락"):
            with self.subTest(entry=entry):
                self.con.execute("DELETE FROM queue")
                row_id = self.enqueue(entry)
                counter_key = send.UNCERTAIN_ROUNDS + str(row_id)
                self.con.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,6)", (counter_key,))

                if entry == "오래된 보냄":
                    self.con.execute("UPDATE queue SET status='보냄'")
                    send.mark_stale_sent(self.con, self.c)
                elif entry == "이전 실패":
                    self.con.execute("UPDATE queue SET status='실패', last_error=?", (error,))
                    send.retry_failed(self.con, self.c)
                elif entry == "이전 대기":
                    self.con.execute("UPDATE queue SET last_error=?", (error,))
                    send.send_creates(self.con, self.c, [])
                elif entry == "생성 오류":
                    with mock.patch.object(send, "create_pages",
                                           side_effect=notion.NotionError("응답 유실", "시험", uncertain=True)):
                        send.send_creates(self.con, self.c, [])
                else:
                    with mock.patch.object(send, "create_pages", return_value=[]):
                        send.send_creates(self.con, self.c, [])

                self.assertEqual(self.queue(entry)["status"], "결과 미확인")
                counter = self.con.execute("SELECT v FROM meta WHERE k=?", (counter_key,)).fetchone()
                self.assertEqual(int(counter["v"]) if counter else 0, 0)
                with mock.patch.object(send, "rows_by_keys", return_value=[]) as lookup:
                    send.resolve_uncertain(self.con, self.c, [], wait=0)
                self.assertEqual(lookup.call_count, 2)

    def test_lookup_stops_at_six_rounds_and_does_not_recreate(self):
        row_id = self.enqueue("key")
        self.con.execute("UPDATE queue SET status='결과 미확인', last_error='응답 유실'")
        with mock.patch.object(send, "rows_by_keys", return_value=[]) as lookup, \
                mock.patch.object(notion, "run_notion") as relay:
            for _ in range(6):
                send.resolve_uncertain(self.con, self.c, [], wait=0)
            with closing(connect(self.c["db"])) as reopened:
                send.resolve_uncertain(reopened, self.c, [], wait=0)
            self.assertEqual(send.retry_failed(self.con, self.c), 0)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        self.assertEqual(lookup.call_count, 12)
        relay.assert_not_called()
        with mock.patch("brain.maintain.index_refresh_warning", return_value=None), \
                mock.patch.object(status, "_embedding_backlog_lines", return_value=[]):
            self.assertIn("자동 확인 중단 1건", "\n".join(status.summary_lines(self.con, self.c, short=True)))
        with mock.patch("brain.record.__main__.cfg", return_value=self.c), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["retry-queue", str(row_id), "--reason", "수정"]), 1)
        self.assertEqual(self.queue("key")["status"], "결과 미확인")
        self.assertEqual(self.queue("key")["last_error"], "응답 유실")

    def test_lookup_cap_counts_only_completed_query_rounds(self):
        self.c["uncertain_max_rounds"] = 1
        self.enqueue("key")
        self.con.execute("UPDATE queue SET status='결과 미확인'")
        with mock.patch.object(send, "rows_by_keys", side_effect=notion.NotionError("부분 응답", "시험")) as lookup:
            with self.assertRaises(notion.NotionError):
                send.resolve_uncertain(self.con, self.c, [], wait=0)
        lookup.assert_called_once()
        with mock.patch.object(send, "rows_by_keys", return_value=[]) as lookup:
            send.resolve_uncertain(self.con, self.c, [], wait=0)
            send.resolve_uncertain(self.con, self.c, [], wait=0)
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(self.queue("key")["status"], "결과 미확인")

    def test_budget_denial_before_lookup_does_not_use_a_round(self):
        self.c["uncertain_max_rounds"] = 1
        self.enqueue("key")
        self.con.execute("UPDATE queue SET status='결과 미확인'")
        with mock.patch.object(notion, "run_notion", side_effect=notion.ClaudeError("사용량 예산", "시험")):
            with self.assertRaises(notion.NotionError):
                send.resolve_uncertain(self.con, self.c, [], wait=0)
        with mock.patch.object(send, "rows_by_keys", return_value=[]) as lookup:
            send.resolve_uncertain(self.con, self.c, [], wait=0)
            send.resolve_uncertain(self.con, self.c, [], wait=0)
        self.assertEqual(lookup.call_count, 2)

    def test_retry_queue_rebuilds_payload_and_logs_reason(self):
        key, _ = local.create(self.con, "knowledge", {"제목": "지식", "종류": "TIL", "검증": "검증됨",
                                                     "근거": "시험", "축": "research"})
        req_key = "pub:" + key
        row_id = self.enqueue(req_key, "research")
        self.con.execute("UPDATE queue SET status='차단', attempts=1, last_error='확정 거부', sent_at='t'")
        local.update(self.con, key, {"축": "ACME"})
        self.assertEqual(send.publish_verified(self.con, self.c)["대기"], 0)
        with mock.patch("brain.record.__main__.cfg", return_value=self.c), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["retry-queue", str(row_id), "--reason", "축 수정"]), 0)
        row = self.queue(req_key)
        self.assertEqual((row["status"], row["attempts"], row["last_error"], row["sent_at"]), ("대기", 0, None, None))
        self.assertEqual(json.loads(row["payload"])["props"]["축"], "ACME")
        event = self.con.execute("SELECT detail FROM changelog WHERE page_id=? ORDER BY id DESC", ("queue:%d" % row_id,)).fetchone()
        self.assertEqual(json.loads(event["detail"])["사유"], "축 수정")

    def test_skip_axes_excludes_new_and_already_queued_rows_without_model(self):
        self.assertEqual(self.c["notion_skip_axes"], ["testDemo"])
        self.c["notion_skip_axes"].append("시험 축")
        did, _ = local.create(self.con, "knowledge", {"제목": "지식", "종류": "TIL", "검증": "검증됨",
                                                     "근거": "시험", "축": "testDemo"})
        self.enqueue("existing", "시험 축")
        with mock.patch("brain.record.usage.gate") as gate, mock.patch.object(notion, "run_notion") as relay:
            self.assertEqual(send.publish_verified(self.con, self.c)["노션 제외"], 1)
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        gate.assert_not_called()
        relay.assert_not_called()
        for key, axis in (("pub:" + did, "testDemo"), ("existing", "시험 축")):
            row = self.queue(key)
            self.assertEqual((row["status"], row["attempts"]), ("노션 제외", 0))
            self.assertIn(axis, row["last_error"])

    def test_unpersist_reads_only_the_fixed_project_tool_results(self):
        home = Path(self.tmp)
        cwd = "/example/.local/state/brain/claude-cwd"
        project = home / ".claude/projects/-example--local-state-brain-claude-cwd"
        tools_dir = project / "session/tool-results"
        tools_dir.mkdir(parents=True)
        saved = tools_dir / "toolu_x.json"
        saved.write_text('{"pages":[]}', encoding="utf-8")
        outer = home / "outside.json"
        outer.write_text('{"outside":true}', encoding="utf-8")
        link = tools_dir / "link.json"
        link.symlink_to(outer)
        wrong_project = project.with_name("other") / "session/tool-results/toolu_x.json"
        wrong_project.parent.mkdir(parents=True)
        wrong_project.write_text('{"outside":true}', encoding="utf-8")
        marker = "<persisted-output> Full output saved to: %s"
        with mock.patch.object(notion, "CWD", cwd), mock.patch.object(Path, "home", return_value=home):
            self.assertEqual(notion.jresult(marker % saved), {"pages": []})
            for path in (outer, link, wrong_project):
                with self.subTest(path=path), mock.patch("builtins.open") as reader:
                    with self.assertRaises(notion.NotionError) as error:
                        notion.unpersist(marker % path)
                    self.assertEqual(error.exception.kind, "응답 본문 없음")
                    reader.assert_not_called()
