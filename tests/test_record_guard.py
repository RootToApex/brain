"""승인 신호와 할 일 조건 관문. 임시 DB만 쓰고 모델·외부 호출은 막는다."""
import tests
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock

from tests.test_record import Base
from brain.record import __main__ as cli
from brain.record import check, extract, hooks, local, review, rows, status
from brain.record.db import meta_set, stage_ok


HELD = "보류(조건 부족)"
REFUSAL = "거부: 할 일은 --next(다음 행동)와 --done(끝남 기준)이 둘 다 필요 — 빠진 것: "


class RecordGuardTests(Base):
    def setUp(self):
        super().setUp()
        self.addCleanup(self.con.close)
        self.no_model = mock.patch("brain.record.claude._run", side_effect=AssertionError("모델 호출 금지"))
        self.no_model.start()
        self.addCleanup(self.no_model.stop)
        self.no_embed = mock.patch("brain.embed.query_vector", side_effect=AssertionError("임베딩 호출 금지"))
        self.no_embed.start()
        self.addCleanup(self.no_embed.stop)

    def run_cli(self, *args, code=0):
        output = io.StringIO()
        with mock.patch.object(cli, "cfg", return_value=self.c), redirect_stdout(output), redirect_stderr(output):
            result = cli.main(list(args))
        self.assertEqual(result, code, output.getvalue())
        return output.getvalue()

    def capture(self, answer="u1", state="대기", cand_id=None):
        self.con.execute("INSERT OR IGNORE INTO messages(uuid,role,text,ts,session_id) VALUES(?,'user','ㅇㅇ','2026-11-02T00:00:00Z','S')", (answer,))
        cur = self.con.execute("""INSERT INTO captures(path,session_id,proposal_uuid,proposal_text,answer_text,
          answer_uuid,status,cand_id) VALUES('승인 신호','S','p','제안 원문\n그대로','ㅇㅇ',?,?,?)""", (answer, state, cand_id))
        return cur.lastrowid

    def candidate(self, key, kind="결정", data=None, src="u1", paths=None):
        cur = self.con.execute("""INSERT INTO candidates(req_key,kind,src_uuid,quote,axis,data,paths,status)
          VALUES(?,?,?,'ㅇㅇ','미정',?,?,'대기')""",
                               (key, kind, src, json.dumps(data or {}), json.dumps(paths or ["정산"])))
        return cur.lastrowid

    def create_todo(self, key, nxt="다음", done="완료", axis="미정", **extra):
        props = {"제목": "보류 표식 " + key, "내용": "원문 내용 " + key, "근거": "시험", "축": axis,
                 "다음 행동": nxt, "끝남 기준": done, "상태": "열림"}
        rows.review(props, "원문 확인", owner="관문시험")
        props.update(extra)
        self.assertEqual(rows.enqueue(self.con, self.c, key, "create", "todo", "local", props, "원문 본문", None, "시험", set()), "기록")
        return dict(self.con.execute("SELECT * FROM records WHERE record_key=?", (key,)).fetchone())

    def test_capture_without_candidate_preserves_verbatim_without_new_rows(self):
        cap = self.capture()
        before = dict(self.con.execute("SELECT * FROM captures WHERE id=?", (cap,)).fetchone())
        self.assertEqual(rows.merge_captures(self.con, self.c), 1)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 0)
        after = dict(self.con.execute("SELECT * FROM captures WHERE id=?", (cap,)).fetchone())
        self.assertEqual(after, dict(before, status="포착만"))
        self.assertEqual(rows.merge_captures(self.con, self.c), 0)
        rows.plan_rows(self.con, self.c, set())
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 0)

    def test_capture_matching_candidates_patch_existing_paths_and_row(self):
        cid = self.candidate("match")
        self.candidate("match2", kind="할 일", paths=["rec"])
        did, _ = local.create(self.con, "decision", {"기록 키": "match", "제목": "기존", "상태": "미확정"})
        self.capture()
        self.assertEqual(rows.merge_captures(self.con, self.c), 1)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 2)
        for r in self.con.execute("SELECT paths FROM candidates"):
            self.assertIn("승인 신호", json.loads(r["paths"]))
        cap = self.con.execute("SELECT * FROM captures").fetchone()
        self.assertEqual((cap["status"], cap["cand_id"]), ("묶음", cid))
        self.assertIn("승인 신호", json.loads(local.get(self.con, did)["props"])["포착 경로"])

    def test_historical_standalone_capture_and_candidate_unchanged(self):
        cid = self.candidate("old", data={"_capture_only": True})
        self.con.execute("UPDATE candidates SET status='행됨' WHERE id=?", (cid,))
        local.create(self.con, "decision", {"기록 키": "old", "제목": "과거 단독 후보", "상태": "미확정"})
        self.capture(state="단독 후보", cand_id=cid)
        tables = ("captures", "candidates", "records")
        before = {t: [tuple(r) for r in self.con.execute("SELECT * FROM " + t)] for t in tables}
        self.assertEqual(rows.merge_captures(self.con, self.c), 0)
        self.assertEqual({t: [tuple(r) for r in self.con.execute("SELECT * FROM " + t)] for t in tables}, before)

    def test_status_exposes_capture_only_count_before_worker_runs(self):
        self.capture()
        rows.merge_captures(self.con, self.c)
        self.assertIn("포착만 1건", self.run_cli("status"))

    def test_build_props_requires_explicit_conditions_without_content_fallback(self):
        cand = {"kind": "할 일", "req_key": "build", "axis": "미정"}
        for nxt, done in (("", ""), ("다음", ""), ("", "완료"), ("  ", "완료"), ("다음", "완료")):
            with self.subTest(nxt=nxt, done=done):
                db, p = rows.build_props(self.c, cand, {"content": "대신 채우면 안 됨", "next_action": nxt, "done_criteria": done}, ["정산"])
                self.assertEqual(bool(check.missing_fields(db, p)), not (nxt.strip() and done.strip()))
                self.assertEqual(p.get("다음 행동", ""), nxt)
                self.assertNotEqual(p["상태"], HELD)

    def test_enqueue_gate_covers_all_condition_combinations(self):
        for i, (nxt, done) in enumerate((("", ""), ("다음", ""), ("", "완료"), (" ", "완료"), ("다음", " "), ("다음", "완료"))):
            with self.subTest(nxt=nxt, done=done):
                key = str(i)
                cid = self.candidate(key, kind="할 일")
                p = {"제목": key, "내용": "원문", "근거": "시험", "다음 행동": nxt, "끝남 기준": done}
                result = rows.enqueue(self.con, self.c, key, "create", "todo", "local", p, "본문", cid, "시험", set())
                complete = bool(nxt.strip() and done.strip())
                self.assertEqual(result, "기록" if complete else "조건 부족")
                self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE record_key=?", (key,)).fetchone()[0], int(complete))
                if not complete:
                    cand = self.con.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
                    self.assertEqual(cand["status"], "조건 부족")
                    for name, value in (("다음 행동", nxt), ("끝남 기준", done)):
                        if not value.strip():
                            self.assertIn(name, cand["note"])
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)

    def test_rec_missing_conditions_rejected_without_saving(self):
        for options, missing in (((), "다음 행동, 끝남 기준"), (("--next", "실행"), "끝남 기준"),
                                 (("--done", "완료"), "다음 행동"), (("--next", " "), "다음 행동, 끝남 기준")):
            out = self.run_cli("rec", "할일", "--title", "조건 누락", "--content", "원문 작업", "--evidence", "시험", "--no-wake", *options, code=1)
            self.assertIn(REFUSAL + missing, out)
        for table in ("records", "candidates", "queue"):
            self.assertEqual(self.con.execute("SELECT COUNT(*) FROM " + table).fetchone()[0], 0)

    def test_rec_complete_conditions_opens(self):
        self.run_cli("rec", "할일", "--title", "준비 완료", "--content", "작업", "--evidence", "시험",
                     "--next", "다음", "--done", "완료", "--no-wake")
        self.assertEqual(self.con.execute("SELECT status FROM records").fetchone()[0], "열림")

    def test_rec_id_fills_legacy_open_and_waiting_same_row(self):
        for state in (HELD, "열림", "기다림"):
            did, _ = local.create(self.con, "todo", {"제목": state, "근거": "시험", "상태": state, "시작 조건": "승인 뒤", "축": "미정"})
            self.run_cli("rec", "할일", "--id", did, "--next", "검사", "--no-wake", code=1)
            self.assertNotIn("다음 행동", json.loads(local.get(self.con, did)["props"]))
            self.run_cli("rec", "할일", "--id", did.lower(), "--next", "검사", "--done", "통과", "--no-wake")
            self.assertEqual(local.get(self.con, did)["status"], "기다림" if state == "기다림" else "열림")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 3)

    def test_plan_rows_including_retro_todo_uses_gate(self):
        meta_set(self.con, "since", "2026-11-02T00:00:00Z")
        cid = self.candidate("retro", kind="할 일", data={"title": "소급 작업", "content": "할 일 내용", "done_criteria": "완료"})
        self.con.execute("UPDATE candidates SET ts='2026-10-01T00:00:00Z'")
        rows.plan_rows(self.con, self.c, set())
        rows.plan_rows(self.con, self.c, set())
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 0)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)
        r = self.con.execute("SELECT * FROM candidates WHERE id=?", (cid,)).fetchone()
        self.assertEqual(r["status"], "조건 부족")
        self.assertIn("다음 행동", r["note"])
        self.assertEqual(json.loads(r["data"])["content"], "할 일 내용")

    def test_weekly_review_todo_uses_gate_and_preserves_candidate(self):
        self.con.execute("INSERT INTO messages(uuid,role,text,ts,session_id) VALUES('miss','user','이 작업은 내일 하자','2026-11-02T00:00:00Z','S')")
        result = {"results": [{"msg": "o1", "missed": True, "kind": "할 일", "title": "검토 작업", "content": "구체 조건 없음", "quote": "이 작업은 내일 하자"}]}
        with mock.patch.object(review, "run_extract", return_value=(result, {"cost": 0})):
            review.find_missed(self.con, self.c, [])
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 0)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)
        r = self.con.execute("SELECT * FROM candidates").fetchone()
        self.assertEqual(r["status"], "조건 부족")
        self.assertIn("다음 행동", r["note"])
        self.assertIn("끝남 기준", r["note"])
        self.assertEqual(json.loads(r["data"])["content"], "구체 조건 없음")

    def rec_wait(self, title, *options, code=0):
        return self.run_cli("rec", "할일", "--title", title, "--content", "내용", "--evidence", "시험",
                            "--next", "실행", "--done", "확인", "--no-wake", *options, code=code)

    def test_wait_creation_date_and_condition(self):
        self.rec_wait("날짜형", "--wait-date", "2026-11-04")
        self.rec_wait("조건형", "--wait-until", "오너 승인")
        records = list(self.con.execute("SELECT * FROM records ORDER BY display_id"))
        self.assertEqual([r["status"] for r in records], ["기다림", "기다림"])
        self.assertEqual(json.loads(records[0]["props"])["시작 날짜"], "2026-11-04")
        self.assertEqual(json.loads(records[1]["props"])["시작 조건"], "오너 승인")

    def test_wait_creation_rejects_missing_invalid_conditions(self):
        for options, missing in ((("--wait-date", ""), "시작 날짜 또는 시작 조건"),
                                 (("--wait-date",), "시작 날짜 또는 시작 조건"),
                                 (("--wait-until",), "시작 날짜 또는 시작 조건"),
                                 (("--wait-until", " "), "시작 날짜 또는 시작 조건"),
                                 (("--wait-date", "2026-02-30"), "시작 날짜"),
                                 (("--wait-date", "2026-1-01"), "시작 날짜"),
                                 (("--wait-until", "승인\n배포"), "시작 조건")):
            with self.subTest(options=options):
                out = self.rec_wait("거부", *options, code=1)
                self.assertIn(REFUSAL, out)
                self.assertIn(missing, out)
        self.run_cli("rec", "할일", "--title", "누락", "--content", "내용", "--evidence", "시험", "--wait-until", "승인", "--no-wake", code=1)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 0)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)

    def test_required_waiting_fields(self):
        p = {"근거": "시험", "상태": "기다림"}
        self.assertEqual(check.missing_fields("todo", p), ["다음 행동", "끝남 기준", "시작 날짜 또는 시작 조건"])
        p.update({"다음 행동": "실행", "끝남 기준": "완료", "시작 조건": "승인"})
        self.assertEqual(check.missing_fields("todo", p), [])
        self.assertEqual(check.missing_fields("todo", {"상태": HELD}, "update"), [])

    def test_enqueue_wait_update_validates_result_without_failed_queue(self):
        did, _ = local.create(self.con, "todo", {"제목": "옛 열린 일", "상태": "열림", "근거": "시험"})
        before = local.get(self.con, did)
        up = {"상태": "기다림", "시작 조건": "승인"}
        self.assertEqual(check.missing_fields("todo", dict(up, 근거="시험"), "update"), ["다음 행동", "끝남 기준"])
        self.assertEqual(rows.enqueue(self.con, self.c, "invalid-update", "update", "todo", did, up, "", None, "시험", set()), "조건 부족")
        self.assertEqual(local.get(self.con, did), before)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)
        up.update({"다음 행동": "실행", "끝남 기준": "완료"})
        self.assertEqual(rows.enqueue(self.con, self.c, "valid-update", "update", "todo", did, up, "", None, "시험", set()), "기록")
        after = local.get(self.con, did)
        self.assertEqual(after["status"], "기다림")
        self.assertEqual(json.loads(after["props"])["근거"], "시험")
        self.assertEqual(rows.enqueue(self.con, self.c, "remove-condition", "update", "todo", did, {"시작 조건": " "}, "", None, "시험", set()), "조건 부족")
        self.assertEqual(local.get(self.con, did), after)

    def test_wait_command_transition_and_open(self):
        r = self.create_todo("switch")
        self.run_cli("wait", r["display_id"].lower(), "--date", "2026-11-04")
        self.assertEqual(local.get(self.con, r["page_id"])["status"], "기다림")
        self.run_cli("wait", r["display_id"], "--until", "승인", "--next", "재검사")
        p = json.loads(local.get(self.con, r["page_id"])["props"])
        self.assertNotIn("시작 날짜", p)
        self.assertEqual(p["다음 행동"], "재검사")
        self.run_cli("wait", r["display_id"], "--open")
        self.assertEqual(local.get(self.con, r["page_id"])["status"], "열림")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 1)

    def test_wait_command_rejects_incomplete_result_and_closed_row(self):
        did, _ = local.create(self.con, "todo", {"제목": "옛 할 일", "상태": "열림", "근거": "시험"})
        before = local.get(self.con, did)
        self.run_cli("wait", did, "--until", "승인", code=1)
        self.assertEqual(local.get(self.con, did), before)
        self.run_cli("wait", did, "--date", "2026-02-30", "--next", "실행", "--done", "완료", code=1)
        self.run_cli("wait", did, "--until", "승인", "--next", "실행", "--done", "완료")
        closed, _ = local.create(self.con, "todo", {"제목": "종료", "상태": "끝남", "근거": "시험"})
        self.run_cli("wait", closed, "--until", "승인", code=1)

    def test_wait_due_kst_opens_logs_and_injects_for_day(self):
        import datetime
        r = self.create_todo("due", **{"상태": "기다림", "시작 날짜": "2026-11-03"})
        future = self.create_todo("future", **{"상태": "기다림", "시작 날짜": "2026-11-04"})
        class Clock(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                instant = cls(2026, 11, 2, 15, 0, tzinfo=datetime.timezone.utc)
                return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)
        with mock.patch("brain.record.rows.datetime.datetime", Clock), mock.patch("brain.maintain.index_refresh_warning", return_value=None):
            start = hooks.start_context(self.con, self.c)
            self.assertIn("때가 된 일: " + r["display_id"], start)
            self.assertIn(r["title"], start)
            self.assertEqual(local.get(self.con, r["page_id"])["status"], "열림")
            self.assertEqual(local.get(self.con, future["page_id"])["status"], "기다림")
            self.assertIn("때가 된 일: " + r["display_id"], hooks.start_context(self.con, self.c))
        logs = list(self.con.execute("SELECT * FROM changelog WHERE kind='기다림 날짜 도래'"))
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["page_id"], r["page_id"])
        self.assertEqual(json.loads(logs[0]["detail"])["날짜"], "2026-11-03")

    def test_wait_overdue_opens_and_due_notice_expires_next_day(self):
        r = self.create_todo("overdue", **{"상태": "기다림", "시작 날짜": "2000-01-01"})
        with mock.patch("brain.maintain.index_refresh_warning", return_value=None):
            self.assertIn("때가 된 일: " + r["display_id"], hooks.start_context(self.con, self.c))
            self.con.execute("UPDATE changelog SET detail=? WHERE kind='기다림 날짜 도래'", ('{"날짜":"2000-01-01"}',))
            self.assertNotIn("때가 된 일:", hooks.start_context(self.con, self.c))

    def test_condition_wait_count_and_ten_item_limit_always_injected(self):
        with mock.patch("brain.maintain.index_refresh_warning", return_value=None):
            self.assertIn("기다리는 일 0건(조건형)", hooks.start_context(self.con, self.c))
            for i in range(11):
                self.create_todo("cond-%02d" % i, **{"상태": "기다림", "시작 조건": "승인-%02d" % i})
            start = hooks.start_context(self.con, self.c)
            self.assertIn("기다리는 일 11건(조건형)", start)
            self.assertIn("승인-00", start)
            self.assertEqual(sum(" — 승인-" in line for line in start.splitlines()), 10)
            self.assertIn("외 1건", start)

    def test_waiting_recall_visible_open_and_review_queues_excluded(self):
        r = self.create_todo("waiting", **{"상태": "기다림", "시작 조건": "오너 승인"})
        self.assertTrue(rows.is_active(r))
        self.assertNotIn("기다림", rows.OPEN_TODO)
        self.assertIsNone(rows.find_todo(self.con, r["display_id"]))
        self.assertIsNone(rows.find_todo(self.con, r["title"]))
        self.assertEqual(extract.related_todos(self.con, r["title"]), "(없음)")
        self.assertIn(r["title"], self.run_cli("recall", "미정", "--kind", "할일"))
        self.run_cli("done", r["display_id"], "--evidence", "완료", code=1)
        self.assertEqual(local.get(self.con, r["page_id"])["status"], "기다림")
        stage_ok(self.con, "작업자")
        with mock.patch("brain.maintain.index_refresh_warning", return_value=None):
            self.assertNotIn("관문시험", "\n".join(status.summary_lines(self.con, self.c)))
        self.run_cli("review", "--no-model")
        from brain import DATA
        from brain.record import today
        from pathlib import Path
        report = (Path(DATA) / "record" / ("review-%s.md" % today())).read_text()
        self.assertNotIn("관문시험", report)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)

    def test_legacy_held_rows_remain_closed_without_migration(self):
        did, _ = local.create(self.con, "todo", {"제목": "과거 보류", "상태": HELD, "근거": "시험", "축": "미정"})
        before = local.get(self.con, did)
        self.assertFalse(rows.is_active(before))
        self.assertNotIn("과거 보류", self.run_cli("recall", "미정", "--kind", "할일"))
        self.assertIn("과거 보류", self.run_cli("recall", "미정", "--kind", "할일", "--closed"))
        with mock.patch("brain.maintain.index_refresh_warning", return_value=None):
            hooks.start_context(self.con, self.c)
        self.assertEqual(local.get(self.con, did), before)
        self.assertFalse(hasattr(rows, "HELD_TODO"))
