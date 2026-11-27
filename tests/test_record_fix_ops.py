"""기록 체계 운영 단위 시험. 임시 DB·임시 로그만 쓴다(운영 DB·로그·노션·모델 호출 없음)."""
import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import datetime
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_record import Base, line, mk_cfg, mkdec, write_tr  # noqa: E402

from brain import conv  # noqa: E402
from brain.record import claude, hooks, local, review, rows, status, usage, worker  # noqa: E402
from brain.record.claude import ClaudeError  # noqa: E402
from brain.record.db import connect, counter, meta_get, meta_set  # noqa: E402


def hot_rate(w=0.2, f=0.1):
    return {"status": "allowed", "unifiedWindows": {
        "seven_day": {"utilization": w, "resetsAt": int(time.time()) + 86400},
        "five_hour": {"utilization": f, "resetsAt": int(time.time()) + 3600}}}


class TGuard(Base):
    """모든 claude 호출이 관문(+기록)을 지난다."""

    def setUp(self):
        super().setUp()
        self.c["budget"] = {"enabled": True, "five_hour_max": 60, "weekly_max": 85}
        claude.GUARD_C = self.c
        self.addCleanup(setattr, claude, "GUARD_C", None)

    def test_blocked_run_extract_never_calls_claude(self):
        with mock.patch.object(usage, "gate", return_value=(False, "주간 90% ≥ 85%")), \
                mock.patch.object(claude, "_run") as run:
            with self.assertRaises(ClaudeError) as e:
                claude.run_extract("p", {}, "haiku", 5, kind="review")
        run.assert_not_called()
        self.assertEqual(e.exception.kind, "사용량 예산")

    def test_call_is_logged_even_when_it_fails(self):
        ok = mock.Mock(stdout=json.dumps({"type": "result", "structured_output": {"a": 1}, "total_cost_usd": 0.001,
                                          "usage": {}, "terminal_reason": "completed"}), stderr="", returncode=0)
        bad = mock.Mock(stdout="", stderr="boom", returncode=1)
        with mock.patch.object(usage, "gate", return_value=(True, "ok")), mock.patch.object(claude, "_run", side_effect=[ok, bad]):
            claude.run_extract("p", {}, "haiku", 5, kind="review")
            with self.assertRaises(ClaudeError):
                claude.run_extract("p", {}, "haiku", 5, kind="review")
        kinds = [r[0] for r in self.con.execute("SELECT kind FROM usage_log ORDER BY id")]
        self.assertEqual(kinds, ["review", "review-실패"])

    def test_notion_relay_is_guarded(self):
        with mock.patch.object(usage, "gate", return_value=(False, "5시간 창")), mock.patch.object(claude, "_run") as run:
            with self.assertRaises(ClaudeError):
                claude.run_notion("notion-fetch", {"id": "x"}, "haiku", 5)
        run.assert_not_called()

    def test_extract_without_kind_is_not_double_gated(self):
        """작업자 추출은 호출부(worker)가 관문·기록을 한다 — kind 가 없으면 여기서 또 하지 않는다."""
        ok = mock.Mock(stdout=json.dumps({"type": "result", "structured_output": {"a": 1}, "usage": {}}), stderr="", returncode=0)
        with mock.patch.object(usage, "gate") as g, mock.patch.object(claude, "_run", return_value=ok):
            claude.run_extract("p", {}, "haiku", 5)
        g.assert_not_called()
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM usage_log").fetchone()[0], 0)

    def test_send_creates_stops_before_marking_sent(self):
        from brain.record import send
        self.con.execute("""INSERT INTO queue(req_key,op,db,target,payload,status,created_at,updated_at)
          VALUES('k1','create','knowledge','ds',?,'대기','t','t')""", (json.dumps({"props": {"제목": "x"}, "content": ""}),))
        with mock.patch.object(usage, "gate", return_value=(False, "막힘")), mock.patch.object(send, "create_pages") as cp:
            self.assertEqual(send.send_creates(self.con, self.c, []), (0, 0))
        cp.assert_not_called()
        self.assertEqual(self.con.execute("SELECT status FROM queue").fetchone()[0], "대기")  # '보냄'으로 안 바뀜


class TGate(Base):
    def test_stale_usage_probes_and_unknown_blocks(self):
        b = {"enabled": True, "five_hour_max": 60, "weekly_max": 85}
        c = dict(self.c, budget=b)
        fresh = {"f_pct": 10, "w_pct": 20, "src": "직접 조회", "saved_at": 1}
        with mock.patch.object(usage, "current", return_value=None):
            self.assertTrue(usage.gate(c, probe_fn=lambda: fresh)[0])
            ok, why = usage.gate(c, probe_fn=lambda: None)
            self.assertFalse(ok)
            self.assertIn("확인 실패", why)

    def test_rate_over_checks_weekly_too(self):
        c = dict(self.c, budget={"enabled": True, "five_hour_max": 60, "weekly_max": 85})
        self.assertIsNone(usage.rate_over(c, hot_rate(0.5, 0.5)))
        self.assertIn("주간", usage.rate_over(c, hot_rate(0.86, 0.1)))
        self.assertIn("5시간", usage.rate_over(c, hot_rate(0.1, 0.7)))

    def test_worker_midrun_stops_on_weekly(self):
        from brain.record import extract
        c = dict(self.c, since=None, budget={"enabled": True, "five_hour_max": 60, "weekly_max": 85})
        for i in range(2):
            write_tr(self.tmp, "w%d.jsonl" % i, [line("u%d" % i, "user", "결정 내용 " * 100, sid="S%d" % i,
                                                     ts="2026-10-12T0%d:00:00Z" % (i + 1))], proj="-Users-x-p%d" % i)
        os.utime(os.path.join(self.tmp, "projects", "-Users-x-p0", "w0.jsonl"), (time.time() - 3600,) * 2)
        os.utime(os.path.join(self.tmp, "projects", "-Users-x-p1", "w1.jsonl"), (time.time() - 3600,) * 2)
        calls = []

        def fake(*a, **k):
            calls.append(1)
            return {"items": [], "unresolved": []}, {"cost": 0, "in_tokens": 1, "out_tokens": 1, "rate": hot_rate(0.9, 0.1)}
        meta_set(self.con, "since", "2026-10-01T00:00:00Z")
        with mock.patch.object(usage, "current", return_value={"f_pct": 10, "w_pct": 10, "src": "x"}), \
                mock.patch("brain.record.extract.run_extract", fake):
            r = worker.run(c, no_sync=True)
        self.assertEqual(len(calls), 1)  # 첫 구간 뒤 주간 90% 를 보고 멈춤
        self.assertIn("주간", r["backlog"])

    def test_worker_skips_gate_and_probe_when_nothing_to_extract(self):
        c = dict(self.c, budget={"enabled": True, "five_hour_max": 60, "weekly_max": 85})
        with mock.patch.object(usage, "probe") as pr:
            worker.run(c, no_sync=True)
        pr.assert_not_called()  # 새 구간이 없으면 모델 호출 0 (probe 포함)


class TWeekWindow(Base):
    def test_window_is_by_now_not_by_last_row(self):
        old = {"unifiedWindows": {"seven_day": {"utilization": 0.9, "resetsAt": 1000}, "five_hour": {"utilization": 0.1}}}
        for w in (0.80, 0.85, 0.90):
            old["unifiedWindows"]["seven_day"]["utilization"] = w
            usage.log_call(self.con, "retro", old)
        u = usage.week_usage(self.con, self.c, now=5000)  # 창 마감(1000)이 지난 뒤 = 새 주
        self.assertEqual((u["retro"]["calls"], u["retro"]["used"], u["live"]["used"]), (0, 0.0, 0.0))
        self.assertEqual(u["window_reset"], None)
        usage.log_call(self.con, "retro", {"unifiedWindows": {"seven_day": {"utilization": 0.02, "resetsAt": 9000}}})
        self.assertEqual(usage.week_usage(self.con, self.c, now=5000)["retro"]["calls"], 1)  # 새 창의 기록만

    def test_other_kinds_count_measured_only(self):
        for k in ("live", "review", "review-실패"):
            usage.log_call(self.con, k, hot_rate(0.2))
        u = usage.week_usage(self.con, self.c)
        self.assertEqual((u["live"]["calls"], u["other"]["calls"], u["other"]["estimate"]), (1, 2, 0.0))

    def test_failed_live_retro_count_in_their_share(self):
        for k in ("live-실패", "retro-실패", "retro-실패", "probe", "probe-실패"):
            usage.log_call(self.con, k, hot_rate(0.2))
        u = usage.week_usage(self.con, self.c)
        self.assertEqual((u["live"]["calls"], u["retro"]["calls"], u["other"]["calls"]), (1, 2, 2))

    def test_retro_gate_passes_logged_probe(self):
        night = time.mktime(time.strptime("2026-10-13 03:00", "%Y-%m-%d %H:%M"))
        c = dict(self.c, budget={"enabled": False}, retro_run={"weekly_cap_pct": 10})
        sentinel = object()
        with mock.patch.object(claude, "logged_probe", return_value=sentinel) as lp, \
                mock.patch.object(usage, "gate", return_value=(True, "ok")) as g:
            usage.retro_gate(self.con, c, now=night)
        lp.assert_called_once_with(c)
        self.assertIs(g.call_args.kwargs["probe_fn"], sentinel)


class TFailures(Base):
    """실패가 상태·카운터에 남고 status 첫 줄에 보인다."""

    def test_hook_failure_recorded_and_shown_first(self):
        hooks.record_failure("prompt", RuntimeError("Read-only file system"), self.c)
        self.assertEqual(counter(self.con, time.strftime("%Y-%m-%d"), "hook_fail"), 1)
        lines = status.summary_lines(self.con, self.c)
        self.assertTrue(lines[0].startswith("⚠ 실패 기록: 훅 실패 오늘 1"), lines[0])
        self.assertIn("prompt", lines[0])
        with open(self.c["log"], encoding="utf-8") as lf:
            self.assertIn("실패", lf.read())  # 임시 로그에만

    def test_hook_failure_with_unreachable_db_never_raises(self):
        c = dict(self.c, db="/nonexistent-dir/x/y.db")
        hooks.record_failure("session-start", RuntimeError("x"), c)  # 예외 없음

    def test_conv_index_failure_keeps_retrying_and_is_visible(self):
        c = dict(self.c, night_hours=[0, 24], conv_embed=False)
        with mock.patch("brain.conv.build", side_effect=OSError("disk")), \
                mock.patch("brain.record.github.sync_github", return_value={"실패": 0}):
            r = worker.run(c)
        self.assertIn("disk", r["conv_index_error"])
        self.assertIsNone(meta_get(self.con, "last_conv_sync"))  # 성공 표시 안 함 → 다음 회차에 다시
        self.assertIsNotNone(meta_get(self.con, "last_sync"))    # 다른 야간 일은 반복하지 않는다
        self.assertEqual(counter(self.con, time.strftime("%Y-%m-%d"), "conv_index_fail"), 1)
        self.assertIn("대화 색인 실패", status.summary_lines(self.con, c)[0])
        with mock.patch("brain.conv.build", return_value={"pieces": 3, "messages": 2}):
            worker.run(c)
        self.assertIsNotNone(meta_get(self.con, "last_conv_sync"))
        self.assertNotIn("✗", " ".join(x for x in status.summary_lines(self.con, c) if x.startswith("작업자 단계")).split("대화 색인")[-1][:3])


class TNight(Base):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.c = mk_cfg(self.tmp)
        self.con = connect(self.c["db"])
        self.addCleanup(self.con.close)

    def test_in_night_window_and_wrap(self):
        t = lambda h: time.mktime(time.strptime("2026-10-13 %02d:30" % h, "%Y-%m-%d %H:%M"))  # noqa: E731
        self.assertTrue(worker.in_night({}, t(3)))
        self.assertFalse(worker.in_night({}, t(12)))
        self.assertTrue(worker.in_night({"night_hours": [23, 5]}, t(23)))
        self.assertTrue(worker.in_night({"night_hours": [23, 5]}, t(2)))
        self.assertFalse(worker.in_night({"night_hours": [23, 5]}, t(12)))

    def test_daytime_run_skips_night_jobs_then_runs_at_night(self):
        c = dict(self.c, conv_embed=False)
        meta_set(self.con, "last_sync", "2026-10-12T03:00:00Z")
        meta_set(self.con, "last_conv_sync", "2026-10-12T03:00:00Z")
        with mock.patch("brain.record.github.sync_github", return_value={"실패": 0}) as gh, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}) as cb:
            with mock.patch("time.time", return_value=datetime.datetime(2026, 10, 13, 12).timestamp()):
                worker.run(c)
            gh.assert_not_called()
            cb.assert_not_called()
            self.assertEqual(meta_get(self.con, "last_sync"), "2026-10-12T03:00:00Z")
            with mock.patch("time.time", return_value=datetime.datetime(2026, 10, 14, 1).timestamp()):
                worker.run(c)
            gh.assert_called_once()
            cb.assert_called_once()

    def test_nightly_stages_run_once_in_each_of_fourteen_windows(self):
        for lo, hi in ((1, 6), (23, 4)):
            with self.subTest(night_hours=[lo, hi]):
                with tempfile.TemporaryDirectory(dir=tests.TEST_ROOT) as td:
                    self._check_fourteen_windows(mk_cfg(td), lo, hi)

    def _check_fourteen_windows(self, c, lo, hi):
        c.update(night_hours=[lo, hi], llm_extract=False, vectors=True, conv_embed=True)
        start = datetime.datetime(2026, 10, 13, lo)
        expected = {"github": 1, "publish": 1, "backup": 1, "conv": 1, "embed": 1, "vectors": 1}
        with mock.patch("time.time") as clock, mock.patch.object(worker, "now_iso") as stamp, \
                mock.patch("brain.load_config", return_value={}), \
                mock.patch("brain.record.github.sync_github", return_value={"실패": 0}) as gh, \
                mock.patch("brain.record.send.publish_verified", return_value={}) as publish, \
                mock.patch("brain.record.backup.make", return_value=("backup", {"counts": {}})) as backup, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}) as conv_build, \
                mock.patch("brain.indexer.embed_documents", return_value={"new": 0, "pending": 0}), \
                mock.patch("brain.record.semantic.drain_night", return_value={"new": 0, "pending": 0}) as embed, \
                mock.patch("brain.record.vectors.sync_records", return_value={}) as vectors:
            for day in range(14):
                for job in (gh, publish, backup, conv_build, embed, vectors):
                    job.reset_mock()
                for tick in range(48):
                    current = start + datetime.timedelta(days=day, minutes=30 * tick)
                    clock.return_value = current.timestamp()
                    stamp.return_value = datetime.datetime.fromtimestamp(
                        clock.return_value, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    worker.run(c)
                self.assertEqual(dict(github=gh.call_count, publish=publish.call_count, backup=backup.call_count,
                                      conv=conv_build.call_count, embed=embed.call_count,
                                      vectors=vectors.call_count - 2 * 48), expected, current.date())

    def test_night_retries_failed_stages_across_midnight(self):
        c = dict(self.c, night_hours=[23, 4], llm_extract=False, vectors=True)
        old_sync = "2026-10-12T03:00:00Z"
        meta_set(self.con, "last_sync", old_sync)
        with mock.patch("time.time") as clock, mock.patch.object(worker, "now_iso") as stamp, \
                mock.patch("brain.load_config", return_value={}), \
                mock.patch("brain.record.github.sync_github", side_effect=[{"실패": 1}, {"실패": 0}]) as gh, \
                mock.patch("brain.record.send.publish_verified", return_value={}) as publish, \
                mock.patch("brain.record.backup.make", side_effect=[OSError("disk"), ("backup", {"counts": {}})]) as backup, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}) as conv_build, \
                mock.patch("brain.record.vectors.sync_records", side_effect=[{}, {}, OSError("vectors")] + [{}] * 5) as vectors:
            def tick(hour, minute):
                day = 13 if hour == 23 else 14
                clock.return_value = datetime.datetime(2026, 10, day, hour, minute).timestamp()
                stamp.return_value = datetime.datetime.fromtimestamp(
                    clock.return_value, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                return worker.run(c)

            tick(23, 30)
            self.assertEqual(meta_get(self.con, "last_sync"), old_sync)
            self.assertEqual(meta_get(self.con, "last_run"), stamp.return_value)
            failures = {r["stage"]: r["detail"] for r in self.con.execute(
                "SELECT stage, detail FROM worker_state WHERE err_kind IS NOT NULL")}
            self.assertIn("disk", failures["백업"])
            self.assertIn("조회 실패", failures["GitHub"])
            self.assertIn("기록 벡터", failures)
            tick(0, 0)
            self.assertEqual(meta_get(self.con, "last_sync"), stamp.return_value)
            finished = stamp.return_value
            tick(0, 30)
            self.assertEqual(meta_get(self.con, "last_sync"), finished)
            self.assertEqual(meta_get(self.con, "last_run"), stamp.return_value)
            self.assertEqual((gh.call_count, publish.call_count, backup.call_count, conv_build.call_count,
                              vectors.call_count), (2, 1, 2, 1, 8))
            self.assertEqual(backup.call_args.kwargs.get("day"), "2026-10-13")

    def test_semantic_tick_error_does_not_complete_the_night(self):
        c = dict(self.c, night_hours=[0, 24], llm_extract=False, vectors=True, semantic_tick=True)
        interval = {"reason": "interval"}
        with mock.patch("brain.load_config", return_value={}), \
                mock.patch("brain.record.github.sync_github", return_value={"실패": 0}) as gh, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}), \
                mock.patch("brain.record.semantic.tick", side_effect=[
                    {"error": "TimeoutError"}, interval, interval, {"new": 1}, interval, interval]):
            worker.run(c, send=False)
            self.assertIsNone(meta_get(self.con, "last_sync"))
            error = self.con.execute("SELECT detail FROM worker_state WHERE stage='기록 벡터'").fetchone()
            self.assertEqual(error["detail"], "TimeoutError")
            worker.run(c, send=False)
        gh.assert_called_once()
        self.assertIsNotNone(meta_get(self.con, "last_sync"))

    def test_night_publish_retries_until_the_queue_is_resolved(self):
        c = dict(self.c, night_hours=[0, 24], llm_extract=False)
        self.con.execute("INSERT INTO queue(req_key, op, status) VALUES('pub:KNW-1', 'create', '대기')")
        with mock.patch("brain.record.github.sync_github", return_value={"실패": 0}) as gh, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}), \
                mock.patch("brain.record.send.publish_verified", return_value={}) as publish, \
                mock.patch("brain.record.send.send_creates", side_effect=[(0, 0), (0, 1)] + [(0, 0)] * 4):
            worker.run(c)
            self.assertIsNone(meta_get(self.con, "last_sync"))
            failure = self.con.execute("SELECT err_kind FROM worker_state WHERE stage='지식 발행'").fetchone()
            self.assertEqual(failure["err_kind"], "노션")
            worker.run(c)
            self.assertIsNone(meta_get(self.con, "last_sync"))
            self.con.execute("UPDATE queue SET status='완료' WHERE req_key='pub:KNW-1'")
            worker.run(c)
        gh.assert_called_once()
        self.assertEqual(publish.call_count, 3)
        self.assertIsNotNone(meta_get(self.con, "last_sync"))


class TOrder(unittest.TestCase):
    def test_same_session_keeps_id_order_live_first(self):
        mk = lambda i, s, r: {"id": i, "session_id": s, "_retro": r}  # noqa: E731
        segs = [mk(1, "A", True), mk(2, "B", False), mk(3, "A", False), mk(4, "C", True), mk(5, "B", False)]
        order = [s["id"] for s in worker.order_segments(segs)]
        self.assertEqual(order, [2, 5, 1, 3, 4])  # 순수 라이브(B) 먼저, A 는 경계 세션이라 1→3 순서 유지
        self.assertLess(order.index(1), order.index(3))


class TRequestion(Base):
    def test_only_earlier_decisions_and_title_coverage(self):
        for i in range(40):  # 실제 원본 규모 비슷하게(BM25 idf)
            mkdec(self.con, "DEC-%d" % (100 + i), {"제목": "다른 결정 %d 화면 색" % i, "상태": "유효", "축": "ACME", "내용": "색 %d" % i,
                                                  "date:날짜:start": "2026-09-01"})
        mkdec(self.con, "DEC-1", {"제목": "폴더 이름은 Demotool", "상태": "유효", "축": "ACME", "내용": "폴더 이름 Demotool 로 한다",
                                  "date:날짜:start": "2026-10-01"})
        mkdec(self.con, "DEC-2", {"제목": "배포 순서 확정", "상태": "유효", "축": "ACME", "내용": "배포 순서는 dev 먼저",
                                  "date:날짜:start": "2026-10-10"})
        q = {"quote": "폴더 이름은 Demotool 로 할까요 아니면 다른 이름을 쓸까요 폴더 이름 정해야 합니다", "ts": "2026-10-05T00:00:00Z"}
        self.assertEqual(rows.requestion_check(self.con, q)["display_id"], "DEC-1")
        self.assertIsNone(rows.requestion_check(self.con, dict(q, ts="2026-09-30T00:00:00Z")))  # 결정보다 앞선 질문
        q2 = {"quote": "배포 순서를 어떻게 할까요 dev 먼저 하고 나서 폴더 정리도 할까요", "ts": "2026-10-05T00:00:00Z"}
        self.assertIsNone(rows.requestion_check(self.con, q2))  # DEC-2 는 질문 뒤에 나온 결정
        q3 = {"quote": "긴 질문 " + "이것저것 여러 가지를 한꺼번에 묻는 내용 " * 20 + " 폴더 에 대해", "ts": "2026-10-05T00:00:00Z"}
        self.assertIsNone(rows.requestion_check(self.con, q3))  # 제목 낱말 대부분이 안 나오면 점수가 높아도 아님


class TReviewC3(Base):
    def _draft(self, did, judged):
        p = {"제목": did, "종류": "TIL", "검증": "초안", "근거": "시험"}
        pid, _ = local.create(self.con, "knowledge", p, "", display_id=did)
        if judged:
            local.update(self.con, pid, {"주간 검토 판정": "반려: 원문 없음"}, "t")
            self.con.execute("UPDATE records SET props=json_set(props,'$._judged_at',?) WHERE page_id=?", ("9999", pid))
        return pid

    def test_rejected_do_not_block_new_drafts(self):
        for i in range(3):
            self._draft("KNW-%d" % (10 + i), True)
        new = self._draft("KNW-20", False)
        seen = []

        def fake(prompt, schema, model, timeout, **k):
            seen.append(prompt)
            return {"results": [{"id": new, "verdict": "검증됨", "reason": "ok"}]}, {"cost": 0}
        with mock.patch.object(review, "_run_extract", fake):
            st = review.judge_notes(self.con, self.c, [], limit=3)
        self.assertEqual(st["want"], 1)  # LIMIT 3 이어도 반려 3건을 먼저 빼고 새 초안을 본다
        self.assertEqual(st["검증됨"], 1)

    def test_missed_message_with_one_saved_row_is_still_reviewed_and_cursor_saved(self):
        write_tr(self.tmp, "a.jsonl", [line("m1", "user", "A 는 이렇게 하고 B 는 저렇게 하자", ts="2026-10-12T01:00:00Z"),
                                       line("m2", "user", "다음 건 이렇게 하자 정말로", ts="2026-10-12T02:00:00Z")])
        self.collect_all()
        mkdec(self.con, "DEC-1", {"제목": "A 는 이렇게", "상태": "유효", "축": "ACME", "내용": "A"})
        self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,status,created_at) VALUES('K1','결정','m1','행됨','t')")
        self.con.execute("UPDATE records SET record_key='K1' WHERE page_id='DEC-1'")
        got = []

        def fake(prompt, schema, model, timeout, **k):
            got.append(prompt)
            return {"results": [{"msg": "o1", "missed": True, "kind": "결정", "title": "B 는 저렇게", "content": "B", "quote": "B 는 저렇게 하자"},
                                {"msg": "o2", "missed": False}]}, {"cost": 0}
        with mock.patch.object(review, "_run_extract", fake):
            st = review.find_missed(self.con, self.c, [], days=3650, limit=120)
        self.assertEqual(st["messages"], 2)  # m1(행 1개 이미 있음)도 검토 대상
        self.assertIn("DEC-1", got[0])       # 이미 이어진 행을 '기록된 것'으로 보여 준다
        self.assertEqual(st["missed"], 1)
        self.assertEqual(meta_get(self.con, review.MISSED_CURSOR), "2026-10-12T02:00:00Z")
        with mock.patch.object(review, "_run_extract", fake):
            st2 = review.find_missed(self.con, self.c, [], days=3650, limit=120)
        self.assertEqual(st2["messages"], 0)  # 이어보기: 본 메시지는 다시 안 본다


class TReviewC2(Base):
    def _setup(self, quote_in_text=True):
        write_tr(self.tmp, "a.jsonl", [line("a0", "assistant", "이렇게 할까요?", ts="2026-10-12T00:59:00Z"),
                                       line("m1", "user", "응 앞으로 커밋은 한 줄로만 쓰자", ts="2026-10-12T01:00:00Z")])
        self.collect_all()
        pid = mkdec(self.con, "DEC-5", {"제목": "커밋 한 줄", "상태": "미확정", "축": "전역", "내용": "커밋은 한 줄", "검토": "확인 필요",
                                        "검토 담당": "주간 검토", "검토 사유": "원문 대조 필요"})
        self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,session_id,status,created_at) VALUES('K5','결정','m1','S1','행됨','t')")
        self.con.execute("UPDATE records SET record_key='K5' WHERE page_id='DEC-5'")
        return pid

    def _fake(self, verdict, quote=""):
        def f(prompt, schema, model, timeout, **k):
            return {"results": [{"id": "DEC-5", "verdict": verdict, "quote": quote, "reason": "사유"}]}, {"cost": 0}
        return f

    def test_valid_needs_real_owner_quote(self):
        self._setup()
        with mock.patch.object(review, "_run_extract", self._fake("유효", "커밋은 한 줄로만 쓰자")):
            st = review.judge_pending(self.con, self.c, [])
        r = local.get(self.con, "DEC-5")
        self.assertEqual((st["유효"], r["status"], r["review"]), (1, "유효", None))  # 검토 칸 비움
        with mock.patch.object(review, "_run_extract", self._fake("유효", "커밋은 한 줄로만 쓰자")):
            self.assertEqual(review.judge_pending(self.con, self.c, [])["want"], 0)  # 처리된 행은 다시 안 봄

    def test_valid_with_fabricated_quote_goes_to_hub(self):
        self._setup()
        with mock.patch.object(review, "_run_extract", self._fake("유효", "원문에 없는 문장입니다")):
            st = review.judge_pending(self.con, self.c, [])
        r = local.get(self.con, "DEC-5")
        self.assertEqual((st["허브 몫"], r["status"], r["review_owner"]), (1, "미확정", "허브"))

    def test_withdraw_marks_retracted(self):
        self._setup()
        with mock.patch.object(review, "_run_extract", self._fake("철회")):
            review.judge_pending(self.con, self.c, [])
        r = local.get(self.con, "DEC-5")
        self.assertEqual(r["status"], "철회됨")
        self.assertIn("철회 근거", json.loads(r["props"]))

    def test_no_source_goes_to_hub_without_model(self):
        mkdec(self.con, "DEC-6", {"제목": "옛 행", "상태": "미확정", "축": "전역", "내용": "x", "검토": "확인 필요", "검토 담당": "주간 검토"})
        with mock.patch.object(review, "_run_extract", side_effect=AssertionError("모델 호출 금지")):
            st = review.judge_pending(self.con, self.c, [])
        self.assertEqual((st["허브 몫"], local.get(self.con, "DEC-6")["review_owner"]), (1, "허브"))

    def test_limit_and_resume(self):
        for i in range(3):
            mkdec(self.con, "DEC-%d" % (10 + i), {"제목": "옛 %d" % i, "상태": "미확정", "축": "전역", "내용": "x", "검토": "확인 필요",
                                                  "검토 담당": "주간 검토"})
        self.assertEqual(review.judge_pending(self.con, self.c, [], limit=2)["want"], 2)
        self.assertEqual(review.judge_pending(self.con, self.c, [], limit=2)["want"], 1)  # 이어서 남은 1건

    def test_axis_judging_sets_axis_and_clears_reason(self):
        pid = self._setup()
        self.con.execute("UPDATE records SET axis='미정' WHERE page_id=?", (pid,))
        local.update(self.con, pid, {"축": "미정", "검토 사유": "축 판정 안 됨(x)"}, "t")

        def f(prompt, schema, model, timeout, **k):
            self.assertIn("전역", prompt)
            return {"results": [{"id": "DEC-5", "axis": "전역", "reason": "작업 규칙"}]}, {"cost": 0}
        with mock.patch.object(review, "_run_extract", f):
            st = review.judge_axes(self.con, self.c, [])
        r = local.get(self.con, "DEC-5")
        self.assertEqual((st["정함"], r["axis"]), (1, "전역"))
        self.assertNotIn("축 판정 안 됨", json.loads(r["props"]).get("검토 사유") or "")

    def test_review_run_uses_gate(self):
        with mock.patch.object(usage, "gate", return_value=(False, "막힘")):
            self.assertEqual(review.run(self.con, self.c), {"budget": "막힘"})


class TFreshAndCe(unittest.TestCase):
    def test_fresh_results_finds_messages_added_after_index(self):
        tmp = tempfile.mkdtemp()
        f = write_tr(tmp, "a.jsonl", [line("old1", "user", "오래된 배포 이야기", ts="2026-10-01T00:00:00Z")])
        out = os.path.join(tmp, "conv")
        conv.build(days=None, out_dir=out, files=[f])
        with open(f, "a", encoding="utf-8") as fh:  # 색인 뒤에 새 대화가 붙음
            fh.write(line("new1", "user", "방금 정한 재정렬 서버 정책 이야기", ts="2026-10-13T00:00:00Z"))
        cp = conv.Corpus(out)
        self.assertEqual(conv.fresh_results("재정렬 서버 정책", cp, files=[f])[0]["uuid"], "new1")
        self.assertEqual(conv.fresh_results("오래된 배포", cp, files=[f]), [])  # 색인에 있는 건 보완 대상 아님
        self.assertEqual(conv.fresh_results("재정렬 서버", cp), [])  # 운영 색인이 아니면 건드리지 않음

    def test_merge_fresh_inserts_hit(self):
        main = [{"uuid": "a"}, {"uuid": "b"}, {"uuid": "c"}]
        got = conv.merge_fresh(main, [{"uuid": "n"}], 3)
        self.assertIn("n", [r["uuid"] for r in got])  # 당일 보완 1위는 상위 k 안에 든다
        self.assertEqual(conv.merge_fresh(main, [], 2), main[:2])

    def test_deep_search_default_has_no_reranker_and_stops_what_it_started(self):
        rs = [{"uuid": "a", "text": "x", "role": "user"}, {"uuid": "b", "text": "y", "role": "user"}]
        with mock.patch.object(conv, "search", return_value=rs), mock.patch.object(conv, "ce_rerank") as ce, \
                mock.patch.object(conv, "ce_server_stop") as stop:
            conv.deep_search("q", 2, corpus=object(), cfg={})
        ce.assert_not_called()
        stop.assert_not_called()
        with mock.patch.object(conv, "search", return_value=rs), mock.patch.object(conv, "ce_alive", return_value=False), \
                mock.patch.object(conv, "ce_rerank", return_value=rs) as ce, mock.patch.object(conv, "ce_server_stop") as stop:
            conv.deep_search("q", 2, corpus=object(), cfg={}, ce=True)
        ce.assert_called_once()
        stop.assert_not_called()  # 재정렬 모의 호출은 서버를 띄우지 않는다.
        with mock.patch.object(conv, "search", return_value=rs), mock.patch.object(conv, "ce_alive", return_value=True), \
                mock.patch.object(conv, "ce_rerank", return_value=rs), mock.patch.object(conv, "ce_server_stop") as stop:
            conv.deep_search("q", 2, corpus=object(), cfg={}, ce=True)
        stop.assert_not_called()  # 이미 떠 있던 건 안 내림


if __name__ == "__main__":
    unittest.main()
