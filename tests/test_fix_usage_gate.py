import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tests.test_record import Base
from brain import record
from brain.record import claude, status, usage


WEEKLY = {
    "status": "allowed", "resetsAt": 1800000000, "rateLimitType": "seven_day",
    "overageStatus": "disabled", "overageDisabledReason": "disabled", "isUsingOverage": False,
    "unifiedWindows": {"seven_day": {"utilization": 0.15, "resetsAt": 1800000000, "status": "allowed"}},
}


class UsageGate(Base):
    def setUp(self):
        super().setUp()
        self.rate_file = Path(self.tmp) / "usage-last.json"
        self.c["budget"] = {"enabled": True, "five_hour_max": 60, "weekly_max": 85}
        for module, key, value in (
            (usage, "LAST", self.rate_file), (usage, "STATUSLINE", Path(self.tmp) / "statusline.json"),
            (usage, "CWD", self.tmp), (claude, "RATE_FILE", str(self.rate_file)),
            (usage, "child_env", mock.Mock(return_value={})),
        ):
            patch = mock.patch.object(module, key, value)
            patch.start()
            self.addCleanup(patch.stop)

    def fake_response(self, rate):
        self.rate_file.unlink(missing_ok=True)
        events = [{"type": "result", "is_error": False}]
        if rate is not None:
            events.insert(0, {"type": "rate_limit_event", "rate_limit_info": rate})
        return mock.patch.object(usage.subprocess, "run", return_value=mock.Mock(
            stdout="\n".join(map(json.dumps, events)), returncode=0))

    def test_weekly_only_probes_and_reads_saved_rate(self):
        now = WEEKLY["resetsAt"] - 60
        with self.fake_response(WEEKLY) as run, mock.patch.object(usage.time, "time", return_value=now):
            expected = (True, "5시간 보고 없음 · 주간 15% (직접 조회)")
            self.assertEqual(usage.gate(self.c, now=now), expected)
            cached = usage.current(now=now)
            self.assertEqual((cached["f_pct"], cached["w_pct"]), (None, 15))
            self.assertTrue(usage.gate(self.c, now=now)[0])
            run.assert_called_once()
        saved = json.loads(self.rate_file.read_text())
        self.assertIsNone(saved["f_pct"])
        self.assertEqual(saved["w_pct"], 15)
        self.rate_file.write_text(json.dumps(dict(saved, f_rst=now - 1)))
        self.assertEqual(usage.current(now=now)["w_pct"], 15)

    def test_shapes_agree_in_probe_and_midrun(self):
        for five_hour, weekly, allowed in (
            (0, None, True), (0.60, None, False), (None, 0.849, True), (None, 0.85, False),
            (0.12, 0.15, True), (0.12, 0.86, False), (0.61, 0.15, False),
            (None, None, False), ("0", -1, False),
        ):
            with self.subTest(five_hour=five_hour, weekly=weekly):
                windows = {name: {"utilization": util} for name, util in (
                    ("five_hour", five_hour), ("seven_day", weekly)) if util is not None}
                rate = {"status": "allowed", "unifiedWindows": windows}
                with self.fake_response(rate) as run:
                    self.assertEqual(usage.gate(self.c)[0], allowed)
                    self.assertEqual(usage.rate_over(self.c, rate) is None, allowed)
                    if allowed:
                        self.assertTrue(usage.gate(self.c)[0])
                        run.assert_called_once()
                saved = json.loads(self.rate_file.read_text())
                if not windows or five_hour == "0":
                    self.assertEqual((saved["f_pct"], saved["w_pct"]), (None, None))

    def test_missing_rate_and_denied_statuses(self):
        denied, window_denied, missing_status = (copy.deepcopy(WEEKLY) for _ in range(3))
        denied["status"] = "rejected"
        window_denied["unifiedWindows"]["seven_day"]["status"] = "rejected"
        del missing_status["status"]
        denied_without_windows = {"status": "rejected"}
        for rate in (None, {}, {"status": "allowed"}, denied, window_denied, missing_status, denied_without_windows):
            with self.subTest(rate=rate), self.fake_response(rate) as run:
                now = WEEKLY["resetsAt"] - 60
                with mock.patch.object(usage.time, "time", return_value=now):
                    ok, why = usage.gate(self.c, now=now)
                    self.assertFalse(ok)
                    self.assertIsNotNone(usage.rate_over(self.c, rate))
                    if rate in (denied, window_denied, missing_status, denied_without_windows):
                        self.assertIn("상태", why)
                        self.assertFalse(usage.gate(self.c, now=now)[0])
                    run.assert_called_once()
                if rate is None:
                    self.assertFalse(self.rate_file.exists())

    def test_measurement_and_status_accept_missing_window(self):
        before = {"f_pct": None, "w_pct": 15, "f_util": None, "w_util": 0.15}
        after = dict(before, w_pct=17, w_util=0.17)
        with mock.patch.object(record, "cfg", return_value=dict(self.c)), \
                mock.patch.object(usage, "probe", side_effect=(before, after)), redirect_stdout(io.StringIO()):
            measured = usage.measure(str(Path(self.tmp) / "measure-copy.db"), 0)  # 운영 설정 DB 와 다른 사본
        self.assertEqual(measured["weekly_delta_pct"], 2)
        self.assertNotIn("five_hour_delta_pct", measured)
        self.assertNotIn("five_hour_delta_util", measured)

        usage.log_call(self.con, "live", {"unifiedWindows": {"five_hour": {"utilization": 0.10}}})
        with mock.patch.object(status, "retro_progress", return_value=None):
            self.assertIn("이번 주 기록 체계 사용량", status.usage_lines(self.con, self.c)[0])
            usage.log_call(self.con, "live", WEEKLY)
            self.assertIn("이번 주 기록 체계 사용량", status.usage_lines(self.con, self.c)[0])
