"""기록 원본을 잘못 바꾸거나 잘못 확정하는 입력. 임시 DB·임시 설정만 쓴다."""
import io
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
from brain.record import __main__ as cli, local, rows
from tests.test_record import Base, mkdec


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
