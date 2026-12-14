import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from unittest import mock, skipUnless

from brain.record import cfggit, collect, send, worker
from brain.record.__main__ import _worker_exit_code
from brain.record.db import connect, meta_get, meta_set, stage_err
from tests.test_record import Base, SINCE, line, rp, write_tr

STAMP = "2026-10-13T15:00:00.000Z"
OPS = Path(__file__).resolve().parents[1] / "ops"


class PipelineB(Base):
    def test_night_deadline_resumes_unfinished_stages_after_midnight(self):
        c = dict(self.c, night_hours=[23, 4], run_max_sec=10, llm_extract=False)
        started = datetime.datetime(2026, 10, 13, 23, 30).timestamp()
        with mock.patch("time.time", return_value=started) as clock, \
                mock.patch("brain.record.github.sync_github") as github, \
                mock.patch("brain.record.send.publish_verified", return_value={}) as publish, \
                mock.patch("brain.record.backup.make", return_value=("backup", {"counts": {}})) as backup, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}) as conv:
            def slow_github(*args):
                clock.return_value = started + 11
                return {"실패": 0}

            github.side_effect = slow_github
            worker.run(c)
            self.assertEqual(meta_get(self.con, "night_github"), "2026-10-13")
            for job, fn in (("publish", publish), ("backup", backup), ("conv", conv)):
                fn.assert_not_called()
                self.assertIsNone(meta_get(self.con, "night_" + job))
            self.assertIsNone(meta_get(self.con, "last_sync_night"))
            clock.return_value = started + 1800
            worker.run(c)
            github.assert_called_once()
            for job, fn in (("publish", publish), ("backup", backup), ("conv", conv)):
                fn.assert_called_once()
                self.assertEqual(meta_get(self.con, "night_" + job), "2026-10-13")
            self.assertEqual(meta_get(self.con, "last_sync_night"), "2026-10-13")

    def test_daytime_semantic_success_clears_vector_error(self):
        c = dict(self.c, night_hours=[1, 6], llm_extract=False, semantic_tick=True)
        stage_err(self.con, "기록 벡터", "변환", "이전 오류")
        noon = datetime.datetime(2026, 10, 13, 12).timestamp()
        with mock.patch("time.time", return_value=noon), \
                mock.patch("brain.load_config", return_value={}), \
                mock.patch("brain.record.semantic.tick", side_effect=[{"new": 1}, {"reason": "interval"}]):
            worker.run(c, send=False)
        state = self.con.execute("SELECT last_ok, err_kind FROM worker_state WHERE stage='기록 벡터'").fetchone()
        self.assertIsNotNone(state["last_ok"])
        self.assertIsNone(state["err_kind"])
        self.assertIsNone(meta_get(self.con, "night_vectors"))

    def test_unexpected_extraction_error_leaves_rows_send_and_backup_running(self):
        c = dict(self.c, night_hours=[1, 6], since=SINCE)
        night = datetime.datetime(2026, 10, 13, 2).timestamp()
        write_tr(self.tmp, "extract.jsonl", [line("u", "user", "오너 발화 " * 300)])
        with mock.patch("time.time", return_value=night), \
                mock.patch.object(worker, "now_iso", return_value=STAMP), \
                mock.patch("brain.record.db.now_iso", return_value=STAMP), \
                mock.patch("brain.record.extract.extract_segment", side_effect=sqlite3.OperationalError("쓰기 잠김")), \
                mock.patch("brain.record.rows.plan_rows", return_value={}) as rows, \
                mock.patch("brain.record.send.send_creates", return_value=(0, 0)) as sender, \
                mock.patch("brain.record.send.publish_verified", return_value={}), \
                mock.patch("brain.record.github.sync_github", return_value={"실패": 0}), \
                mock.patch("brain.record.backup.make", return_value=("backup", {"counts": {}})) as backup, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}):
            result = worker.run(c)
        rows.assert_called_once()
        self.assertGreaterEqual(sender.call_count, 1)
        backup.assert_called_once()
        state = self.con.execute("SELECT err_kind, detail FROM worker_state WHERE stage='추출'").fetchone()
        self.assertEqual(state["err_kind"], "작업자")
        self.assertIn("쓰기 잠김", state["detail"])
        self.assertEqual(_worker_exit_code(c, result, STAMP), 1)
        self.assertIsNone(meta_get(self.con, "run_open"))

    def test_collect_counts_non_object_json_and_keeps_following_messages(self):
        path = write_tr(self.tmp, "mixed.jsonl", [
            line("before", "user", "앞"), '[]\n', '"문자열"\n', 'null\n', '12\n', 'false\n',
            line("after", "assistant", "뒤")])
        self.assertEqual(collect.collect(self.con, self.c, SINCE), (2, 5, [(path, 5)]))
        self.assertEqual(collect.collect(self.con, self.c, SINCE), (0, 0, []))
        self.assertEqual(self.con.execute("SELECT parse_errors FROM files WHERE path=?", (path,)).fetchone()[0], 5)

    def test_segments_and_context_belong_to_their_session(self):
        write_tr(self.tmp, "sessions.jsonl", [line("a1", "user", "가" * 20, sid="A"),
                                             line("b1", "user", "나" * 20, sid="B"),
                                             line("a2", "assistant", "다" * 20, sid="A")])
        self.collect_all()
        write_tr(self.tmp, "sessions.jsonl", [line("b2", "assistant", "라" * 20, sid="B")])
        self.collect_all()
        sessions = {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}
        seen = set()
        for seg in self.con.execute("SELECT session_id, units, context FROM segments ORDER BY id"):
            units, context = json.loads(seg["units"]), json.loads(seg["context"])
            seen.update(u["uuid"] for u in units)
            for u in units + context:
                self.assertEqual(sessions[u["uuid"]], seg["session_id"])
            if units[0]["uuid"] == "b2":
                self.assertEqual([u["uuid"] for u in context], ["b1"])
        self.assertEqual(seen, set(sessions))

    def test_budget_precheck_does_not_reread_the_same_retro_units(self):
        self.c.update(retro_run={"enabled": False})
        meta_set(self.con, "since", SINCE)
        for n in range(20):
            status = "차단" if n == 0 else "대기"
            units = json.dumps([{"ts": "2026-09-01T00:00:00Z" if n == 0 else "2026-10-02T00:00:00Z"}])
            self.con.execute("INSERT INTO segments(session_id,units,status) VALUES('A',?,?)", (units, status))
        statements = []
        run_con = connect(self.c["db"])
        run_con.set_trace_callback(statements.append)
        with mock.patch.object(worker, "connect", return_value=run_con), \
                mock.patch("brain.record.usage.gate") as gate, \
                mock.patch("brain.record.extract.extract_segment") as extract:
            result = worker.run(self.c, no_sync=True, send=False)
        gate.assert_not_called()
        extract.assert_not_called()
        self.assertEqual(result["held_order"], 19)
        self.assertEqual(sum("SELECT units FROM segments WHERE id=" in sql for sql in statements), 0)


class ConfigGitB(Base):
    def setUp(self):
        super().setUp()
        self.d = Path(self.c["config_git"]["dir"])
        (self.d / "hooks").mkdir(parents=True)
        (self.d / "settings.json").write_text("{}\n")
        self.author = self.c["config_git"]["author"]
        dates = mock.patch.dict(os.environ, {"GIT_AUTHOR_DATE": STAMP, "GIT_COMMITTER_DATE": STAMP})
        dates.start()
        self.addCleanup(dates.stop)
        stamp = mock.patch.object(cfggit, "now_iso", return_value=STAMP)
        stamp.start()
        self.addCleanup(stamp.stop)
        cfggit.init_repo(str(self.d), self.author)
        self.ids = send.allow_ids(self.con, self.c)

    def test_replays_missing_config_row_then_records_new_commit_once(self):
        (self.d / "settings.json").write_text('{"theme":"dark"}\n')
        with mock.patch("brain.record.rows.enqueue", side_effect=sqlite3.OperationalError("잠김")):
            with self.assertRaises(sqlite3.OperationalError):
                cfggit.run(self.con, self.c, self.ids)
        lost = cfggit.git(str(self.d), "rev-parse", "HEAD").strip()
        self.assertIsNone(rp(self.con, "cfg:" + lost[:20]))
        cfggit.run(self.con, self.c, self.ids)
        self.assertEqual(rp(self.con, "cfg:" + lost[:20])["종류"], "설정 변경")

        (self.d / "settings.json").write_text('{"theme":"light"}\n')
        current = cfggit.run(self.con, self.c, self.ids)["commit"]
        self.assertNotEqual(lost, current)
        self.assertIsNotNone(rp(self.con, "cfg:" + current[:20]))
        cfggit.run(self.con, self.c, self.ids)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 2)

    def test_secret_screen_checks_large_diffs_and_logs_excluded_only_run(self):
        sample = "fixture ghp_" + "a" * 36
        (self.d / "hooks" / "large input.txt").write_text("#" * 2_000_000 + "\n" + sample + "\n")
        r = cfggit.run(self.con, self.c, self.ids)
        self.assertIsNone(r["commit"])
        self.assertEqual(r["excluded"], ["hooks/large input.txt"])
        logged = Path(self.c["log"]).read_text()
        self.assertIn("hooks/large input.txt", logged)
        self.assertNotIn(sample, logged)
        self.assertNotIn("large input.txt", cfggit.git(str(self.d), "ls-files"))

    def test_secret_text_never_becomes_a_git_object(self):
        sample = "fixture ghp_" + "c" * 36 + "\n"
        leak = self.d / "hooks" / "leak.txt"
        leak.write_text(sample)
        digest = cfggit.git(str(self.d), "hash-object", "hooks/leak.txt").strip()
        r = cfggit.run(self.con, self.c, self.ids)
        self.assertEqual(r["excluded"], ["hooks/leak.txt"])
        has = subprocess.run(["git", "-C", str(self.d), "cat-file", "-e", digest], capture_output=True)
        self.assertNotEqual(has.returncode, 0)
        self.assertEqual(cfggit.git(str(self.d), "ls-files", "--stage", "--", "hooks/leak.txt"), "")

    def test_init_keeps_existing_gitignore_and_applies_managed_rules_separately(self):
        d = Path(self.tmp) / "fresh"
        (d / "hooks").mkdir(parents=True)
        mine = "hooks/private.sh\n"
        (d / ".gitignore").write_text(mine)
        (d / "hooks" / "private.sh").write_text("echo 내 파일\n")
        (d / "hooks" / "a.sh").write_text("echo a\n")
        (d / "notes.txt").write_text("관리 대상 밖\n")
        self.assertTrue(cfggit.init_repo(str(d), self.author))
        self.assertEqual((d / ".gitignore").read_text(), mine)
        tracked = set(cfggit.git(str(d), "ls-files").split())
        self.assertEqual(tracked, {".gitignore", "hooks/a.sh"})

    def test_secret_screen_keeps_unrelated_edit_to_legacy_file(self):
        path = self.d / "hooks" / "legacy.txt"
        legacy = "fixture ghp_" + "b" * 36 + "\n"
        path.write_text(legacy + "old text\n")
        cfggit.git(str(self.d), "add", "--", "hooks/legacy.txt")
        cfggit.git(str(self.d), "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                   "commit", "-qm", "legacy fixture")
        path.write_text(legacy + "new text\n")
        r = cfggit.run(self.con, self.c, self.ids)
        self.assertEqual(r["files"], ["hooks/legacy.txt"])
        self.assertEqual(r["excluded"], [])


class ShellB(Base):
    @skipUnless(shutil.which("jq"), "훅 등록에 필요한 jq 없음")
    def test_hook_registration_deduplicates_all_five_and_is_idempotent(self):
        settings = Path(self.tmp) / "settings.json"
        candidate = Path(self.tmp) / "candidate.json"
        bak = Path(self.tmp) / "backups"
        fake_bin = Path(self.tmp) / "bin"
        fake_bin.mkdir()
        diff = fake_bin / "diff"
        diff.write_text('#!/bin/sh\ncp "$3" "$CANDIDATE"\n')
        diff.chmod(0o755)
        hook = "/Users/dev/Developer/projects/brain/ops/hooks/rec-hook.sh"
        events = {"SessionStart": "session-start", "UserPromptSubmit": "prompt", "PostToolUse": "ask-answer",
                  "ConfigChange": "config-change", "SessionEnd": "session-end"}
        unrelated = {"type": "command", "command": "echo fixture"}
        hooks = {}
        for event, arg in events.items():
            cmd = {"type": "command", "command": hook + " " + arg}
            wrapped = dict(cmd, command="/bin/sh " + cmd["command"])
            matcher = {"matcher": "AskUserQuestion"} if event == "PostToolUse" else {}
            hooks[event] = [dict(matcher, hooks=[wrapped, unrelated]), dict(matcher, hooks=[cmd, wrapped])]
        settings.write_text(json.dumps({"hooks": hooks, "other": 1}))
        env = dict(os.environ, SETTINGS=str(settings), BACKUP_DIR=str(bak), CANDIDATE=str(candidate),
                   TMPDIR=self.tmp, PATH=str(fake_bin) + os.pathsep + os.environ["PATH"])

        def candidate_settings():
            # dry-run 의 jq 결과를 임시 파일로 복사한다. 설치 단계는 시작하지 않는다.
            subprocess.run(["/bin/sh", str(OPS / "register-hooks.sh"), "--dry-run"],
                           check=True, env=env, capture_output=True, text=True)
            return candidate.read_bytes()

        first = candidate_settings()
        data = json.loads(first)
        self.assertEqual(data["other"], 1)
        for event, arg in events.items():
            groups = data["hooks"][event]
            self.assertEqual([h["command"] for g in groups for h in g["hooks"]],
                             [unrelated["command"], "/bin/sh " + hook + " " + arg])
            if event == "PostToolUse":
                self.assertTrue(all(g["matcher"] == "AskUserQuestion" for g in groups))
        settings.write_bytes(first)
        self.assertEqual(candidate_settings(), first)

    def test_usage_measure_stops_before_call_when_extraction_is_off_or_db_is_an_alias(self):
        root = Path(self.tmp) / "fixture"
        (root / "ops").mkdir(parents=True)
        (root / "brain" / "record").mkdir(parents=True)
        script = root / "ops" / "usage-measure.sh"
        shutil.copyfile(OPS / script.name, script)
        (root / "brain" / "record" / "__init__.py").write_text(
            "import os\ndef cfg():\n    return {'llm_extract': os.environ['EXTRACT'] == '1', 'db': os.environ['OPERATING_DB']}\n")
        (root / "brain" / "record" / "usage.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "def main(argv=None):\n    Path(os.environ['CALLED']).touch()\n    return 0\n"
            "if __name__ == '__main__':\n    raise SystemExit(main())\n")
        operating = root / "operating.db"
        operating.touch()
        copy = root / "copy.db"
        copy.touch()
        alias = root / "alias.db"
        alias.symlink_to(os.path.relpath(operating.resolve(), alias.parent.resolve()))
        marker = root / "called"

        def run(extract, path):
            env = dict(os.environ, EXTRACT=extract, OPERATING_DB=str(operating), HOME=str(root),
                       CALLED=str(marker), TMPDIR=self.tmp, PYTHONDONTWRITEBYTECODE="1")
            return subprocess.run(["/bin/sh", str(script), path], cwd=root, env=env, capture_output=True, text=True)

        for extract, path, reason in (("0", copy.name, "전체 추출"), ("1", alias.name, "운영 DB"),
                                      ("1", operating.name, "운영 DB")):
            with self.subTest(path=path):
                result = run(extract, path)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(reason, result.stderr)
                self.assertFalse(marker.exists())
        self.assertEqual(run("1", copy.name).returncode, 0)
        self.assertTrue(marker.exists())
