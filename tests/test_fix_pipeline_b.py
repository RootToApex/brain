import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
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

    def test_repo_made_by_user_is_never_committed(self):
        d = Path(self.tmp) / "own"
        (d / "projects" / "p").mkdir(parents=True)
        cfggit.git(str(d), "init", "-q")
        (d / "projects" / "p" / "s.jsonl").write_text("{}\n")
        self.assertFalse(cfggit.init_repo(str(d), self.author))
        c = dict(self.c, config_git=dict(self.c["config_git"], dir=str(d)))
        self.assertIn("skip", cfggit.run(self.con, c, self.ids))
        self.assertEqual(cfggit.git(str(d), "ls-files"), "")

    def test_excluded_secret_already_in_index_is_unstaged(self):
        sample = "fixture ghp_" + "d" * 36 + "\n"
        (self.d / "hooks" / "staged.txt").write_text(sample)
        cfggit.git(str(self.d), "add", "--", "hooks/staged.txt")
        (self.d / "hooks" / "ok.txt").write_text("ok\n")
        r = cfggit.run(self.con, self.c, self.ids)
        self.assertEqual((r["files"], r["excluded"]), (["hooks/ok.txt"], ["hooks/staged.txt"]))
        self.assertNotIn("staged.txt", cfggit.git(str(self.d), "ls-files"))
        # 첫 커밋 전(HEAD 없음)에도 내려간다.
        fresh = Path(self.tmp) / "unborn"
        (fresh / "hooks").mkdir(parents=True)
        cfggit.git(str(fresh), "init", "-q")
        (fresh / "hooks" / "staged.txt").write_text(sample)
        (fresh / "hooks" / "ok.txt").write_text("ok\n")
        cfggit.git(str(fresh), "add", "-f", "--", "hooks/staged.txt")
        r = cfggit.autocommit(str(fresh), self.author)
        self.assertEqual(r["excluded"], ["hooks/staged.txt"])
        self.assertNotIn("staged.txt", cfggit.git(str(fresh), "ls-files"))

    def test_file_link_and_directory_swaps_match_add_all(self):
        def put(root, kind, name):
            path = root / "hooks" / name
            if kind == "file":
                path.write_text("내용\n")
            elif kind == "link":
                path.symlink_to("대상")
            else:
                path.mkdir()
                (path / "inner.txt").write_text("안쪽\n")

        for before, after in (("link", "dir"), ("dir", "link"), ("file", "dir"), ("dir", "file")):
            with self.subTest(before=before, after=after):
                root = Path(self.tmp) / ("swap-%s-%s" % (before, after))
                (root / "hooks").mkdir(parents=True)
                (root / "hooks" / "keep.txt").write_text("v1\n")
                put(root, before, "x")
                self.assertTrue(cfggit.init_repo(str(root), self.author))
                if before == "dir":
                    shutil.rmtree(root / "hooks" / "x")
                else:
                    (root / "hooks" / "x").unlink()
                put(root, after, "x")
                (root / "hooks" / "keep.txt").write_text("v2\n")
                reference = Path(self.tmp) / ("ref-%s-%s" % (before, after))
                shutil.copytree(root, reference, symlinks=True)
                cfggit.git(str(reference), "add", "-A")
                expected = cfggit.git(str(reference), "ls-files", "--stage")
                result = cfggit.autocommit(str(root), self.author)
                self.assertIsNotNone(result["commit"])
                self.assertEqual(cfggit.git(str(root), "ls-files", "--stage"), expected)
                self.assertIn("hooks/keep.txt", result["files"])
                self.assertEqual(cfggit.git(str(root), "status", "--porcelain"), "")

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
    def _install_env(self):
        """HOME 을 임시 폴더로 바꾸고 launchctl 을 기록만 하는 가짜로 바꾼 환경."""
        home = Path(self.tmp) / "home"
        (home / ".claude").mkdir(parents=True)
        fake_bin = Path(self.tmp) / "bin"
        fake_bin.mkdir()
        calls = Path(self.tmp) / "launchctl.log"
        fake = fake_bin / "launchctl"
        fake.write_text('#!/bin/sh\necho "$@" >> "%s"\n' % calls)
        fake.chmod(0o755)
        env = dict(os.environ, HOME=str(home), TMPDIR=self.tmp, PATH=str(fake_bin) + os.pathsep + os.environ["PATH"])
        for name in ("SETTINGS", "BACKUP_DIR"):
            env.pop(name, None)
        return home, fake_bin, calls, env

    def _register(self, env, *args):
        return subprocess.run(["/bin/sh", str(OPS / "register-hooks.sh"), *args], env=env, capture_output=True, text=True)

    @skipUnless(shutil.which("jq"), "훅 등록에 필요한 jq 없음")
    def test_printed_undo_removes_everything_and_settings_link_is_kept(self):
        home, _, calls, env = self._install_env()
        real = Path(self.tmp) / "dotfiles-settings.json"
        real.write_text('{"other": 1}')
        link = home / ".claude" / "settings.json"
        link.unlink(missing_ok=True)
        link.symlink_to(real)
        r = self._register(env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(link.is_symlink())
        self.assertIn("rec-hook.sh", real.read_text())
        agents = home / "Library" / "LaunchAgents"
        self.assertEqual(len(list(agents.iterdir())), 2)
        undo = next(x for x in r.stdout.splitlines() if x.startswith("되돌리기: "))[len("되돌리기: "):]
        subprocess.run(["/bin/sh", "-c", undo], env=env, check=True)
        self.assertEqual(real.read_text(), '{"other": 1}')
        self.assertTrue(link.is_symlink())
        self.assertEqual(list(agents.iterdir()), [])
        self.assertEqual(calls.read_text().count("bootout"), 4)

    @skipUnless(shutil.which("jq"), "훅 등록에 필요한 jq 없음")
    def test_hook_registration_deduplicates_all_five_and_is_idempotent(self):
        home, _, calls, env = self._install_env()
        settings = home / ".claude" / "settings.json"
        hook = str(OPS / "hooks" / "rec-hook.sh")
        events = {"SessionStart": "session-start", "UserPromptSubmit": "prompt", "PostToolUse": "ask-answer",
                  "ConfigChange": "config-change", "SessionEnd": "session-end"}
        unrelated = {"type": "command", "command": "echo fixture"}
        hooks = {}
        for event, arg in events.items():
            cmd = {"type": "command", "command": hook + " " + arg}
            wrapped = dict(cmd, command="/bin/sh " + cmd["command"])
            matcher = {"matcher": "AskUserQuestion"} if event == "PostToolUse" else {}
            hooks[event] = [dict(matcher, hooks=[wrapped, unrelated]), dict(matcher, hooks=[cmd, wrapped])]
        hidden = "fixture-hidden-value-9731"
        settings.write_text(json.dumps({"hooks": hooks, "other": 1, "env": {"TOKEN": hidden}}, separators=(",", ":")))
        settings.chmod(0o600)

        # 미리보기는 아무것도 바꾸지 않고 설정 값을 출력하지 않는다. 옵션 위치와 무관하다.
        before = settings.read_bytes()
        for args in (("--dry-run",), ("x", "--dry-run")):
            dry = self._register(env, *args)
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertNotIn(hidden, dry.stdout + dry.stderr)
            self.assertEqual(settings.read_bytes(), before)
            self.assertFalse(calls.exists())
            self.assertFalse((home / "Library").exists())
            self.assertFalse((home / ".claude" / "backups").exists())

        first = self._register(env)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertNotIn(hidden, first.stdout + first.stderr)
        data = json.loads(settings.read_text())
        self.assertEqual((data["other"], data["env"]), (1, {"TOKEN": hidden}))
        for event, arg in events.items():
            groups = data["hooks"][event]
            self.assertEqual([h["command"] for g in groups for h in g["hooks"]],
                             [unrelated["command"], "/bin/sh " + hook + " " + arg])
            if event == "PostToolUse":
                self.assertTrue(all(g["matcher"] == "AskUserQuestion" for g in groups))
        self.assertEqual(stat.S_IMODE(settings.stat().st_mode), 0o600)
        backups = list((home / ".claude" / "backups").rglob("settings.json.pre-record-hooks-*"))
        self.assertEqual([b.read_bytes() for b in backups], [before])
        # 설치한 plist 는 이 사본의 폴더와 지금의 HOME 을 가리킨다.
        agents = home / "Library" / "LaunchAgents"
        for name in ("com.dev.brain-record.plist", "com.dev.brain-record-review.plist"):
            plist = (agents / name).read_text()
            self.assertIn(str(OPS.parent), plist)
            self.assertIn(str(home), plist)
            self.assertNotIn("@ROOT@", plist + "@")
            self.assertNotIn("/Users/dev/", plist.replace(str(OPS.parent), "").replace(str(home), ""))
        self.assertIn("bootstrap", calls.read_text())

        # 다시 실행해도 같다: 설정은 그대로, 새 백업 없음.
        done = settings.read_bytes()
        again = self._register(env)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(settings.read_bytes(), done)
        self.assertEqual(len(list((home / ".claude" / "backups").rglob("settings.json.pre-record-hooks-*"))), 1)

    @skipUnless(shutil.which("jq"), "훅 등록에 필요한 jq 없음")
    def test_hook_registration_keeps_permission_of_linked_settings(self):
        home, _, _, env = self._install_env()
        target = Path(self.tmp) / "real-settings.json"
        target.write_text("{}")
        target.chmod(0o600)
        settings = home / ".claude" / "settings.json"
        settings.symlink_to(target)
        result = self._register(env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(stat.S_IMODE(settings.stat().st_mode), 0o600)

    @skipUnless(shutil.which("jq"), "훅 등록에 필요한 jq 없음")
    def test_hook_registration_keeps_setting_added_by_another_writer(self):
        home, fake_bin, _, env = self._install_env()
        settings = home / ".claude" / "settings.json"
        settings.write_text('{"hooks":{},"first":1}')
        # 첫 jq 실행 직후 다른 작성자가 무관한 설정 하나를 추가한다.
        fake = fake_bin / "jq"
        fake.write_text('#!/bin/sh\n'
                        'if [ ! -e "%(m)s" ]; then : > "%(m)s"; "%(jq)s" "$@" || exit $?; '
                        '"%(jq)s" \'. + {"added": 2}\' "%(s)s" > "%(s)s.w" && mv "%(s)s.w" "%(s)s"; exit 0; fi\n'
                        'exec "%(jq)s" "$@"\n' % {"m": Path(self.tmp) / "jq-ran", "jq": shutil.which("jq"), "s": settings})
        fake.chmod(0o755)
        result = self._register(env)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(settings.read_text())
        self.assertEqual((data["first"], data["added"]), (1, 2))
        self.assertEqual(len(data["hooks"]), 5)
        self.assertFalse(Path(str(settings) + ".brain-lock").exists())

    def test_install_renders_plist_with_this_copy_and_current_home(self):
        home, _, calls, env = self._install_env()
        root = Path(self.tmp) / "copy"
        shutil.copytree(OPS, root / "ops")
        result = subprocess.run(["/bin/sh", str(root / "ops" / "install.sh")], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plist = (home / "Library" / "LaunchAgents" / "com.dev.brain-maintain.plist").read_text()
        self.assertIn("<string>%s</string>" % root.resolve(), plist)
        self.assertIn("%s/data/maintain/launchd.log" % root.resolve(), plist)
        self.assertIn("<string>%s</string>" % home, plist)
        self.assertNotIn("@", plist)
        self.assertNotIn("/Users/dev", plist)
        self.assertTrue((root / "data" / "maintain").is_dir())
        self.assertIn("load", calls.read_text())

    def test_hook_script_uses_modules_next_to_it(self):
        root = Path(self.tmp) / "copy"
        (root / "ops" / "hooks").mkdir(parents=True)
        (root / "brain" / "record").mkdir(parents=True)
        shutil.copy(OPS / "hooks" / "rec-hook.sh", root / "ops" / "hooks" / "rec-hook.sh")
        (root / "brain" / "__init__.py").write_text("")
        (root / "brain" / "record" / "__init__.py").write_text("")
        (root / "brain" / "record" / "hooks.py").write_text(
            "import sys\nfrom pathlib import Path\nPath(sys.argv[1] + '.ran').write_text(__file__)\n")
        env = dict(os.environ, HOME=self.tmp, TMPDIR=self.tmp)
        env.pop("BRAIN_ROOT", None)
        marker = Path(self.tmp) / "marker"
        result = subprocess.run(["/bin/sh", str(root / "ops" / "hooks" / "rec-hook.sh"), str(marker)],
                                cwd=self.tmp, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(str(marker) + ".ran").read_text(), str(root.resolve() / "brain" / "record" / "hooks.py"))

    def test_usage_measure_stops_before_call_when_extraction_is_off_or_db_is_an_alias(self):
        root = Path(self.tmp) / "fixture"
        (root / "ops").mkdir(parents=True)
        (root / "brain" / "record").mkdir(parents=True)
        script = root / "ops" / "usage-measure.sh"
        shutil.copyfile(OPS / script.name, script)
        (root / "brain" / "record" / "__init__.py").write_text(
            "import os\ndef now_iso():\n    return ''\ndef cfg():\n    return {'llm_extract': os.environ['EXTRACT'] == '1', 'db': os.environ['OPERATING_DB']}\n")
        shutil.copyfile(Path(__file__).resolve().parents[1] / "brain" / "record" / "db.py", root / "brain" / "record" / "db.py")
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
        hard = root / "hard.db"
        os.link(operating, hard)
        marker = root / "called"

        def run(extract, path):
            env = dict(os.environ, EXTRACT=extract, OPERATING_DB=str(operating), HOME=str(root),
                       CALLED=str(marker), TMPDIR=self.tmp, PYTHONDONTWRITEBYTECODE="1")
            return subprocess.run(["/bin/sh", str(script), path], cwd=root, env=env, capture_output=True, text=True)

        for extract, path, reason in (("0", copy.name, "전체 추출"), ("1", alias.name, "운영 DB"), ("1", hard.name, "운영 DB"),
                                      ("1", operating.name, "운영 DB")):
            with self.subTest(path=path):
                result = run(extract, path)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(reason, result.stderr)
                self.assertFalse(marker.exists())
        self.assertEqual(run("1", copy.name).returncode, 0)
        self.assertTrue(marker.exists())
