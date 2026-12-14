"""노션 쓰기 직전 관문: 훅 프로그램 자체와 claude -p 에 넘기는 인자. 모델·노션은 부르지 않는다."""
import json
import subprocess
from unittest import mock

from tests.test_record import Base
from brain.record import claude, notion, send

ARGS = {"parent": {"type": "data_source_id", "data_source_id": "A"}, "allow_async": False,
        "pages": [{"properties": {"제목": "한글 😀"}, "content": "본문\n줄"}]}


def hook_of(cmd):
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    (entry,), = settings["hooks"].values()
    return entry, entry["hooks"][0]


class TWriteGuard(Base):
    def cmd(self, tool=notion.T_CREATE, args=ARGS):
        return claude.notion_cmd("haiku", [tool], claude.fingerprint(tool, args))

    def run_hook(self, stdin, cmd=None):
        _, hook = hook_of(cmd or self.cmd())
        return subprocess.run([hook["command"]] + hook["args"], input=stdin, capture_output=True, cwd=self.tmp)

    def event(self, tool=notion.T_CREATE, args=ARGS):
        return json.dumps({"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": args}).encode()

    def test_only_the_approved_call_passes(self):
        p = self.run_hook(self.event())
        self.assertEqual((p.returncode, p.stdout, p.stderr), (0, b"", b""))
        reordered = dict(reversed(list(ARGS.items())))
        self.assertEqual(self.run_hook(self.event(args=reordered)).returncode, 0)
        other_ds = dict(ARGS, parent={"type": "data_source_id", "data_source_id": "B"})
        for label, event in (("다른 대상", self.event(args=other_ds)), ("다른 값 형", self.event(args=dict(ARGS, allow_async=0))),
                             ("칸 추가", self.event(args=dict(ARGS, x=1))), ("다른 도구", self.event(tool=notion.T_UPDATE))):
            with self.subTest(label):
                p = self.run_hook(event)
                self.assertEqual((p.returncode, p.stdout), (2, b""))
                self.assertIn("실행하지 않음", p.stderr.decode())

    def test_unreadable_input_blocks(self):
        for stdin in (b"", b"{", b"\xff\xfe", b"[]", b'{"tool_name": "x"}'):
            with self.subTest(stdin):
                self.assertEqual(self.run_hook(stdin).returncode, 2)

    def test_write_command_blocks_on_hook_failure_and_drops_user_hooks(self):
        cmd = self.cmd()
        entry, hook = hook_of(cmd)
        self.assertNotIn("matcher", entry)  # 모든 도구가 지난다
        self.assertEqual((hook["type"], hook["onFailure"]), ("command", "block"))
        self.assertNotIn("disableAllHooks", cmd[cmd.index("--settings") + 1])
        self.assertEqual(cmd[cmd.index("--setting-sources") + 1], "")
        self.assertEqual(cmd[cmd.index("--allowedTools") + 1], notion.T_CREATE)
        self.assertNotIn("--setting-sources", claude.notion_cmd("haiku", [notion.T_FETCH]))

    def test_relay_waits_for_the_notion_connection(self):
        # 사용자 설정을 안 읽으면 시작이 빨라, 기다리게 하지 않으면 연결이 뜨기 전에 첫 요청이 나가 도구가 없다
        done = mock.Mock(stdout=json.dumps({"type": "result", "is_error": False}), stderr="", returncode=0)
        for write in (True, False):
            with mock.patch.object(claude, "_guard"), mock.patch.object(claude, "_note"), \
                    mock.patch.object(claude, "CWD", str(self.tmp)), \
                    mock.patch.object(claude.subprocess, "run", return_value=done) as run:
                claude.run_notion(notion.T_FETCH, {"id": "self"}, "haiku", 180, write=write)
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["MCP_CONNECTION_NONBLOCKING"], "0")
            self.assertGreaterEqual(int(env["MCP_CONNECT_TIMEOUT_MS"]), 30000)
        self.assertNotIn("MCP_CONNECTION_NONBLOCKING", claude.child_env())  # 노션을 안 쓰는 호출은 기다리지 않는다

    def relay_cmd(self, tool, args):
        done = mock.Mock(stdout=json.dumps({"type": "result", "is_error": False}), stderr="", returncode=0)
        with mock.patch.object(claude, "_guard"), mock.patch.object(claude, "_note"), \
                mock.patch.object(claude, "_run", return_value=done) as run:
            with self.assertRaises(notion.NotionError):
                notion.relay(self.c, tool, args)
        return run.call_args_list[0].args[0]

    def test_relay_guards_writes_with_their_own_arguments(self):
        for tool in (notion.T_CREATE, notion.T_UPDATE):
            cmd = self.relay_cmd(tool, ARGS)
            self.assertEqual(self.run_hook(self.event(tool), cmd).returncode, 0)
            self.assertEqual(self.run_hook(self.event(tool, {}), cmd).returncode, 2)
        self.assertIn(claude.NO_HOOKS, self.relay_cmd(notion.T_FETCH, {"id": "x"}))

    def denied(self, args, *extra):
        text = "PreToolUse:%s hook error: [python3 write_guard.py]: 승인한 인자와 달라 실행하지 않음" % notion.T_CREATE
        calls = [{"name": notion.T_CREATE, "input": dict(args, allow_async=True), "result": text, "is_error": True}] + list(extra)
        return {"calls": calls, "cost": 0, "denials": [{"tool_name": notion.T_CREATE}]}

    def test_blocked_write_is_a_known_failure_not_an_unknown_result(self):
        run = mock.Mock(side_effect=lambda tool, args, *a, **k: self.denied(args))
        with mock.patch.object(notion, "run_notion", run), self.assertRaises(notion.NotionError) as caught:
            notion.relay(self.c, notion.T_CREATE, ARGS)
        self.assertEqual((caught.exception.kind, caught.exception.uncertain), (notion.WRITE_DENIED, False))
        self.assertIn("승인한 인자와 달라 실행하지 않음", str(caught.exception))  # 훅이 죽어서 막힌 것과 구분된다
        executed = {"name": notion.T_CREATE, "input": ARGS, "result": "{}", "is_error": False}
        with mock.patch.object(notion, "run_notion", return_value=self.denied(ARGS, executed)), \
                self.assertRaises(notion.NotionError) as caught:
            notion.relay(self.c, notion.T_CREATE, ARGS)
        self.assertTrue(caught.exception.uncertain)  # 막힌 뒤 다시 불러 실행됐으면 결과 확인 대상

    def test_blocked_batch_is_retried_one_page_at_a_time(self):
        for did in ("KNW-1", "KNW-2"):
            self.enqueue_knowledge(did)

        def run(tool, args, *unused, **kwargs):
            keys = [p["properties"]["기록 키"] for p in args["pages"]]
            if "pub:KNW-1" in keys:
                return self.denied(args)
            made = {"pages": [{"id": "11111111-1111-1111-1111-111111111111", "properties": {"기록 키": keys[0]}}]}
            return {"calls": [{"name": tool, "input": args, "result": json.dumps(made), "is_error": False}], "cost": 0, "denials": []}

        with mock.patch.object(notion, "run_notion", side_effect=run):
            self.assertEqual(send.send_creates(self.con, self.c, []), (1, 1))
        self.assertEqual([tuple(r) for r in self.con.execute("SELECT req_key,status,attempts FROM queue ORDER BY id")],
                         [("pub:KNW-1", "실패", 1), ("pub:KNW-2", "완료", 1)])
