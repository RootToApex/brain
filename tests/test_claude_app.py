import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from brain import conv
from brain.claude_app import export_docs, iter_export_messages


class ClaudeAppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.export = self.root / "export"
        self.write("conversations.json", [
            {"uuid": "c1", "name": "첫 대화", "created_at": "2020-01-01T00:00:00Z", "chat_messages": [
                {"uuid": "m1", "sender": "human", "text": "fallback 무시", "content": [
                    {"type": "text", "text": "검색 "}, {"type": "tool_use", "text": "비밀도구"},
                    {"type": "tool_result", "text": "도구결과"}, {"type": "token_budget", "text": "예산"},
                    {"type": "text", "text": "질문"}]},
                {"uuid": "empty", "sender": "assistant", "content": [{"type": "tool_use", "text": "도구"}]},
                {"uuid": "m2", "sender": "assistant", "text": "검색 답변", "content": [],
                 "created_at": "2020-01-02T00:00:00Z"},
                {"uuid": "blank", "sender": "human", "text": "  \n"}]},
            {"uuid": "c2", "name": "둘째 대화", "chat_messages": [
                {"uuid": "m1", "sender": "human", "text": "중복"},
                {"uuid": "m3", "sender": "human", "text": "검색 세 번째"}]}])
        self.write("design_chats/design.json", {"uuid": "d1", "title": "디자인 대화",
                   "created_at": "2021-01-01T00:00:00Z", "messages": [
                       {"uuid": "m2", "role": "assistant", "content": "중복"},
                       {"uuid": "m4", "role": "user", "content": "검색 디자인"},
                       {"uuid": "m5", "role": "assistant", "content": [{"type": "text", "text": "검색 설계"}]}]})
        self.write("projects/project.json", {"name": "../프로젝트", "description": "프로젝트 설명",
                   "prompt_template": "프로젝트 지침", "docs": [{"filename": "참조.md", "content": "참조 본문"}]})
        self.write("memories/memory.json", {"conversations_memory": "대화 기억", "project_memories": {"p": "프로젝트 기억"},
                   "memory_files": [{"path": "../../기억.md", "content": "기억 본문", "updated_at": "2020-02-01"},
                                    {"path": "../../기억.md", "content": "다른 기억"}]})

    def write(self, name, value):
        path = self.export / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def test_messages(self):
        messages = list(iter_export_messages(self.export))
        self.assertEqual([m["uuid"] for m in messages], ["m1", "m2", "m3", "m4", "m5"])
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "user", "assistant"])
        self.assertEqual([m["line"] for m in messages], [1, 3, 2, 2, 3])
        self.assertEqual(messages[0]["text"], "검색 질문")
        self.assertEqual(messages[1]["text"], "검색 답변")
        self.assertEqual(messages[0]["ts"], "2020-01-01T00:00:00Z")
        self.assertEqual(messages[1]["ts"], "2020-01-02T00:00:00Z")
        self.assertEqual(messages[3]["session_id"], "d1")
        self.assertEqual(messages[3]["title"], "디자인 대화")
        self.assertEqual(messages[3]["file"], str(self.export / "design_chats/design.json"))

    def test_build_and_search(self):
        code = self.root / "code.jsonl"
        code.write_text(json.dumps({"type": "user", "uuid": "code1", "sessionId": "code-session",
                                   "timestamp": "2026-10-17T00:00:00Z", "message": {"content": "검색 코드"}}) + "\n")
        out = self.root / "index"
        meta = conv.build(days=1, out_dir=str(out), files=[str(code)], now=1792195200)
        baseline = conv.Corpus(str(out)).pieces
        self.assertEqual(meta["messages"], 1)
        self.assertEqual(meta["claude_app_messages"], 0)
        self.assertNotIn("source", baseline[0])
        meta = conv.build(days=1, out_dir=str(out), files=[str(code)], now=1792195200, size=4,
                          app_export=str(self.export))
        corpus = conv.Corpus(str(out))
        self.assertEqual(meta["messages"], 6)
        self.assertEqual(meta["claude_app_messages"], 5)
        self.assertEqual({pc["uuid"] for pc in corpus.pieces}, {"code1", "m1", "m2", "m3", "m4", "m5"})
        self.assertTrue(all(pc["title"] for pc in corpus.pieces if pc.get("source") == "claude_app"))
        result = conv.search("검색", k=10, mode="bm25", corpus=corpus, cfg={"embed": {}}, fresh=False)
        app = next(r for r in result if r.get("source") == "claude_app")
        self.assertTrue(conv.fmt(app).startswith("[claude 앱] " + app["title"] + " · "))
        original = conv._result(baseline[0], 1, "bm25", meta)
        self.assertTrue(conv.fmt(original).startswith("2026-10-17T00:00 [user] 세션 code-ses"))
        conv.build(days=1, out_dir=str(out), files=[str(code)], now=1792195200)
        self.assertEqual(conv.Corpus(str(out)).pieces, baseline)

    def test_docs_idempotent_and_cli(self):
        out = self.root / "docs"
        paths = export_docs(self.export, out)
        self.assertEqual(len(paths), 4)
        first = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
        self.assertEqual(export_docs(self.export, out), paths)
        self.assertEqual(first, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()})
        self.assertTrue(all(Path(p).parent == out for p in paths))
        self.assertTrue(all(".." not in Path(p).name for p in paths))
        body = "\n".join(p.read_text(encoding="utf-8") for p in out.iterdir())
        for text in ("프로젝트 설명", "프로젝트 지침", "참조 본문", "대화 기억", "프로젝트 기억", "기억 본문", "다른 기억", "2020-02-01"):
            self.assertIn(text, body)
        from brain.__main__ import main
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(["claude-app-docs", str(self.export), str(out)])
        self.assertIn("문서 4개", output.getvalue())
