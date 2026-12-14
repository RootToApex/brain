import tests  # 기본 저장 경로 격리
from pathlib import Path
from unittest import mock

from brain import audit
from tests import test_record_reduction
from tests.test_record import Base


class AuditSessionMemo(Base):
    run_audit = test_record_reduction.TMiscAudit.run_audit

    def test_session_memo_outside_index_is_not_sent(self):
        root = Path(self.tmp)
        memo_dir = root / "projects" / "-Users-x-proj" / "memory"
        memo_dir.mkdir(parents=True)
        indexed, excluded = memo_dir / "색인됨.md", memo_dir / "제외됨.md"
        indexed.write_text("색인된 메모 본문", encoding="utf-8")
        excluded.write_text("색인 제외 메모 전문", encoding="utf-8")
        prompts = []

        def fake(prompt):
            prompts.append(prompt)
            if prompt.startswith("아래는 Claude Code"):
                return '[{"kind":"결정","content":"시험 항목"}]', 0
            return '[{"id":0,"verdict":"반영됨"}]', 0

        with mock.patch.object(audit, "collect", return_value=[(str(indexed), "memory:x")]):
            self.run_audit(fake)
        judged = "\n".join(prompts)
        self.assertIn("색인된 메모 본문", judged)
        self.assertNotIn("색인 제외 메모 전문", judged)
