"""대화와 규칙 문서가 뜻하지 않게 읽히거나 모델로 가지 않는지 본다."""
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brain import audit, maintain
from brain.record.check import mask_secrets
from brain.record.db import connect

TOKEN = "ghp_" + "a" * 36


class PrivateOutputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def test_record_db_is_owner_only(self):
        p = self.d / "state" / "record.db"
        connect(str(p)).close()
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
        os.chmod(p, 0o644)  # 예전에 만든 DB
        con = connect(str(p))
        self.addCleanup(con.close)
        con.execute("CREATE TABLE t(x)")
        for f in p.parent.glob("record.db*"):
            self.assertEqual(stat.S_IMODE(os.stat(f).st_mode), 0o600, f.name)

    def test_rules_are_masked_before_cut(self):
        doc = self.d / "CLAUDE.md"
        doc.write_text("규" * 2989 + " " + TOKEN)
        self.assertNotIn("ghp_", mask_secrets(audit.rules_section1({"rules_doc": str(doc)})))
        doc.write_text("규칙 " * 163 + TOKEN)
        cfg = dict(maintain.DEFAULTS, global_claude_md=str(doc), global_skills_glob=str(self.d / "none/*"))
        with mock.patch.object(maintain, "load_config", return_value={}):
            top = maintain.RuleIndex(cfg).top("규칙")
        self.assertTrue(top)
        self.assertNotIn("ghp_", mask_secrets(top[0][1]))

    def test_latest_skips_excluded_project(self):
        for name, at in (("open", 1000), ("secret-app", 2000)):
            (self.d / name).mkdir()
            f = self.d / name / "s.jsonl"
            f.write_text("{}\n")
            os.utime(f, (at, at))
        got = audit.latest_transcript(root=str(self.d), now=99999, record={"exclude_project_regex": "^secret"})
        self.assertEqual(Path(got).parent.name, "open")


if __name__ == "__main__":
    unittest.main()
