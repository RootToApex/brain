import tests  # 기본 저장 경로 격리
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from brain.claude_app import export_docs


class ExportPermissions(unittest.TestCase):
    def test_export_folder_and_files_are_owner_only_including_existing_ones(self):
        temporary = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        raw = root / "raw"
        (raw / "projects").mkdir(parents=True)
        (raw / "projects" / "p.json").write_text(
            json.dumps({"name": "프로젝트", "prompt_template": "지침", "docs": []}), encoding="utf-8")
        out = root / "docs_md"
        old_umask = os.umask(0o022)
        self.addCleanup(os.umask, old_umask)
        paths = export_docs(raw, out)
        mode = lambda p: stat.S_IMODE(os.stat(p).st_mode)  # noqa: E731
        self.assertEqual(mode(out), 0o700)
        self.assertEqual([mode(p) for p in paths], [0o600])
        # 내용이 같아 다시 쓰지 않는 기존 파일과 폴더도 좁힌다
        os.chmod(out, 0o755)
        os.chmod(paths[0], 0o644)
        self.assertEqual(export_docs(raw, out), paths)
        self.assertEqual((mode(out), mode(paths[0])), (0o700, 0o600))
