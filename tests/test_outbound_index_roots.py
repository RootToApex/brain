import tests  # 기본 저장 경로 격리
import os
import tempfile
import unittest
from pathlib import Path

from brain import indexer


class IndexRoots(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.outside = self.base / "비공개"
        self.outside.mkdir()
        (self.outside / "비밀.md").write_text("루트 밖 본문", encoding="utf-8")

    def cfg(self, **extra):
        base = dict(roots=[], files=[], exclude_dirs=[], memory_glob=str(self.base / "no-such" / "*"),
                    memory_exclude_dir_regex="")
        return dict(base, **extra)

    def names(self, cfg):
        outside = []
        found = {Path(p).name for p, _ in indexer.collect(cfg, outside)}
        return found, {Path(p).name for p in outside}

    def test_link_pointing_outside_a_scanned_folder_is_not_indexed(self):
        root = self.base / "docs"
        root.mkdir()
        (root / "정상.md").write_text("본문", encoding="utf-8")
        (root / "링크.md").symlink_to(self.outside / "비밀.md")
        found, skipped = self.names(self.cfg(roots=[dict(path=str(root), axis="a")]))
        self.assertIn("정상.md", found)
        self.assertNotIn("링크.md", found)
        self.assertEqual(skipped, {"링크.md"})

    def test_rules_dir_and_memory_dirs_are_checked_too(self):
        rules = self.base / "rules"
        rules.mkdir()
        (rules / "밖.md").symlink_to(self.outside / "비밀.md")
        memory = self.base / "projects" / "-p" / "memory"
        memory.mkdir(parents=True)
        (memory / "밖.md").symlink_to(self.outside / "비밀.md")
        (memory / "안.md").write_text("메모", encoding="utf-8")
        cfg = self.cfg(rules_dir=str(rules))
        cfg["memory_glob"] = str(self.base / "projects" / "*" / "memory")
        found, skipped = self.names(cfg)
        self.assertEqual(found, {"안.md"})
        self.assertEqual(skipped, {"밖.md"})

    def test_explicitly_configured_links_still_indexed(self):
        real = self.base / "실제"
        real.mkdir()
        (real / "문서.md").write_text("본문", encoding="utf-8")
        root_link = self.base / "루트링크"
        root_link.symlink_to(real)
        file_link = self.base / "개별.md"
        file_link.symlink_to(self.outside / "비밀.md")
        rules_link = self.base / "규칙링크"
        rules_link.symlink_to(real)
        memory_real = self.base / "메모실제"
        memory_real.mkdir()
        (memory_real / "메모.md").write_text("메모", encoding="utf-8")
        projects = self.base / "projects" / "-p"
        projects.mkdir(parents=True)
        (projects / "memory").symlink_to(memory_real)
        cfg = self.cfg(roots=[dict(path=str(root_link), axis="a")], files=[dict(path=str(file_link), axis="g")],
                       rules_dir=str(rules_link))
        cfg["memory_glob"] = str(self.base / "projects" / "*" / "memory")
        found, skipped = self.names(cfg)
        self.assertEqual(found, {"문서.md", "개별.md", "메모.md"})
        self.assertEqual(skipped, set())
