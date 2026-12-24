"""홈 경로에서 구한 값이 다른 사용자의 홈에서도 맞는지 본다. 값은 불러올 때 정해지므로 HOME 을 바꾼 새 프로세스에서 읽는다."""
import tests
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOMES = {"/Users/someone": "-Users-someone", "/home/a.b": "-home-a-b"}
CODE = """
import json, os, sys, tempfile
sys.dont_write_bytecode = True
from brain import indexer, maintain
from brain.record import DEFAULTS
home, folder = sys.argv[1:]
with tempfile.TemporaryDirectory() as base:
    for name in (folder, folder + "-Developer-app"):
        os.mkdir(os.path.join(base, name))
        open(os.path.join(base, name, "s.jsonl"), "w").close()
    recent = [maintain.recent_session([d], 30, base) for d in ("~", "Developer-app", "Developer-none")]
print(json.dumps(dict(
    recent=recent,
    axes=[indexer._mem_axis(n) for n in (folder, folder + "-Developer-app", folder + "x-Developer-app", "-private-tmp")],
    folder_axes=sorted(DEFAULTS["folder_axes"]),
    paths=maintain.extract_paths("%s/a.md 와 ~/b.md, 다른 곳 /opt%s/c.md, /Users/other/d.md, /home/aXb/e.md" % (home, home)))))
"""


class HomePath(unittest.TestCase):
    def values(self, home, folder):
        env = dict(os.environ, HOME=home, PYTHONPATH=str(ROOT))
        r = subprocess.run([sys.executable, "-c", CODE, home, folder], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_other_homes(self):
        for home, folder in HOMES.items():
            with self.subTest(home=home):
                v = self.values(home, folder)
                self.assertEqual(v["recent"], [True, True, False])
                self.assertEqual(v["axes"], ["memory:~", "memory:Developer-app", "memory:" + folder + "x-Developer-app",
                                             "memory:-private-tmp"])
                self.assertIn(folder + "-Developer-projects-brain", v["folder_axes"])
                self.assertTrue(all(k.startswith(folder + "-") for k in v["folder_axes"]))
                self.assertEqual(v["paths"], [home + "/a.md", "~/b.md"])

    def test_example_exclude_patterns_do_not_depend_on_user_name(self):
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        for rx in (config["memory_exclude_dir_regex"], config["record"]["exclude_project_regex"]):
            for name in ("-Users-someone-playground", "-home-someone-playground-x", "-private-tmp"):
                self.assertTrue(re.search(rx, name), (rx, name))
            for name in ("-Users-someone", "-Users-someone-Developer-playground", "-Users-someone-Developer-app"):
                self.assertFalse(re.search(rx, name), (rx, name))


if __name__ == "__main__":
    unittest.main()
