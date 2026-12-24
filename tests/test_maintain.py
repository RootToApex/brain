import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import contextlib
import datetime
import io
import json
import os
import re
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain import HOME_PROJECT, project_dir_name  # noqa: E402
from brain import maintain as M  # noqa: E402
from brain.text import trigrams  # noqa: E402


def doc(path, body, mtime, dirname="d"):
    return {"path": path, "name": "x", "dir": dirname, "type": "feedback", "mtime": mtime,
            "tg_body": trigrams(body)}


BODY = "사용자는 표 제목을 짧게 쓰고 단위는 머리글에 적으라고 여러 번 말했다. " * 6


class T(unittest.TestCase):
    def test_copy_vs_distinct(self):
        a = doc("/a.md", BODY, 100, "a")
        b = doc("/b.md", BODY + "끝.", 200, "b")  # 본문 거의 동일 + 수정시각 차이 → 복사본
        c = M.classify_group([a, b], 0.9)
        self.assertEqual(c["kind"], "copy")
        self.assertEqual(len(c["clusters"]), 1)
        self.assertEqual(c["clusters"][0][0]["path"], "/b.md")  # 최신이 대표(유지)

        other = doc("/c.md", "다른 날 저장된 비슷한 주제의 말: 그림 아래에 출처를 한 줄로 붙여 달라. " * 4, 300, "c")
        c2 = M.classify_group([a, b, other], 0.9)
        self.assertEqual(c2["kind"], "distinct")
        self.assertEqual(sorted(len(x) for x in c2["clusters"]), [1, 2])

    def test_broken_paths(self):
        with tempfile.TemporaryDirectory() as td:  # td 를 가짜 홈으로
            open(os.path.join(td, "real.md"), "w").write("x")
            os.mkdir(os.path.join(td, "Dev"))
            text = ("see ~/real.md and ~/real.md:12 and ~/gone/missing.md.\n"
                    "경로 ~/Dev에서 와 ~/ 단독 ~/Dev/x.md#앵커")
            self.assertEqual(M.broken_refs(text, home=td), ["~/gone/missing.md", "~/Dev/x.md"])

    def test_broken_refs_ignore_record_links_note_links_and_path_fragments(self):
        cases = (
            "[[DEC-1]] [[TSK-2]] [[KNW-3]]",
            "[[메모]] [[긴-이름|별칭]]",
            "예: `~/rec-`, ~/archive/_log/2026-01-02_폴더정리_, "
            "~/.claude· ~/.claude·/Library ~/Developer·폴더",
        )
        with tempfile.TemporaryDirectory() as td:
            for text in cases:
                with self.subTest(text=text):
                    self.assertEqual(M.broken_refs(text, home=td), [])

    def test_broken_refs_keep_missing_complete_paths(self):
        with tempfile.TemporaryDirectory() as td:
            paths = ["~/old-preview", "~/.claude/skills/_bak-old/"]
            self.assertEqual(M.broken_refs(" ".join(paths), home=td), paths)

    def test_broken_refs_follow_names_with_spaces(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "Pics", "Photos Library.lib", "originals"))
            os.makedirs(os.path.join(td, "work", unicodedata.normalize("NFD", "초안 1:23")))
            open(os.path.join(td, "work", "초안 1:23", "a.txt"), "w").close()
            ok = "`~/Pics/Photos Library.lib/originals/<x>/<id>.heic` 와 `~/work/초안 1:23/a.txt` 는 있다. ~/work/초안 1:23에서 본다"
            self.assertEqual(M.broken_refs(ok, home=td), [])
            bad = "`~/Pics/Photos Library.lib/gone.txt` ~/Pics/Photos 앨범 ~/work/없음 1:23"
            self.assertEqual(M.broken_refs(bad, home=td),
                             ["~/Pics/Photos Library.lib/gone.txt", "~/Pics/Photos", "~/work/없음"])

    def test_broken_refs_skip_other_account_home(self):
        with tempfile.TemporaryDirectory() as td:
            text = "~/projects/app ~/.other/logs/log.jsonl ~/projects-old/x ~/Developer/projects/gone"
            self.assertEqual(M.broken_refs(text, home=td, other_home=["~/projects", "~/.other"]),
                             ["~/projects-old/x", "~/Developer/projects/gone"])
            self.assertEqual(len(M.broken_refs(text, home=td)), 4)

    def test_path_with_korean_particle(self):
        with tempfile.TemporaryDirectory() as td:
            os.mkdir(os.path.join(td, "Dev"))
            self.assertTrue(M.path_exists("~/Dev에서", home=td))
            self.assertFalse(M.path_exists("~/없는곳에서", home=td))

    def test_call_cap(self):
        calls = []
        b = M.Budget(2, runner=lambda p: (calls.append(p) or "[]", 0.5))
        b.ask("a")
        b.ask("b")
        with self.assertRaises(M.BudgetExceeded):
            b.ask("c")
        self.assertEqual((b.calls, len(calls), b.cost), (2, 2, 1.0))

    def test_quote_guard(self):
        corp = {"CLAUDE.md": "**색은 셋만 쓴다: 파랑 계열 · 회색** 나머지는 표로"}
        self.assertEqual(M.quote_in_corpus("색은 셋만 쓴다: 파랑 계열 · 회색", corp), "CLAUDE.md")
        self.assertIsNone(M.quote_in_corpus("존재하지 않는 문장입니다 정말로", corp))

    def test_repeat_score_copies_count_once(self):
        t = {"/a.md": "2026-05-02 지적", "/b.md": "2026-05-02 지적", "/c.md": "05-04 와 05-07 에 또 지적"}
        d = lambda p: {"path": p, "mtime": datetime.datetime(2026, 9, 1).timestamp()}  # noqa: E731
        s1, _ = M.repeat_score([[d("/a.md"), d("/b.md")]], t)  # 복사본 2개 = 1개
        self.assertEqual(s1, 1)
        s2, dates = M.repeat_score([[d("/a.md")], [d("/c.md")]], t)
        self.assertEqual(s2, 3)
        self.assertIn("2026-05-07", dates)
        s3, _ = M.repeat_score([[d("/x.md")]], {"/x.md": "날짜 없음"})  # 날짜 없으면 mtime 하나
        self.assertEqual(s3, 1)

    def test_archive_only_dead_folders_and_scripts(self):
        arch = [{"name": "n", "keep": "/p/-Users-dev-A/memory/n.md",
                 "archive": [{"path": "/p/-Users-dev-Dead/memory/n.md", "mtime": "x"},
                             {"path": "/p/-Users-dev-Live/memory/n.md", "mtime": "x"}]}]
        with mock.patch.object(M, "_workspace_missing", side_effect=lambda p: p.endswith("-Dead")):
            moves, kept = M.plan_archive(arch)
        self.assertEqual([m["path"] for m in moves], ["/p/-Users-dev-Dead/memory/n.md"])
        self.assertEqual(kept, 1)
        with tempfile.TemporaryDirectory() as td:
            n = M.write_archive_scripts(moves, td, "2026-10-01")
            a = open(os.path.join(td, "apply-archive.sh"), encoding="utf-8").read()
            u = open(os.path.join(td, "undo-archive.sh"), encoding="utf-8").read()
            self.assertIn("_보관/2026-10-01", a)
            self.assertIn("mv", u)
            self.assertNotIn("rm ", a)
            self.assertEqual(n, 0)

    def test_split_broken(self):
        now = 1_000_000_000
        B = [{"paths": ["a"], "handoff": True, "mtime": 0},
             {"paths": ["b"], "handoff": False, "mtime": now - 86400},
             {"paths": ["c"], "handoff": False, "mtime": now - 90 * 86400}]
        act, old = M.split_broken(B, now)
        self.assertEqual((len(act), len(old)), (2, 1))

    def test_merge_rejects_truncation_text(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.md")
            open(p, "w").write("본문")
            docs = {p: {"path": p, "mtime": 1}}
            m = {"key": "k", "name": "n", "members": [{"path": p}], "merged": None, "status": "pending"}
            ok = M.Budget(5, runner=lambda pr: ('[{"id":"m1","merged":"원본이 잘려 못 옮겼다"}]', 0))
            deferred, rej = M.run_merges([m], ok, dict(M.DEFAULTS), set(), docs)
            self.assertEqual((m["status"], rej, len(deferred)), ("rejected-truncation", 1, 1))
            m2 = dict(m, status="pending")
            ok2 = M.Budget(5, runner=lambda pr: ('[{"id":"m1","merged":"깨끗한 문안"}]', 0))
            M.run_merges([m2], ok2, dict(M.DEFAULTS), set(), docs)
            self.assertEqual(m2["status"], "written")

    def test_merge_respects_weekly_cap_and_call_cap(self):
        with tempfile.TemporaryDirectory() as td:
            docs, ms = {}, []
            for i in range(9):
                p = os.path.join(td, "%d.md" % i)
                open(p, "w").write("x")
                docs[p] = {"path": p, "mtime": 1}
                ms.append({"key": "k%d" % i, "name": "n", "members": [{"path": p}], "merged": None, "status": "pending"})
            b = M.Budget(1, runner=lambda pr: ("[]", 0))
            deferred, _ = M.run_merges(ms, b, dict(M.DEFAULTS), set(), docs)
            self.assertEqual(b.calls, 1)  # 호출 상한
            self.assertEqual(len(deferred), 9)

    def test_report_within_3kb(self):
        cfg = dict(M.DEFAULTS)
        P = {"archive_plan": {"moves": [1] * 70, "kept_active": 3, "index_lines": 2},
             "merges": [{"status": "written", "name": "n%d" % i} for i in range(5)],
             "rules": [{"rule": "아주 긴 규칙 문장 " * 10} for _ in range(5)],
             "rules_covered": [{"theme_id": "t"}] * 3,
             "handoff": [{"path": "/a/b%d.md" % i, "reasons": ["크기 16KB > 15KB"]} for i in range(6)],
             "broken_refs": [{"paths": ["x"] * 9, "handoff": True, "mtime": 0}] * 30}
        st = {"sec": 1, "calls": 4, "max_calls": 8, "cost": 1.2, "deferred": "합침 3묶음"}
        out = M.render_report("2026-10-01", False, P, st, cfg)
        self.assertLessEqual(len(out.encode("utf-8")), cfg["report_max_bytes"])
        self.assertIn("apply-archive.sh", out)
        self.assertNotIn("~/Developer/projects/brain", out)
        self.assertIn(M.os.path.join(M.ROOT, "data/maintain/2026-10-01"), out)


    def test_scope_and_session_activity(self):
        self.assertEqual(M.scope_of(["Developer-webapp-web-app-project", "Desktop-web-app-project"]), ("프로젝트", "webapp"))
        self.assertEqual(M.scope_of(["Developer-notes", "Developer-docs"]), ("전역", None))
        self.assertEqual(M.scope_of(["Developer-projects-testDemo", "Developer-notes"])[0], "전역")  # 여러 곳 → 전역
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, HOME_PROJECT + "-Developer-webapp-web-app-project")
            os.makedirs(d)
            f = os.path.join(d, "s.jsonl")
            with open(f, "w") as fh:
                fh.write("{}")
            now = os.stat(f).st_mtime
            self.assertTrue(M.recent_session(["Developer-webapp-web-app-project"], 30, td, now + 86400))
            self.assertFalse(M.recent_session(["Developer-webapp-web-app-project"], 30, td, now + 40 * 86400))
            self.assertFalse(M.recent_session(["Developer-nothing"], 30, td, now))

    def test_one_line_rule_never_truncates(self):
        self.assertEqual(M.one_line_rule({"rule_short": "커밋은 하지 않는다.", "rule": "x" * 300}), "커밋은 하지 않는다.")
        self.assertEqual(M.one_line_rule({"rule_short": "너무 긴 " * 60 + "문장이다.", "rule": "첫 문장이다. 둘째 문장이다."}), "첫 문장이다.")
        self.assertIsNone(M.one_line_rule({"rule_short": "", "rule": "길게 이어지는 " * 40}))

    def test_report_drops_candidates_to_fit(self):
        cfg = dict(M.DEFAULTS, report_max_bytes=900)
        rs = [{"scope": "전역", "project": None, "rule_short": "규칙 문장 %d 번은 이렇게 한다." % i} for i in range(5)]
        P = {"archive_plan": {"moves": [], "kept_active": 0, "index_lines": 0}, "merges": [], "rules": rs,
             "rules_covered": [], "handoff": [], "broken_refs": []}
        st = {"sec": 1, "calls": 1, "max_calls": 8, "cost": 0.1, "deferred": ""}
        out = M.render_report("2026-10-01", False, P, st, cfg)
        self.assertLessEqual(len(out.encode("utf-8")), 900)
        for ln in out.split("\n"):
            if ln.startswith("   - "):
                self.assertTrue(ln.endswith("."))  # 잘린 문장 없음


    def test_run_promote_scopes_and_closed_projects(self):
        with tempfile.TemporaryDirectory() as td:
            def grp(name, dirs):
                ds = []
                for dn in dirs:
                    pth = os.path.join(td, name + dn + ".md")
                    with open(pth, "w") as fh:
                        fh.write("2026-05-02 와 2026-05-04 지적")
                    ds.append(dict(doc(pth, name + dn, 1, dn), name=name, description="d"))
                return {"docs": ds, "clusters": [[d] for d in ds], "score": 2, "dates": ["a", "b"]}
            cands = [grp("g", ["Developer-notes", "Developer-docs"]),
                     grp("p", ["Developer-webapp-web-app-project", "Desktop-web-app-project"])]

            class Stub:
                corpus = {}

                def top(self, q, k=3):
                    return []
            ans = '[{"id":"g1","rule":"전역 규칙.","rule_short":"전역 규칙.","evidence":"e","covered":false}]'
            b = M.Budget(3, runner=lambda pr: (ans, 0.1))
            cfg = dict(M.DEFAULTS, sessions_base=td)
            new, cov, st = M.run_promote(cands, b, cfg, set(), ridx=Stub())
            self.assertEqual([r["scope"] for r in new], ["전역"])
            self.assertEqual([c["project"] for c in st["closed"]], ["webapp"])  # 세션 기록 없는 프로젝트는 제안 안 함
            self.assertEqual(st["sent"], 1)

    def test_run_promote_excludes_ended_projects(self):
        """ended_projects 에 든 프로젝트는 최근 세션이 있어도 report 에서 제외"""
        with tempfile.TemporaryDirectory() as td:
            def grp(name, dirs):
                ds = []
                for dn in dirs:
                    pth = os.path.join(td, name + dn + ".md")
                    with open(pth, "w") as fh:
                        fh.write("2026-05-02 와 2026-05-04 지적")
                    ds.append(dict(doc(pth, name + dn, 1, dn), name=name, description="d"))
                return {"docs": ds, "clusters": [[d] for d in ds], "score": 2, "dates": ["a", "b"]}
            # ended_projects 에 testdemo 추가 → 세션 기록이 있어도 closed 로 분류
            cands = [grp("shop", ["Developer-projects-testdemo", "Desktop-testdemo"])]

            class Stub:
                corpus = {}

                def top(self, q, k=3):
                    return []
            # 세션 기록 생성
            d = os.path.join(td, HOME_PROJECT + "-Developer-projects-testdemo")
            os.makedirs(d)
            with open(os.path.join(d, "s.jsonl"), "w") as fh:
                fh.write("{}")
            ans = '[{"id":"g1","rule":"규칙.","rule_short":"규칙.","evidence":"e","covered":false}]'
            b = M.Budget(3, runner=lambda pr: (ans, 0.1))
            cfg = dict(M.DEFAULTS, sessions_base=td, ended_projects=["testdemo"])
            new, cov, st = M.run_promote(cands, b, cfg, set(), ridx=Stub())
            self.assertEqual(len(new), 0)  # 제안이 없음
            self.assertEqual([c["project"] for c in st["closed"]], ["testdemo"])  # ended_projects 에 있으므로 closed


    def _auto(self, counts, days, ran):
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "state.json")
            last = (datetime.datetime.now() - datetime.timedelta(days=days)).isoformat()
            with open(sp, "w") as fh:
                json.dump({"done": {}, "seen": {"merge": [], "promote": []}, "last_run": last}, fh)
            base = {"new_merge": 0, "new_promote": 0, "deferred": 0, "broken_active": 3,
                    "seeded": False, "_seed": {}}
            base.update(counts)
            called = []
            with mock.patch.object(M, "ensure_index"):
                go, why, rec, _ = M.auto(dict(M.DEFAULTS), check_fn=lambda *a: base,
                                         run_fn=lambda: called.append(1), state_path=sp)
            self.assertEqual((go, len(called)), (ran, 1 if ran else 0))
            self.assertTrue(os.path.exists(os.path.join(td, "last_check.json")))
            self.assertFalse(any(n.endswith("report.md") for _, _, fs in os.walk(td) for n in fs))  # 리포트는 안 만든다
            return why

    def test_auto_below_threshold_is_quiet(self):
        self._auto({"new_merge": 3, "new_promote": 4, "deferred": 5}, 3, False)

    def test_auto_triggers(self):
        self._auto({"new_merge": 6, "new_promote": 4}, 3, True)      # 새 후보 ≥ 10
        self._auto({}, 8, True)                                        # 7일 경과
        self._auto({"deferred": 10}, 3, True)                          # 이월 ≥ 10
        self._auto({"new_merge": 20, "deferred": 20}, 0.5, False)     # 최소 간격 안에서는 조용히

    def test_auto_runs_once_with_llm_disabled(self):
        with tempfile.TemporaryDirectory(dir=tests.TEST_ROOT) as td:
            config = {"dupe_jaccard": 0.5, "record": {"llm_extract": False}}
            with open(os.path.join(td, "index.json"), "w", encoding="utf-8") as fh:
                json.dump({"records": []}, fh)
            with mock.patch.object(M, "DATA", td), mock.patch.object(M, "load_config", return_value=config), \
                    mock.patch.object(M, "load_memory_docs", return_value=[]), \
                    mock.patch.object(M, "claude_json") as model:
                self.assertTrue(M.auto()[0])
                second, why, _, result = M.auto()
                self.assertFalse(second)
                self.assertIn("최소 간격", why)
                self.assertIsNone(result)
                self.assertIn("last_run", M.load_state())
                model.assert_not_called()
            report = os.path.join(td, "maintain", datetime.date.today().isoformat(), "report.md")
            with open(report, encoding="utf-8") as fh:
                self.assertIn("기계 판정만", fh.read())

    def test_mechanical_run_preserves_seen_and_done(self):
        with tempfile.TemporaryDirectory(dir=tests.TEST_ROOT) as td:
            config = {"dupe_jaccard": 0.5, "record": {"llm_extract": False}}
            os.mkdir(os.path.join(td, "maintain"))
            previous = {"seen": {"merge": ["merge-a"], "promote": ["promote-a"]},
                        "done": {"merge-a": "2025-01-01", "promote-a": "2026-09-01"},
                        "last_run": "2026-09-01T02:00:00"}
            with open(os.path.join(td, "index.json"), "w", encoding="utf-8") as fh:
                json.dump({"records": []}, fh)
            with mock.patch.object(M, "DATA", td), mock.patch.object(M, "load_config", return_value=config), \
                    mock.patch.object(M, "load_memory_docs", return_value=[]):
                M.save_state(previous)
                M.run()
                current = M.load_state()
                self.assertNotEqual(current["last_run"], previous["last_run"])
                self.assertEqual(current["seen"], previous["seen"])
                self.assertEqual(current["done"], previous["done"])
                config["record"]["llm_extract"] = True
                with mock.patch.object(M, "build_dupe_proposals", return_value=([], [{"key": "merge-a", "members": []}])), \
                        mock.patch.object(M, "_promote_keys", return_value=["promote-a"]):
                    counts = M.mechanical_check(M.mcfg(config), datetime.date.today(), current)
                self.assertEqual((counts["new_merge"], counts["new_promote"], counts["deferred"]), (0, 0, 0))

    def test_decisions_respect_configured_cap(self):
        cfg = dict(M.DEFAULTS)
        P = {"archive_plan": {"moves": [1] * 5, "kept_active": 0, "index_lines": 0},
             "merges": [{"status": "written", "name": "n"}],
             "rules": [{"scope": "전역", "project": None, "rule_short": "전역 규칙이다."},
                       {"scope": "프로젝트", "project": "p", "rule_short": "프로젝트 규칙이다."}],
             "rules_covered": [],
             "broken_refs": [{"paths": ["x"], "handoff": True, "mtime": 0}]}
        st = {"sec": 1, "calls": 1, "max_calls": 8, "cost": 0.1, "deferred": ""}
        out = M.render_report("2026-10-01", False, P, st, dict(cfg, max_decisions=3))
        self.assertEqual(len([l for l in out.split("\n") if re.match(r"^\d+\. ", l)]), 3)
        out5 = M.render_report("2026-10-01", False, P, st, cfg)
        self.assertEqual(len([l for l in out5.split("\n") if re.match(r"^\d+\. ", l)]), 4)
        self.assertIn("# 정리 리포트 2026-10-01", out5)
        self.assertTrue(out5.rstrip().split("\n")[-3].startswith("실행만 하면 되는 것"))
        self.assertEqual(out5.rstrip().split("\n")[-1], "다 보면 `brain notify --ack`")  # 보관 스크립트는 결정이 아님


    def test_notify_and_ack(self):
        from brain import notify as N
        with tempfile.TemporaryDirectory(dir=tests.TEST_ROOT) as td:
            self.assertIsNone(N.message(td))  # 리포트 없음 → 무출력
            for d, title in (("2026-10-01", "# 정리 리포트 2026-10-01"), ("2026-10-03", "# 정리 리포트 2026-10-03 (dry-run)")):
                os.makedirs(os.path.join(td, d))
                with open(os.path.join(td, d, "report.md"), "w", encoding="utf-8") as fh:
                    fh.write(title + "\n\n## 이번 주 결정\n1. a\n2. b\n")
            m = N.message(td)  # dry-run 은 무시하고 정식 리포트 알림
            self.assertIn("(2026-10-01): 결정 2개 — " + os.path.join(td, "2026-10-01", "report.md"), m)
            self.assertTrue(m.endswith("세션 첫 답에서 오너에게 먼저 알린다."))
            self.assertEqual(N.ack(td), "2026-10-01")
            self.assertIsNone(N.message(td))  # 확인함 → 무출력
            p = os.path.join(td, "2026-10-01", "report.md")
            os.utime(p, (os.stat(p).st_atime, os.stat(p).st_mtime + 10))
            self.assertIsNone(N.message(td))  # 시각만 바뀜
            os.mkdir(os.path.join(td, "2026-10-04"))
            latest = os.path.join(td, "2026-10-04", "report.md")
            with open(latest, "w", encoding="utf-8") as fh:
                fh.write("# 정리 리포트 2026-10-04\n\n## 이번 주 결정\n1. a\n2. b\n\n실행 시간 변경\n")
            self.assertIsNone(N.message(td))
            with open(latest, "w", encoding="utf-8") as fh:
                fh.write("# 정리 리포트 2026-10-04\n\n## 이번 주 결정\n1. a\n2. c\n")
            self.assertIn("결정 2개", N.message(td))

    def test_notify_reads_legacy_ack(self):
        from brain import notify as N
        with tempfile.TemporaryDirectory(dir=tests.TEST_ROOT) as td:
            for d in ("2026-10-01", "2026-10-02"):
                os.mkdir(os.path.join(td, d))
                p = os.path.join(td, d, "report.md")
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write("# 정리 리포트 %s\n\n## 이번 주 결정\n1. a\n" % d)
                if d == "2026-10-01":
                    with open(os.path.join(td, "acked.json"), "w", encoding="utf-8") as fh:
                        json.dump({d: int(os.stat(p).st_mtime)}, fh)
            self.assertIsNone(N.message(td))


class DailyIndex(unittest.TestCase):
    def setUp(self):
        from brain import indexer
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.td = self.tmp.name
        for module in (M, indexer):
            p = mock.patch.object(module, "DATA", self.td)
            p.start()
            self.addCleanup(p.stop)
        self.cfg = dict(M.DEFAULTS)

    def auto_closed(self, check=None, run=None):
        sp = os.path.join(self.td, "maintain", "state.json")
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        with open(sp, "w") as f:
            json.dump({"last_run": datetime.datetime.now().isoformat()}, f)
        counts = {"new_merge": 0, "new_promote": 0, "deferred": 0,
                  "broken_active": 0}
        return M.auto(self.cfg, check_fn=check or (lambda *a: counts),
                      run_fn=run or mock.Mock(), state_path=sp)

    def test_closed_gate_refreshes_before_check_and_reuses_fresh_index(self):
        from brain import indexer
        ip = os.path.join(self.td, "index.json")
        with open(ip, "w") as f:
            f.write("{}")
        os.utime(ip, (1, 1))

        def build(**kw):
            self.assertTrue(kw["embed"])
            os.utime(ip, None)
            return {"files": 0, "embed": {"new": 0}}

        def check(*a):
            self.assertGreater(os.stat(ip).st_mtime, 1)
            return {"new_merge": 0, "new_promote": 0, "deferred": 0}

        run = mock.Mock()
        with mock.patch.object(indexer, "build", side_effect=build) as b:
            self.assertFalse(self.auto_closed(check, run)[0])
            M.ensure_index(self.cfg)  # run()의 중복 호출도 재생성하지 않는다
            b.assert_called_once_with(embed=True, daytime=True)
        run.assert_not_called()

    def test_embed_failure_persists_and_is_visible_until_recovery(self):
        from brain import indexer
        from brain.record import hooks, status
        from brain.record.db import connect
        cfg = {"index_md_max_lines": 100}
        with mock.patch.object(indexer, "collect", return_value=[]), \
                mock.patch.object(indexer, "record_chunks", return_value=[]), \
                mock.patch.object(indexer, "load_config", return_value=cfg), \
                mock.patch("brain.embed.sync", side_effect=RuntimeError("ollama off")):
            self.auto_closed()
        with open(os.path.join(self.td, "maintain", "index_refresh.json")) as f:
            rec = json.load(f)
        self.assertEqual((rec["index"], rec["embed"]), ("success", "failed"))
        self.assertTrue(os.path.exists(os.path.join(self.td, "index.json")))
        con = connect(os.path.join(self.td, "test.db"))
        self.addCleanup(con.close)
        c = {"log": os.path.join(self.td, "record.log"), "start_inject_chars": 6000}
        self.assertIn("ollama off", "\n".join(status.summary_lines(con, c)))
        self.assertIn("ollama off", hooks.start_context(con, c))
        with mock.patch.object(indexer, "build") as b:
            M.ensure_index(self.cfg)
            b.assert_not_called()
        with mock.patch.object(M, "auto", return_value=(False, "관문 닫힘", {}, None)), \
                mock.patch("builtins.print") as output:
            self.assertEqual(M.main(["--auto"]), 1)
            self.assertIn("ollama off", str(output.call_args_list))
        os.utime(os.path.join(self.td, "index.json"), (1, 1))
        with mock.patch.object(indexer, "build", return_value={"embed": {"new": 0}}):
            M.ensure_index(self.cfg)
        self.assertNotIn("ollama off", "\n".join(status.summary_lines(con, c)))

    def test_skipped_embedding_and_locked_index_are_not_success(self):
        from brain import indexer
        for result, expected in (({"files": 1, "embed": {"skipped": "offline"}}, ("success", "skipped")),
                                 ({"skipped": "locked"}, ("skipped", "skipped"))):
            with mock.patch.object(indexer, "build", return_value=result):
                self.auto_closed()
            with open(os.path.join(self.td, "maintain", "index_refresh.json")) as f:
                rec = json.load(f)
            self.assertEqual((rec["index"], rec["embed"]), expected)
            with mock.patch.object(M, "auto", return_value=(False, "관문 닫힘", {}, None)), \
                    mock.patch("builtins.print"):
                self.assertEqual(M.main(["--auto"]), 1)


class MaintainRegressions(unittest.TestCase):
    today = datetime.date(2026, 10, 1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.cfg = dict(M.DEFAULTS, global_claude_md=str(self.root / "CLAUDE.md"),
                        global_skills_glob=str(self.root / "skills/*/SKILL.md"),
                        themes_file=str(self.root / "themes.json"))
        self.source_cfg = {"dupe_jaccard": 0.5, "rules_dir": "", "record": {"llm_extract": False},
                           "maintain": self.cfg}
        self.stats = dict(sec=1, calls=0, max_calls=8, cost=0, errors=[])
        self.proposals = dict(archive_plan=dict(moves=[], kept_active=0, index_lines=0), archive=[],
                              merges=[], rules=[], rules_covered=[], handoff=[], promote_stats={}, broken_refs=[])
        self.patch(M, "DATA", str(self.root))
        self.patch(M, "load_config", return_value=self.source_cfg)
        self.patch(M, "ensure_index")
        self.patch(M.time, "time", return_value=1790812800)
        self.patch(M.os.path, "expanduser", side_effect=lambda p: str(self.root) + p[1:] if p.startswith("~") else p)

    def patch(self, obj, name, *args, **kwargs):
        patcher = mock.patch.object(obj, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def index(self, *paths):
        from brain import dupes
        self.patch(dupes, "DATA", str(self.root))
        self.write("index.json", json.dumps({"records": [
            dict(path=str(p), axis="memory:d", description="", type="feedback") for p in paths
        ]}))

    def merge(self, text):
        path = str(self.write("note.md", text))
        proposal = dict(key="merge", name="note", members=[{"path": path}], merged=None, status="pending")
        return proposal, {path: dict(path=path, mtime=1)}

    def test_claude_disables_hooks_sessions_and_tools(self):
        from brain import llm
        from brain.record import claude, usage
        self.patch(claude, "CWD", str(self.root))
        tempdir = self.patch(tempfile, "mkdtemp", return_value=str(self.root / "temporary"))
        self.patch(usage, "guard_call")
        self.patch(usage, "record_call")
        result = SimpleNamespace(returncode=0, stderr="", stdout='{"type":"result","result":"ok"}')
        execute = self.patch(llm.subprocess, "run", return_value=result)
        self.assertEqual(llm.call_claude("test", c={"llm_extract": True}), ("ok", 0.0))
        cmd = execute.call_args.args[0]
        for flag, arg in (("--settings", claude.NO_HOOKS), ("--tools", ""), ("--disallowedTools", "mcp__*")):
            self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], arg)
        self.assertIn("--no-session-persistence", cmd)
        self.assertEqual(execute.call_args.kwargs["cwd"], str(self.root))
        tempdir.assert_not_called()

    def test_disabled_blocks_every_shared_call_kind_before_budget(self):
        from brain import llm
        from brain.record import usage
        guard = self.patch(usage, "guard_call", side_effect=llm.BudgetBlocked("unexpected budget check"))
        execute = self.patch(llm.subprocess, "run")
        for kind in ("brain", "maintain", "eval", "promote", "arbitrary", None):
            with self.subTest(kind=kind), self.assertRaisesRegex(llm.BudgetBlocked, "llm_extract=true"):
                llm.call_claude("test", kind=kind, c={"llm_extract": False})
        guard.assert_not_called()
        execute.assert_not_called()

    def test_manual_model_commands_explain_disabled_setting(self):
        from brain import __main__ as cli, audit, evalset, llm, promote, record
        from brain.record import usage
        self.patch(record, "cfg", return_value={"llm_extract": False})
        self.patch(usage, "guard_call", side_effect=AssertionError("unexpected budget check"))
        self.patch(llm.subprocess, "run", side_effect=AssertionError("unexpected model call"))
        self.patch(audit, "load_config", return_value=self.source_cfg)
        self.patch(cli, "load_config", return_value=self.source_cfg)
        groups = self.patch(promote, "groups_for_promote", return_value=[])
        chunks = self.patch(evalset, "load_chunks", return_value=[])
        self.patch(evalset, "PATH", str(self.root / "eval.json"))
        self.patch(evalset, "load_config", return_value=self.source_cfg)
        self.index()
        for main, args in ((cli.main, ["promote"]), (cli.main, ["eval", "--regen"]),
                           (cli.main, ["eval"]), (cli.main, ["audit", "--transcript", "unused.jsonl"]),
                           (M.main, [])):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()) as err, \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                try:
                    main(args)
                except SystemExit:
                    pass
                self.assertIn("record.llm_extract=true", err.getvalue() + out.getvalue())
        groups.assert_not_called()
        chunks.assert_not_called()

    def test_legacy_handoff_absent_from_owner_decisions(self):
        self.proposals["handoff"] = [{"path": "/x/HANDOFF/old.md", "reasons": ["크기 초과"]}]
        report = M.render_report(str(self.today), False, self.proposals, self.stats, self.cfg)
        self.assertNotIn("낡은 인계", report)
        self.assertIn("옛 인계 문서는 읽기 전용이라 점검하지 않는다", report)

    def test_dry_run_preserves_official_report_and_state(self):
        from brain import notify
        self.index()
        _, _, formal = M.run(today=self.today)
        files = [Path(formal) / name for name in ("report.md", "proposals.json", "details.md")]
        files.append(self.root / "maintain/state.json")
        before = [p.read_bytes() for p in files]
        _, _, practice = M.run(dry_run=True, today=self.today)
        self.assertNotEqual(practice, formal)
        self.assertEqual([p.read_bytes() for p in files], before)
        self.assertIn(" (dry-run)", (Path(practice) / "report.md").read_text(encoding="utf-8"))
        self.assertEqual(notify.latest_report(str(self.root / "maintain"))[1], str(files[0]))

    def test_mechanical_counts_exclude_ended_project_with_recent_session(self):
        self.index()
        self.patch(M, "recent_session", return_value=True)
        self.patch(M, "promote_groups", return_value=[
            dict(score=3, docs=[dict(dir="Developer-projects-testdemo", path="/note.md")])
        ])
        counts = M.mechanical_check(self.cfg, self.today, {"seen": {"merge": [], "promote": []}})
        self.assertEqual((counts["new_promote"], counts["deferred"]), (0, 0))

    def test_oversized_merge_is_manual_and_excluded_from_auto(self):
        self.index()
        merge, docs = self.merge("한" * 11)
        self.cfg["merge_max_chars"] = 10
        self.patch(M, "build_dupe_proposals", return_value=([], [merge]))
        budget = M.Budget(1, runner=mock.Mock(side_effect=AssertionError("unexpected model call")))
        deferred, _ = M.run_merges([merge], budget, self.cfg, set(), docs)
        self.assertEqual((merge["status"], deferred, budget.calls), ("too-large", [], 0))
        counts = M.mechanical_check(self.cfg, self.today, {"seen": {"merge": [], "promote": []}})
        self.assertEqual((counts["new_merge"], counts["deferred"]), (0, 0))
        self.write("note.md", "한" * 10)
        counts = M.mechanical_check(self.cfg, self.today, {"seen": {"merge": [], "promote": []}})
        self.assertEqual((counts["new_merge"], counts["deferred"]), (1, 1))

    def test_missing_indexed_memory_is_counted_and_skipped(self):
        from brain import promote, record
        existing = self.write("existing.md", "# 메모")
        self.index(existing, self.root / "gone.md")
        counts = M.mechanical_check(self.cfg, self.today, {})
        self.assertEqual(counts["memory_skipped"], 1)
        _, stats, out = M.run(today=self.today)
        self.assertEqual(stats["memory_skipped"], 1)
        self.assertIn("건너뛴 메모 파일 1개", (Path(out) / "report.md").read_text(encoding="utf-8"))
        self.patch(record, "cfg", return_value={"llm_extract": True})
        self.patch(promote, "DATA", str(self.root))
        self.patch(promote, "groups_for_promote", return_value=[[
            {"name": "메모", "dir": "d", "path": str(self.root / "gone.md")}
        ]])
        model = self.patch(promote, "run_claude", side_effect=AssertionError("unexpected model call"))
        promote.run()
        self.assertIn("건너뜀", (self.root / "rules-proposal.md").read_text(encoding="utf-8"))
        model.assert_not_called()

    def test_archive_requires_evidence_of_missing_workspace(self):
        paths = ["Desktop/live", "Developer/a/b/c/d", "Developer/.hidden", "Developer/gone", "unknown",
                 "Developer/ambiguous-name"]
        for path in paths[:3]:
            (self.root / path).mkdir(parents=True)
        archive = {"name": "note", "keep": str(self.root / "keep.md"), "archive": []}
        for relative in paths:
            cwd = str(self.root / relative)
            session = Path(".claude/projects") / project_dir_name(cwd)
            if relative != "unknown":
                self.write(session / "session.jsonl", json.dumps({"cwd": cwd}) + "\n")
            note = self.write(session / "memory/note.md", "복사본")
            archive["archive"].append({"path": str(note)})
        alias = self.root / "Developer/ambiguous/name"
        alias.mkdir(parents=True)
        session = Path(".claude/projects") / project_dir_name(str(alias))
        self.write(session / "other.jsonl", json.dumps({"cwd": str(alias)}) + "\n")
        self.index()
        self.patch(M, "build_dupe_proposals", return_value=([archive], []))
        proposals, _, _ = M.run(today=self.today)
        self.assertEqual([m["path"] for m in proposals["archive_plan"]["moves"]],
                         [archive["archive"][3]["path"]])
        self.assertEqual(proposals["archive_plan"]["kept_active"], 5)

    def test_merge_finds_batch_json_after_explanatory_array(self):
        merge, docs = self.merge("본문")
        text = '설명 [1] 참고. [{"id":"m1","merged":"합친 문안"}]'
        budget = M.Budget(1, runner=lambda p: (text, 0))
        M.run_merges([merge], budget, self.cfg, set(), docs)
        self.assertEqual((merge["status"], merge["merged"]), ("written", "합친 문안"))

    def test_batch_without_expected_json_reports_error(self):
        merge, docs = self.merge("본문")
        budget = M.Budget(1, runner=lambda p: ('설명 [1]과 [{"other": "m1"}]만 있다', 0))
        deferred, rejected = M.run_merges([merge], budget, self.cfg, set(), docs)
        self.assertEqual((deferred, rejected), ([merge], 0))
        self.assertTrue(budget.errors)

    def test_report_trims_project_rules_before_global_rules(self):
        for scope, word in (("전역", "global"), ("프로젝트", "project")):
            for n in range(3):
                self.proposals["rules"].append(dict(scope=scope, project="p", rule_short=word + str(n) + " " + "x" * 90 + "."))
        self.cfg["report_max_bytes"] = 900
        report = M.render_report(str(self.today), False, self.proposals, self.stats, self.cfg)
        self.assertLessEqual(len(report.encode()), 900)
        self.assertIn("global0", report)
        self.assertNotIn("project2", report)

    def test_broken_refs_skip_legacy_handoff_sources(self):
        top = self.write("Developer/HANDOFF/top.md", "~/missing-top")
        nested = self.write("Developer/axis/HANDOFF/nested.md", "~/missing-nested")
        reference = self.write("reference.md", "[[top]] [[nested]] ~/missing-reference")
        self.index(reference, top, nested)
        self.assertEqual(M.broken_ref_proposals(), [
            {"file": str(reference), "paths": ["~/missing-reference"], "mtime": reference.stat().st_mtime},
        ])

    def test_run_and_auto_share_exclusive_lock(self):
        self.index()
        original = M.build_dupe_proposals
        unexpected = mock.Mock()

        def build(*args):
            self.assertFalse(M.auto(check_fn=lambda *a: {}, run_fn=unexpected)[0])
            return original(*args)
        with mock.patch.object(M, "build_dupe_proposals", side_effect=build):
            M.run(today=self.today)
        unexpected.assert_not_called()
        self.assertFalse((self.root / "maintain/last_check.json").exists())
        self.assertFalse(M.auto()[0])

    def test_state_and_ack_survive_failed_atomic_replace(self):
        from brain import notify
        base = self.root / "maintain"
        self.write("maintain/state.json", '{"done":{"old":"2026-10-01"}}')
        self.write("maintain/acked.json", '{"old":"old-digest"}')
        self.write("maintain/2026-10-01/report.md", "# 정리 리포트\n\n## 이번 주 결정\n1. a\n")
        with mock.patch.object(os, "replace", side_effect=OSError("failed replacement")):
            with self.assertRaises(OSError):
                M.save_state({"done": {}})
            with self.assertRaises(OSError):
                notify.ack(str(base))
        self.assertEqual(M.load_state()["done"], {"old": "2026-10-01"})
        self.assertEqual(json.loads((base / "acked.json").read_text()), {"old": "old-digest"})

    def test_run_preserves_prior_report_artifacts(self):
        self.index()
        old = self.write("maintain/2026-01-01/report.md", "이전 정리 기록")
        audit = self.write("audit-2026-01-01.json", "{}")
        M.run(today=self.today)
        self.assertEqual(old.read_text(), "이전 정리 기록")
        self.assertEqual(audit.read_text(), "{}")

    def test_missing_merge_answer_is_not_truncation(self):
        merge, docs = self.merge("본문")
        other = dict(merge, key="other")
        budget = M.Budget(1, runner=lambda p: ('[{"id":"m2","merged":"완성 문안"}]', 0))
        deferred, rejected = M.run_merges([merge, other], budget, self.cfg, set(), docs)
        self.assertEqual((deferred, rejected), ([merge], 0))

    def test_details_use_configured_limits(self):
        self.cfg.update(active_days=7, rules_per_week=2)
        self.proposals["broken_refs"] = [{"file": "note.md", "paths": ["missing"],
                                           "mtime": M.time.time() - 8 * 86400}]
        self.proposals["promote_stats"]["closed"] = [dict(project="p", name="n", score=2, paths=["note.md"])]
        details = M.render_details(str(self.today), False, self.proposals, self.stats, self.cfg)
        self.assertIn("주당 최대 2", details)
        self.assertIn("최근 7일", details)
        self.assertIn("현역 문서 0개", details)

    def test_archive_index_matches_complete_file_name(self):
        target = self.write("memory/a.md", "메모")
        self.write("memory/MEMORY.md", "- [긴 이름](data.md)\n- [메모](a.md)\n- [[a.md|메모]]\n")
        self.assertEqual(M._memory_index_lines(str(target)), ["- [메모](a.md)", "- [[a.md|메모]]"])

    def test_undo_script_succeeds_when_destination_is_absent(self):
        from subprocess import run
        note = self.write("memory/a.md", "메모")
        # 스크립트 본문의 이동 명령은 실행되지 않는다. 예정 보관 경로가 없다.
        M.write_archive_scripts([{"path": str(note)}], str(self.root), str(self.today))
        self.assertEqual(run(["/bin/sh", str(self.root / "undo-archive.sh")], capture_output=True).returncode, 0)
        self.assertEqual(note.read_text(), "메모")

    def _archive(self, note):
        from subprocess import run
        M.write_archive_scripts([{"path": str(note)}], str(self.root), str(self.today))
        return lambda name: run(["/bin/sh", str(self.root / name)], capture_output=True, text=True)

    def test_archive_apply_and_undo_round_trip(self):
        note = self.write("memory/a.md", "메모")
        script = self._archive(note)
        done = self.root / "memory" / "_보관" / str(self.today) / "a.md"
        self.assertEqual(script("apply-archive.sh").returncode, 0)
        self.assertEqual((done.read_text(), note.exists()), ("메모", False))
        self.assertEqual(script("undo-archive.sh").returncode, 0)
        self.assertEqual((note.read_text(), done.exists()), ("메모", False))

    def test_archive_apply_keeps_both_when_destination_exists_or_note_changed(self):
        note = self.write("memory/a.md", "새 메모")
        script = self._archive(note)
        done = self.root / "memory" / "_보관" / str(self.today) / "a.md"
        done.parent.mkdir(parents=True)
        done.write_text("이전 보관본")
        result = script("apply-archive.sh")
        self.assertEqual(result.returncode, 1)
        self.assertIn("충돌", result.stdout)
        self.assertEqual((note.read_text(), done.read_text()), ("새 메모", "이전 보관본"))
        done.unlink()
        note.write_text("계획 뒤에 고친 메모")
        result = script("apply-archive.sh")
        self.assertEqual(result.returncode, 1)
        self.assertIn("바뀜", result.stdout)
        self.assertEqual(note.read_text(), "계획 뒤에 고친 메모")
        self.assertFalse(done.exists())

    def test_archive_undo_keeps_both_when_new_note_appeared(self):
        note = self.write("memory/a.md", "메모")
        script = self._archive(note)
        self.assertEqual(script("apply-archive.sh").returncode, 0)
        note.write_text("그 사이 새로 쓴 메모")
        result = script("undo-archive.sh")
        self.assertEqual(result.returncode, 1)
        self.assertIn("충돌", result.stdout)
        done = self.root / "memory" / "_보관" / str(self.today) / "a.md"
        self.assertEqual((note.read_text(), done.read_text()), ("그 사이 새로 쓴 메모", "메모"))

    def test_unset_rules_dir_never_globs_root(self):
        glob = self.patch(M.glob, "glob", return_value=[])
        M.RuleIndex(self.cfg)
        self.assertNotIn(mock.call("/*.md"), glob.call_args_list)

    def test_auto_failed_run_records_ran_false(self):
        self.index()
        run = mock.Mock(side_effect=RuntimeError("run failed"))
        with self.assertRaisesRegex(RuntimeError, "run failed"):
            M.auto(self.cfg, run_fn=run)
        info = json.loads((self.root / "maintain/last_check.json").read_text())
        self.assertFalse(info["ran"])
        self.assertIn("run failed", info["error"])

    def test_audit_latest_without_transcript_has_specific_error(self):
        from brain import __main__ as cli, audit, record
        self.source_cfg["record"]["llm_extract"] = True
        self.patch(cli, "load_config", return_value=self.source_cfg)
        self.patch(record, "cfg", return_value={"llm_extract": True})
        self.patch(audit, "latest_transcript", return_value=None)
        with contextlib.redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit):
            cli.main(["audit", "--latest"])
        self.assertIn("최근 트랜스크립트를 찾지 못했습니다", output.getvalue())


if __name__ == "__main__":
    unittest.main()
