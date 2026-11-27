import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import datetime
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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

    def test_broken_paths_and_links(self):
        with tempfile.TemporaryDirectory() as td:  # td 를 가짜 홈으로
            open(os.path.join(td, "real.md"), "w").write("x")
            os.mkdir(os.path.join(td, "Dev"))
            text = ("see ~/real.md and ~/real.md:12 and ~/gone/missing.md.\n[[Feedback_A]] [[nope-link]]\n"
                    "경로 ~/Dev에서 와 ~/ 단독 ~/Dev/x.md#앵커")
            bp, bl = M.broken_refs(text, {M._lk("feedback-a")}, home=td)
            self.assertEqual(bp, ["~/gone/missing.md", "~/Dev/x.md"])
            self.assertEqual(bl, ["nope-link"])  # Feedback_A 는 _→- 정규화로 일치

    def test_path_with_korean_particle(self):
        with tempfile.TemporaryDirectory() as td:
            os.mkdir(os.path.join(td, "Dev"))
            self.assertTrue(M.path_exists("~/Dev에서", home=td))
            self.assertFalse(M.path_exists("~/없는곳에서", home=td))

    def test_handoff_rules(self):
        cfg = dict(M.DEFAULTS)
        today = datetime.date(2026, 10, 1)
        old = datetime.datetime(2026, 8, 1).timestamp()
        new = datetime.datetime(2026, 9, 30).timestamp()
        big = "# t\n" + "가" * 6000 + "\n"  # > 15KB(UTF-8 3바이트)
        self.assertIn("크기", M.analyze_handoff("/h.md", big, new, today, cfg)["reasons"][0])
        oq = "# t\n## 열린 질문\n- 이거 정해야 함\n"
        self.assertIsNotNone(M.analyze_handoff("/h.md", oq, old, today, cfg))   # 30일+열린 질문
        self.assertIsNone(M.analyze_handoff("/h.md", oq, new, today, cfg))      # 최근 수정
        empty = "# t\n## 열린 질문\n없음\n"
        self.assertIsNone(M.analyze_handoff("/h.md", empty, old, today, cfg))
        r = M.analyze_handoff("/h.md", "# t\n\n> 갱신 09-10\n", new, today, cfg)
        self.assertIn("갱신", r["reasons"][0])
        self.assertIsNone(M.analyze_handoff("/h.md", "# t\n\n> 갱신 09-25\n", new, today, cfg))
        self.assertFalse(M.is_handoff_target("/x/HANDOFF/ACME_결정.md"))
        self.assertFalse(M.is_handoff_target("/x/HANDOFF/ACME_조사_0926.md"))
        self.assertTrue(M.is_handoff_target("/x/HANDOFF/ACME.md"))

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
        moves, kept = M.plan_archive(arch, {"-Users-dev-Live"})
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
        B = [{"paths": ["a"], "links": [], "handoff": True, "mtime": 0},
             {"paths": ["b"], "links": [], "handoff": False, "mtime": now - 86400},
             {"paths": ["c"], "links": [], "handoff": False, "mtime": now - 90 * 86400}]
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
             "broken_refs": [{"paths": ["x"] * 9, "links": [], "handoff": True, "mtime": 0}] * 30}
        st = {"sec": 1, "calls": 4, "max_calls": 8, "cost": 1.2, "deferred": "합침 3묶음"}
        out = M.render_report("2026-10-01", False, P, st, cfg)
        self.assertLessEqual(len(out.encode("utf-8")), cfg["report_max_bytes"])
        self.assertIn("apply-archive.sh", out)


    def test_scope_and_session_activity(self):
        self.assertEqual(M.scope_of(["Developer-webapp-web-app-project", "Desktop-web-app-project"]), ("프로젝트", "webapp"))
        self.assertEqual(M.scope_of(["Developer-notes", "Developer-docs"]), ("전역", None))
        self.assertEqual(M.scope_of(["Developer-projects-testDemo", "Developer-notes"])[0], "전역")  # 여러 곳 → 전역
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "-Users-dev-Developer-webapp-web-app-project")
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
            d = os.path.join(td, "-Users-dev-Developer-projects-testdemo")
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
            base = {"new_merge": 0, "new_promote": 0, "deferred": 0, "broken_active": 3, "handoff_over": 1,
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
            config = {"dupe_jaccard": 0.5, "record": {"llm_extract": False},
                      "maintain": {"handoff_glob": os.path.join(td, "*.md")}}
            with open(os.path.join(td, "index.json"), "w", encoding="utf-8") as fh:
                json.dump({"records": []}, fh)
            with mock.patch.object(M, "DATA", td), mock.patch.object(M, "load_config", return_value=config), \
                    mock.patch.object(M, "load_memory_docs", return_value=[]), \
                    mock.patch.object(M, "active_memory_dirs", return_value=set()), \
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
            config = {"dupe_jaccard": 0.5, "record": {"llm_extract": False},
                      "maintain": {"handoff_glob": os.path.join(td, "*.md")}}
            os.mkdir(os.path.join(td, "maintain"))
            previous = {"seen": {"merge": ["merge-a"], "promote": ["promote-a"]},
                        "done": {"merge-a": "2025-01-01", "promote-a": "2026-09-01"},
                        "last_run": "2026-09-01T02:00:00"}
            with open(os.path.join(td, "index.json"), "w", encoding="utf-8") as fh:
                json.dump({"records": []}, fh)
            with mock.patch.object(M, "DATA", td), mock.patch.object(M, "load_config", return_value=config), \
                    mock.patch.object(M, "load_memory_docs", return_value=[]), \
                    mock.patch.object(M, "active_memory_dirs", return_value=set()):
                M.save_state(previous)
                M.run()
                current = M.load_state()
                self.assertNotEqual(current["last_run"], previous["last_run"])
                self.assertEqual(current["seen"], previous["seen"])
                self.assertEqual(current["done"], previous["done"])
                config["record"]["llm_extract"] = True
                with mock.patch.object(M, "build_dupe_proposals", return_value=([], [{"key": "merge-a"}])), \
                        mock.patch.object(M, "_promote_keys", return_value=["promote-a"]):
                    counts = M.mechanical_check(M.mcfg(config), datetime.date.today(), current)
                self.assertEqual((counts["new_merge"], counts["new_promote"], counts["deferred"]), (0, 0, 0))

    def test_decisions_capped_at_five(self):
        cfg = dict(M.DEFAULTS)
        P = {"archive_plan": {"moves": [1] * 5, "kept_active": 0, "index_lines": 0},
             "merges": [{"status": "written", "name": "n"}],
             "rules": [{"scope": "전역", "project": None, "rule_short": "전역 규칙이다."},
                       {"scope": "프로젝트", "project": "p", "rule_short": "프로젝트 규칙이다."}],
             "rules_covered": [], "handoff": [{"path": "/a.md", "reasons": ["크기 16KB > 15KB"]}],
             "broken_refs": [{"paths": ["x"], "links": [], "handoff": True, "mtime": 0}]}
        st = {"sec": 1, "calls": 1, "max_calls": 8, "cost": 0.1, "deferred": ""}
        out = M.render_report("2026-10-01", False, P, st, dict(cfg, max_decisions=4))
        self.assertEqual(len([l for l in out.split("\n") if re.match(r"^\d+\. ", l)]), 4)
        out5 = M.render_report("2026-10-01", False, P, st, cfg)
        self.assertEqual(len([l for l in out5.split("\n") if re.match(r"^\d+\. ", l)]), 5)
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
                  "broken_active": 0, "handoff_over": 0}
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
            b.assert_called_once_with(embed=True)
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


if __name__ == "__main__":
    unittest.main()
