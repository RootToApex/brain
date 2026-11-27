import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import json
import os
import time
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.text import tokenize, trigrams, jaccard, chunk_lines, parse_frontmatter  # noqa: E402
from brain.search import bm25_rank  # noqa: E402
from brain.audit import parse_transcript, render, resolve_target, canonical_files  # noqa: E402
from brain.llm import extract_json  # noqa: E402
from brain.embed import rrf, sync, load_store, chunk_id, embed_text, text_hash  # noqa: E402

SEARCH_CFG = dict(recency_days=30, recency_boost=0, embed=dict(topn=100, weights=[1, 1]))


class T(unittest.TestCase):
    def test_tokenize_hangul_bigram(self):
        t = tokenize("하늘바다섬 완성 Basis-12")
        for w in ("하늘바다섬", "하늘", "늘바", "바다", "다섬", "완성", "basis", "12"):
            self.assertIn(w, t)
        self.assertNotIn("섬완", t)  # 단어 경계를 넘는 bigram 없음

    def test_bm25_rank(self):
        docs = ["기타 연습 순서 기록", "하늘바다섬 완성 기준 정책", "점심 메뉴 이야기 잡담"]
        r = bm25_rank("하늘바다섬 완성", [tokenize(d) for d in docs])
        self.assertEqual(r[0][1], 1)
        self.assertEqual(len(r), 1)  # 무관 문서는 0점 제외
        r2 = bm25_rank("기타 연습", [tokenize(d) for d in docs])
        self.assertEqual(r2[0][1], 0)

    def test_chunk_headings(self):
        lines = ["서문", "# A", "a1", "a2", "## B", "b1", "```", "# 코드안", "```", "# C", "c1"]
        ch = chunk_lines(lines, 80, "T")
        self.assertEqual([(c[0], c[1], c[2]) for c in ch],
                         [(1, 1, "T"), (2, 4, "A"), (5, 9, "B"), (10, 11, "C")])

    def test_chunk_split_long(self):
        lines = ["# H"] + ["x"] * 199  # 200줄
        ch = chunk_lines(lines, 80)
        self.assertEqual([(c[0], c[1]) for c in ch], [(1, 80), (81, 160), (161, 200)])
        self.assertEqual(ch[1][2], "H (2/3)")

    def test_jaccard(self):
        self.assertEqual(jaccard(trigrams("abcdef"), trigrams("abcdef")), 1.0)
        self.assertEqual(jaccard(trigrams("abcdef"), trigrams("uvwxyz")), 0.0)
        self.assertAlmostEqual(jaccard(trigrams("abcd"), trigrams("abce")), 1 / 3)

    def test_frontmatter(self):
        fm, s = parse_frontmatter('---\nname: x\ndescription: "설명"\nmetadata:\n  type: feedback\n---\n본문')
        self.assertEqual((fm["name"], fm["description"], fm["type"], s), ("x", "설명", "feedback", 6))

    def test_transcript(self):
        rows = [
            {"type": "user", "timestamp": "2026-10-01T00:00:00Z", "message": {"content": "<system-reminder>x</system-reminder>결정: A로 간다"}},
            {"type": "assistant", "message": {"content": [
                {"type": "text", "text": "알겠다"}, {"type": "tool_use", "name": "Bash", "input": {}}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": "출력"}]}},
            {"type": "summary", "summary": "s"},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\nnot json\n")
        try:
            tr = parse_transcript(f.name)
            self.assertEqual(tr, [("user", "결정: A로 간다"), ("assistant", "알겠다")])
            self.assertEqual(parse_transcript(f.name, since="2026-10-02"), [("assistant", "알겠다")])
            self.assertEqual(len(render([("user", "a" * 70000)])), 70000 + len("[오너] "))  # 자르지 않음
            self.assertEqual(len(render([("user", "a" * 70000)], 60000)), 60000)
        finally:
            os.unlink(f.name)

    def test_transcript_roles(self):
        """서브에이전트 보고는 틀을 벗기고, 스킬 본문은 호출 인자만, 작업 알림은 버린다."""
        peer = ("Another Claude session sent a message:\n<agent-message from=\"x\">\n[Subagent hand-back] blah "
                "The report follows:\n  보고 1줄\n  보고 2줄\n</agent-message>\n\nThat other session ...")
        rows = [
            {"type": "user", "isMeta": True, "origin": {"kind": "peer"}, "message": {"content": peer}},
            {"type": "user", "isMeta": True, "message": {"content": "# Skill\n" + "본문 " * 5000 + "\n## User Request\n\n설정에 X 추가"}},
            {"type": "user", "isMeta": True, "message": {"content": "Base directory for this skill: /x\n# 스킬 본문만"}},
            {"type": "user", "origin": {"kind": "task-notification"}, "message": {"content": "<task-notification>..</task-notification>"}},
            {"type": "user", "message": {"content": "<bash-stdout>" + "z" * 9000 + "</bash-stdout>"}},
            {"type": "user", "message": {"content": "오너 말 " + "가" * 20000}},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        try:
            tr = parse_transcript(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual([r for r, _ in tr], ["agent", "meta", "user", "user"])
        self.assertEqual(tr[0][1], "보고 1줄\n보고 2줄")
        self.assertEqual(tr[1][1], "설정에 X 추가")
        self.assertLess(len(tr[2][1]), 1600)   # 셸 출력 상한
        self.assertLess(len(tr[3][1]), 6100)   # 턴 상한(앞뒤 절반)
        self.assertTrue(tr[3][1].startswith("오너 말"))

    def test_segments_cover_everything(self):
        from brain.audit import segments
        turns = [("user", "%03d" % i + "x" * 95) for i in range(50)]  # 블록 ≈ 105자
        segs = segments(turns, 1000, overlap=50)
        self.assertGreater(len(segs), 4)
        body = "\n\n".join(b for _, b in segs)
        for i in range(50):
            self.assertIn("[오너] %03d" % i, body)  # 빠지는 턴 없음
        self.assertTrue(all(len(b) <= 1000 for _, b in segs))
        self.assertEqual(segs[0][0], "")
        self.assertEqual(segs[1][0], segs[0][1][-50:])

    def test_dedupe_and_groups(self):
        from brain.audit import mech_dedupe, apply_plan
        a = {"kind": "결정", "content": "python3 실행을 전역 설정에서 허용한다", "keywords": ["python3"]}
        b = {"kind": "결정", "content": "python3 실행을 전역 설정에서 허용한다.", "keywords": ["Bash(python3:*)"]}
        c = {"kind": "사실", "content": "보관 69개 완료", "keywords": []}
        d = {"kind": "할일", "content": "settings.json 에 허용 규칙 추가", "keywords": ["settings.json"]}
        out = mech_dedupe([a, b, c])
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["keywords"], ["Bash(python3:*)", "python3"])  # 뒤쪽이 대표, 검색어는 합침
        items, dropped = apply_plan([a, c, d], {"same": [{"keep": 2, "remove": [0]}], "drop": [{"id": 1, "by": 2}]})
        self.assertEqual(dropped, 1)
        self.assertEqual([i["content"] for i in items], [d["content"]])
        self.assertIn("python3", items[0]["keywords"])
        # by 가 없거나 앞쪽이면 drop 무시(남긴다), 이상한 번호는 무시
        items, dropped = apply_plan([a, c, d], {"drop": [{"id": 2, "by": 1}, {"id": 1}, 5], "same": [{"keep": 9, "remove": [0]}]})
        self.assertEqual((len(items), dropped), (3, 0))
        items, dropped = apply_plan([a, c, d], {"drop": [{"id": 0, "by": 2}]})  # 결정은 drop 안 함
        self.assertEqual((len(items), dropped), (3, 0))
        items, _ = apply_plan([a, c], None)
        self.assertEqual(len(items), 2)

    def test_grep_corpus(self):
        from brain.audit import GrepCorpus, keywords_of
        with tempfile.TemporaryDirectory() as d:
            new = os.path.join(d, "HANDOFF")
            os.makedirs(new)
            p1 = os.path.join(new, "x.md")
            p2 = os.path.join(d, "old.md")
            open(p1, "w").write("# 결정\n- 잡담\n- 10-02 · `Bash(python3:*)` 실행 허용(전역 settings)\n- 끝\n")
            open(p2, "w").write("- `Bash(python3:*)` 옛 기록\n")
            NOW = 1_800_000_000
            os.utime(p1, (NOW - 86400, NOW - 86400))
            os.utime(p2, (NOW - 30 * 86400, NOW - 30 * 86400))
            c = GrepCorpus({}, 7, now=NOW, files=[p1, p2])
            self.assertEqual([x[0] for x in c.docs], [p1])  # 7일 넘은 문서는 제외
            kws = keywords_of({"content": "permissions.allow 에 Bash(python3:*) 추가", "keywords": ["python3 허용"]})
            self.assertIn("bash(python3:*)", kws)
            hs = c.hits(kws)
            self.assertEqual(len(hs), 1)
            self.assertEqual(hs[0][0], p1)
            self.assertIn("실행 허용", hs[0][4])
            self.assertEqual(c.hits(["없는말"]), [])

    def test_extract_items_with_fake_llm(self):
        from brain.audit import extract_items, Meter, DEFAULTS
        calls = []

        def fake(prompt):
            calls.append(prompt)
            if prompt.startswith("아래는 한 세션"):
                return '{"same":[{"keep":1,"remove":[0]}],"drop":[]}', 0.01
            n = len(calls)
            return '[{"kind":"결정","content":"항목 %d","quote":"q","keywords":["k%d"]}]' % (n, n), 0.01
        a = dict(DEFAULTS, segment_chars=12000, turn_max_chars=6000, max_segments=12, workers=1)
        turns = [("user", "x" * 5000) for _ in range(6)]
        m = Meter(fake)
        items, st = extract_items(turns, a, m, 40)
        self.assertEqual(st["segments"], 3)
        self.assertEqual(st["raw"], 3)
        self.assertEqual(len(items), 2)  # 0·1 묶임
        self.assertEqual(m.calls, 4)     # 구간 3 + 묶기 1
        self.assertAlmostEqual(m.cost, 0.04)

    def test_judge_batch_maps_ids(self):
        from brain.audit import judge_batch, Meter
        out = '[{"id":1,"verdict":"반영됨","evidence":"a.md:3"},{"id":0,"verdict":"누락","target_file":""},{"id":2,"verdict":"이상"}]'
        n = []

        def fake0(pr):
            n.append(1)
            return (out if len(n) == 1 else '{"id":0,"verdict":"이상"}'), 0.0
        m = Meter(fake0)
        its = [({"kind": "결정", "content": "c%d" % i}, ["조각"]) for i in range(3)]
        vs = judge_batch(its, [], "", m)
        self.assertEqual([v["verdict"] for v in vs], ["누락", "반영됨", "누락"])
        self.assertTrue(vs[2].get("failed"))   # 알 수 없는 verdict → 단건 재시도 → 그래도 실패면 누락 쪽으로
        self.assertFalse(vs[0].get("failed"))
        self.assertEqual(m.calls, 2)          # 묶음 1회 + 빠진 항목 단건 재시도 1회
        # 깨진 배열이라도 객체 단위로 건지고, 끝내 없는 것만 단건 재시도
        seen = []

        def fake(pr):
            seen.append(pr)
            if len(seen) == 1:
                return '[{"id":0,"verdict":"반영됨","evidence":"x"}, {"id":1, "verdict":"누락", "reason": "깨진 "따옴표"}]', 0.0
            return '{"id":0,"verdict":"불필요","reason":"r"}', 0.0
        vs = judge_batch(its[:2], [], "", Meter(fake), shared=["--- [문서 전문] a.md\n1| x"])
        self.assertEqual([v["verdict"] for v in vs], ["반영됨", "불필요"])
        self.assertEqual(len(seen), 2)
        self.assertIn("문서 전문", seen[0])

    def test_shared_docs_picks_record_docs(self):
        from brain.audit import shared_docs, DEFAULTS
        with tempfile.TemporaryDirectory() as d:
            h = os.path.join(d, "HANDOFF")
            os.makedirs(h)
            p1, p2 = os.path.join(h, "a.md"), os.path.join(d, "note.md")
            open(p1, "w").write("첫줄\n둘째")
            open(p2, "w").write("x")
            out = shared_docs([{p1: 2.0, p2: 9.0}, {p1: 1.0}], DEFAULTS)
            self.assertEqual(len(out), 1)  # 인계·메모리만
            self.assertIn("1| 첫줄\n2| 둘째", out[0])

    def test_session_memory_files(self):
        from brain.audit import session_memory_files, first_timestamp
        with tempfile.TemporaryDirectory() as d:
            tr = os.path.join(d, "s.jsonl")
            open(tr, "w").write('{"type":"x"}\n{"timestamp":"2026-10-01T00:00:00.000Z"}\n')
            t0 = first_timestamp(tr)
            self.assertEqual(t0, 1790812800.0)
            os.makedirs(os.path.join(d, "memory"))
            new, old, idx = (os.path.join(d, "memory", n) for n in ("new.md", "old.md", "MEMORY.md"))
            for p_, t in ((new, t0 + 60), (old, t0 - 60), (idx, t0 + 60)):
                open(p_, "w").write("x")
                os.utime(p_, (t, t))
            self.assertEqual(session_memory_files(tr, t0), [new])
            self.assertEqual(session_memory_files(tr, None), [])

    def test_verify_missing_only_overturns(self):
        from brain.audit import verify_missing, Meter, GrepCorpus, DEFAULTS
        c = GrepCorpus({}, 7, files=[])
        m = Meter(lambda pr: ('[{"id":0,"reason":"8줄","verdict":"반영됨","evidence":"a.md:8"},'
                              '{"id":1,"reason":"없음","verdict":"누락"}]', 0.0))
        rows = [({"kind": "결정", "content": "A"}, {"verdict": "누락", "missing": "A"}),
                ({"kind": "사실", "content": "B"}, {"verdict": "누락", "missing": "B"})]
        r = verify_missing(rows, c, DEFAULTS, m, [], "")
        self.assertEqual(r[0]["verdict"], "반영됨")
        self.assertIsNone(r[1])               # 누락 유지
        self.assertEqual(verify_missing([], c, DEFAULTS, m, [], ""), [])
        self.assertEqual(m.calls, 1)

    def test_resolve_target(self):
        with tempfile.NamedTemporaryFile(suffix=".md") as f:
            self.assertEqual(resolve_target(f.name, [f.name]), (f.name, True))
            self.assertFalse(resolve_target(f.name, [])[1])
        r, ok = resolve_target("/nonexistent/악기_결정.md", [])
        self.assertFalse(ok)
        self.assertTrue(r.startswith("새 파일 필요(확인)"))
        self.assertFalse(resolve_target("", [])[1])

    def test_canonical_files_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            handoff = os.path.join(tmp, 'HANDOFF')
            os.makedirs(handoff)
            for name in ('brain_결정.md', '_규칙.md', 'brain_2026.md'):
                with open(os.path.join(handoff, name), 'w') as f:
                    f.write('시험 정본')
            fs = canonical_files({'roots': [{'path': tmp}]})
            self.assertTrue(fs)
            self.assertTrue(all(os.path.isfile(p) for p in fs))
            self.assertFalse(any(os.path.basename(p).startswith("_") for p in fs))
            self.assertEqual(fs, [os.path.join(handoff, 'brain_결정.md')])

    def test_extract_json(self):
        self.assertEqual(extract_json('설명 ```json\n[{"a":1}]\n```'), [{"a": 1}])


class EmbedTests(unittest.TestCase):
    def _chunks(self):
        return [{"path": "/x/a.md", "axis": "g", "start": 1, "end": 3, "heading": "위임", "mtime": 0, "text": "작은 일은 서브에이전트에 맡긴다"},
                {"path": "/x/b.md", "axis": "g", "start": 1, "end": 2, "heading": "악기", "mtime": 0, "text": "기타 줄 교체일"},
                {"path": "/x/c.md", "axis": "g", "start": 1, "end": 2, "heading": "잡담", "mtime": 0, "text": "점심 메뉴"}]

    def test_rrf_sum(self):
        r = rrf([["a", "b", "c"], ["b", "c", "d"]], 60)
        d = {i: s for s, i in r}
        self.assertAlmostEqual(d["b"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(d["a"], 1 / 61)
        self.assertEqual(r[0][1], "b")  # 양쪽에 든 항목이 1위
        self.assertEqual(rrf([], 60), [])

    def test_incremental_hash(self):
        calls = []

        def fake(ts):
            calls.append(len(ts))
            return [[1.0, 0.0, 0.0] for _ in ts]
        with tempfile.TemporaryDirectory() as d:
            vp, mp = os.path.join(d, "v.f32"), os.path.join(d, "m.json")
            cfg = {"embed": {"model": "t"}}
            ch = self._chunks()
            r1 = sync(ch, cfg, fake, vp, mp)
            self.assertEqual((r1["new"], r1["reused"], r1["dim"]), (3, 0, 3))
            r2 = sync(ch, cfg, fake, vp, mp)  # 변경 없음 → 호출 없음
            self.assertEqual((r2["new"], r2["reused"]), (0, 3))
            self.assertEqual(calls, [3])
            ch[1]["text"] += " 바뀜"
            r3 = sync(ch, cfg, fake, vp, mp)
            self.assertEqual((r3["new"], r3["reused"]), (1, 2))
            st = load_store(vp, mp)
            self.assertEqual(len(st["ids"]), 3)
            self.assertEqual(len(st["vecs"]), 9)

    def test_fallback_to_bm25(self):
        from brain import embed
        from brain.search import search
        ch = self._chunks()
        for scenario, target, kwargs in (
                ("저장소 없음", "brain.embed.load_store", dict(return_value=None)),
                ("쿼리 임베딩 실패", "brain.embed.ollama_embed", dict(side_effect=OSError)),
                ("벡터 경로 예외", "brain.search._vec_ranked", dict(side_effect=ValueError))):
            with self.subTest(scenario=scenario), patch(target, **kwargs) as failing:
                store = {"dim": 2} if target == "brain.embed.ollama_embed" else None
                r = search("기타 줄", 5, chunks=ch, cfg=SEARCH_CFG, mode="hybrid", store=store)
                failing.assert_called_once()
                self.assertTrue(r and all(x["via"] == "bm25" for x in r))
                self.assertEqual(r[0]["path"], "/x/b.md")

    def test_hybrid_uses_vectors(self):
        from array import array
        from brain.search import search
        cfg = SEARCH_CFG
        ch = self._chunks()
        # 'c' 청크가 BM25 로는 0점이지만 벡터가 가깝다 → hybrid 에서 올라온다
        vecs = {0: [1.0, 0, 0], 1: [0, 1.0, 0], 2: [0, 0, 1.0]}
        st = {"dim": 3, "model": "t", "ids": [chunk_id(c) for c in ch],
              "hashes": [text_hash(embed_text(c, cfg)) for c in ch],
              "vecs": array("f", [x for i in range(3) for x in vecs[i]])}
        r = search("줄", 5, chunks=ch, cfg=cfg, mode="hybrid", store=st, qvec=[0, 0, 1.0])
        self.assertEqual({x["via"] for x in r}, {"hybrid"})
        paths = [x["path"] for x in r]
        self.assertIn("/x/c.md", paths)
        self.assertIn("/x/b.md", paths)
        rv = search("줄", 5, chunks=ch, cfg=cfg, mode="vec", store=st, qvec=[0, 0, 1.0])
        self.assertEqual(rv[0]["path"], "/x/c.md")


class SafetyTests(unittest.TestCase):
    def test_dedupe_copies(self):
        from brain.search import search
        body = "---\nname: x\ndescription: \"옛 양식 사용 금지\"\nmetadata:\n  modified: %s\n---\n본문 옛 양식 종료"
        ch = [{"path": "/a/%d/m.md" % i, "axis": "g", "start": 1, "end": 6, "heading": "m",
               "mtime": 100 + i, "text": body % i} for i in range(3)]
        r = search("양식", 5, chunks=ch, cfg=SEARCH_CFG, mode="bm25")
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["dups"], 2)
        self.assertEqual(r[0]["path"], "/a/2/m.md")  # 최신 1개

    def test_embed_text_strips_frontmatter(self):
        from brain.embed import clean_body
        t = clean_body('---\nname: x\ndescription: "설명문"\nmetadata:\n  type: feedback\n---\n본문')
        self.assertEqual(t, "설명문\n본문")

    def test_rrf_weights(self):
        d = {i: s for s, i in rrf([["a"], ["b"]], 60, [0.5, 1])}
        self.assertAlmostEqual(d["a"], 0.5 / 61)
        self.assertAlmostEqual(d["b"], 1 / 61)

    def test_lock_skips_when_held(self):
        import brain.indexer as ix
        with tempfile.TemporaryDirectory() as d:
            old = ix.DATA
            ix.DATA = d
            try:
                with ix.index_lock() as a:
                    self.assertTrue(a)
                    with ix.index_lock() as b:  # 같은 프로세스 다른 fd 도 flock 은 충돌
                        self.assertFalse(b)
                with ix.index_lock() as c:
                    self.assertTrue(c)
            finally:
                ix.DATA = old

    def test_atomic_store_reader_never_sees_partial(self):
        from array import array
        from brain import embed
        with tempfile.TemporaryDirectory() as d:
            vp, mp = os.path.join(d, "v.f32"), os.path.join(d, "m.json")
            ids = ["a", "b"]
            embed.save_store("t", 2, ids, ["h1", "h2"], array("f", [1, 0, 0, 1]), vp, mp)
            stale = os.path.join(d, load_store(vp, mp)["file"])
            real_open = open

            def racing_open(path, *args, **kwargs):
                if path == stale and args == ("rb",):
                    embed.save_store("t", 2, ids, ["h3", "h4"], array("f", [0, 1, 1, 0]), vp, mp)
                return real_open(path, *args, **kwargs)

            with patch.object(embed, 'open', side_effect=racing_open, create=True):
                store = load_store(vp, mp)
            self.assertIsNotNone(store)
            self.assertEqual(store["hashes"], ["h3", "h4"])
            self.assertEqual(store["vecs"].tolist(), [0, 1, 1, 0])
            self.assertEqual(len([f for f in os.listdir(d) if f.startswith("v.f32")]), 1)  # 옛 파일 정리

    def test_atomic_write_no_tmp_left(self):
        from brain.indexer import atomic_write
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            atomic_write(p, "a")
            atomic_write(p, "b")
            self.assertEqual(open(p).read(), "b")
            self.assertEqual(os.listdir(d), ["x.json"])

    def test_latest_transcript_refuses_when_concurrent(self):
        """가짜 projects 루트 + 가짜 now 만 본다(실제 ~/.claude/projects 를 읽지 않음)."""
        from brain.audit import latest_transcript
        with tempfile.TemporaryDirectory() as root:
            def mk(proj, name, mtime):
                os.makedirs(os.path.join(root, proj), exist_ok=True)
                p = os.path.join(root, proj, name)
                open(p, "w").close()
                os.utime(p, (mtime, mtime))
                return p
            NOW = 1_800_000_000
            self.assertIsNone(latest_transcript(now=NOW, root=root))  # 비어 있음
            a = mk("p1", "a.jsonl", NOW - 3600)
            b = mk("p2", "b.jsonl", NOW - 3000)
            self.assertEqual(latest_transcript(now=NOW, root=root), b)  # 둘 다 오래됨 → 최신
            c = mk("p1", "c.jsonl", NOW - 60)
            self.assertEqual(latest_transcript(now=NOW, root=root), c)  # 최근 1개만 → OK
            mk("p2", "d.jsonl", NOW - 120)
            with self.assertRaises(SystemExit) as cm:  # 최근 2개 → 거부
                latest_transcript(now=NOW, root=root)
            self.assertIn("--transcript", str(cm.exception))
            with self.assertRaises(SystemExit):
                latest_transcript([a, c, c], now=NOW)  # files 주입 경로도 동일 규칙


if __name__ == "__main__":
    unittest.main()
