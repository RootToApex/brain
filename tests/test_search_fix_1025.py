"""실제 자료·모델 없이 공개 검색 경로를 검증한다."""
import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import copy
import io
import json
import os
import sqlite3
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from brain import conv, embed, indexer, search, t4, text
from brain.__main__ import main
from brain.record import hooks, rows
from brain.record.db import SCHEMA


CFG = {"recency_days": 30, "recency_boost": 0, "embed": {"topn": 100}}
Q = "폴더 이름 뭐로 하기로 했지"
N2 = "첨부 파일 상한 뭐로 하기로 했지"


class ForbiddenCall(BaseException):
    """운영 코드의 Exception 폴백으로 감출 수 없는 시험 sentinel."""


def forbidden(*args, **kwargs):
    raise ForbiddenCall("실제 파일·모델·서버 접근 금지")


def chunk(ident, body, status="유효", db="decision", props=None):
    p = dict({"내용": body}, **(props or {}))
    return {"path": "rec:%s/%s" % (db, ident), "axis": "기록", "heading": "중립",
            "text": body, "mtime": 1, "start": 0, "end": 0,
            "record": {"db": indexer.RECORD_NAME[db], "raw_db": db, "id": ident,
                       "status": status, "props": p}}


def document():
    c = chunk("doc", "폴더 이름 문서")
    c.update(path="/synthetic/doc.md", axis="문서")
    c.pop("record")
    return c


def piece(ident, role, source=None, body="짧은 답"):
    p = dict(uuid=ident, session_id="synthetic", ts="2026-10-25T00:00:00Z", role=role,
             file="/synthetic/messages", line=1, start=0, end=len(body), text=body)
    if source:
        p["source"] = source
    return p


def corpus():
    pcs = [piece("au", "user", "claude_app"), piece("aa", "assistant", "claude_app"),
           piece("cu", "user"), piece("ca", "assistant")]
    return SimpleNamespace(pieces=pcs, meta={}, bm25=mock.Mock(return_value=[(1.1, 1), (1.1, 3), (1.0, 0), (1.0, 2)]))


class SearchFix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = os.path.join(self.tmp.name, "synthetic.db")
        self.con = sqlite3.connect(self.db)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)
        self.addCleanup(self.con.close)
        cfgp = os.path.join(self.tmp.name, "record-config.json")
        with open(cfgp, "w") as f:
            json.dump({"db": self.db}, f)
        self.patch(mock.patch.dict(os.environ, {"BRAIN_REC_CONFIG": cfgp}))
        self.patch(mock.patch("brain.record.cfg", return_value={"db": self.db}))
        for target in ("brain.load_config", "brain.search.load_config", "brain.conv.load_config"):
            self.patch(mock.patch(target, return_value=copy.deepcopy(CFG)))
        for target in ("brain.embed.query_vector", "brain.embed.ollama_embed", "brain.embed.load_store",
                       "brain.conv.Corpus", "brain.conv.list_files",
                       "brain.conv.ce_server_start", "brain.conv.ce_server_stop", "brain.conv.ce_alive",
                       "brain.conv._http_json", "brain.record.claude.run_extract",
                       "brain.claude_app.iter_export_messages", "subprocess.Popen"):
            self.patch(mock.patch(target, side_effect=forbidden))
        original_connect = sqlite3.connect

        def connect(path, *args, **kwargs):
            if self.tmp.name not in str(path):
                forbidden()
            return original_connect(path, *args, **kwargs)

        self.patch(mock.patch("sqlite3.connect", side_effect=connect))
        for target in ("builtins.open", "io.open"):
            original_open = open if target == "builtins.open" else io.open

            def safe_open(path, *args, _open=original_open, **kwargs):
                if not isinstance(path, int) and not os.path.abspath(os.fspath(path)).startswith(self.tmp.name + os.sep):
                    forbidden()
                return _open(path, *args, **kwargs)

            self.patch(mock.patch(target, side_effect=safe_open))

    def patch(self, p):
        value = p.start()
        self.addCleanup(p.stop)
        return value

    def add(self, ident="r", db="decision", status="유효", props=None, kind="결정"):
        p = props if props is not None else {"내용": "폴더 이름 첨부 파일 상한"}
        self.con.execute("INSERT INTO records(page_id,db,display_id,title,status,kind,axis,props,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                         (ident, db, ident, "중립", status, kind, "시험", json.dumps(p), "2026-10-25T00:00:00Z"))
        self.con.commit()

    def run_search(self, query=Q, **kw):
        return search.search(query, cfg=CFG, now=1, mode=kw.pop("mode", "bm25"), **kw)

    def test_record_query_is_cleaned_in_real_search(self):
        for q, expected in ((Q, "폴더 이름"), (N2, "첨부 파일 상한")):
            with self.subTest(q=q), mock.patch.object(search, "bm25_rank", wraps=search.bm25_rank) as rank:
                result = self.run_search(q, axis="기록", chunks=[chunk("r", expected)])
                self.assertTrue(result)
                self.assertEqual(rank.call_args.args[0], expected)

    def test_record_question_noise_can_displace_answer(self):
        # 고치기 전 코드에서 고정한 자료다: 제목/mtime 동일, 본문 길이 유사. 고친 뒤 자료를 다시 고르지 않는다.
        answer = chunk("answer", "폴더 이름 " + "중립 " * 58)
        noise = [chunk("n%d" % i, "뭐로 하기로 했지 " * 20 + "여분%d" % i) for i in range(6)]
        neutral = [chunk("f%d" % i, "무관 " * 60 + str(i)) for i in range(30)]
        result = self.run_search(chunks=[answer] + noise + neutral, axis="기록", k=5)
        self.assertIn(answer["path"], [r["path"] for r in result])
        self.assertEqual(result[0]["path"], answer["path"])

    def test_t4_uses_operational_record_query(self):
        with mock.patch.object(search, "bm25_rank", wraps=search.bm25_rank) as rank:
            result = t4.record_search(Q, chunks=[chunk("r", "폴더 이름")])
        self.assertTrue(result)
        self.assertEqual(rank.call_args.args[0], "폴더 이름")

    def test_hooks_use_same_query_before_threshold(self):
        self.add()
        for i in range(10):
            self.add("f%d" % i, props={"내용": "무관 %d" % i})
        with mock.patch.object(search, "bm25_rank", wraps=search.bm25_rank) as rank:
            result = hooks.relevant(self.con, {"inject_mode": "bm25", "inject_min_score": 3.0, "inject_max": 5}, N2)
        self.assertTrue(result)
        self.assertEqual(rank.call_args.args[0], "첨부 파일 상한")

    def test_store_open_sentinel_fallback_is_independent_of_config_mode(self):
        self.add()
        for mode in ('semantic', 'bm25'):
            cfg = dict(CFG, record={'inject_mode': mode})
            with self.subTest(mode=mode), \
                    mock.patch('brain.load_config', return_value=cfg), \
                    mock.patch('brain.record.inject_vec.load_record_store', side_effect=forbidden) as store, \
                    mock.patch('brain.record.inject_vec.ollama_embed', side_effect=forbidden) as query, \
                    mock.patch.object(search, 'bm25_rank', return_value=[(3.0, 0)]):
                audit = {}
                hits = hooks.relevant(self.con, {'inject_min_score': 3.0, 'inject_max': 5}, Q, audit=audit)
                self.assertEqual(len(hits), 1)
                self.assertEqual(audit['fallback'], mode == 'semantic')
                self.assertEqual(store.call_count, int(mode == 'semantic'))
                query.assert_not_called()

    def test_search_excludes_closed_before_topk(self):
        active = chunk("active", "폴더 " + "무관 " * 50)
        closed = [chunk("c%d" % i, "폴더 " * 10 + str(i), "철회됨") for i in range(6)]
        result = self.run_search("폴더", chunks=closed + [active], axis="기록", k=5)
        self.assertEqual([r["path"] for r in result], [active["path"]])

    def test_status_matrix_matches_rows_is_active(self):
        cases = [(db, s, {}) for db, states in rows.CLOSED_STATUS.items() for s in states]
        cases += [("decision", "유효", {rows.RETRACT_MARK: True})]
        cases += [("decision", "유효", {}), ("decision", "미확정", {}),
                  ("decision", "일부 대체", {"남은 범위": "폴더"}),
                  ("note", "초안", {}), ("note", "검증됨", {}), ("note", None, {})]
        for i, (db, status, props) in enumerate(cases):
            with self.subTest(db=db, status=status, props=props):
                self.con.execute("DELETE FROM records")
                self.add(str(i), db, status, dict({"내용": "폴더"}, **props))
                chunks = indexer.record_chunks(CFG)
                result = self.run_search("폴더", chunks=chunks)
                self.assertEqual(bool(result), rows.is_active({"db": db, "status": status}, props))

    def test_mixed_docs_filter_and_live_refresh(self):
        self.add(status="철회됨")
        stale = chunk("r", "폴더 이름")
        with mock.patch.object(search, "load_chunks", return_value=[stale, document()]), \
                mock.patch.object(indexer, "record_chunks", wraps=indexer.record_chunks) as read:
            for axis in ("기록", None):
                with self.subTest(axis=axis):
                    result = self.run_search(axis=axis)
                    self.assertNotIn(stale["path"], [r["path"] for r in result])
                    if axis is None:
                        self.assertEqual([r["path"] for r in result], [document()["path"]])
            self.assertEqual(read.call_count, 2)
            self.con.execute("UPDATE records SET status='유효'")
            self.con.commit()
            self.assertIn(stale["path"], [r["path"] for r in self.run_search()])
            self.assertEqual(read.call_count, 3)
            self.run_search(axis="문서")
            self.assertEqual(read.call_count, 3)

    def test_filter_precedes_vector_candidates(self):
        chunks = [chunk("closed", "폴더", "대체됨"), chunk("active", "폴더 이름"), document()]
        for mode in ("bm25", "vec", "hybrid"):
            pools = []

            def vector(query, pool, *args):
                pools.append(pool)
                return [(1.0, i) for i in range(len(pool))]

            with self.subTest(mode=mode), mock.patch.object(search, "_vec_ranked", side_effect=vector):
                result = self.run_search("폴더", mode=mode, chunks=chunks)
                self.assertNotIn(chunks[0]["path"], [r["path"] for r in result])
                if mode != "bm25":
                    self.assertEqual([c["path"] for c in pools[0]], [c["path"] for c in chunks[1:]])

    def test_partial_scope_uses_current_body(self):
        self.add(status="일부 대체", props={"내용": "평일 무제한", "적용 범위": "야간전용",
                                           "남은 범위": "주말 점검분만"})
        chunks = indexer.record_chunks(CFG)
        result = self.run_search("점검분만", chunks=chunks)
        self.assertTrue(result)
        self.assertNotIn("무제한", result[0]["text"])
        self.assertNotIn("야간전용", result[0]["text"])
        self.assertIn("남은 범위: 주말 점검분만", result[0]["text"])
        self.assertFalse(self.run_search("무제한", chunks=chunks))
        c = {"inject_mode": "bm25", "inject_min_score": 0, "inject_max": 5}
        hits = hooks.relevant(self.con, c, "점검분만")
        self.assertTrue(hits)
        self.assertNotIn("무제한", hits[0][4])
        self.assertFalse(hooks.relevant(self.con, c, "무제한"))
        self.con.execute("UPDATE records SET props=?", (json.dumps({"내용": "무제한", "남은 범위": " "}),))
        self.con.commit()
        self.assertFalse(self.run_search("무제한", chunks=indexer.record_chunks(CFG)))
        self.assertFalse(hooks.relevant(self.con, c, "무제한"))

    def test_strict_record_read_failure_never_uses_stale_rows(self):
        stale = [chunk("r", "폴더 이름")]
        with mock.patch.object(search, "load_chunks", return_value=stale):
            with mock.patch("brain.record.cfg", return_value={"db": self.db + ".missing"}):
                with self.assertRaises(Exception):
                    self.run_search()
            with mock.patch.object(indexer, "record_chunks", side_effect=OSError("synthetic read failure")):
                with self.assertRaises(OSError):
                    self.run_search()
            self.add(props={"내용": "폴더"})
            self.con.execute("UPDATE records SET props='broken json'")
            self.con.commit()
            with self.assertRaises(ValueError):
                self.run_search()
            self.con.execute("DELETE FROM records")
            self.con.commit()
            self.assertEqual(self.run_search(), [])

    def test_app_user_boost_removed_bm25(self):
        cp = corpus()
        rank, via = conv._ranked("q", "bm25", cp, CFG)
        self.assertEqual(via, "bm25")
        self.assertEqual(dict((i, s) for s, i in rank), {0: 1.0, 1: 1.1, 2: 1.3, 3: 1.1})
        self.assertEqual([i for _, i in rank], [2, 1, 3, 0])

    def test_app_boost_removed_after_rrf_and_vec(self):
        cp = corpus()
        fixed = [(1.1, 1), (1.1, 3), (1.0, 0), (1.0, 2)]
        for mode in ("hybrid", "vec"):
            with self.subTest(mode=mode), mock.patch.object(conv, "_load_store", return_value={"synthetic": True}), \
                    mock.patch.object(conv, "_piece_rows", return_value=[]), \
                    mock.patch.object(embed, "vec_rank", return_value=fixed), \
                    mock.patch.object(embed, "rrf", return_value=fixed):
                rank, via = conv._ranked("q", mode, cp, CFG, qvec=[1.0], store={"synthetic": True})
                self.assertEqual(via, mode)
                self.assertEqual(dict((i, s) for s, i in rank), {0: 1.0, 1: 1.1, 2: 1.3, 3: 1.1})

    @staticmethod
    def post(body):
        return {"results": [{"index": i, "relevance_score": .5 if i == 0 else 0.0}
                            for i in range(len(body["documents"]))]}

    def test_app_ce_bonus_removed_without_changing_code(self):
        for source in ("claude_app", None):
            rs = [piece("a", "assistant", source), piece("u", "user", source)]
            with self.subTest(source=source):
                out = conv.ce_rerank("q", rs, CFG, post=self.post, blend=False)
                self.assertEqual([r["uuid"] for r in out], ["a", "u"] if source else ["u", "a"])
                self.assertEqual({r["uuid"]: r["ce"] for r in out}, {"a": .5, "u": 0.0})

    def test_ce_blend_respects_app_zero_bonus(self):
        original_sorted = sorted
        keys = []

        def capture(values, *args, **kwargs):
            if isinstance(values, range) and "key" in kwargs:
                ks = [kwargs["key"](i) for i in values]
                if ks and isinstance(ks[0], tuple):
                    keys.append(ks)
            return original_sorted(values, *args, **kwargs)

        rs = [piece("a", "assistant", "claude_app"), piece("u", "user", "claude_app")]
        with mock.patch("builtins.sorted", side_effect=capture):
            out = conv.ce_rerank("q", rs, CFG, post=self.post, blend=True)
        self.assertEqual([r["uuid"] for r in out], ["a", "u"])
        # 순서만 검사하면 고치기 전의 동점도 통과하므로 실제 RRF 비교 키의 엄격한 차이를 검사한다.
        self.assertLess(keys[-1][0][0], keys[-1][1][0])
        code = [piece("a", "assistant"), piece("u", "user")]
        with mock.patch("builtins.sorted", side_effect=capture):
            conv.ce_rerank("q", code, CFG, post=self.post, blend=True)
        self.assertEqual(keys[-1][0][0], keys[-1][1][0])

    def test_hybrid_uses_unboosted_app_order(self):
        cp = corpus()
        with mock.patch.object(conv, "_load_store", return_value=None):
            out = conv.search("q", 4, corpus=cp, cfg=CFG, fresh=False)
        self.assertEqual([r["uuid"] for r in out], ["cu", "aa", "ca", "au"])

    def test_record_query_preserves_identifiers_quotes_and_intent(self):
        q = 'C++ x.y DEC-30 7 가 "하기로" 처음 언제 왜 현재 최신 누가 뭐로 했지?'
        expected = 'C++ x.y DEC-30 7 가 "하기로" 처음 언제 왜 현재 최신 누가'
        self.assertEqual(text.record_query(q), expected)
        for quoted in ('"뭐로 했지"', "'뭐로 했지'", '“뭐로 했지”', '‘뭐로 했지’', '`뭐로 했지`'):
            self.assertEqual(text.record_query(quoted + " 어떻게 했지!"), quoted)
        self.assertEqual(text.record_query('a"b c"d 뭐로'), 'a"b c"d')
        self.assertEqual(text.record_query('뭐로? 했지! "닫히지 않은 인용 뭐로'), '"닫히지 않은 인용 뭐로')
        self.assertEqual(text.record_query("뭐로, 했지. 폴더는 하기로요"), "뭐로, 했지. 폴더는 하기로요")
        with mock.patch.object(search, "bm25_rank", wraps=search.bm25_rank) as rank:
            self.run_search(q, axis="기록", chunks=[chunk("r", expected)])
        self.assertEqual(rank.call_args.args[0], expected)

    def test_empty_cleaning_falls_back_and_is_idempotent(self):
        for q in ("뭐로 하기로 했지", "폴더 이름", Q, '"뭐로 했지"', "", "  "):
            with self.subTest(q=q):
                cleaned = text.record_query(q)
                self.assertEqual(text.record_query(cleaned), cleaned)
        self.assertEqual(text.record_query("뭐로 하기로 했지"), "뭐로 하기로 했지")
        self.assertEqual(text.record_query("폴더 이름"), "폴더 이름")

    def test_docs_and_vector_query_remain_original(self):
        chunks = [chunk("r", "폴더 이름"), document()]
        for axis in ("기록", "문서", None):
            for mode in ("bm25", "vec", "hybrid"):
                with self.subTest(axis=axis, mode=mode), \
                        mock.patch.object(search, "bm25_rank", wraps=search.bm25_rank) as rank, \
                        mock.patch.object(search, "_vec_ranked", return_value=[(1, 0)]) as vector:
                    self.assertTrue(self.run_search(Q, axis=axis, mode=mode, chunks=chunks))
                    self.assertEqual(rank.call_args.args[0], "폴더 이름" if axis == "기록" else Q)
                    if mode != "bm25":
                        self.assertEqual(vector.call_args.args[0], Q)

    def test_hook_score_boundary_and_exclusion_not_bypassed(self):
        for ident in ("low", "boundary", "high"):
            self.add(ident, props={"내용": ident})
        self.add("closed", "note", "반려", {"내용": "EXCLUDED_CLOSED"})
        self.add("retracted", props={"내용": "EXCLUDED_RETRACTED", rows.RETRACT_MARK: True})
        self.add("retro", status="미확정", props={"내용": "EXCLUDED_RETRO", "소급": True})
        self.add("config", status="미확정", props={"내용": "EXCLUDED_CONFIG"}, kind="설정 변경")
        with mock.patch.object(search, "bm25_rank", return_value=[(3.01, 2), (3.0, 1), (2.99, 0)]) as rank:
            hits = hooks.relevant(self.con, {"inject_mode": "bm25", "inject_min_score": 3.0, "inject_max": 2}, Q)
        self.assertEqual([h[0] for h in hits], ["high", "boundary"])
        self.assertEqual(len(rank.call_args.args[1]), 3)
        self.assertNotIn("excluded", str(rank.call_args.args[1]))

    def test_history_is_explicit_and_preserves_status(self):
        self.add("closed", status="철회됨", props={"내용": "무제한"})
        self.add("partial", status="일부 대체", props={"내용": "무제한", "남은 범위": "점검분"})
        self.add("empty", status="일부 대체", props={"내용": "무제한"})
        chunks = indexer.record_chunks(CFG)
        self.assertFalse(self.run_search("무제한", chunks=chunks))
        history = self.run_search("무제한", chunks=chunks, include_closed=True)
        self.assertEqual(len(history), 2)  # 같은 역사 본문 closed/empty는 기존 중복 접기 유지
        statuses = {r["record"]["status"] for r in history}
        self.assertIn("철회됨", statuses)
        partial = next(r for r in history if r["record"]["id"] == "partial")
        self.assertIn("무제한", partial["text"])
        self.assertIn("점검분", partial["text"])
        self.assertIn("일부 대체", search.fmt(dict(partial, indexed_at="synthetic")))
        self.assertIn("점검분", search.fmt(dict(partial, text="긴 역사 본문 " * 100, indexed_at="synthetic")))
        with mock.patch.object(search, "search", return_value=[]) as call, \
                mock.patch.object(search, "index_time", return_value=None), mock.patch("sys.stdout", new=io.StringIO()):
            main(["search", "폴더", "--mode", "bm25", "--include-closed"])
            self.assertTrue(call.call_args.kwargs["include_closed"])
            main(["search", "폴더", "--mode", "bm25"])
            self.assertFalse(call.call_args.kwargs["include_closed"])
        with mock.patch.object(conv, "search") as call, mock.patch("sys.stderr", new=io.StringIO()), \
                self.assertRaises(SystemExit) as error:
            main(["search", "폴더", "--source", "conv", "--include-closed"])
        self.assertEqual(error.exception.code, 2)
        call.assert_not_called()

    def test_chunks_injection_is_self_contained(self):
        with mock.patch("brain.record.cfg", side_effect=forbidden), \
                mock.patch.object(indexer, "record_chunks", side_effect=forbidden), \
                mock.patch.object(search, "load_chunks", side_effect=forbidden):
            result = self.run_search("폴더", chunks=[chunk("r", "폴더"), chunk("c", "폴더 옛", "철회됨")])
        self.assertEqual([r["record"]["id"] for r in result], ["r"])

    def test_no_db_merge_and_existing_hook_guards(self):
        for i in range(4):
            self.add(str(i), props={"내용": "폴더 동일 결정" if i < 2 else "폴더 다른%d" % i})
        self.add("c", status="철회됨")
        before = [tuple(r) for r in self.con.execute("SELECT * FROM records ORDER BY page_id")]

        def read_only(action, *args):
            return sqlite3.SQLITE_OK if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION) else sqlite3.SQLITE_DENY

        self.con.set_authorizer(read_only)
        statements = []
        self.con.set_trace_callback(statements.append)
        chunks = indexer.record_chunks(CFG)
        result = self.run_search("폴더", chunks=chunks)
        self.assertTrue(result)
        self.assertFalse(any(r["record"]["id"] == "c" for r in result))
        hooks.relevant(self.con, {"inject_mode": "bm25", "inject_min_score": 0, "inject_max": 5}, "폴더")
        self.assertEqual([tuple(r) for r in self.con.execute("SELECT * FROM records ORDER BY page_id")], before)
        self.assertTrue(all(s.lstrip().upper().startswith("SELECT") for s in statements))

    def test_source_and_short_answer_are_preserved(self):
        cp = corpus()
        cp.pieces[1]["text"] = "긴 답 " * 1000
        with mock.patch.object(conv, "_load_store", return_value=None):
            result = conv.search("q", 4, corpus=cp, cfg=CFG, fresh=False)
        result = conv.ce_rerank("q", result, CFG, post=self.post, blend=False)
        by_id = {r["uuid"]: r for r in result}
        self.assertEqual(set(by_id), {"au", "aa", "cu", "ca"})
        for ident in ("au", "aa"):
            self.assertEqual(by_id[ident]["source"], "claude_app")
        self.assertNotIn("source", by_id["cu"])
        self.assertEqual(by_id["au"]["text"], "짧은 답")

    def test_default_ce_and_other_factors_unchanged(self):
        cp = corpus()
        before = copy.deepcopy(cp.pieces)
        self.assertEqual(conv.OWNER_BOOST, 1.3)
        self.assertEqual(conv.CE_DEFAULTS["top"], 40)
        self.assertEqual(conv.CE_DEFAULTS["max_chars"], 1000)
        self.assertEqual(conv.CE_DEFAULTS["blend_k"], 10)
        with mock.patch.object(conv, "_load_store", return_value=None), \
                mock.patch.object(conv, "ce_rerank", side_effect=forbidden):
            self.assertTrue(conv.deep_search("q", 4, corpus=cp, cfg=CFG, fresh=False))
        self.assertEqual(cp.pieces, before)

    def test_projected_vector_hash_and_fallback(self):
        c = chunk("partial", "평일 무제한", "일부 대체", props={"남은 범위": "점검분만"})
        old_hash = embed.text_hash(embed.embed_text(c, CFG))
        store = {"hashes": [old_hash], "ids": ["synthetic"], "dim": 1, "vecs": [1.0]}
        seen = []

        def vector(qvec, memory, hashes, topn):
            seen.extend(hashes)
            return [(1.0, i) for i, h in hashes if h in memory["hashes"]]

        with mock.patch.object(embed, "vec_rank", side_effect=vector), \
                mock.patch("brain.record.vectors.load_record_store", return_value=None):
            result = self.run_search("점검분만", mode="vec", chunks=[c], store=store, qvec=[1.0])
        self.assertTrue(result)
        self.assertEqual(result[0]["via"], "bm25")
        self.assertNotEqual(seen[0][1], old_hash)

    def test_strict_reader_distinguishes_empty_and_unreadable(self):
        self.assertEqual(indexer.record_chunks(CFG, strict=True), [])
        with mock.patch("sqlite3.connect", side_effect=sqlite3.OperationalError("synthetic denied")) as connect:
            with self.assertRaises(sqlite3.OperationalError):
                indexer.record_chunks(CFG, strict=True)
            self.assertEqual(connect.call_count, 1)
            self.assertEqual(indexer.record_chunks(CFG), [])
        self.add(props={"내용": "폴더"})
        self.con.execute("UPDATE records SET props='[]'")
        self.con.commit()
        with self.assertRaises(ValueError):
            indexer.record_chunks(CFG, strict=True)
        self.assertEqual(len(indexer.record_chunks(CFG)), 1)

    def test_ce_tail_raw_scores_and_failure_fallback(self):
        cp = corpus()
        result = [dict(p, via="bm25") for p in cp.pieces]
        out = conv.ce_rerank("q", result, CFG, post=self.post, top=2)
        self.assertEqual(out[2:], result[2:])
        self.assertEqual(out[0]["via"], "bm25+교차")
        self.assertEqual({r["uuid"]: r["ce"] for r in out[:2]}, {"au": .5, "aa": 0.0})
        self.assertIs(conv.ce_rerank("q", result, CFG, post=lambda b: {"results": []}), result)

    def test_live_snapshot_read_cost(self):
        # 지정된 단위 검사 안에서만 합성 표의 SELECT+변환 비용을 측정한다.
        for n in (10, 1000):
            self.con.execute("DELETE FROM records")
            p = json.dumps({"내용": "합성 본문 " * 40, "적용 범위": "시험"})
            self.con.executemany("INSERT INTO records(page_id,db,display_id,title,status,props) VALUES(?,?,?,?,?,?)",
                                 [(str(i), "decision", str(i), "중립", "유효", p) for i in range(n)])
            self.con.commit()
            elapsed = []
            for _ in range(5):
                start = time.perf_counter()
                snapshot = indexer.record_chunks(CFG, strict=True)
                elapsed.append((time.perf_counter() - start) * 1000)
                self.assertEqual(len(snapshot), n)
            print("합성 기록 읽기 n=%d props_utf8=%d회당 min/mean/max_ms=%.3f/%.3f/%.3f" %
                  (n, len(p.encode()), min(elapsed), sum(elapsed) / len(elapsed), max(elapsed)))

    def test_fixed_query_words_and_code_configured_bonus(self):
        for word in ("뭐로", "뭘로", "뭐라고", "하기로", "했지", "했었지", "하자고", "어떻게", "이었지", "였지"):
            with self.subTest(word=word):
                self.assertEqual(text.record_query("C++ " + word + "?!"), "C++")
                self.assertEqual(text.record_query("C++ " + word + "도"), "C++ " + word + "도")
        for bonus in (.25, 2.0):
            cfg = dict(CFG, rerank={"owner_bonus": bonus})
            for source in (None, "claude_code", "claude_app"):
                with self.subTest(bonus=bonus, source=source):
                    rs = [piece("a", "assistant", source), piece("u", "user", source)]
                    out = conv.ce_rerank("q", rs, cfg, post=self.post, blend=False)
                    expected = ["u", "a"] if source != "claude_app" and bonus > .5 else ["a", "u"]
                    self.assertEqual([r["uuid"] for r in out], expected)


def load_tests(loader, suite, pattern):
    # 지정 검사에 첫 묶음 회귀 시험을 포함한다. 전체 발견 시에는 파일을 직접 읽는다.
    if pattern is None:
        suite.addTests(loader.loadTestsFromName('tests.test_fix_search_a'))
    return suite
