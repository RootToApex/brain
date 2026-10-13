"""기록 체계 주간 검토·관문 단위 시험. 임시 DB·임시 로그·임시 잠금만 쓴다 — 운영 DB·usage_log·모델 호출 없음."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_record import Base, mkdec  # noqa: E402

from brain import conv, llm, maintain, t4  # noqa: E402
from brain.record import DEFAULTS, claude, local, review, rows, status, usage  # noqa: E402
from brain.record.claude import ClaudeError  # noqa: E402
from brain.record.db import counter, meta_get, meta_set  # noqa: E402


def add_msg(con, uuid, role, text, ts, sid="S1", file="/x/-Users-x-proj/S1.jsonl"):
    con.execute("INSERT INTO messages(uuid,file,line,session_id,ts,role,text) VALUES(?,?,?,?,?,?,?)",
                (uuid, file, 1, sid, ts, role, text))


def no_prod_cfg():
    """전역 cfg()(운영 설정)가 불리면 시험 실패 — 시험이 운영 DB·usage_log 에 쓰지 않는다는 보증."""
    return mock.patch("brain.record.cfg", side_effect=AssertionError("전역 cfg() 호출 — 운영 usage_log 를 건드릴 수 있다"))


def alive(con):
    """summary_lines 는 작업자 단계 기록이 없으면 첫 줄만 내고 끝낸다 — 시험에선 한 번 돈 것으로 표시."""
    con.execute("INSERT OR REPLACE INTO worker_state(stage,last_ok,updated_at) VALUES('작업자','2026-10-13T00:00:00Z','2026-10-13T00:00:00Z')")


class TMissed(Base):
    def _fake(self, items_by_msg):
        def f(prompt, schema, model, timeout, **k):
            out = []
            for i in range(1, 40):
                if "[o%d " % i not in prompt:
                    break
                for it in items_by_msg.get(i, [{"missed": False}]):
                    out.append(dict({"msg": "o%d" % i}, **it))
            return {"results": out}, {"cost": 0}
        return f

    def test_no_floor_old_messages_and_cursor_to_the_end(self):
        add_msg(self.con, "old1", "user", "오래전에 정한 규칙은 이렇게 하자 하고 말했다", "2026-06-30T01:00:00Z")
        add_msg(self.con, "old2", "user", "그 다음 규칙도 이렇게 하자 하고 말했다", "2026-07-01T01:00:00Z")
        add_msg(self.con, "new1", "user", "방금 한 말은 이렇게 하는 걸로 가자", "2026-10-12T01:00:00Z")
        seen = []
        f = self._fake({})  # 메시지마다 결과(missed=false)를 낸다 — 결과가 빠지면 거기서 멈춘다
        with mock.patch.object(review, "run_extract", lambda p, s, m, t, **k: (seen.append(p), f(p, s, m, t))[1]):
            st = review.find_missed(self.con, dict(self.c, review_missed_batch=2, review_missed_batches=5), [])
        self.assertEqual(st["messages"], 3)  # 14일 하한 없음 — 오래된 것도 본다
        self.assertEqual(len(seen), 2)       # 묶음 크기 2 → 2번
        self.assertEqual(meta_get(self.con, review.MISSED_CURSOR), "2026-10-12T01:00:00Z")
        self.assertEqual(st["backlog_after"], 0)

    def test_per_run_cap_leaves_backlog_visible(self):
        for i in range(7):
            add_msg(self.con, "m%d" % i, "user", "이런 결정을 내렸다 번호 %d" % i, "2026-10-10T0%d:00:00Z" % i)
        c = dict(self.c, review_missed_batch=2, review_missed_batches=2)
        with mock.patch.object(review, "run_extract", self._fake({})):
            st = review.find_missed(self.con, c, [])
        self.assertEqual((st["messages"], st["backlog_before"], st["backlog_after"]), (4, 7, 3))
        n, cur = review.missed_backlog(self.con)
        self.assertEqual((n, cur), (3, "2026-10-10T03:00:00Z"))
        lines = status.missed_lines(self.con, c)
        self.assertIn("3개", lines[0])

    def test_several_items_from_one_message(self):
        add_msg(self.con, "m1", "user", "A 는 이렇게 하고 B 는 저렇게 하고 C 는 내일 하자", "2026-10-12T01:00:00Z")
        two = [{"missed": True, "kind": "결정", "title": "A 는 이렇게", "content": "A", "quote": "A 는 이렇게 하고"},
               {"missed": True, "kind": "결정", "title": "B 는 저렇게", "content": "B", "quote": "B 는 저렇게 하고"},
               {"missed": True, "kind": "할 일", "title": "C 는 내일", "content": "C", "quote": "C 는 내일 하자"}]
        with mock.patch.object(review, "run_extract", self._fake({1: two})):
            st = review.find_missed(self.con, self.c, [])
        self.assertEqual(st["missed"], 3)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 3)

    def test_cursor_moves_with_saved_results_same_tx(self):
        add_msg(self.con, "m1", "user", "이렇게 하기로 정하자 라고 말했다", "2026-10-12T01:00:00Z")
        item = [{"missed": True, "kind": "결정", "title": "T", "content": "c", "quote": "이렇게 하기로"}]
        with mock.patch.object(review, "run_extract", self._fake({1: item})), \
                mock.patch("brain.record.rows.enqueue", side_effect=RuntimeError("저장 실패")):
            with self.assertRaises(RuntimeError):
                review.find_missed(self.con, self.c, [])
        self.assertIsNone(meta_get(self.con, review.MISSED_CURSOR))  # 저장이 롤백되면 지점도 안 갔다
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 0)

    def test_budget_block_stops_and_keeps_cursor(self):
        add_msg(self.con, "m1", "user", "이렇게 하기로 정하자 라고 말했다", "2026-10-12T01:00:00Z")
        with mock.patch.object(review, "run_extract", side_effect=ClaudeError("사용량 예산", "주간 90%")):
            st = review.find_missed(self.con, self.c, [])
        self.assertEqual(st["fail"], 1)
        self.assertIsNone(meta_get(self.con, review.MISSED_CURSOR))

    def test_retro_message_row_goes_to_weekly_review_not_hub(self):
        meta_set(self.con, "since", "2026-10-01T00:00:00Z")
        add_msg(self.con, "old", "user", "소급 구간에서 정한 규칙이다 이렇게 하자", "2026-09-01T01:00:00Z")
        add_msg(self.con, "new", "user", "라이브 구간에서 정한 규칙이다 이렇게 하자", "2026-10-12T01:00:00Z")
        item = [{"missed": True, "kind": "결정", "title": "규칙", "content": "c", "quote": "이렇게 하자"}]
        with mock.patch.object(review, "run_extract", self._fake({1: item, 2: item})):
            review.find_missed(self.con, self.c, [])
        got = {r["props"] and json.loads(r["props"]).get("소급"): r["review_owner"] for r in self.con.execute("SELECT * FROM records")}
        self.assertEqual(got, {"예": "주간 검토", None: "허브"})
        # 소급 미확정은 확인 필요 대기열 집계에서 빠지고 따로 건수만 표시
        alive(self.con)
        txt = "\n".join(status.summary_lines(self.con, self.c))
        self.assertIn("확인 필요: 허브 1건", txt)
        self.assertNotIn("주간 검토 1건", txt)
        self.assertIn("소급 미확정 1건", txt)


class TPending(Base):
    def _setup(self):
        add_msg(self.con, "a0", "assistant", "이렇게 할까요?", "2026-10-12T00:59:00Z")
        add_msg(self.con, "m1", "user", "응 앞으로 커밋은 한 줄로만 쓰자", "2026-10-12T01:00:00Z")
        pid = mkdec(self.con, "DEC-5", {"제목": "커밋 한 줄", "상태": "미확정", "축": "전역", "내용": "커밋은 한 줄", "검토": "확인 필요",
                                        "검토 담당": "주간 검토", "검토 사유": "원문 대조 필요"})
        self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,session_id,status,created_at) VALUES('K5','결정','m1','S1','행됨','t')")
        self.con.execute("UPDATE records SET record_key='K5' WHERE page_id='DEC-5'")
        return pid

    def test_row_changed_while_waiting_is_not_overwritten(self):
        pid = self._setup()

        def during_call(prompt, schema, model, timeout, **k):
            local.update(self.con, pid, {"상태": "철회됨", "철회 근거": "오너가 그 사이에 철회"}, "오너 편집")  # 모델을 기다리는 사이
            return {"results": [{"id": "DEC-5", "verdict": "유효", "quote": "커밋은 한 줄로만 쓰자", "reason": "ok"}]}, {"cost": 0}
        with mock.patch.object(review, "run_extract", during_call):
            st = review.judge_pending(self.con, self.c, [])
        self.assertEqual(st["바뀐 행 건너뜀"], 1)
        self.assertEqual(st["유효"], 0)
        self.assertEqual(local.get(self.con, "DEC-5")["status"], "철회됨")  # 덮어쓰지 않았다

    def test_notes_and_axes_skip_changed_rows(self):
        pid, _ = local.create(self.con, "knowledge", {"제목": "초안", "종류": "TIL", "검증": "초안", "근거": "시험"}, "", display_id="KNW-1")

        def during_call(prompt, schema, model, timeout, **k):
            local.update(self.con, pid, {"제목": "오너가 고침"}, "오너 편집")
            return {"results": [{"id": pid, "verdict": "반려", "reason": "x"}]}, {"cost": 0}
        with mock.patch.object(review, "run_extract", during_call):
            st = review.judge_notes(self.con, self.c, [])
        self.assertEqual((st["바뀐 행 건너뜀"], st["반려"]), (1, 0))
        self.assertEqual(json.loads(local.get(self.con, pid)["props"])["제목"], "오너가 고침")

    def test_review_run_takes_worker_lock(self):
        with mock.patch("brain.record.worker.acquire", side_effect=__import__("brain.record.worker", fromlist=["Locked"]).Locked()):
            res = review.run(self.con, self.c)
        self.assertIn("작업자가 돌고 있음", res["skip"])
        # 잠금이 비어 있으면 잡고 일이 끝나면 놓는다
        with mock.patch.object(review, "judge_notes", return_value={}), mock.patch.object(review, "judge_pending", return_value={}), \
                mock.patch.object(review, "judge_axes", return_value={}), mock.patch.object(review, "find_missed", return_value={}), \
                mock.patch("brain.record.send.publish_verified", return_value="x"):
            res = review.run(self.con, self.c)
        self.assertIn("cost", res)
        from brain.record import worker
        os.close(worker.acquire(self.c))  # 다시 잡을 수 있다 = 놓았다

    def test_valid_goes_through_make_valid_when_it_exists(self):
        self._setup()
        calls = []

        def fake_make_valid(con, c, row, quote, decider, evidence, **kw):
            calls.append((row["page_id"], quote, decider, evidence))
            local.update(con, row["page_id"], {"상태": "유효", "결정자": [decider]}, "공통 함수")
            return {"ok": True}
        fake = lambda p, s, m, t, **k: ({"results": [{"id": "DEC-5", "verdict": "유효", "quote": "커밋은 한 줄로만 쓰자", "reason": "ok"}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake), mock.patch.object(rows, "make_valid", fake_make_valid, create=True):
            st = review.judge_pending(self.con, self.c, [])
        self.assertEqual(st["유효"], 1)
        self.assertEqual(calls[0][0:3], ("DEC-5", "커밋은 한 줄로만 쓰자", "오너"))
        self.assertIn("메시지 m1", calls[0][3])
        self.assertEqual(st["임시 경로(make_valid 없음)"], 0)

    def test_make_valid_refusal_goes_to_hub(self):
        self._setup()
        fake = lambda p, s, m, t, **k: ({"results": [{"id": "DEC-5", "verdict": "유효", "quote": "커밋은 한 줄로만 쓰자", "reason": "ok"}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake), \
                mock.patch.object(rows, "make_valid", lambda *a, **k: {"ok": False, "why": "대조 실패"}, create=True):
            st = review.judge_pending(self.con, self.c, [])
        r = local.get(self.con, "DEC-5")
        self.assertEqual((st["유효"], st["허브 몫"], r["status"]), (0, 1, "미확정"))

    def test_fallback_when_make_valid_missing_is_counted(self):
        self._setup()
        fake = lambda p, s, m, t, **k: ({"results": [{"id": "DEC-5", "verdict": "유효", "quote": "커밋은 한 줄로만 쓰자", "reason": "ok"}]}, {"cost": 0})  # noqa: E731
        saved = rows.__dict__.pop("make_valid", None)  # 공통 함수가 아직 없는 상태를 만든다
        try:
            with mock.patch.object(review, "run_extract", fake):
                st = review.judge_pending(self.con, self.c, [])
        finally:
            if saved is not None:
                rows.make_valid = saved
        self.assertEqual((st["유효"], st["임시 경로(make_valid 없음)"]), (1, 1))


class TQuote(Base):
    def test_two_char_substring_no_longer_validates(self):
        add_msg(self.con, "m1", "user", "그건 아직 정한 게 아니고 일단 보류하자", "2026-10-12T01:00:00Z")
        w = [{"uuid": "m1", "role": "user", "ts": "2026-10-12T01:00:00Z", "text": "그건 아직 정한 게 아니고 일단 보류하자"}]
        self.assertIsNone(review.owner_quote_in_window(self.con, self.c, "일단", w))        # 2글자 부분 일치는 안 된다
        self.assertIsNone(review.owner_quote_in_window(self.con, self.c, "그건 아직 정한 게 아니고 일단 보류하자 ㅇㅇ", w))
        self.assertTrue(review.owner_quote_in_window(self.con, self.c, "정한 게 아니고 일단 보류하자", w)["ok"])
        w[0]["role"] = "assistant"
        self.assertIsNone(review.owner_quote_in_window(self.con, self.c, "정한 게 아니고 일단 보류하자", w))  # 허브 말은 오너 인용이 아니다


class TGate(Base):
    def setUp(self):
        super().setUp()
        self.c["budget"] = {"enabled": True, "five_hour_max": 60, "weekly_max": 85, "probe_stale": True}

    def _ok(self, text="답", cost=0.001):
        out = "\n".join(json.dumps(x) for x in (
            {"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {"seven_day": {"utilization": 0.3, "resetsAt": 9999999999},
                                                                                 "five_hour": {"utilization": 0.1, "resetsAt": 9999999999}}}},
            {"type": "result", "result": text, "total_cost_usd": cost}))
        return mock.Mock(stdout=out, stderr="", returncode=0)

    def test_llm_call_is_gated_logged_and_env_stripped(self):
        with mock.patch.object(usage, "gate", return_value=(True, "ok")), mock.patch("brain.llm.subprocess.run", return_value=self._ok()) as run, \
                mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-x", "ANTHROPIC_AUTH_TOKEN": "t", "CLAUDECODE": "1"}), \
                mock.patch("brain.record.claude.RATE_FILE", os.path.join(self.tmp, "rate.json")), no_prod_cfg():
            self.assertEqual(llm.call_claude("p", "haiku", 5, kind="promote", c=self.c), ("답", 0.001))
        env = run.call_args.kwargs["env"]
        self.assertNotIn("ANTHROPIC_API_KEY", env)
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN", env)
        self.assertNotIn("CLAUDECODE", env)
        self.assertEqual([r[0] for r in self.con.execute("SELECT kind FROM usage_log")], ["promote"])

    def test_blocked_never_calls_claude(self):
        with mock.patch.object(usage, "gate", return_value=(False, "주간 90% ≥ 85%")), mock.patch("brain.llm.subprocess.run") as run:
            with self.assertRaises(llm.BudgetBlocked):
                llm.run_claude("p", c=self.c)
            with self.assertRaises(maintain.BudgetExceeded):
                maintain.claude_json("p", c=self.c)
        run.assert_not_called()

    def test_failed_call_is_logged(self):
        bad = mock.Mock(stdout="", stderr="boom", returncode=1)
        with mock.patch.object(usage, "gate", return_value=(True, "ok")), mock.patch("brain.llm.subprocess.run", return_value=bad):
            with self.assertRaises(RuntimeError):
                llm.run_claude("p", kind="evalset", c=self.c)
        self.assertEqual([r[0] for r in self.con.execute("SELECT kind FROM usage_log")], ["evalset-실패"])

    def test_review_and_conv_calls_use_callers_config_not_global(self):
        ok = mock.Mock(stdout=json.dumps({"type": "result", "structured_output": {"queries": ["가 나", "다 라"]}, "usage": {}}),
                       stderr="", returncode=0)
        with mock.patch.object(usage, "gate", return_value=(True, "ok")), mock.patch.object(claude, "_run", return_value=ok), no_prod_cfg():
            review.run_extract("p", {}, "haiku", 5, c=self.c)
            qs = conv.expand("질문", cache_path=os.path.join(self.tmp, "mq.json"), c=self.c)
        self.assertEqual(qs, ["가 나", "다 라"])  # 캐시 변수가 설정 c 를 가리던 버그 회귀
        self.assertEqual(sorted(r[0] for r in self.con.execute("SELECT kind FROM usage_log")), ["conv-넓히기", "review"])
        self.assertIsNone(claude.GUARD_C)          # 끝나면 원래대로


class TStatus(Base):
    def test_budget_mode_hides_daily_cap_and_requestion_uses_new_counter_only(self):
        alive(self.con)
        self.con.execute("INSERT INTO segments(file,session_id,units,status,created_at) VALUES('f','S','[]','대기','t')")
        from brain.record.db import bump
        from brain.record import today
        for _ in range(60):
            bump(self.con, today(), "extract_calls")
        bump(self.con, today(), "requestion")         # 옛 규칙 카운터 — 안 센다
        txt = "\n".join(status.summary_lines(self.con, self.c))
        self.assertNotIn("하루 상한", txt)
        self.assertNotIn("재질문 발생", txt)
        bump(self.con, today(), status.REQUESTION_KEY)
        self.assertIn("재질문 발생(오늘) 1", "\n".join(status.summary_lines(self.con, self.c)))
        self.assertIn("하루 상한 48 도달", "\n".join(status.summary_lines(self.con, dict(self.c, cap_mode="segments"))))

    def test_probe_key_is_one_name(self):
        self.assertIn("probe_stale", DEFAULTS["budget"])
        self.assertNotIn("probe_when_stale", DEFAULTS["budget"])
        self.assertIn("probe_stale", usage.DEFAULT)

    def test_hook_fail_marker_file_shown(self):
        p = os.path.join(self.tmp, "hook-fail.txt")
        c = dict(self.c, hook_fail_file=p)
        alive(self.con)
        # 설정 키가 없으면 로그와 같은 폴더의 hook-fail.txt(임시 폴더) — 운영 파일을 읽지 않는다
        self.assertIsNone(status.hook_fail_line(self.c))
        self.assertIsNone(status.hook_fail_line(None))
        self.assertEqual([x for x in status.failure_lines(self.con, c=c) if "훅 실패(표식" in x], [])
        with open(p, "w") as f:
            f.write("2020-01-01T00:00:00Z prompt\n")                           # 오래된 줄은 안 센다
            f.write("%sT03:00:00Z session-start\n" % __import__("brain.record", fromlist=["today"]).today())
        ln = [x for x in status.summary_lines(self.con, c) if "훅 실패(표식" in x]
        self.assertEqual(len(ln), 1)
        self.assertIn("1건", ln[0])
        self.assertIn("session-start", ln[0])
        self.assertTrue(ln[0].startswith("⚠"))


class TRequestion(Base):
    def _setup(self, dec_ts):
        pid = mkdec(self.con, "DEC-9", {"제목": "커밋 메시지는 한 줄로 쓴다", "상태": "유효", "축": "전역", "내용": "커밋 메시지는 한 줄로 쓴다",
                                        "date:날짜:start": "2026-10-12"})
        self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,ts,status,created_at) VALUES('K9','결정','m9',?,'행됨','t')", (dec_ts,))
        self.con.execute("UPDATE records SET record_key='K9' WHERE page_id=?", (pid,))

    Q = {"quote": "커밋 메시지는 한 줄로 쓴다 로 했는데 다시 정할까요 커밋 메시지는 한 줄로 쓴다", "ts": "2026-10-12T09:00:00Z"}

    def test_same_day_earlier_decision_is_a_requestion(self):
        self._setup("2026-10-12T08:00:00Z")
        self.assertEqual(rows.requestion_check(self.con, self.Q, thr=1.0)["display_id"], "DEC-9")
        self.assertEqual(counter(self.con, __import__("brain.record", fromlist=["today"]).today(), status.REQUESTION_KEY), 1)

    def test_same_day_later_decision_is_not(self):
        self._setup("2026-10-12T10:00:00Z")  # 질문 뒤에 나온 결정 — 같은 날이어도 재질문 아님
        self.assertIsNone(rows.requestion_check(self.con, self.Q, thr=1.0))

    def test_date_only_decision_same_day_is_not(self):
        pid = mkdec(self.con, "DEC-8", {"제목": "커밋 메시지는 한 줄로 쓴다", "상태": "유효", "축": "전역", "내용": "커밋 메시지는 한 줄로 쓴다",
                                        "date:날짜:start": "2026-10-12"})
        self.assertIsNone(rows.requestion_check(self.con, self.Q, thr=1.0))  # 시각을 모르면 같은 날은 비교하지 않는다(보수적)


class TSearchCache(Base):
    def test_no_cache_swaps_and_restores_cache_path(self):
        seen = {}

        def fake_run(*a, **k):
            seen["during"] = conv.MQ_CACHE
            with open(conv.MQ_CACHE, "w") as f:
                json.dump({"a": 1, "b": 2}, f)
            return {"summary": {}}, ""
        before = conv.MQ_CACHE
        with mock.patch.object(t4, "_run", fake_run):
            rep, _ = t4.run(modes=("mq",), no_cache=True)
        self.assertNotEqual(seen["during"], before)
        self.assertEqual(conv.MQ_CACHE, before)
        self.assertEqual(rep["expand_calls"], 2)
        self.assertFalse(os.path.exists(seen["during"]))


if __name__ == "__main__":
    unittest.main()
