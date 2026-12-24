"""기록 체계 시험(찾기·입력·처리). 임시 DB·임시 로그만."""
import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import argparse
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_record import Base, fake_extract, line, mkdec, rp, write_tr  # noqa: E402
from brain import HOME_PROJECT  # noqa: E402
from brain.record import __main__ as m  # noqa: E402
from brain.record import extract, hooks, local, rows, send  # noqa: E402


def ns(**kw):
    d = dict(kind="결정", title="t", content="c", evidence="세션 S · 메시지 m", quote="", axis="ACME", status=None,
             decider="없음", reason="", scope="", alternatives="", next="", done="", related="", withdraw_reason="", ktype="",
             remaining="", always=False, no_wake=True, session="S", message_uuid=None)
    d.update(kw)
    return argparse.Namespace(**d)


def run(fn, a, c):
    with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
        return fn(a, c)


class RecBase(Base):
    def setUp(self):
        super().setUp()
        write_tr(self.tmp, "S.jsonl", [line("o1", "user", "폴더 이름은 Demotool 로 간다", ts="2026-10-13T01:00:00Z", sid="S"),
                                       line("h1", "assistant", "네, 바꾸겠습니다", ts="2026-10-13T01:00:05Z", sid="S"),
                                       line("o2", "user", "해", ts="2026-10-13T01:01:00Z", sid="S")])

    def rec(self, **kw):
        return run(m.cmd_rec, ns(**kw), self.c)

    def row(self, title):
        r = self.con.execute("SELECT * FROM records WHERE title=?", (title,)).fetchone()
        return dict(r, p=json.loads(r["props"])) if r else None


class TRecValid(RecBase):
    """기본 결정자 없음 · 유효는 결정자 오너 + 인용이 오너 원문에 실제로 있을 때만."""

    def test_default_decider_is_none(self):
        self.rec(title="a", quote="폴더 이름은 Demotool 로 간다")
        self.assertEqual(self.row("a")["status"], "미확정")

    def test_owner_quote_found_in_session(self):
        self.rec(title="b", quote="폴더 이름은 Demotool", decider="오너")
        r = self.row("b")
        self.assertEqual(r["status"], "유효")
        cd = dict(self.con.execute("SELECT * FROM candidates WHERE req_key=?", (r["record_key"],)).fetchone())
        self.assertEqual((cd["src_uuid"], cd["src_start"]), ("o1", 0))  # 인용이 있는 메시지·위치

    def test_quote_not_in_owner_message(self):
        self.rec(title="c", quote="네, 바꾸겠습니다", decider="오너")  # 허브 말을 오너 인용으로
        r = self.row("c")
        self.assertEqual(r["status"], "미확정")
        self.assertIn("원문 대조 실패", r["p"]["검토 사유"])

    def test_explicit_status_still_checked(self):
        self.rec(title="d", quote="지어낸 말", decider="오너", status="유효")
        self.assertEqual(self.row("d")["status"], "미확정")
        self.rec(title="d2", quote="폴더 이름은 Demotool 로 간다", status="유효")  # 결정자 없음
        self.assertEqual(self.row("d2")["status"], "미확정")

    def test_message_uuid_and_short_quote(self):
        self.rec(title="e", quote="해", decider="오너", message_uuid="o2")
        self.assertEqual(self.row("e")["status"], "유효")
        self.rec(title="e2", quote="해", decider="오너", message_uuid="o1")  # 그 메시지에 '해' 하나만 있는 게 아님
        self.assertEqual(self.row("e2")["status"], "미확정")

    def test_hook_prompt_fallback_without_jsonl(self):
        # UUID 없는 훅 본문만으로는 유효 근거가 아니다 — jsonl·messages 의 실제 오너 메시지와 대조될 때만
        hooks.on_prompt(self.con, self.c, {"prompt": "앞으로 PR base 는 dev 로 한다", "session_id": "S9", "transcript_path": ""})
        self.rec(title="f", quote="PR base 는 dev 로", decider="오너", session="S9")
        self.assertEqual(self.row("f")["status"], "미확정")
        tr = write_tr(self.tmp, "S10.jsonl", [line("t1", "user", "앞으로 PR base 는 dev 로 한다", ts="2026-10-13T02:00:00Z", sid="S10")])
        hooks.on_prompt(self.con, self.c, {"prompt": "앞으로 PR base 는 dev 로 한다", "session_id": "S10", "transcript_path": tr})
        self.rec(title="f2", quote="PR base 는 dev 로", decider="오너", session="S10")  # 수집 전이어도 jsonl 에서 직접 읽어 대조
        self.assertEqual(self.row("f2")["status"], "유효")


class TRecKeyAndTransition(RecBase):
    """요청 키·마지막 오너 메시지 / 즉시 경로 상태 전이."""

    def test_key_includes_axis_and_fills_last_owner(self):
        self.rec(title="같은 문구", content="같은 내용", axis="ACME")
        self.rec(title="같은 문구", content="같은 내용", axis="backend")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE title='같은 문구'").fetchone()[0], 2)
        cd = self.con.execute("SELECT src_uuid, data FROM candidates WHERE paths LIKE '%rec%' LIMIT 1").fetchone()
        # 인용이 대조되지 않으면 원문 위치를 자동으로 채우지 않고 세션 마지막 오너 메시지는 '근처'로만
        self.assertIsNone(cd["src_uuid"])
        self.assertEqual(json.loads(cd["data"])["_near_msg"]["uuid"], "o2")

    def test_rec_reversal_changes_old_row(self):
        mkdec(self.con, "DEC-7", {"제목": "폴더 이름 demotool-old", "상태": "유효", "축": "ACME", "내용": "옛 이름",
                                  "date:날짜:start": "2026-10-01"})  # 번복 전이는 원문 선후가 분명할 때만
        self.rec(kind="번복", title="새 폴더 이름", quote="폴더 이름은 Demotool 로 간다", decider="오너", related="DEC-7")
        new = self.row("새 폴더 이름")
        old = local.get(self.con, "DEC-7")
        self.assertEqual((new["status"], old["status"]), ("유효", "대체됨"))
        self.assertEqual(json.loads(old["props"])["대체된 결정"], [new["display_id"]])
        self.assertEqual(new["p"]["대체한 결정"], ["DEC-7"])
        mkdec(self.con, "DEC-50", {"제목": "옛 결정 둘", "상태": "유효", "축": "ACME", "내용": "x", "date:날짜:start": "2026-10-01"})
        self.rec(kind="철회", title="거둠", quote="폴더 이름은 Demotool", decider="오너", related="DEC-50", withdraw_reason="안 씀")
        self.assertEqual(local.get(self.con, "DEC-50")["status"], "철회됨")

    def test_unverified_reversal_leaves_old_row(self):
        mkdec(self.con, "DEC-9", {"제목": "옛", "상태": "유효", "축": "ACME"})
        self.rec(kind="번복", title="허브가 바꿈", related="DEC-9")
        self.assertEqual(local.get(self.con, "DEC-9")["status"], "유효")

    def test_settlement_near_rec_row(self):
        self.rec(title="PR base 는 dev", content="작업 브랜치는 dev 에서, PR base 도 dev", quote="폴더 이름은 Demotool", decider="오너")
        self.con.execute("""INSERT INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,axis,data,
          paths,session_id,ts,status,created_at) VALUES('s1','결정','x','o9',0,1,'오너','오너','승인','ACME',?,'["정산"]','S',
          '2026-10-13T01:05:00Z','대기','x')""", (json.dumps({"title": "PR base 는 dev 로", "content": "작업 브랜치 dev, PR base dev"}),))
        st = rows.plan_rows(self.con, self.c, send.allow_ids(self.con, self.c))
        # 흡수 폐지 — 두 행 모두 두고 새 행에 '중복 의심: <rec 행>' + 서로 연결
        self.assertEqual(st["같은 행 있음"], 0)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE db='decision'").fetchone()[0], 2)
        rec = self.row("PR base 는 dev")
        self.assertIn("중복 의심: %s" % rec["display_id"], self.row("PR base 는 dev 로")["p"]["검토 사유"])

    def test_settlement_close_in_time_lower_threshold(self):
        """같은 승인 직후 요약 문구가 달라 유사도가 낮은 두 행 — 가까우면(20분 안) 문턱을 0.1 로 낮춰 중복 의심으로 찾는다."""
        rec = {"title": "목록 화면 정리안 모두 반영", "content": "목록은 최신순으로 보이고 긴 글은 줄인다. 빈 목록에는 안내를 넣는다. 입력칸은 형식을 확인하고 중복을 막는다. 저장 실패는 화면에 표시한다. 다른 서비스로 옮기지 않는다."}
        d = {"title": "목록 화면 정리안(목록·입력·표시) 모두 반영", "content": "최신순으로 보이고 나머지는 건수만 적는다. 빈 목록에는 안내를 둔다. 형식이 맞는 값만 저장한다. 지난 항목은 지우지 않고 보관함으로 옮긴다. 저장 실패는 알린다. 주간 점검 순서를 바꾼다."}
        self.rec(title=rec["title"], content=rec["content"], quote="폴더 이름은 Demotool", decider="오너")
        self.con.execute("""INSERT INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,axis,data,
          paths,session_id,ts,status,created_at) VALUES('s2','결정','ㄱㄱ','o9',0,1,'오너','오너','승인','ACME',?,'["정산"]','S',?,'대기','x')""",
                         (json.dumps(d), "2026-10-13T01:01:20Z"))
        sim = rows.jaccard(rows.trigrams(d["title"] + " " + d["content"]), rows.trigrams(rec["title"] + " " + rec["content"]))
        self.assertTrue(0.1 <= sim < 0.2, sim)
        cand = dict(self.con.execute("SELECT * FROM candidates WHERE req_key='s2'").fetchone())
        # 가까운 rec 행(20분 안·유사도 0.1 이상)은 '중복 의심' 표시 대상으로만 찾는다(흡수 안 함)
        self.c["rec_near_sim"] = 0.2
        self.assertIsNone(rows.rec_near(self.con, self.c, cand, d))
        self.c["rec_near_sim"] = 0.1
        self.assertIsNotNone(rows.rec_near(self.con, self.c, cand, d))

    def test_retract(self):
        mkdec(self.con, "DEC-1", {"제목": "중복 결정", "상태": "유효", "축": "전역"})
        self.assertEqual(run(m.cmd_retract, argparse.Namespace(id="DEC-1", reason="DEC-9 와 중복"), self.c), 0)
        p = json.loads(local.get(self.con, "DEC-1")["props"])
        self.assertEqual((p["상태"], p["철회 근거"]), ("철회됨", "DEC-9 와 중복"))
        self.assertEqual(run(m.cmd_retract, argparse.Namespace(id="DEC-1", reason="again"), self.c), 1)

    def test_note_reject(self):
        """틀린 지식 초안을 손으로 반려: 행은 남고 검증만 반려, 사유·정정본 연결, 주입·recall 기본 결과에서 빠진다."""
        mk = lambda did, **kw: local.create(self.con, "note", dict({"제목": did, "검증": "초안", "축": "전역", "근거": "시험"}, **kw),
                                            display_id=did)[0]
        mk("KNW-1"), mk("KNW-2", 검증="검증됨"), mk("KNW-3")
        mkdec(self.con, "DEC-1", {"제목": "결정", "상태": "유효", "축": "전역"})
        ns = lambda i, reason="틀림", by=None: argparse.Namespace(id=i, reason=reason, by=by)
        self.assertEqual(run(m.cmd_note_reject, ns("DEC-1"), self.c), 1)           # 결정 행은 거부
        self.assertEqual(run(m.cmd_note_reject, ns("KNW-1", reason=" "), self.c), 1)  # 사유 없음
        self.assertEqual(run(m.cmd_note_reject, ns("KNW-1", by="DEC-1"), self.c), 1)  # 정정본이 지식이 아님
        self.assertEqual(run(m.cmd_note_reject, ns("KNW-1", by="KNW-1"), self.c), 1)  # 자기 자신
        self.assertEqual(json.loads(local.get(self.con, "KNW-1")["props"])["검증"], "초안")
        self.assertEqual(run(m.cmd_note_reject, ns("knw-1", reason="환산 근거 없음", by="knw-2"), self.c), 0)
        r = local.get(self.con, "KNW-1")
        p = json.loads(r["props"])
        self.assertEqual((r["status"], p["검증"], p["반려 사유"], p["정정본"]), ("반려", "반려", "환산 근거 없음", ["KNW-2"]))
        self.assertFalse(rows.is_active(r))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE db='note'").fetchone()[0], 3)
        self.assertEqual(run(m.cmd_note_reject, ns("KNW-1"), self.c), 1)           # 이미 반려
        self.assertEqual(run(m.cmd_note_reject, ns("KNW-3", by="KNW-1"), self.c), 1)  # 반려된 행은 정정본이 못 됨
        self.con.execute("UPDATE records SET notion_page_id='np' WHERE page_id='KNW-2'")
        self.assertEqual(run(m.cmd_note_reject, ns("KNW-2"), self.c), 1)           # 노션에 발행된 행은 거부
        self.assertEqual(local.get(self.con, "KNW-2")["status"], "검증됨")

    def test_supersede(self):
        mkdec(self.con, "DEC-1", {"제목": "옛 문서 절차", "상태": "유효", "축": "전역"})
        mkdec(self.con, "DEC-2", {"제목": "새 규칙", "상태": "유효", "축": "전역"})
        mkdec(self.con, "DEC-3", {"제목": "미확정", "상태": "미확정", "축": "전역"})
        self.assertEqual(run(m.cmd_supersede, argparse.Namespace(id="DEC-1", by="DEC-3", reason="r"), self.c), 1)
        self.assertEqual(run(m.cmd_supersede, argparse.Namespace(id="DEC-1", by="DEC-2", reason="새 체계"), self.c), 0)
        o, n = json.loads(local.get(self.con, "DEC-1")["props"]), json.loads(local.get(self.con, "DEC-2")["props"])
        self.assertEqual((o["상태"], o["대체된 결정"], n["대체한 결정"], o["대체 근거"]), ("대체됨", ["DEC-2"], ["DEC-1"], "새 체계"))


class TTodoClose(Base):
    """done/drop · 추출 '할 일 끝남'."""

    def setUp(self):
        super().setUp()
        local.create(self.con, "todo", {"제목": "배포 스크립트 고치기", "상태": "열림", "근거": "x", "축": "ACME"}, display_id="TSK-5")

    def test_done_and_drop(self):
        self.assertEqual(run(m.cmd_done, argparse.Namespace(id="TSK-5", evidence=""), self.c), 1)
        self.assertEqual(run(m.cmd_done, argparse.Namespace(id="tsk-5", evidence="PR #3 머지·끝남 기준 확인"), self.c), 0)
        p = json.loads(local.get(self.con, "TSK-5")["props"])
        self.assertEqual((p["상태"], p["끝남 근거"]), ("끝남", "PR #3 머지·끝남 기준 확인"))
        self.assertEqual(run(m.cmd_drop, argparse.Namespace(id="TSK-5", reason="x"), self.c), 1)  # 이미 끝남
        local.create(self.con, "todo", {"제목": "b", "상태": "열림", "근거": "x"}, display_id="TSK-6")
        self.assertEqual(run(m.cmd_drop, argparse.Namespace(id="TSK-6", reason="안 하기로"), self.c), 0)
        self.assertEqual(local.get(self.con, "TSK-6")["status"], "미실행 종결")
        self.assertTrue(self.con.execute("SELECT 1 FROM changelog WHERE page_id='TSK-6' AND kind LIKE '%drop%'").fetchone())

    def _cand(self, key, speaker, certainty, related="TSK-5"):
        self.con.execute("""INSERT INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,axis,data,
          paths,session_id,ts,status,created_at) VALUES(?,'할 일 끝남','그거 끝났어','u1',0,5,?,'오너',?,'ACME',?,'["정산"]','S1',
          '2026-10-13T01:00:00Z','대기','x')""", (key, speaker, certainty,
                                                 json.dumps({"title": "배포 스크립트", "content": "고쳐서 돌려 봄", "related": related})))

    def test_extracted_done(self):
        self.con.execute("INSERT INTO messages(uuid,session_id,ts,role,text) VALUES('u1','S1','2026-10-13T01:00:00Z','user','그거 끝났어')")
        self._cand("d0", "허브", "제안")
        rows.plan_rows(self.con, self.c, set())
        r = local.get(self.con, "TSK-5")
        self.assertEqual((r["status"], r["review"]), ("열림", "확인 필요"))  # 허브 보고만으로는 끝남 아님
        self._cand("d1", "오너", "승인")
        st = rows.plan_rows(self.con, self.c, set())
        self.assertEqual(st.get("끝남"), 1)
        p = json.loads(local.get(self.con, "TSK-5")["props"])
        self.assertEqual(p["상태"], "끝남")
        self.assertIn("고쳐서 돌려 봄", p["끝남 근거"])
        self._cand("d2", "오너", "승인", related="TSK-99")
        self.assertEqual(rows.plan_rows(self.con, self.c, set()).get("대상 없음"), 1)

    def test_schema_and_prompt_have_done_kind(self):
        self.assertIn("할 일 끝남", extract.SCHEMA["properties"]["items"]["items"]["properties"]["kind"]["enum"])
        self.assertIn("할 일 끝남", extract.SLIM_KINDS)
        self.assertIn("GitHub", extract.PROMPT)


class TStartContext(Base):
    """항상 읽기 먼저, 결정 날짜순(updated_at 아님), 줄 단위로 자르고 '외 N건'."""

    def test_order_and_truncation(self):
        mkdec(self.con, "DEC-1", {"제목": "옛 전역", "상태": "유효", "축": "전역", "date:날짜:start": "2026-07-01", "내용": "a"})
        mkdec(self.con, "DEC-2", {"제목": "새 전역", "상태": "유효", "축": "전역", "date:날짜:start": "2026-10-01", "내용": "b"})
        mkdec(self.con, "DEC-3", {"제목": "항상 읽기 ACME", "상태": "유효", "축": "ACME", "항상 읽기": "__YES__",
                                  "date:날짜:start": "2026-06-01"})
        local.update(self.con, "DEC-1", {"이유": "소급 갱신"})  # updated_at 이 가장 최근이어도 순서는 결정 날짜
        s = hooks.start_context(self.con, self.c)
        self.assertLess(s.index("항상 읽기 ACME"), s.index("새 전역"))
        self.assertLess(s.index("새 전역"), s.index("옛 전역"))
        for i in range(60):
            mkdec(self.con, "DEC-%d" % (100 + i), {"제목": "전역 규칙 %d" % i, "상태": "유효", "축": "전역", "내용": "가" * 150,
                                                   "date:날짜:start": "2026-09-%02d" % (1 + i % 28)})
        self.c["start_inject_chars"] = 3000
        s = hooks.start_context(self.con, self.c)
        self.assertLessEqual(len(s), 3000)
        last = s.rstrip().split("\n")[-1]
        self.assertRegex(last, r"^… 외 \d+건 — recall 전역")
        shown = sum(1 for ln in s.split("\n") if ln.startswith("- DEC-"))
        self.assertEqual(int(last.split("외 ")[1].split("건")[0]), 63 - shown)
        for ln in s.split("\n"):
            if ln.startswith("- DEC-"):
                self.assertTrue(ln.endswith("가" * 10) or ln.endswith("b") or ln.endswith("a") or ln.endswith("— ") or ln.endswith("항상 읽기 ACME"), ln)


class TStartAlwaysTitleOnly(Base):
    """항상 읽기는 번호·제목(80자 상한)만, 전역은 내용 일부."""

    def test_always_title_only(self):
        mkdec(self.con, "DEC-1", {"제목": "제" * 100, "상태": "유효", "축": "ACME", "항상 읽기": "__YES__", "내용": "숨은내용"})
        mkdec(self.con, "DEC-2", {"제목": "전역 결정", "상태": "유효", "축": "전역", "내용": "보이는내용"})
        s = hooks.start_context(self.con, self.c)
        self.assertIn("- DEC-1 " + "제" * 80 + "\n", s)
        self.assertNotIn("숨은내용", s)
        self.assertIn("보이는내용", s)


class TRetroSkipFolders(Base):
    """소급에서 제외한 폴더: 모델 없이 '성공(소급 제외)'. 라이브(since 이후)는 그대로."""

    def seg(self, folder, ts):
        self.con.execute("INSERT INTO segments(file,session_id,units,status,attempts,created_at) VALUES(?,?,?,'대기',0,'x')",
                         ("/h/.claude/projects/%s/s.jsonl" % folder, "S", json.dumps([{"ts": ts, "role": "user", "text": "x"}])))

    def test_skip(self):
        from brain.record import usage
        since = "2026-10-12T00:00:00Z"
        self.seg(HOME_PROJECT + "-Developer--archive-testDemo", "2026-08-01T00:00:00Z")      # 이름에 -archive-
        self.seg(HOME_PROJECT + "-Developer-projects-testDemo", "2026-08-01T00:00:00Z")         # 축 매핑
        self.seg(HOME_PROJECT + "-Developer-docs", "2026-08-01T00:00:00Z")               # 소급이지만 활성 폴더
        self.seg(HOME_PROJECT + "-Developer--archive-testDemo", "2026-10-13T00:00:00Z")      # 라이브
        self.assertEqual(usage.skip_retro_segments(self.con, self.c, since), 2)
        got = [(r[0], r[1]) for r in self.con.execute("SELECT status, reason FROM segments ORDER BY id")]
        self.assertEqual(got[0], ("성공", usage.SKIP_REASON))
        self.assertEqual(got[1], ("성공", usage.SKIP_REASON))
        self.assertEqual((got[2][0], got[3][0]), ("대기", "대기"))


class TRecall(Base):
    """결정 + 열린 할 일(+지식), 종류별 건수, 점수 0 은 '일치 없음', 미정 축은 보조."""

    def setUp(self):
        super().setUp()
        mkdec(self.con, "DEC-1", {"제목": "운영 배포는 오너 승인 뒤", "상태": "유효", "축": "ACME", "내용": "main 머지는 승인 기록"})
        mkdec(self.con, "DEC-2", {"제목": "화면 색", "상태": "유효", "축": "ACME", "내용": "파랑"})
        for i in range(3):
            local.create(self.con, "todo", {"제목": "UTC 점검 %d" % i, "상태": "열림", "근거": "x", "축": "ACME",
                                            "다음 행동": "이슈로", "다시 꺼낼 조건": "배포 뒤"})
        local.create(self.con, "todo", {"제목": "끝난 일 배포 뒤", "상태": "끝남", "근거": "x", "축": "ACME", "끝남 근거": "y"})
        local.create(self.con, "todo", {"제목": "미정 축 배포 뒤 확인", "상태": "열림", "근거": "x", "축": "미정"})
        local.create(self.con, "note", {"제목": "배포 뒤 캐시 비우기", "검증": "초안", "근거": "x", "축": "ACME", "종류": "방법·운영법"})

    def out(self, *words, **kw):
        a = argparse.Namespace(axis="ACME", words=list(words), limit=40, note=False, kind="", all=False)
        for k, v in kw.items():
            setattr(a, k, v)
        with mock.patch("builtins.print") as p:
            m.cmd_recall(a, self.c)
        return "\n".join(" ".join(str(x) for x in call.args) for call in p.call_args_list)

    def test_todos_found_with_condition(self):
        o = self.out("배포", "뒤")
        self.assertIn("할 일 3/3", o)
        self.assertIn("UTC 점검 0", o)
        self.assertIn("다시 꺼낼 조건: 배포 뒤", o)
        self.assertNotIn("끝난 일", o)  # 닫힌 할 일은 안 봄
        self.assertIn("보조: 축 미정", o)
        self.assertIn("미정 축 배포 뒤 확인", o)
        self.assertNotIn("캐시 비우기", o)
        self.assertIn("캐시 비우기", self.out("배포", "뒤", note=True))

    def test_zero_score_is_not_shown_as_hit(self):
        o = self.out("슬랙", "알림")
        self.assertIn("결정 0/2", o)
        self.assertIn("일치 없음", o)
        self.assertNotIn("화면 색", o)
        self.assertIn("화면 색", self.out("슬랙", "알림", all=True))
        self.assertIn("결정 2/2", self.out())  # 낱말 없으면 전부


class TExtractContract(Base):
    """계약에 결정 정의·반례, 요청 키에 계약 판, 재추출이 옛 행을 거두고 새로 뽑는다. 지식 내용."""

    def setUp(self):
        super().setUp()
        write_tr(self.tmp, "a.jsonl", [line("a1", "assistant", "저장하고 다음으로 갈까요?"), line("u1", "user", "응 저장하고 검색 화면 작업으로 넘어가")])
        n, e, _ = __import__("brain.record.collect", fromlist=["x"]).collect(self.con, self.c, "2026-10-01T00:00:00Z")
        __import__("brain.record.collect", fromlist=["x"]).segment(self.con, self.c, settle_sec=0, min_chars=0)
        self.seg = dict(self.con.execute("SELECT * FROM segments").fetchone())

    def item(self, **kw):
        it = {"kind": "결정", "msg": "m2", "quote": "응 저장하고 검색 화면 작업으로 넘어가", "speaker": "오너", "decider": "오너",
              "certainty": "승인", "axis": "ACME", "title": "저장 후 검색 화면 작업", "content": "저장하고 검색 화면으로"}
        it.update(kw)
        return it

    def test_prompt_contract(self):
        for p in (extract.PROMPT, extract.PROMPT_SLIM):
            self.assertIn("이후에도 지켜야 할 규칙·방침·선택", p)
            self.assertIn("일회성", p)
            self.assertIn("저장하고 검색 화면 작업으로 넘어가", p)

    def test_key_version(self):
        self.assertNotEqual(extract.req_key("u", 0, 1, "결정", 0), extract.req_key("u", 0, 1, "결정", 0, ver=1))

    def test_retract_and_reextract(self):
        with mock.patch.object(extract, "run_extract", fake_extract([self.item(), self.item(kind="할 일", title="검색 화면 작업", next_action="검색 화면 실행", done_criteria="검색 화면 확인"),
                                                                    self.item(kind="지식", title="저장 방법")])):
            extract.extract_segment(self.con, self.c, self.seg)
        rows.plan_rows(self.con, self.c, set())
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 3)
        st = extract.retract_segments(self.con, [self.seg["id"]], "재추출: 추출 계약 개정")
        self.assertEqual((st["결정"], st["할 일"], st["지식"], st["구간"]), (1, 1, 1, 1))
        got = {r["db"]: dict(r) for r in self.con.execute("SELECT * FROM records")}
        self.assertEqual((got["decision"]["status"], got["todo"]["status"], got["note"]["status"]), ("철회됨", "미실행 종결", "반려"))
        self.assertIn("재추출", json.loads(got["decision"]["props"])["철회 근거"])
        self.assertEqual(self.con.execute("SELECT status, attempts FROM segments").fetchone()[:], ("대기", 0))
        seg = dict(self.con.execute("SELECT * FROM segments").fetchone())
        with mock.patch.object(extract, "run_extract", fake_extract([self.item(kind="할 일", title="검색 화면 작업", next_action="검색 화면 실행", done_criteria="검색 화면 확인")])):
            extract.extract_segment(self.con, self.c, seg)  # 같은 메시지·같은 문구여도 새 키 → 새 행
        rows.plan_rows(self.con, self.c, set())
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 4)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE status='열림'").fetchone()[0], 1)

    def test_note_has_content_and_backfill(self):
        db, p = rows.build_props(self.c, {"kind": "지식", "req_key": "k", "quote": "q", "axis": "ACME"},
                                 {"title": "t", "content": "배운 것"}, ["정산"])
        self.assertEqual(p["내용"], "배운 것")
        local.create(self.con, "note", {"제목": "옛 지식", "검증": "초안", "근거": "x", "기록 키": "kk"})
        self.con.execute("""INSERT INTO candidates(req_key,kind,data,status) VALUES('kk','지식',?,'행됨')""",
                         (json.dumps({"content": "후보에 있던 내용"}),))
        run(m.cmd_fill_note_content, argparse.Namespace(), self.c)
        self.assertEqual(rp(self.con, "kk")["내용"], "후보에 있던 내용")


if __name__ == "__main__":
    unittest.main()
