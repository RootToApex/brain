"""기록 체계 회귀 시험 — 결함마다 재현을 하나씩 둔다(고치기 전 실패 → 고친 뒤 통과).
임시 DB·임시 로그·임시 표식 파일만 쓴다(운영 DB·운영 usage_log·노션·모델 호출 없음). 전역 cfg() 는 부르지 않는다."""
import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import argparse
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_record import Base, mkdec, write_tr, line  # noqa: E402
from test_record_fix3_x import cand_row, plan, quiet, rec_ns  # noqa: E402
from test_record_fix3_y import add_msg, no_prod_cfg  # noqa: E402
from brain.record import __main__ as m  # noqa: E402
from brain.record import extract, hooks, local, review, rows, usage  # noqa: E402
from brain.record.db import meta_get, meta_set  # noqa: E402


def props(con, did):
    return json.loads(local.get(con, did)["props"])


def row_by_title(con, title):
    r = con.execute("SELECT * FROM records WHERE title=?", (title,)).fetchone()
    return dict(r, p=json.loads(r["props"])) if r else None


# ---------- 내용 기반 흡수(same 분기) 잔존 ----------

class TRow1NoContentAbsorb(Base):
    def setUp(self):
        super().setUp()
        write_tr(self.tmp, "S.jsonl", [line("o1", "user", "그림은 위키 대신 공용 docs 폴더에 둔다", ts="2026-10-13T01:00:00Z", sid="S")])
        write_tr(self.tmp, "S2.jsonl", [line("p1", "user", "그림은 위키 대신 공용 docs 폴더에 둔다", ts="2026-10-13T03:00:00Z", sid="S2")],
                 proj="-Users-x-backend")
        self.collect_all()

    def test_other_session_axis_scope_same_text_gets_own_row(self):
        """재현: cmd_rec 으로 ACME '문서 정책' 등록 → 다른 세션·backend 축·다른 적용 범위의 같은 제목·본문 후보 정산
        → 고치기 전: 같은 행 있음=1, backend 행 없음."""
        quiet(m.cmd_rec, rec_ns(title="문서 정책", content="그림은 위키 대신 공용 docs 폴더에 둔다", quote="그림은 위키 대신 공용 docs 폴더에 둔다",
                                decider="오너", axis="ACME", scope="ACME 레포", session="S"), self.c)
        cand_row(self.con, "c1", "p1", {"title": "문서 정책", "content": "그림은 위키 대신 공용 docs 폴더에 둔다", "scope": "backend 레포"},
                 quote="그림은 위키 대신 공용 docs 폴더에 둔다", axis="backend", sid="S2", ts="2026-10-13T03:00:00Z", a=0, b=20)
        st = plan(self)
        self.assertEqual(st["같은 행 있음"], 0)
        got = {r["axis"]: dict(r) for r in self.con.execute("SELECT * FROM records WHERE db='decision' AND title='문서 정책'")}
        self.assertEqual(set(got), {"ACME", "backend"})
        a, b = got["ACME"], got["backend"]
        self.assertEqual(json.loads(b["props"])["중복 의심 행"], [a["display_id"]])  # 두 행 + 중복 의심 연결
        self.assertEqual(json.loads(a["props"])["중복 의심 행"], [b["display_id"]])
        self.assertEqual(self.con.execute("SELECT status FROM candidates WHERE req_key='c1'").fetchone()[0], "행됨")

    def test_same_request_key_retry_still_skipped(self):
        """진짜 재시도(같은 요청 키)는 새 행을 만들지 않는다."""
        cand_row(self.con, "c1", "p1", {"title": "문서 정책", "content": "그림은 위키 대신 공용 docs 폴더에 둔다"},
                 quote="그림은 위키 대신 공용 docs 폴더에 둔다", axis="backend", sid="S2", ts="2026-10-13T03:00:00Z", a=0, b=20)
        plan(self)
        self.con.execute("UPDATE candidates SET status='대기' WHERE req_key='c1'")  # 같은 후보를 다시 처리(재시도)
        st = plan(self)
        self.assertEqual(st["중복 요청"], 1)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE db='decision'").fetchone()[0], 1)


# ---------- 메타·압축 요약 훅 본문이 오너 승인 근거 ----------

class TRow2HookSource(Base):
    SENT = "앞으로 배포는 금요일에 하지 않는다"

    def _try(self, sid, **flags):
        inp = {"prompt": self.SENT, "session_id": sid, "transcript_path": ""}
        inp.update(flags)
        hooks.on_prompt(self.con, self.c, inp)
        did = mkdec(self.con, "DEC-%d" % (10 + len(sid)), {"제목": "금요일 배포 금지 " + sid, "상태": "미확정", "축": "ACME"})
        return rows.make_valid(self.con, self.c, did, self.SENT, "오너", "", session=sid), did

    def test_meta_hook_prompt_not_owner_approval(self):
        """재현: isMeta=True 인 일반 문장 프롬프트 → 고치기 전 make_valid.ok=True, 상태 유효."""
        res, did = self._try("SM", isMeta=True)
        self.assertFalse(res["ok"], res)
        self.assertEqual(local.get(self.con, did)["status"], "미확정")
        self.assertIsNone(meta_get(self.con, "prompt:SM"))  # 훅도 오너 프롬프트로 남기지 않는다

    def test_compact_summary_hook_prompt_not_owner_approval(self):
        """재현: isCompactSummary=True → 고치기 전 make_valid.ok=True."""
        res, did = self._try("SCS", isCompactSummary=True)
        self.assertFalse(res["ok"], res)
        self.assertEqual(local.get(self.con, did)["status"], "미확정")

    def test_uuidless_hook_body_alone_is_not_evidence(self):
        """UUID 없는 훅 본문만으로는 유효 근거가 아니다 — jsonl/messages 의 실제 오너 메시지(UUID)와 대조될 때만."""
        res, did = self._try("SX")
        self.assertFalse(res["ok"], res)
        tr = write_tr(self.tmp, "SY.jsonl", [line("y1", "user", self.SENT, ts="2026-10-13T02:00:00Z", sid="SY")])
        hooks.on_prompt(self.con, self.c, {"prompt": self.SENT, "session_id": "SY", "transcript_path": tr})
        did2 = mkdec(self.con, "DEC-30", {"제목": "금요일 배포 금지 jsonl", "상태": "미확정", "축": "ACME"})
        res2 = rows.make_valid(self.con, self.c, did2, self.SENT, "오너", "", session="SY")
        self.assertTrue(res2["ok"], res2)
        self.assertIn("y1", props(self.con, did2)["확정 인용"])  # 확정 인용에 실제 메시지 UUID

    def test_hook_body_is_near_hint_only(self):
        """훅 본문은 rec 의 '근처 메시지' 찾기 힌트 — 같은 본문의 jsonl 메시지 UUID 를 고른다."""
        tr = write_tr(self.tmp, "SZ.jsonl", [line("z1", "user", "첫 말", ts="2026-10-13T02:00:00Z", sid="SZ"),
                                             line("z2", "user", "두 번째 말", ts="2026-10-13T02:01:00Z", sid="SZ")])
        hooks.on_prompt(self.con, self.c, {"prompt": "첫 말", "session_id": "SZ", "transcript_path": tr})
        self.assertEqual(rows.last_owner(self.con, self.c, "SZ")[0], "z1")


# ---------- 과거 번복이 더 나중의 유효 결정을 대체 ----------

class TRow3TimeOrder(Base):
    def _new_mysql(self):
        add_msg(self.con, "n1", "user", "DB는 MySQL 로 간다", "2026-10-12T01:00:00Z", sid="SN")
        cand_row(self.con, "k_new", "n1", {"title": "DB MySQL", "content": "DB는 MySQL"}, quote="DB는 MySQL 로 간다",
                 sid="SN", ts="2026-10-12T01:00:00Z")
        plan(self)
        r = row_by_title(self.con, "DB MySQL")
        self.assertEqual(r["status"], "유효")
        return r["display_id"]

    def test_past_reversal_does_not_supersede_newer(self):
        """재현: 9/1 'MySQL 대신 PostgreSQL' 번복 후보가 10/12 MySQL 결정을 대상으로 → 고치기 전 과거 행 유효, 10/12 행 대체됨."""
        new = self._new_mysql()
        add_msg(self.con, "o1", "user", "MySQL 대신 PostgreSQL 로 바꾼다", "2026-09-01T01:00:00Z", sid="SO")
        cand_row(self.con, "k_old", "o1", {"title": "DB PostgreSQL 로", "content": "MySQL 대신 PostgreSQL", "related": new},
                 quote="MySQL 대신 PostgreSQL 로 바꾼다", kind="번복", sid="SO", ts="2026-09-01T01:00:00Z")
        plan(self)
        old = row_by_title(self.con, "DB PostgreSQL 로")
        self.assertEqual(local.get(self.con, new)["status"], "유효")
        self.assertEqual(old["status"], "미확정")
        self.assertEqual(old["p"]["검토 담당"], "허브")
        self.assertIn("선후", old["p"]["검토 사유"])

    def test_newer_reversal_still_applies(self):
        new = self._new_mysql()
        add_msg(self.con, "o2", "user", "MySQL 대신 PostgreSQL 로 바꾼다", "2026-10-13T01:00:00Z", sid="SO")
        cand_row(self.con, "k_later", "o2", {"title": "DB PostgreSQL 로", "content": "MySQL 대신 PostgreSQL", "related": new},
                 quote="MySQL 대신 PostgreSQL 로 바꾼다", kind="번복", sid="SO", ts="2026-10-13T01:00:00Z")
        plan(self)
        self.assertEqual(row_by_title(self.con, "DB PostgreSQL 로")["status"], "유효")
        self.assertEqual(local.get(self.con, new)["status"], "대체됨")

    def test_unclear_order_held(self):
        """선후 불명확(대상에 원문 시각·결정 날짜가 없고 만든 시각이 새 결정 뒤) → 전이 보류."""
        mkdec(self.con, "DEC-50", {"제목": "옛 규칙", "상태": "유효", "축": "ACME"})  # 원문 시각·날짜 없음, 만든 시각 = 지금
        add_msg(self.con, "o3", "user", "옛 규칙 대신 새 규칙으로 간다", "2026-09-01T01:00:00Z", sid="SO")
        cand_row(self.con, "k3", "o3", {"title": "새 규칙", "content": "새 규칙", "related": "DEC-50"},
                 quote="옛 규칙 대신 새 규칙으로 간다", kind="번복", sid="SO", ts="2026-09-01T01:00:00Z")
        plan(self)
        self.assertEqual(local.get(self.con, "DEC-50")["status"], "유효")
        self.assertEqual(row_by_title(self.con, "새 규칙")["status"], "미확정")

    def test_related_list_excludes_later_decisions(self):
        """재현: 최신 행(10/12)이 과거(9/1… 여기선 10/02) 구간 추출의 관련 결정 목록에 노출됨."""
        new = self._new_mysql()
        write_tr(self.tmp, "SP.jsonl", [line("q1", "user", "MySQL 대신 PostgreSQL 로 바꾸자", ts="2026-10-02T01:00:00Z", sid="SP")])
        self.collect_all()
        seg = dict(self.con.execute("SELECT * FROM segments WHERE session_id='SP'").fetchone())
        seen = []

        def fake(prompt, schema, model, timeout, **k):
            seen.append(prompt)
            return {"items": [], "unresolved": []}, {"cost": 0}
        with mock.patch.object(extract, "run_extract", fake):
            extract.extract_segment(self.con, self.c, seg)
        self.assertTrue(seen)
        self.assertNotIn(new, seen[0])
        self.assertIn(new, extract.related_rows(self.con, "MySQL PostgreSQL"))  # 기준 시각이 없으면 그대로


# ---------- 소급 전역 확인 우회(축 변경) ----------

class TRow4RetroGlobalOnAxisChange(Base):
    def setUp(self):
        super().setUp()
        meta_set(self.con, "since", "2026-10-10T00:00:00Z")
        add_msg(self.con, "o1", "user", "커밋 메시지는 한국어 한 줄로 쓴다", "2026-10-02T01:00:00Z", sid="SR")
        cand_row(self.con, "kr", "o1", {"title": "커밋 한국어 한 줄", "content": "커밋 메시지는 한국어 한 줄"},
                 quote="커밋 메시지는 한국어 한 줄로 쓴다", axis="미정", sid="SR", ts="2026-10-02T01:00:00Z")
        plan(self)
        self.r = row_by_title(self.con, "커밋 한국어 한 줄")
        self.assertEqual((self.r["axis"], self.r["status"]), ("미정", "유효"))

    def _check_held(self):
        r = row_by_title(self.con, "커밋 한국어 한 줄")
        self.assertEqual((r["axis"], r["status"]), ("전역", "미확정"))
        self.assertEqual(r["p"]["검토 담당"], "허브")
        self.assertIn("소급 전역", r["p"]["검토 사유"])
        self.assertIn(r["page_id"], usage.retro_unconfirmed_ids(self.con))
        self.assertNotIn(r["page_id"], [h[0] for h in hooks.relevant(self.con, self.c, "커밋 메시지 한국어 한 줄")])

    def test_judge_axes_global_rechecks_retro_policy(self):
        """재현: 과거 오너 발언 → 미정·유효 → judge_axes 가 전역 → 고치기 전 전역·유효 유지, 제외 집합 빈 값."""
        fake = lambda p, s, mo, t, **k: ({"results": [{"id": self.r["page_id"], "axis": "전역", "reason": "공통 작업 규칙"}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake):
            review.judge_axes(self.con, self.c, [])
        self._check_held()

    def test_set_axis_global_rechecks_retro_policy(self):
        quiet(m.cmd_set_axis, argparse.Namespace(id=self.r["page_id"], axis="전역"), self.c)
        self._check_held()

    def test_set_axis_non_global_keeps_valid(self):
        quiet(m.cmd_set_axis, argparse.Namespace(id=self.r["page_id"], axis="ACME"), self.c)
        self.assertEqual(row_by_title(self.con, "커밋 한국어 한 줄")["status"], "유효")


# ---------- 판정하지 않은 중복 쌍이 완료 처리됨 ----------

class TRow5PairJudged(Base):
    def setUp(self):
        super().setUp()
        add_msg(self.con, "m1", "user", "폴더 이름은 Demotool 로 간다", "2026-10-12T01:00:00Z")
        links = {"DEC-1": ["DEC-2"], "DEC-2": ["DEC-1", "DEC-3"], "DEC-3": ["DEC-2", "DEC-4"], "DEC-4": ["DEC-3"]}
        for did, ln in links.items():
            mkdec(self.con, did, {"제목": "폴더 이름 " + did, "상태": "유효", "축": "ACME", "기록 키": "K" + did, "중복 의심 행": ln})
            self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,session_id,status,created_at) VALUES(?,'결정','m1','S1','행됨','t')",
                             ("K" + did,))
        self.asked = []

    def _fake(self, p, s, mo, t, **k):
        n = sum(1 for i in range(1, 10) if "### 묶음 P%d" % i in p)
        self.asked.append(n)
        return {"results": [{"id": "P%d" % i, "verdict": "다른 결정", "reason": "대상 다름"} for i in range(1, n + 1)]}, {"cost": 0}

    def test_skipped_pair_remains_for_next_round(self):
        """재현: A–B, B–C, C–D → A–B 처리 뒤 B–C 는 변경 감지로 건너뜀 → C–D 처리 → 고치기 전 다음 dup_pairs 0쌍(B–C 사라짐)."""
        self.assertEqual(len(review.dup_pairs(self.con)), 3)
        with mock.patch.object(review, "run_extract", self._fake):
            st = review.judge_dups(self.con, self.c, [])
        self.assertEqual((st["다른 결정"], st["바뀐 행 건너뜀"]), (2, 1))
        left = [(a["page_id"], b["page_id"]) for a, b in review.dup_pairs(self.con)]
        self.assertEqual(left, [("DEC-2", "DEC-3")])
        with mock.patch.object(review, "run_extract", self._fake):
            st2 = review.judge_dups(self.con, self.c, [])
        self.assertEqual(st2["다른 결정"], 1)
        self.assertEqual(review.dup_pairs(self.con), [])  # 판정 쓰기가 이미 본 쌍(A–B·C–D)을 다시 열지 않는다

    def test_real_edit_reopens_pair(self):
        with mock.patch.object(review, "run_extract", self._fake):
            review.judge_dups(self.con, self.c, [])
            review.judge_dups(self.con, self.c, [])
        local.update(self.con, "DEC-1", {"내용": "오너가 고침"}, "오너 편집")
        self.assertEqual([(a["page_id"], b["page_id"]) for a, b in review.dup_pairs(self.con)], [("DEC-1", "DEC-2")])


# ---------- 같은 시각 메시지를 커서가 건너뜀 ----------

class TRow6CursorTsUuid(Base):
    def test_same_ts_unanswered_message_not_skipped(self):
        """재현: 같은 ts 의 o1·o2 중 o1 만 응답 → 응답 누락=1 인데 고치기 전 커서가 그 시각으로 전진, backlog_after=0."""
        add_msg(self.con, "u1", "user", "첫 메시지 내용", "2026-10-12T01:00:00Z")
        add_msg(self.con, "u2", "user", "둘째 메시지 내용", "2026-10-12T01:00:00Z")
        with mock.patch.object(review, "run_extract", lambda *a, **k: ({"results": [{"msg": "o1", "missed": False}]}, {"cost": 0})):
            st = review.find_missed(self.con, self.c, [])
        self.assertEqual(st["응답 누락"], 1)
        self.assertEqual(st["backlog_after"], 1)
        seen = []

        def nxt(prompt, *a, **k):
            seen.append(prompt)
            return {"results": [{"msg": "o1", "missed": False}]}, {"cost": 0}
        with mock.patch.object(review, "run_extract", nxt):
            st2 = review.find_missed(self.con, self.c, [])
        self.assertIn("둘째 메시지", seen[0])
        self.assertNotIn("첫 메시지", seen[0])
        self.assertEqual(st2["backlog_after"], 0)

    def test_order_is_ts_then_uuid(self):
        add_msg(self.con, "b", "user", "비 메시지", "2026-10-12T01:00:00Z")
        add_msg(self.con, "a", "user", "에이 메시지", "2026-10-12T01:00:00Z")
        msgs = review.unlinked_owner_messages(self.con, since="0")
        self.assertEqual([x["uuid"] for x in msgs], ["a", "b"])
        self.assertEqual(review.missed_backlog(self.con)[0], 2)


class TNoGlobalCfg5(Base):
    def test_fix5_paths_do_not_call_global_cfg(self):
        with no_prod_cfg():
            hooks.on_prompt(self.con, self.c, {"prompt": "안녕", "session_id": "S1", "transcript_path": "", "isMeta": True})
            with mock.patch.object(review, "run_extract", lambda *a, **k: ({"results": []}, {"cost": 0})):
                review.judge_dups(self.con, self.c, [])
                review.judge_axes(self.con, self.c, [])
                review.find_missed(self.con, self.c, [])


if __name__ == "__main__":
    unittest.main()
