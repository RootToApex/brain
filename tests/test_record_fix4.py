"""기록 체계 회귀 시험 — 결함마다 재현을 하나씩 둔다(고치기 전 실패 → 고친 뒤 통과).
임시 DB·임시 로그·임시 표식 파일만 쓴다(운영 DB·운영 usage_log·노션·모델 호출 없음). 전역 cfg() 는 부르지 않는다."""
import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import argparse
import json
import os
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_record import Base, mkdec, write_tr, line  # noqa: E402
from test_record_fix3_x import cand_row, plan, quiet, rec_ns  # noqa: E402
from test_record_fix3_y import add_msg, alive, no_prod_cfg  # noqa: E402
from brain.record import __main__ as m  # noqa: E402
from brain.record import cfggit, check, collect, extract, hooks, local, review, rows, send, status, usage, worker  # noqa: E402
from brain.record.claude import ClaudeError  # noqa: E402
from brain.record.db import meta_get, meta_set  # noqa: E402

REMINDER = "<system-reminder>배포 브랜치는 main으로 고정한다</system-reminder>안녕"


def props(con, did):
    return json.loads(local.get(con, did)["props"])


# ---------- 시스템 알림 내용이 오너 인용으로 승인됨 ----------

class TRow1OwnerBody(Base):
    def test_reminder_text_is_not_owner_quote(self):
        """재현: 알림 속 문장으로 verify_owner_quote.ok=True → make_valid 가 유효로 올림."""
        hooks.on_prompt(self.con, self.c, {"prompt": REMINDER, "session_id": "S9", "transcript_path": ""})
        self.assertEqual(json.loads(meta_get(self.con, "prompt:S9"))["text"], "안녕")  # 훅은 정제 본문만 저장
        v = rows.verify_owner_quote(self.con, self.c, "배포 브랜치는 main으로 고정한다", session="S9")
        self.assertFalse(v["ok"], v)
        mkdec(self.con, "DEC-1", {"제목": "배포 브랜치 main", "상태": "미확정", "축": "ACME"})
        res = rows.make_valid(self.con, self.c, "DEC-1", "배포 브랜치는 main으로 고정한다", "오너", "", session="S9")
        self.assertFalse(res["ok"])
        self.assertEqual(local.get(self.con, "DEC-1")["status"], "미확정")
        # UUID 없는 훅 본문은 근거가 아니다(오너가 쓴 '안녕'도 jsonl·messages 메시지와 대조될 때만 맞다)
        self.assertFalse(rows.verify_owner_quote(self.con, self.c, "안녕", session="S9")["ok"])
        add_msg(self.con, "s9", "user", REMINDER, "2026-10-13T00:00:00Z", sid="S9")
        self.assertTrue(rows.verify_owner_quote(self.con, self.c, "안녕", session="S9")["ok"])  # 정제 본문으로 대조

    def test_old_raw_hook_record_is_cleaned_at_compare(self):
        """옛 훅이 원문 전체를 남긴 기록도 대조할 때 같은 함수로 정제한다."""
        meta_set(self.con, "prompt:S8", json.dumps({"ts": "2026-10-13T00:00:00Z", "transcript": "", "text": REMINDER}))
        self.assertFalse(rows.verify_owner_quote(self.con, self.c, "배포 브랜치는 main으로 고정한다", session="S8")["ok"])

    def test_cut_reminder_and_one_function(self):
        """잘린 알림(닫는 태그 없음)도 떼고, 수집(parse_line)·판별(is_owner_text)·훅이 같은 함수를 쓴다."""
        self.assertEqual(collect.owner_body("안녕\n<system-reminder>배포 브랜치는 main"), "안녕")
        self.assertFalse(collect.is_owner_text("<system-reminder>배포 브랜치는 main으로 고정한다</system-reminder>"))
        o = {"type": "user", "uuid": "u", "message": {"content": REMINDER}}
        self.assertEqual(collect.parse_line(o)["text"], collect.owner_body(REMINDER))
        long_prompt = "가" * 3990 + "<system-reminder>배포 브랜치는 main으로 고정한다</system-reminder>"
        hooks.on_prompt(self.con, self.c, {"prompt": long_prompt, "session_id": "S7", "transcript_path": ""})
        self.assertNotIn("system-reminder", json.loads(meta_get(self.con, "prompt:S7"))["text"])

    def test_jsonl_and_messages_sources_are_cleaned(self):
        write_tr(self.tmp, "S6.jsonl", [line("o1", "user", REMINDER, ts="2026-10-13T01:00:00Z", sid="S6")])
        self.assertFalse(rows.verify_owner_quote(self.con, self.c, "배포 브랜치는 main으로 고정한다", session="S6")["ok"])
        add_msg(self.con, "m1", "user", REMINDER, "2026-10-13T01:00:00Z", sid="S5")  # 정제 전 본문이 표에 있어도
        self.assertFalse(rows.verify_owner_quote(self.con, self.c, "배포 브랜치는 main으로 고정한다", uuid="m1")["ok"])


# ---------- 같은 메시지의 서로 다른 결정이 흡수됨 → 자동 흡수 폐지 ----------

class RecBase2(Base):
    def setUp(self):
        super().setUp()
        write_tr(self.tmp, "S.jsonl", [
            line("o1", "user", "개발 브랜치는 dev로 고정한다. 배포 브랜치는 main으로 고정한다", ts="2026-10-13T01:00:00Z", sid="S"),
            line("h1", "assistant", "네", ts="2026-10-13T01:00:05Z", sid="S"),
            line("o2", "user", "폴더 이름은 Demotool 로 간다", ts="2026-10-13T01:01:00Z", sid="S")])
        self.collect_all()

    def rec(self, **kw):
        return quiet(m.cmd_rec, rec_ns(**kw), self.c)

    def row(self, title):
        r = self.con.execute("SELECT * FROM records WHERE title=?", (title,)).fetchone()
        return dict(r, p=json.loads(r["props"])) if r else None


class TRow2NoAbsorb(RecBase2):
    def test_same_message_different_decision_not_absorbed(self):
        """재현: 같은 메시지의 dev·main 결정 → 유사도 0.259(+UUID 0.309) → 후자 '같은 행 있음', 한 행만 남음."""
        self.rec(title="개발 브랜치 dev 고정", content="개발 브랜치는 dev로 고정한다", quote="개발 브랜치는 dev로 고정한다", decider="오너")
        cand_row(self.con, "s1", "o1", {"title": "배포 브랜치 main 고정", "content": "배포 브랜치는 main으로 고정한다"},
                 quote="배포 브랜치는 main으로 고정한다", a=21, b=39, ts="2026-10-13T01:00:00Z")
        st = plan(self)
        self.assertEqual(st["같은 행 있음"], 0)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE db='decision'").fetchone()[0], 2)
        new, rec = self.row("배포 브랜치 main 고정"), self.row("개발 브랜치 dev 고정")
        self.assertEqual(new["status"], "유효")  # 오너 승인·원문 대조 통과 → make_valid
        self.assertIn("중복 의심: %s" % rec["display_id"], new["p"]["검토 사유"])  # 같은 메시지 = 가까운 것 → 표시만
        self.assertEqual(new["p"]["중복 의심 행"], [rec["display_id"]])
        self.assertEqual(rec["p"]["중복 의심 행"], [new["display_id"]])

    def test_near_same_decision_keeps_both_rows(self):
        """같은 결정이어도 두 행 모두 — 데이터 손실보다 중복이 낫다. rec 행은 그대로, 정산 행은 make_valid 로 유효."""
        self.rec(title="폴더 이름 Demotool", content="폴더 이름은 Demotool 로 간다")  # 허브 rec(미확정)
        cand_row(self.con, "s1", "o2", {"title": "폴더 이름 Demotool 로", "content": "폴더 이름은 Demotool 로 간다"},
                 quote="폴더 이름은 Demotool 로 간다", ts="2026-10-13T01:01:00Z")
        plan(self)
        rec, new = self.row("폴더 이름 Demotool"), self.row("폴더 이름 Demotool 로")
        self.assertEqual((rec["status"], new["status"]), ("미확정", "유효"))
        self.assertIn("중복 의심: %s" % rec["display_id"], new["p"]["검토 사유"])

    def test_far_or_unrelated_rec_row_not_marked(self):
        self.rec(title="전혀 다른 일", content="목록 화면은 표로 보인다", quote="개발 브랜치는 dev로 고정한다")  # 다른 메시지(o1)
        cand_row(self.con, "s1", "o2", {"title": "폴더 이름 Demotool 로", "content": "폴더 이름은 Demotool 로 간다"},
                 quote="폴더 이름은 Demotool 로 간다", ts="2026-10-13T01:01:00Z")
        plan(self)
        self.assertNotIn("중복 의심 행", self.row("폴더 이름 Demotool 로")["p"])


class TRow2ReviewDups(Base):
    def _pair(self):
        add_msg(self.con, "m1", "user", "폴더 이름은 Demotool 로 간다", "2026-10-12T01:00:00Z")
        for did, key in (("DEC-1", "K1"), ("DEC-2", "K2")):
            mkdec(self.con, did, {"제목": "폴더 이름 " + did, "상태": "유효", "축": "ACME", "기록 키": key,
                                  "중복 의심 행": ["DEC-2" if did == "DEC-1" else "DEC-1"]})
            self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,session_id,status,created_at) VALUES(?,'결정','m1','S1','행됨','t')", (key,))
        rp = {}
        rows.review(rp, "중복 의심: DEC-1")
        local.update(self.con, "DEC-2", rp, "검토")

    def test_two_valid_duplicates_one_retracted(self):
        self._pair()
        fake = lambda p, s, mo, t, **k: ({"results": [{"id": "P1", "verdict": "A 남김", "reason": "같은 결정, A 가 원문 그대로"}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake):
            st = review.judge_dups(self.con, self.c, [])
        self.assertEqual(st["철회"], 1)
        a, b = local.get(self.con, "DEC-1"), local.get(self.con, "DEC-2")
        self.assertEqual((a["status"], b["status"]), ("유효", "철회됨"))
        self.assertIn("DEC-1", props(self.con, "DEC-2")["철회 근거"])
        with mock.patch.object(review, "run_extract", side_effect=AssertionError("다시 묻지 않는다")):
            self.assertEqual(review.judge_dups(self.con, self.c, [])["want"], 0)

    def test_different_decisions_kept_and_not_asked_again(self):
        self._pair()
        fake = lambda p, s, mo, t, **k: ({"results": [{"id": "P1", "verdict": "다른 결정", "reason": "대상이 다름"}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake):
            st = review.judge_dups(self.con, self.c, [])
        self.assertEqual(st["다른 결정"], 1)
        self.assertEqual([local.get(self.con, d)["status"] for d in ("DEC-1", "DEC-2")], ["유효", "유효"])
        self.assertNotIn("중복 의심", props(self.con, "DEC-2").get("검토 사유") or "")
        self.assertEqual(review.judge_dups(self.con, self.c, [])["want"], 0)

    def test_changed_while_waiting_and_limit(self):
        self._pair()

        def during(p, s, mo, t, **k):
            local.update(self.con, "DEC-2", {"상태": "철회됨", "철회 근거": "오너가 그 사이에"}, "오너 편집")
            return {"results": [{"id": "P1", "verdict": "B 남김", "reason": "x"}]}, {"cost": 0}
        with mock.patch.object(review, "run_extract", during):
            st = review.judge_dups(self.con, self.c, [])
        self.assertEqual((st["바뀐 행 건너뜀"], local.get(self.con, "DEC-1")["status"]), (1, "유효"))
        self.assertEqual(review.judge_dups(self.con, self.c, [], limit=0)["want"], 0)


# ---------- 소급 미확정 제외가 검토·주입·recall 에서 불완전 ----------

class TRow3Retro(Base):
    def setUp(self):
        super().setUp()
        meta_set(self.con, "since", "2026-10-01T00:00:00Z")

    def test_find_missed_retro_row_excluded_from_injection_and_recall(self):
        """재현: find_missed 로 만든 소급 미확정 → 제외 집합 빈 값 → 관련 결정 주입에 등장, recall 본 결과에 섞임."""
        add_msg(self.con, "old", "user", "배포 스크립트는 항상 블루그린으로 돌리자", "2026-09-01T01:00:00Z")
        item = [{"msg": "o1", "missed": True, "kind": "결정", "title": "배포 스크립트 블루그린", "content": "배포 스크립트는 블루그린",
                 "quote": "배포 스크립트는 항상 블루그린으로 돌리자"}]
        with mock.patch.object(review, "run_extract", lambda *a, **k: ({"results": item}, {"cost": 0})):
            review.find_missed(self.con, self.c, [])
        did = self.con.execute("SELECT page_id FROM records").fetchone()[0]
        self.assertIn(did, usage.retro_unconfirmed_ids(self.con))
        self.assertEqual([h for h in hooks.relevant(self.con, self.c, "배포 스크립트 블루그린") if h[0] == did], [])
        local.update(self.con, did, {"축": "ACME"}, "축")
        out = []
        with mock.patch("builtins.print", lambda *x, **k: out.append(" ".join(map(str, x)))):
            m.cmd_recall(argparse.Namespace(axis="ACME", words=["배포", "스크립트"], note=False, kind=None, all=False, limit=20,
                                            closed=False), self.c)
        txt = "\n".join(out)
        main, _, aux = txt.partition("## 보조")
        self.assertNotIn(did, main)
        self.assertIn(did, aux)

    def test_judge_pending_skips_retro_rows(self):
        """재현: 자동 검토 조건(미확정·확인 필요·주간 검토)에 걸리는 소급 미확정이 judge_pending 대상에 든다."""
        add_msg(self.con, "m0", "user", "옛 결정", "2026-09-01T01:00:00Z")
        mkdec(self.con, "DEC-5", {"제목": "소급 미확정", "상태": "미확정", "축": "ACME", "검토": "확인 필요", "검토 담당": "주간 검토",
                                  "기록 키": "K5"})
        self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,session_id,ts,status,created_at) VALUES('K5','결정','m0','S1','2026-09-01T01:00:00Z','행됨','t')")
        mkdec(self.con, "DEC-6", {"제목": "소급 놓친 행", "상태": "미확정", "축": "ACME", "검토": "확인 필요", "검토 담당": "주간 검토",
                                  "소급": "예", "근거": "메시지 m0"})
        with mock.patch.object(review, "run_extract", side_effect=AssertionError("소급 미확정은 자동 검토에 안 넣는다")):
            st = review.judge_pending(self.con, self.c, [])
        self.assertEqual(st["want"], 0)


# ---------- 재시도 소진 앞 구간이 뒤 구간을 조용히 무기한 보류 ----------

class TRow4Blocked(Base):
    def setUp(self):
        super().setUp()
        meta_set(self.con, "since", "2026-10-01T00:00:00Z")
        for sid, st, att in ((10, "실패", 5), (20, "대기", 0)):
            self.con.execute("INSERT INTO segments(id,file,session_id,units,context,status,attempts,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                             (sid, "/x/S.jsonl", "S", json.dumps([{"uuid": "u%d" % sid, "role": "user", "ts": "2026-10-12T05:00:00Z",
                                                                   "start": 0, "end": 1}]), "[]", st, att, "x", "x"))
        self.calls = []

    def fake(self, con, c, seg, mode=None):
        self.calls.append(seg["id"])
        return 0, {"cost": 0, "calls": 1}

    def run_worker(self):
        with mock.patch.object(extract, "extract_segment", self.fake), mock.patch.object(usage, "gate", return_value=(True, "ok")):
            return worker.run(self.c, no_sync=True, send=False)

    def test_exhausted_front_blocks_with_warning_and_restart(self):
        """재현: 앞 구간 실패·attempts=5, 뒤 구간 대기 → 실행 후보는 뒤 구간뿐이나 매번 조용히 순서 보류."""
        r = self.run_worker()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.con.execute("SELECT status FROM segments WHERE id=10").fetchone()[0], "차단")
        self.assertIn("S", r["blocked"])
        self.assertIn("뒤 구간 1", r["blocked"])
        alive(self.con)
        txt = "\n".join(status.summary_lines(self.con, self.c))
        self.assertIn("재시도 소진 차단 1구간", txt)
        self.assertIn("unblock 10", txt)
        out = []
        with mock.patch("builtins.print", lambda *x, **k: out.append(" ".join(map(str, x)))):
            self.assertEqual(m.cmd_unblock(argparse.Namespace(ids="10", reason="원인 고침: 스키마"), self.c), 0)
        self.assertEqual(tuple(self.con.execute("SELECT status, attempts FROM segments WHERE id=10").fetchone()), ("대기", 0))
        self.run_worker()
        self.assertEqual(self.calls, [10, 20])  # 재시작 뒤 앞 구간부터 순서대로

    def test_failure_reaching_max_attempts_becomes_blocked(self):
        self.con.execute("UPDATE segments SET status='대기', attempts=4 WHERE id=10")

        def boom(con, c, seg, mode=None):
            con.execute("UPDATE segments SET attempts=attempts+1 WHERE id=?", (seg["id"],))
            raise ClaudeError("스키마", "파싱 실패")
        with mock.patch.object(extract, "extract_segment", boom), mock.patch.object(usage, "gate", return_value=(True, "ok")):
            r = worker.run(self.c, no_sync=True, send=False)
        self.assertEqual(self.con.execute("SELECT status FROM segments WHERE id=10").fetchone()[0], "차단")
        self.assertIn("blocked", r)


# ---------- 설정 변경은 공통 유효 판정을 우회 ----------

class TRow5ConfigChange(Base):
    def setUp(self):
        super().setUp()
        d = self.c["config_git"]["dir"]
        os.makedirs(d)
        with open(os.path.join(d, "settings.json"), "w") as f:
            f.write("{}")
        cfggit.init_repo(d, self.c["config_git"]["author"])
        with open(os.path.join(d, "settings.json"), "w") as f:
            f.write('{"hooks":{"x":1}}')
        self.r = cfggit.run(self.con, self.c, send.allow_ids(self.con, self.c))
        self.did = self.con.execute("SELECT page_id FROM records").fetchone()[0]

    def test_config_change_is_unconfirmed_event_not_injected(self):
        """재현: 오너 근거·결정자 없이 곧바로 '전역·유효' 행, make_valid 안 거침."""
        r = local.get(self.con, self.did)
        self.assertEqual((r["status"], r["kind"]), ("미확정", "설정 변경"))
        self.assertNotIn(self.did, hooks.start_context(self.con, self.c))
        self.assertEqual([h for h in hooks.relevant(self.con, self.c, "설정 변경 settings.json") if h[0] == self.did], [])
        out = []
        with mock.patch("builtins.print", lambda *x, **k: out.append(" ".join(map(str, x)))):
            m.cmd_recall(argparse.Namespace(axis="전역", words=["설정", "settings.json"], note=False, kind=None, all=True, limit=20,
                                            closed=False), self.c)
        self.assertNotIn(self.did, "\n".join(out))

    def test_policy_only_through_make_valid(self):
        res = rows.make_valid(self.con, self.c, self.did, "", "허브", "허브 판단: 훅 설정을 방침으로")
        self.assertTrue(res["ok"], res)
        r = local.get(self.con, self.did)
        self.assertEqual((r["status"], json.loads(r["props"])["결정자"]), ("유효", ["허브"]))


# ---------- 검증한 오너 메시지 UUID 를 make_valid 에 넘기지 않음 ----------

class TRow6VerifiedUuid(Base):
    def test_window_owner_approval_goes_to_make_valid(self):
        """재현: 원래 후보는 허브 제안, 다음 오너 메시지는 '해' → 창 대조 성공 → make_valid 는 허브 UUID 를 검사해 거부."""
        add_msg(self.con, "a0", "assistant", "앞으로 커밋은 한 줄로만 쓸까요?", "2026-10-12T00:59:00Z")
        add_msg(self.con, "m1", "user", "해", "2026-10-12T01:00:00Z")
        mkdec(self.con, "DEC-5", {"제목": "커밋 한 줄", "상태": "미확정", "축": "전역", "검토": "확인 필요", "검토 담당": "주간 검토",
                                  "검토 사유": "원문 대조 필요", "기록 키": "K5"})
        self.con.execute("INSERT INTO candidates(req_key,kind,src_uuid,session_id,status,created_at) VALUES('K5','결정','a0','S1','행됨','t')")
        fake = lambda p, s, mo, t, **k: ({"results": [{"id": "DEC-5", "verdict": "유효", "quote": "해", "reason": "제안에 승인"}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake):
            st = review.judge_pending(self.con, self.c, [])
        self.assertEqual(st["유효"], 1, st)
        p = props(self.con, "DEC-5")
        self.assertEqual(local.get(self.con, "DEC-5")["status"], "유효")
        self.assertIn("m1", p["확정 인용"])


# ---------- 놓친 결정 찾기 — 결과 누락 메시지도 완료 처리, 1,500자 자름 ----------

class TRow7MissedComplete(Base):
    def test_missing_result_keeps_cursor(self):
        """재현: 메시지 두 개에 응답은 o1 만 → fail=0, 커서는 o2 까지 전진, 남은 건수 0."""
        add_msg(self.con, "u1", "user", "첫 메시지 내용", "2026-10-12T01:00:00Z")
        add_msg(self.con, "u2", "user", "둘째 메시지 내용", "2026-10-12T02:00:00Z")
        fake = lambda *a, **k: ({"results": [{"msg": "o1", "missed": False}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake):
            st = review.find_missed(self.con, self.c, [])
        self.assertEqual(meta_get(self.con, review.MISSED_CURSOR), "2026-10-12T01:00:00Z")
        self.assertEqual(st["backlog_after"], 1)
        self.assertEqual(st["응답 누락"], 1)

    def test_long_message_reviewed_in_pieces(self):
        """재현: 1,500자 넘는 오너 메시지는 뒷부분이 모델에 안 보였다 — 조각으로 나눠 모두 본다."""
        body = "잡담 " * 900 + "그리고 앞으로 배포 전에는 반드시 스테이징 확인을 하자"
        add_msg(self.con, "u1", "user", body, "2026-10-12T01:00:00Z")
        seen = []

        def fake(prompt, *a, **k):
            seen.append(prompt)
            res = []
            for i in range(1, 20):
                tag = "[o%d " % i
                if tag not in prompt:
                    break
                seg = prompt.split(tag, 1)[1].split("\n[o", 1)[0]
                if "스테이징 확인" in seg:
                    res.append({"msg": "o%d" % i, "missed": True, "kind": "결정", "title": "배포 전 스테이징 확인",
                                "content": "배포 전 스테이징", "quote": "앞으로 배포 전에는 반드시 스테이징 확인을 하자"})
                else:
                    res.append({"msg": "o%d" % i, "missed": False})
            return {"results": res}, {"cost": 0}
        with mock.patch.object(review, "run_extract", fake):
            st = review.find_missed(self.con, self.c, [])
        self.assertEqual(st["missed"], 1)
        self.assertIn("조각", "".join(seen))
        self.assertEqual(st["backlog_after"], 0)

    def test_piece_position_kept_when_partial(self):
        body = "가나다라 " * 1000  # 5,000자 → 조각 여럿
        add_msg(self.con, "u1", "user", body, "2026-10-12T01:00:00Z")
        fake = lambda *a, **k: ({"results": [{"msg": "o1", "missed": False}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake):
            review.find_missed(self.con, self.c, [])
        self.assertIsNone(meta_get(self.con, review.MISSED_CURSOR))  # 메시지를 다 못 봤으니 커서는 그대로
        pos = json.loads(meta_get(self.con, review.MISSED_PIECE))
        self.assertEqual((pos["uuid"], pos["next"]), ("u1", 1))  # 다음은 조각 2(0부터 1)
        prompts = []

        def rest(prompt, *a, **k):
            prompts.append(prompt)
            n = sum(1 for i in range(1, 20) if "[o%d " % i in prompt)
            return {"results": [{"msg": "o%d" % i, "missed": False} for i in range(1, n + 1)]}, {"cost": 0}
        with mock.patch.object(review, "run_extract", rest):
            review.find_missed(self.con, self.c, [])
        self.assertNotIn("조각 1/", prompts[0])
        self.assertEqual(meta_get(self.con, review.MISSED_CURSOR), "2026-10-12T01:00:00Z")
        self.assertIsNone(meta_get(self.con, review.MISSED_PIECE))


# ---------- 반려한 지식이 기본 검색·주입에 남음 ----------

class TRow8Rejected(Base):
    def test_rejected_note_is_closed(self):
        """재현: judge_notes 반려 → 행 상태는 계속 초안, is_active=True."""
        pid, _ = local.create(self.con, "knowledge", {"제목": "레디스 캐시 무효화 순서", "종류": "TIL", "검증": "초안", "근거": "시험",
                                                       "내용": "레디스 캐시 무효화는 쓰기 뒤"}, "", display_id="KNW-1")
        fake = lambda *a, **k: ({"results": [{"id": pid, "verdict": "반려", "reason": "원문에 없음"}]}, {"cost": 0})  # noqa: E731
        with mock.patch.object(review, "run_extract", fake):
            review.judge_notes(self.con, self.c, [])
        r = local.get(self.con, pid)
        self.assertEqual((r["status"], json.loads(r["props"])["검증"]), ("반려", "반려"))
        self.assertFalse(rows.is_active(r))
        self.assertEqual([h for h in hooks.relevant(self.con, self.c, "레디스 캐시 무효화") if h[0] == pid], [])


# ---------- 잔존 일회성·미결 유효 → 정식 경로(demote)로 미확정 ----------

class TRow9Demote(Base):
    IDS = ["DEC-21", "DEC-22", "DEC-23", "DEC-24", "DEC-25", "DEC-26"]

    def test_demote_several_in_one_command(self):
        """재현: 여러 결정이 모두 여전히 유효 — 운영에 쓰는 같은 명령(여러 ID 한 번)으로 미확정."""
        for d in self.IDS:
            mkdec(self.con, d, {"제목": d, "상태": "유효", "축": "testDemo", "결정자": ["오너"]})
        a = argparse.Namespace(id=",".join(self.IDS), reason="그 자리 진행 지시·미결 논의 — 이후 지킬 결정 아님", owner="허브")
        self.assertEqual(quiet(m.cmd_demote, a, self.c), 0)
        self.assertEqual({local.get(self.con, d)["status"] for d in self.IDS}, {"미확정"})
        self.assertEqual({local.get(self.con, d)["review_owner"] for d in self.IDS}, {"허브"})
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM changelog WHERE kind='로컬 행 미확정으로(demote)'").fetchone()[0], 6)

    def test_demote_all_or_nothing(self):
        mkdec(self.con, "DEC-1", {"제목": "a", "상태": "유효", "축": "ACME"})
        mkdec(self.con, "DEC-2", {"제목": "b", "상태": "철회됨", "축": "ACME"})
        a = argparse.Namespace(id="DEC-1,DEC-2", reason="x", owner="허브")
        self.assertEqual(quiet(m.cmd_demote, a, self.c), 1)
        self.assertEqual(local.get(self.con, "DEC-1")["status"], "유효")  # 하나라도 실패하면 아무것도 안 바꾼다


# ---------- 단독 '키:' 할당 ----------

class TRow10Key(unittest.TestCase):
    def test_bare_key_assignment(self):
        """재현: 가짜 값 `키: abcdef1234567890` → 탐지 결과 []."""
        self.assertTrue(check.find_secrets("키: abcdef1234567890"))
        self.assertTrue(check.find_secrets("접속 정보\n키=abcdef1234567890xyz"))
        self.assertTrue(check.find_secrets("- 키 : 'Zx9abcdef1234567'"))
        self.assertEqual(check.find_secrets("기록 키: abcdef1234567890"), [])
        self.assertEqual(check.find_secrets("요청 키: 3f2a9b8c7d6e5f4a3b2c"), [])
        self.assertEqual(check.find_secrets("정렬 키: created_at_desc_order"), [])


class TNoGlobalCfg(Base):
    def test_fix4_paths_do_not_call_global_cfg(self):
        with no_prod_cfg():
            hooks.on_prompt(self.con, self.c, {"prompt": REMINDER, "session_id": "S1", "transcript_path": ""})
            with mock.patch.object(review, "run_extract", lambda *a, **k: ({"results": []}, {"cost": 0})):
                review.judge_dups(self.con, self.c, [])
            alive(self.con)
            status.summary_lines(self.con, self.c)


if __name__ == "__main__":
    unittest.main()
