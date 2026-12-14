"""기록 체계 시험 — 오너 판별·묶기·유효 전이·순서·사용량 기록·발행 내용·시크릿·상태 필터·훅 실패 표식.
임시 DB·임시 로그·임시 표식 파일만 쓴다(운영 DB·운영 usage_log·노션·모델 호출 없음)."""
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
from test_record import Base, fake_extract, line, mkdec, write_tr  # noqa: E402
from brain.record import __main__ as m  # noqa: E402
from brain.record import check, claude, collect, extract, hooks, local, rows, send, usage, worker  # noqa: E402
from brain.record.claude import ClaudeError  # noqa: E402
from brain.record.db import meta_get, meta_set  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def quiet(fn, a, c):
    with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
        return fn(a, c)


def rec_ns(**kw):
    d = dict(kind="결정", title="t", content="c", evidence="세션 S · 메시지 m", quote="", axis="ACME", status=None,
             decider="없음", reason="", scope="", alternatives="", next="", done="", related="", withdraw_reason="", ktype="",
             remaining="", always=False, no_wake=True, session="S", message_uuid=None)
    d.update(kw)
    return argparse.Namespace(**d)


def cand_row(con, key, src, data, ts="2026-10-13T01:00:30Z", kind="결정", speaker="오너", certainty="승인", decider="오너",
             axis="ACME", sid="S", quote="x", a=0, b=1):
    con.execute("""INSERT INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,axis,data,
      paths,session_id,ts,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,'["정산"]',?,?,'대기','x')""",
                (key, kind, quote, src, a, b, speaker, decider, certainty, axis, json.dumps(data, ensure_ascii=False), sid, ts))


def plan(t):
    return rows.plan_rows(t.con, t.c, send.allow_ids(t.con, t.c))


# ---------- 오너 판별 ----------

class TOwnerJudge(Base):
    def test_owner_role_cases(self):
        def u(content, **kw):
            o = {"type": "user", "uuid": "x", "message": {"content": content}}
            o.update(kw)
            return collect.parse_line(o)
        self.assertEqual(u("폴더 이름은 Demotool", origin={"kind": "human"})["role"], "user")
        self.assertEqual(u("[Image #2] 이렇게 보임")["role"], "user")
        self.assertEqual(u('<agent-message from="a1">\n[Subagent hand-back] 보고')["role"], "agent")
        self.assertEqual(u("Another Claude session sent a message: x", origin={"kind": "peer"}, isMeta=True)["role"], "agent")
        self.assertIsNone(u("<task-notification>\n<task-id>1</task-id>"))
        self.assertIsNone(u("[SYSTEM NOTIFICATION] 무엇"))
        self.assertEqual(u("This session is being continued from a previous conversation that ran out", isCompactSummary=True)["role"], "summary")
        self.assertEqual(u("This session is being continued from a previous conversation that ran out")["role"], "summary")
        self.assertEqual(u("<bash-input> ls</bash-input>")["role"], "shell")
        self.assertEqual(u("<bash-stdout>out</bash-stdout>")["role"], "shell")
        self.assertEqual(u("[Request interrupted by user]")["role"], "system")
        self.assertIsNone(u("<command-message>x</command-message>"))
        self.assertEqual(u("이건 이상한 출처", origin={"kind": "weird"})["role"], "system")
        res = {"type": "user", "uuid": "b", "message": {"content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]},
               "toolUseResult": {"stdout": "ok"}}
        self.assertIsNone(collect.parse_line(res))
        ans = {"type": "user", "uuid": "b", "toolUseResult": {"answers": {"q": "가"}},
               "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "answered"}]}}
        self.assertEqual(collect.parse_line(ans)["role"], "user")  # 선택지 답은 오너가 고른 것
        self.assertFalse(collect.is_owner_text('<agent-message from="x">보고'))
        self.assertTrue(collect.is_owner_text("<system-reminder>r</system-reminder>해"))

    def test_hook_does_not_store_subagent_report_as_owner(self):
        hooks.on_prompt(self.con, self.c, {"prompt": "앞으로 PR base 는 dev", "session_id": "S9", "transcript_path": ""})
        hooks.on_prompt(self.con, self.c, {"prompt": '<agent-message from="a8">\n[Subagent hand-back] 결정: PR base 는 main',
                                           "session_id": "S9", "transcript_path": ""})
        hooks.on_prompt(self.con, self.c, {"prompt": "<task-notification>\n<task-id>z</task-id>", "session_id": "S9",
                                           "transcript_path": ""})
        self.assertEqual(json.loads(meta_get(self.con, "prompt:S9"))["text"], "앞으로 PR base 는 dev")
        # 옛 훅이 이미 넣은 서브에이전트 보고는 인용 대조에서 오너 말로 쓰지 않는다
        meta_set(self.con, "prompt:S8", json.dumps({"ts": "2026-10-13T00:00:00Z", "transcript": "",
                                                    "text": '<agent-message from="a">PR base 는 main 으로'}))
        self.assertFalse(rows.verify_owner_quote(self.con, self.c, "PR base 는 main", session="S8")["ok"])

    def test_render_marks_non_owner_rows_context_only(self):
        write_tr(self.tmp, "a.jsonl", [line("h1", "assistant", "할까요?"),
                                       line("b1", "user", "<bash-stdout>결정: 전부 삭제</bash-stdout>"),
                                       line("o1", "user", "해")])
        self.collect_all()
        seg = dict(self.con.execute("SELECT * FROM segments").fetchone())
        body, idmap = extract.render(self.con, seg)
        self.assertIn("셸 입출력", body)
        self.assertTrue(idmap["m2"]["context"])
        it = {"kind": "결정", "msg": "m2", "quote": "결정: 전부 삭제", "speaker": "오너", "decider": "오너", "certainty": "승인",
              "axis": "ACME", "title": "삭제", "content": "삭제", "lasting": True}
        self.c["extract_mode"] = "full"
        with mock.patch.object(extract, "run_extract", fake_extract([it])):
            n, meta = extract.extract_segment(self.con, self.c, seg)
        self.assertEqual((n, meta["context_dropped"]), (0, 1))  # 셸 출력에 귀속된 항목은 버림

    def test_reclassify_messages_and_units(self):
        p = write_tr(self.tmp, "a.jsonl", [line("o1", "user", "폴더 이름은 Demotool", origin={"kind": "human"}),
                                           line("c1", "user", "This session is being continued from a previous conversation",
                                                isCompactSummary=True),
                                           line("s1", "user", "<bash-stdout>x</bash-stdout>")])
        self.collect_all()
        # 옛 분류기로 모인 것처럼 역할을 user 로 되돌려 둔다
        self.con.execute("UPDATE messages SET role='user'")
        seg = self.con.execute("SELECT id, units FROM segments").fetchone()
        units = json.loads(seg["units"])
        for u_ in units:
            u_["role"] = "user"
        self.con.execute("UPDATE segments SET units=? WHERE id=?", (json.dumps(units), seg["id"]))
        out = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))):
            m.cmd_reclassify(argparse.Namespace(apply=False), self.c)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM messages WHERE role='user'").fetchone()[0], 3)  # 미리보기는 안 바꿈
        self.assertIn("오너 아님 2개", "\n".join(out))
        meta_set(self.con, "prompt:S1", json.dumps({"ts": "2026-10-13T00:00:00Z", "transcript": p,
                                                    "text": '<agent-message from="a">[Subagent hand-back] 보고'}))
        with mock.patch("builtins.print"):
            m.cmd_reclassify(argparse.Namespace(apply=True), self.c)
        self.assertEqual(json.loads(meta_get(self.con, "prompt:S1"))["text"], "폴더 이름은 Demotool")  # 실제 마지막 오너 말로
        roles = dict(self.con.execute("SELECT uuid, role FROM messages").fetchall())
        self.assertEqual(roles, {"o1": "user", "c1": "summary", "s1": "shell"})
        units = {u_["uuid"]: u_["role"] for u_ in json.loads(self.con.execute("SELECT units FROM segments").fetchone()[0])}
        self.assertEqual(units, roles)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM changelog WHERE kind='메시지 역할 재분류'").fetchone()[0], 2)
        self.assertTrue(os.path.exists(p))


# ---------- rec 묶기 · 유효 전이 ----------

class RecBase(Base):
    def setUp(self):
        super().setUp()
        write_tr(self.tmp, "S.jsonl", [
            line("o1", "user", "폴더 이름은 Demotool 로 간다. 그리고 PR base 는 dev 로 한다", ts="2026-10-13T01:00:00Z", sid="S"),
            line("h1", "assistant", "네", ts="2026-10-13T01:00:05Z", sid="S"),
            line("o2", "user", "해", ts="2026-10-13T01:01:00Z", sid="S")])
        self.collect_all()

    def rec(self, **kw):
        return quiet(m.cmd_rec, rec_ns(**kw), self.c)

    def row(self, title):
        r = self.con.execute("SELECT * FROM records WHERE title=?", (title,)).fetchone()
        return dict(r, p=json.loads(r["props"])) if r else None


class TRecNear(RecBase):
    def test_rec_does_not_autofill_uuid(self):
        self.rec(title="허브 요약", content="무엇")  # 인용 없음
        cd = dict(self.con.execute("SELECT * FROM candidates WHERE paths LIKE '%rec%'").fetchone())
        self.assertIsNone(cd["src_uuid"])
        self.assertEqual(json.loads(cd["data"])["_near_msg"]["uuid"], "o2")  # 근처 메시지로만 보관

    def test_same_message_two_decisions_two_rows(self):
        """반례: 한 메시지의 서로 다른 결정 2개 — rec 가 그중 하나를 같은 메시지로 넣었어도 다른 결정은 흡수되지 않는다."""
        self.rec(title="폴더 이름 Demotool", content="폴더 이름은 Demotool 로 간다", quote="폴더 이름은 Demotool 로 간다")
        cand_row(self.con, "s1", "o1", {"title": "폴더 이름 Demotool 로", "content": "폴더 이름은 Demotool 로 간다"},
                 quote="폴더 이름은 Demotool 로 간다", a=0, b=17)
        cand_row(self.con, "s2", "o1", {"title": "PR base 는 dev", "content": "작업 PR 의 base 브랜치는 dev"},
                 quote="PR base 는 dev 로 한다", a=23, b=40)
        st = plan(self)
        # 자동 흡수 폐지 — 같은 결정(s1)도 새 행으로 두고 '중복 의심' 표시만, 다른 결정(s2)은 당연히 새 행
        self.assertEqual(st["같은 행 있음"], 0)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records WHERE db='decision'").fetchone()[0], 3)
        self.assertIsNotNone(self.row("PR base 는 dev"))
        self.assertIn("중복 의심", self.row("폴더 이름 Demotool 로")["p"]["검토 사유"])

    def test_rec_row_is_kept_when_owner_approved(self):
        """흡수하지 않는다 — 정산 행이 make_valid 로 유효, rec 행은 미확정 그대로(서로 연결)."""
        self.rec(title="폴더 이름 Demotool", content="폴더 이름은 Demotool 로 간다")  # 허브 rec, 미확정
        self.assertEqual(self.row("폴더 이름 Demotool")["status"], "미확정")
        cand_row(self.con, "s1", "o1", {"title": "폴더 이름 Demotool 로", "content": "폴더 이름은 Demotool 로 간다"},
                 quote="폴더 이름은 Demotool 로 간다", a=0, b=17)
        st = plan(self)
        self.assertIsNone(st.get("rec 유효로"))
        r, new = self.row("폴더 이름 Demotool"), self.row("폴더 이름 Demotool 로")
        self.assertEqual((r["status"], new["status"]), ("미확정", "유효"))
        self.assertIn("Demotool", new["p"]["확정 인용"])
        self.assertEqual(r["p"]["중복 의심 행"], [new["display_id"]])

    def test_absorb_does_not_promote_without_owner_quote(self):
        self.rec(title="폴더 이름 Demotool", content="폴더 이름은 Demotool 로 간다")
        cand_row(self.con, "s1", "h1", {"title": "폴더 이름 Demotool 로", "content": "폴더 이름은 Demotool 로 간다"},
                 quote="네", ts="2026-10-13T01:00:05Z")  # 모델은 오너라 했지만 원문은 허브 말
        plan(self)
        self.assertEqual(self.row("폴더 이름 Demotool")["status"], "미확정")


class TMakeValid(RecBase):
    def test_extraction_quote_mismatch_stays_unconfirmed(self):
        cand_row(self.con, "s1", "o2", {"title": "x 결정", "content": "x", "_quote_mismatch": True}, quote="지어낸 말")
        plan(self)
        r = self.row("x 결정")
        self.assertEqual(r["status"], "미확정")
        self.assertIn("유효 금지", r["p"]["검토 사유"])

    def test_extraction_speaker_checked_against_source_role(self):
        cand_row(self.con, "s1", "h1", {"title": "허브가 한 말", "content": "네"}, quote="네", ts="2026-10-13T01:00:05Z")
        plan(self)
        r = self.row("허브가 한 말")
        self.assertEqual(r["status"], "미확정")
        self.assertIn("오너 원문 대조 실패", r["p"]["검토 사유"])

    def test_extraction_valid_goes_through_make_valid(self):
        cand_row(self.con, "s1", "o2", {"title": "승인", "content": "그대로"}, quote="해", ts="2026-10-13T01:01:00Z")
        st = plan(self)
        r = self.row("승인")
        self.assertEqual((r["status"], st.get("유효")), ("유효", 1))
        self.assertIn("확정 근거", r["p"])
        kinds = [x[0] for x in self.con.execute("SELECT kind FROM changelog WHERE page_id=? ORDER BY id", (r["page_id"],))]
        self.assertIn("로컬 행 유효(결정자 오너)", kinds)

    def test_lasting_false_and_retro_global(self):
        cand_row(self.con, "s1", "o2", {"title": "그 자리 진행", "content": "PR #4 에 추가", "lasting": False}, quote="해",
                 ts="2026-10-13T01:01:00Z")
        meta_set(self.con, "since", "2026-10-14T00:00:00Z")  # 이 후보들은 소급
        cand_row(self.con, "s2", "o1", {"title": "소급 전역", "content": "커밋은 보여주고"}, quote="폴더 이름은 Demotool 로 간다",
                 axis="전역", ts="2026-10-13T01:00:00Z")
        cand_row(self.con, "s3", "o1", {"title": "소급 축 결정", "content": "폴더"}, quote="폴더 이름은 Demotool 로 간다",
                 ts="2026-10-13T01:00:00Z")
        plan(self)
        self.assertEqual(self.row("그 자리 진행")["status"], "미확정")
        g = self.row("소급 전역")
        self.assertEqual((g["status"], g["review_owner"]), ("미확정", "허브"))
        self.assertEqual(self.row("소급 축 결정")["status"], "유효")  # 전역이 아니면 소급도 유효 가능

    def confirm(self, **kw):
        d = dict(id="", quote="", decider="오너", evidence="", session="", message_uuid="")
        d.update(kw)
        return quiet(m.cmd_confirm, argparse.Namespace(**d), self.c)

    def test_confirm_needs_quote_or_hub(self):
        self.rec(title="허브 rec", content="무엇")
        did = self.row("허브 rec")["display_id"]
        self.assertEqual(self.confirm(id=did), 1)  # 인용 없음 → 거부
        self.assertEqual(self.confirm(id=did, quote="지어낸 말"), 1)
        self.assertEqual(self.row("허브 rec")["status"], "미확정")
        self.assertEqual(self.confirm(id=did, decider="허브"), 1)  # 허브는 근거 필수
        self.assertEqual(self.confirm(id=did, decider="허브", evidence="허브 판단: 문서 기준"), 0)
        r = self.row("허브 rec")
        self.assertEqual((r["status"], r["p"]["결정자"]), ("유효", ["허브"]))

    def test_confirm_with_owner_quote_and_reversal_transition(self):
        mkdec(self.con, "DEC-7", {"제목": "옛 폴더 이름", "상태": "유효", "축": "ACME", "date:날짜:start": "2026-10-01"})  # 원문 선후
        self.rec(kind="번복", title="새 폴더 이름", related="DEC-7")  # 미확정 번복 — 옛 행 그대로
        self.assertEqual(local.get(self.con, "DEC-7")["status"], "유효")
        did = self.row("새 폴더 이름")["display_id"]
        self.assertEqual(self.confirm(id=did, quote="폴더 이름은 Demotool 로 간다", session="S"), 0)
        self.assertEqual((self.row("새 폴더 이름")["status"], local.get(self.con, "DEC-7")["status"]), ("유효", "대체됨"))

    def test_make_valid_interface_for_review(self):
        mkdec(self.con, "DEC-30", {"제목": "검토 대상", "상태": "미확정", "축": "ACME"})
        r = local.get(self.con, "DEC-30")
        res = rows.make_valid(self.con, self.c, r, "지어낸", "오너", "주간 검토")
        self.assertFalse(res["ok"])
        res = rows.make_valid(self.con, self.c, r, "해", "오너", "주간 검토", uuid="o2")
        self.assertTrue(res["ok"], res)
        self.assertFalse(rows.make_valid(self.con, self.c, r, "해", "오너", "x", uuid="o2")["ok"])  # 이미 유효

    def test_rec_owner_valid_still_works(self):
        self.rec(title="오너 rec", quote="PR base 는 dev 로 한다", decider="오너")
        r = self.row("오너 rec")
        self.assertEqual(r["status"], "유효")
        cd = dict(self.con.execute("SELECT * FROM candidates WHERE req_key=?", (r["record_key"],)).fetchone())
        self.assertEqual(cd["src_uuid"], "o1")

    def test_demote(self):
        mkdec(self.con, "DEC-40", {"제목": "소급 전역 유효", "상태": "유효", "축": "전역"})
        a = argparse.Namespace(id="DEC-40", reason="소급 전역 결정 — 허브 확인", owner="허브")
        self.assertEqual(quiet(m.cmd_demote, a, self.c), 0)
        r = local.get(self.con, "DEC-40")
        self.assertEqual((r["status"], r["review_owner"]), ("미확정", "허브"))
        self.assertEqual(quiet(m.cmd_demote, a, self.c), 1)  # 이미 미확정


# ---------- 순서 · 사용량 기록 ----------

class TOrderHold(Base):
    def setUp(self):
        super().setUp()
        self.c["since"] = None
        meta_set(self.con, "since", "2026-10-12T00:00:00Z")
        for i, ts in enumerate(["2026-10-11T01:00:00Z", "2026-10-12T05:00:00Z"]):
            self.con.execute("INSERT INTO segments(id,file,session_id,units,context,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                             (10 + i * 10, "/x/S.jsonl", "S", json.dumps([{"uuid": "u%d" % i, "role": "user", "ts": ts, "start": 0, "end": 1}]),
                              "[]", "대기", "x", "x"))

    def test_live_segment_held_behind_earlier_retro(self):
        calls = []

        def fake(con, c, seg, mode=None):
            calls.append(seg["id"])
            return 0, {"cost": 0, "calls": 1}
        self.c["retro_run"] = {"hours": [0, 0]}  # 소급 정지
        with mock.patch.object(extract, "extract_segment", fake), mock.patch.object(usage, "gate", return_value=(True, "ok")):
            r = worker.run(self.c, no_sync=True, send=False)
        self.assertEqual(calls, [])
        self.assertEqual(r.get("held_order"), 1)
        self.c["retro_run"] = {"hours": [0, 24], "weekly_cap_pct": 100}
        with mock.patch.object(extract, "extract_segment", fake), mock.patch.object(usage, "gate", return_value=(True, "ok")):
            with mock.patch("brain.record.usage.retro_gate", return_value=(True, "ok")):
                worker.run(self.c, no_sync=True, send=False)
        self.assertEqual(calls, [10, 20])  # 앞 구간(소급) 먼저, 같은 회차에 뒤 구간

    def test_mark_and_release_reordered(self):
        self.con.execute("UPDATE segments SET status='성공' WHERE id=20")
        self.con.execute("""INSERT INTO candidates(seg_id,req_key,kind,quote,src_uuid,session_id,ts,status,created_at,data,paths)
          VALUES(20,'k20','결정','q','u1','S','2026-10-12T05:00:00Z','행됨','x','{}','["정산"]')""")
        mkdec(self.con, "DEC-90", {"제목": "뒤 구간 산출", "상태": "유효", "축": "ACME", "기록 키": "k20"})
        out = worker.mark_reordered(self.con, apply=True)
        self.assertEqual([(s, i) for s, i, _ in out], [("S", 20)])
        self.assertIsNotNone(meta_get(self.con, "reextract_after:20"))
        self.assertEqual(worker.release_reordered(self.con), 0)  # 앞 구간 10 이 아직 대기
        self.con.execute("UPDATE segments SET status='성공' WHERE id=10")
        self.assertEqual(worker.release_reordered(self.con), 1)
        self.assertEqual(self.con.execute("SELECT status FROM segments WHERE id=20").fetchone()[0], "대기")
        self.assertEqual(local.get(self.con, "DEC-90")["status"], "철회됨")  # 옛 산출은 거두고(지우지 않음) 다시 뽑는다
        self.assertIsNone(meta_get(self.con, "reextract_after:20"))


class TUsageLog(Base):
    def test_worker_extract_failure_is_logged(self):
        write_tr(self.tmp, "a.jsonl", [line("u1", "user", "결정 " * 300, ts="2026-10-12T01:00:00Z")])
        os.utime(os.path.join(self.tmp, "projects", "-Users-x-proj", "a.jsonl"), (time.time() - 3600,) * 2)
        meta_set(self.con, "since", "2026-10-01T00:00:00Z")

        def boom(*a, **k):
            e = ClaudeError("모델 실패", "x")
            e.rate = {"unifiedWindows": {"seven_day": {"utilization": 0.3, "resetsAt": int(time.time()) + 9999}}}
            raise e
        with mock.patch.object(usage, "gate", return_value=(True, "ok")), mock.patch("brain.record.extract.run_extract", boom):
            worker.run(dict(self.c, since=None), no_sync=True, send=False)
        rows_ = self.con.execute("SELECT kind, w_util FROM usage_log").fetchall()
        self.assertEqual([tuple(r) for r in rows_], [("live-실패", 0.3)])

    def test_probe_is_logged(self):
        with mock.patch.object(usage, "probe", return_value={"f_pct": 5, "w_pct": 30, "f_util": 0.05, "w_util": 0.3}):
            claude.logged_probe(self.c)()
        with mock.patch.object(usage, "probe", return_value=None):
            claude.logged_probe(self.c)()
        self.assertEqual([r[0] for r in self.con.execute("SELECT kind FROM usage_log ORDER BY id")], ["probe", "probe-실패"])

    def test_reextract_uses_retro_gate_for_retro_segments(self):
        meta_set(self.con, "since", "2026-10-12T00:00:00Z")
        self.con.execute("INSERT INTO segments(id,file,session_id,units,context,status,created_at,updated_at) VALUES(5,'/x','S',?,'[]','성공','x','x')",
                         (json.dumps([{"uuid": "u", "role": "user", "ts": "2026-10-01T00:00:00Z", "start": 0, "end": 1}]),))
        a = argparse.Namespace(segments="5", reason="시험", keep_old=False, five_hour_stop=50)
        with mock.patch("brain.record.usage.retro_gate", return_value=(False, "소급은 밤(00~00시)에만")) as rg, \
                mock.patch.object(usage, "gate", return_value=(True, "ok")) as g, mock.patch.object(extract, "extract_segment") as ex:
            self.assertEqual(quiet(m.cmd_reextract, a, self.c), 1)
        rg.assert_called_once()
        g.assert_not_called()
        ex.assert_not_called()
        self.assertEqual(self.con.execute("SELECT status FROM segments WHERE id=5").fetchone()[0], "성공")  # 거두지도 않음


# ---------- 시크릿 · 발행 본문 ----------

class TSecrets(unittest.TestCase):
    def test_pem_block_fully_removed(self):
        pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAE\nAAAAMwAAAAtzc2gtZWQy==\n-----END OPENSSH PRIVATE KEY-----"
        ok, p, c, f, miss = check.check_payload("decision", {"제목": "키 붙여넣음", "근거": "x", "내용": "이 키 써 " + pem},
                                                "본문 " + pem, "loc#1")
        self.assertTrue(ok, miss)
        self.assertNotIn("b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAE", json.dumps(p, ensure_ascii=False) + c)
        self.assertIn("원문 생략", p["내용"])
        self.assertEqual(f["secret"], ["private-key"])
        self.assertTrue(check.find_secrets("-----BEGIN PRIVATE KEY-----\nMIIEvQ"))  # END 없이 잘린 블록도
        lines = pem.split("\n")  # 가림은 열쇠 본문까지 덮고, 뒤에 오는 보통 문장은 남긴다
        wraps = {"그대로": "%s", "이어 붙인 문자열": '  "%s\\n" +', "배열": "  '%s',", "주석": "# %s", "diff": "-%s", "줄 번호": "  12\t%s"}
        for name, wrap in wraps.items():
            for part in (lines, lines[:2], [lines[0], lines[1][:12]]):  # 끝줄이 있는 것, 잘린 것, 첫 줄부터 짧게 잘린 것
                with self.subTest(name, part=len("".join(part))):
                    masked = check.mask_secrets("\n".join(wrap % x for x in part) + "\n다음 결정은 유지한다")
                    self.assertNotIn(lines[1][:12], masked)
                    self.assertIn("다음 결정은 유지한다", masked)
        key = [lines[0]] + ["%02d" % n + "Qx7" * 20 + "+/" for n in range(8)] + ["Zz9" * 9 + "="]  # 실제처럼 한 줄 64자, 마지막 줄은 짧다
        wraps = {"파일명": "key.pem:12:%s", "로그": "2026-10-12 01:00:00 INFO %s", "명령": "echo '%s' >> k.pem", "한글 주석": "%s  # 열쇠 본문"}
        for name, wrap in wraps.items():
            for part in (key + [lines[-1]], key, key[:4] + ["... (중략) ..."] + key[4:]):
                with self.subTest(name, part=len(part)):
                    masked = check.mask_secrets("\n".join(wrap % x for x in part) + "\n다음 결정은 유지한다")
                    self.assertNotIn("Qx7Qx7", masked)
                    self.assertNotIn("Zz9Zz9", masked)
                    self.assertIn("다음 결정은 유지한다", masked)
        masked = check.mask_secrets("Detect %s headers. Decision: use dev. Also %s footers" % (lines[0], lines[-1]))
        self.assertIn("Decision: use dev", masked)
        masked = check.mask_secrets("%s 줄이 있으면 막는다. %s 줄도 같다" % (lines[0], lines[-1]))
        self.assertNotIn(lines[0], masked)
        self.assertIn("줄이 있으면 막는다", masked)

    def test_korean_keywords(self):
        for t in ("비번: hunter2abc", "비밀번호는 abc12345", "토큰 = abcdef1234567890", "API 키: AKz8x9y0zzzzzz"):
            self.assertTrue(check.find_secrets(t), t)
        for t in ("비밀번호는 바꿨다", "요청 키 = sha1(종류·제목·내용)", "기록 키: 3f2a", "암호화 키를 쓴다"):
            self.assertEqual(check.find_secrets(t), [], t)


class TPublishBody(Base):
    def test_payload_has_content_sections(self):
        self.con.execute("INSERT INTO messages(uuid,session_id,role,text) VALUES('m1','S','user','시각이 이상해. 확인해 줘')")
        props = {"제목": "UTC 버그", "종류": "트러블슈팅", "검증": "검증됨", "근거": "세션 S · 메시지 m1", "축": "ACME",
                 "내용": "로그 시각이 9시간 밀림", "증상": "알림이 새벽에 옴", "원인": "서버 TZ 가 UTC", "해결법": "ZoneId 명시", "결과": "정상"}
        did, _ = local.create(self.con, "note", props, "## 인용\n> 시각이 이상해")
        send.publish_verified(self.con, self.c)
        pl = json.loads(self.con.execute("SELECT payload FROM queue WHERE req_key=?", ("pub:" + did,)).fetchone()[0])
        for k in ("내용", "증상", "원인", "해결법", "결과"):
            self.assertIn("## " + k, pl["content"])
            self.assertIn(props[k], pl["content"])  # 로컬 내용 = 페이로드
        self.assertIn("시각이 이상해", pl["content"])


# ---------- 상태 필터 ----------

class TStatusFilter(Base):
    def setUp(self):
        super().setUp()
        local.create(self.con, "note", {"제목": "배포 캐시 반려", "검증": "반려", "근거": "x", "축": "ACME", "내용": "배포 캐시 비우기"})
        local.create(self.con, "note", {"제목": "배포 캐시 초안", "검증": "초안", "근거": "x", "축": "ACME", "내용": "배포 캐시 비우기"})
        mkdec(self.con, "DEC-61", {"제목": "야간 작업 규칙 배포 캐시", "상태": "일부 대체", "축": "ACME", "남은 범위": "주말 점검분만",
                                    "내용": "평일 창 무제한 배포 캐시"})
        mkdec(self.con, "DEC-62", {"제목": "철회된 배포 캐시 규칙", "상태": "철회됨", "축": "ACME", "내용": "배포 캐시"})

    def test_inject_excludes_rejected_and_shows_remaining_scope(self):
        self.c["inject_min_score"] = 0.0
        hits = hooks.relevant(self.con, self.c, "배포 캐시 비우기")
        titles = [h[3] for h in hits]
        self.assertIn("배포 캐시 초안", titles)
        self.assertNotIn("배포 캐시 반려", titles)
        self.assertNotIn("철회된 배포 캐시 규칙", titles)
        body = [h[4] for h in hits if h[0] == "DEC-61"][0]
        self.assertTrue(body.startswith("남은 범위: 주말 점검분만"), body)

    def test_recall_default_and_closed(self):
        def out(**kw):
            a = argparse.Namespace(axis="ACME", words=["배포", "캐시"], limit=40, note=True, kind="", all=False, closed=False)
            for k, v in kw.items():
                setattr(a, k, v)
            with mock.patch("builtins.print") as p:
                m.cmd_recall(a, self.c)
            return "\n".join(" ".join(str(x) for x in call.args) for call in p.call_args_list)
        o = out()
        self.assertNotIn("배포 캐시 반려", o)
        self.assertNotIn("철회된 배포 캐시 규칙", o)
        self.assertIn("남은 범위: 주말 점검분만", o)
        o = out(closed=True)
        self.assertIn("배포 캐시 반려", o)
        self.assertIn("철회된 배포 캐시 규칙", o)


class TRetroUnconfirmedInject(Base):
    """소급에서 나온 미확정은 시작·프롬프트 주입에서 뺀다(usage.retro_unconfirmed_ids)."""

    def test_excluded_from_injection(self):
        meta_set(self.con, "since", "2026-10-12T00:00:00Z")
        for key, ts, title in (("kr", "2026-10-01T00:00:00Z", "소급 미확정 배포 규칙"), ("kl", "2026-10-13T00:00:00Z", "라이브 미확정 배포 규칙")):
            self.con.execute("INSERT INTO candidates(req_key,kind,ts,status,created_at) VALUES(?,'결정',?,'행됨','x')", (key, ts))
            local.create(self.con, "decision", {"제목": title, "상태": "미확정", "축": "전역", "근거": "x", "내용": "배포 규칙",
                                                "기록 키": key})
        mkdec(self.con, "DEC-500", {"제목": "유효 전역 배포 규칙", "상태": "유효", "축": "전역", "내용": "배포 규칙"})
        titles = [h[3] for h in hooks.relevant(self.con, dict(self.c, inject_min_score=0.0), "배포 규칙")]
        self.assertIn("라이브 미확정 배포 규칙", titles)
        self.assertNotIn("소급 미확정 배포 규칙", titles)
        s = hooks.start_context(self.con, self.c)
        self.assertIn("유효 전역 배포 규칙", s)
        self.assertNotIn("소급 미확정", s)

    def test_fail_file_defaults_next_to_log(self):
        c = dict(self.c)
        c.pop("hook_fail_file")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BRAIN_HOOK_FAIL_FILE", None)
            self.assertEqual(hooks.fail_file(c), os.path.join(os.path.dirname(c["log"]), "hook-fail.txt"))


# ---------- 훅 실패 표식 ----------

class THookFail(Base):
    def test_unreachable_db_writes_marker_file(self):
        c = dict(self.c, db="/nonexistent-dir/x/y.db")
        hooks.record_failure("session-start", RuntimeError("x"), c)
        with open(self.c["hook_fail_file"], encoding="utf-8") as f:
            ln = f.read().strip()
        self.assertRegex(ln, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ session-start ")

    def test_shell_wrapper_marks_module_load_failure(self):
        mark = os.path.join(self.tmp, "hf.txt")
        env = dict(os.environ, BRAIN_HOOK_FAIL_FILE=mark, BRAIN_ROOT="/nonexistent-brain-root")
        p = subprocess.run([os.path.join(ROOT, "ops", "hooks", "rec-hook.sh"), "prompt"], input="{}", text=True,
                           capture_output=True, env=env, timeout=30, cwd=self.tmp)
        self.assertEqual(p.returncode, 0)  # 세션을 막지 않는다
        with open(mark, encoding="utf-8") as f:
            ln = f.read()
        self.assertRegex(ln, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ prompt rc=1 .*ModuleNotFoundError")


if __name__ == "__main__":
    unittest.main()
