"""기록 체계(brain.record) 단위 시험. 모델·노션·gh 호출은 가짜로 바꾼다."""
import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.record import DEFAULTS  # noqa: E402
from brain.record import check, collect, extract, github, hooks, rows, send, worker  # noqa: E402
from brain.record.claude import ClaudeError, extract_cmd, notion_cmd  # noqa: E402
from brain.record.db import connect  # noqa: E402

SINCE = "2026-10-01T00:00:00Z"


def mk_cfg(tmp):
    c = json.loads(json.dumps(DEFAULTS))
    c["llm_extract"] = True  # 기존 full + sonnet 계약 시험은 명시적으로 켠 설정
    c["require_subscription"] = False
    c.update({"db": os.path.join(tmp, "rec.db"), "lock": os.path.join(tmp, "rec.lock"), "log": os.path.join(tmp, "rec.log"),
              "projects_glob": os.path.join(tmp, "projects", "*", "*.jsonl"),
              "allowlist": os.path.join(tmp, "allow.txt"), "allowlist_append": True,
              "approval_signals": os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ops", "approval-signals.txt"),
              "segment_chars": 400, "overlap_chars": 50, "uncertain_wait_sec": 0,
              "hook_fail_file": os.path.join(tmp, "hook-fail.txt")})  # 운영 표식 파일에 시험 실패를 쓰지 않게
    c["config_git"] = dict(c["config_git"], dir=os.path.join(tmp, "dotclaude"))
    c["policy"] = {"enabled": False, "path": os.path.join(tmp, "POLICY.md")}  # 실제 POLICY.md·노션을 건드리지 않게
    c["blog"] = {"enabled": False, "globs": []}
    c["report"] = {"enabled": False, "files": []}
    c["conv_embed"] = False
    c["vectors"] = False  # rec 즉시 벡터 훅도 실제 모델을 호출하지 않게(전용 시험은 별도)
    c["daytime_docs"] = False  # 기본 작업자 시험에서 실제 문서 설정과 임베딩 서버를 사용하지 않게
    c["backup"] = {"dir": os.path.join(tmp, "backup"), "keep": {}}
    c["budget"] = {"enabled": False}  # 실제 사용량 파일에 시험 결과가 흔들리지 않게(예산 시험은 따로)
    with open(c["allowlist"], "w") as f:
        f.write("# test\n%s # 결정\n%s # 할 일\n%s # 지식\n" % (c["notion"]["decision_ds"], c["notion"]["todo_ds"], c["notion"]["knowledge_ds"]))
    return c


def line(uuid, role, text, ts="2026-10-12T01:00:00Z", sid="S1", **kw):
    o = {"type": role, "uuid": uuid, "sessionId": sid, "timestamp": ts, "isSidechain": False,
         "message": {"role": role, "content": text}}
    o.update(kw)
    return json.dumps(o, ensure_ascii=False) + "\n"


def write_tr(tmp, name, lines, proj="-Users-x-proj"):
    d = os.path.join(tmp, "projects", proj)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    with open(p, "a", encoding="utf-8") as f:
        f.write("".join(lines))
    return p


class Base(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        self.tmp = temporary.name
        self.c = mk_cfg(self.tmp)
        self.con = connect(self.c["db"])
        self.addCleanup(self.con.close)

    def enqueue_knowledge(self, did, axis="전역"):
        """검증된 로컬 지식 한 행을 만들어 실제 경로로 발행 대기열에 넣는다. → 대기열 번호."""
        from brain.record import local
        local.create(self.con, "knowledge", {"제목": did, "종류": "TIL", "검증": "검증됨", "근거": "시험", "축": axis}, display_id=did)
        send.publish_verified(self.con, self.c)
        return self.con.execute("SELECT id FROM queue WHERE req_key=?", ("pub:" + did,)).fetchone()["id"]

    def collect_all(self):
        n, e, _ = collect.collect(self.con, self.c, SINCE)
        collect.segment(self.con, self.c, settle_sec=0, min_chars=0)
        return n, e


def rp(con, key):
    """로컬 원본 표에서 기록 키로 props."""
    r = con.execute("SELECT props FROM records WHERE record_key=?", (key,)).fetchone()
    return json.loads(r["props"]) if r else None


def mkdec(con, did, props):
    from brain.record import local
    p = dict(props)
    p.setdefault("근거", "시험")
    return local.create(con, "decision", p, display_id=did)[0]


class TParse(Base):
    def test_parse_kinds(self):
        self.assertEqual(collect.parse_line({"type": "user", "uuid": "u", "message": {"content": "해"}})["text"], "해")
        self.assertIsNone(collect.parse_line({"type": "user", "uuid": "u", "isSidechain": True, "message": {"content": "x"}}))
        self.assertIsNone(collect.parse_line({"type": "system", "uuid": "u"}))
        ask = {"type": "assistant", "uuid": "a", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "AskUserQuestion",
             "input": {"questions": [{"question": "어디로?", "options": [{"label": "가"}, {"label": "나"}]}]}}]}}
        m = collect.parse_line(ask)
        self.assertIn("어디로?", m["text"])
        self.assertEqual(m["extra"]["ask_tool_use_id"], "t1")
        ans = {"type": "user", "uuid": "b", "toolUseResult": {"answers": {"어디로?": "가"}},
               "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "answered"}]}}
        m = collect.parse_line(ans)
        self.assertIn("선택지 답", m["text"])
        with self.assertRaises(collect.ParseError):
            collect.parse_line({"type": "user", "uuid": "u", "message": {"content": 3}})
        peer = {"type": "user", "uuid": "p", "message": {"content": "Another Claude session sent a message\nThe report follows:\n  보고 본문\n</agent-message>"}}
        self.assertEqual(collect.parse_line(peer)["role"], "agent")

    def test_collect_since_offset_partial_and_resume_copy(self):
        p = write_tr(self.tmp, "a.jsonl", [line("u0", "user", "옛날", ts="2026-09-01T00:00:00Z"),
                                           line("u1", "user", "새 결정 하자"), line("a1", "assistant", "네 제안")])
        with open(p, "a") as f:
            f.write('{"type":"user","uuid":"u2","mess')  # 쓰는 중인 줄
        n, e = self.collect_all()
        self.assertEqual(n, 2)  # since 이전·미완성 줄 제외
        self.assertEqual(e, 0)
        with open(p, "a") as f:
            f.write('age":{"content":"이어짐"},"timestamp":"2026-10-12T02:00:00Z","sessionId":"S1"}\n')
        n, _ = self.collect_all()
        self.assertEqual(n, 1)
        # 재개 세션: 같은 UUID 가 새 파일에 복사됨 → 다시 수집 안 함
        write_tr(self.tmp, "b.jsonl", [line("u1", "user", "새 결정 하자", sid="S2"), line("u9", "user", "새 말", sid="S2")])
        n, _ = self.collect_all()
        self.assertEqual(n, 1)
        # 서브에이전트·제외 폴더는 수집 안 함
        sub = os.path.join(self.tmp, "projects", "-Users-x-proj", "S1", "subagents")
        os.makedirs(sub)
        with open(os.path.join(sub, "agent-1.jsonl"), "w") as f:
            f.write(line("z1", "user", "서브"))
        write_tr(self.tmp, "c.jsonl", [line("z2", "user", "임시")], proj="-private-var-folders-x")
        n, _ = self.collect_all()
        self.assertEqual(n, 0)

    def test_crash_before_checkpoint_rolls_back(self):
        p = write_tr(self.tmp, "a.jsonl", [line("u1", "user", "하나"), line("u2", "user", "둘")])
        calls = []

        def boom(con, m):
            calls.append(m["uuid"])
            if len(calls) == 2:
                raise RuntimeError("처리 지점 저장 전 중단")
        with mock.patch.object(collect, "link_captures", boom):
            with self.assertRaises(RuntimeError):
                collect.collect(self.con, self.c, SINCE)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)
        self.assertIsNone(self.con.execute("SELECT offset FROM files WHERE path=?", (p,)).fetchone())
        n, _ = self.collect_all()
        self.assertEqual(n, 2)  # 누락 0

    def test_parse_error_counted(self):
        write_tr(self.tmp, "a.jsonl", ["{not json\n", line("u1", "user", "정상")])
        n, e = self.collect_all()
        self.assertEqual((n, e), (1, 1))
        r = self.con.execute("SELECT parse_errors FROM files").fetchone()
        self.assertEqual(r[0], 1)

    def test_segment_long_message_split_and_context(self):
        long = "가" * 1000
        write_tr(self.tmp, "a.jsonl", [line("u1", "user", long), line("a1", "assistant", "짧은 답")])
        self.collect_all()
        segs = [dict(r) for r in self.con.execute("SELECT * FROM segments ORDER BY id")]
        units = [u for s in segs for u in json.loads(s["units"])]
        covered = sorted((u["start"], u["end"]) for u in units if u["uuid"] == "u1")
        self.assertEqual(covered[0][0], 0)
        self.assertEqual(covered[-1][1], 1000)
        for (a, b), (c2, d) in zip(covered, covered[1:]):
            self.assertEqual(b, c2)  # 빈틈·생략 없음
        # 두 번째 조각부터는 앞 조각 꼬리가 맥락 전용
        ctx = json.loads(segs[1]["context"])
        self.assertTrue(ctx and ctx[0]["uuid"] == "u1")


def fake_extract(items, unresolved=()):
    def f(prompt, schema, model, timeout):
        return {"items": items, "unresolved": list(unresolved)}, {"cost": 0.01, "session_id": "x"}
    return f


class TExtract(Base):
    def setUp(self):
        super().setUp()
        write_tr(self.tmp, "a.jsonl", [line("a1", "assistant", "폴더 이름을 Demotool 로 할까요?"),
                                       line("u1", "user", "해")])
        self.collect_all()
        self.seg = dict(self.con.execute("SELECT * FROM segments").fetchone())

    def item(self, **kw):
        it = {"kind": "결정", "msg": "m2", "quote": "해", "proposal_msg": "m1", "proposal_quote": "폴더 이름을 Demotool 로 할까요?",
              "speaker": "오너", "decider": "오너", "certainty": "승인", "axis": "ACME", "title": "폴더 이름 Demotool",
              "content": "폴더 이름을 Demotool 로"}
        it.update(kw)
        return it

    def test_success_atomic(self):
        with mock.patch.object(extract, "run_extract", fake_extract([self.item()])):
            n, _ = extract.extract_segment(self.con, self.c, self.seg)
        self.assertEqual(n, 1)
        s = self.con.execute("SELECT status FROM segments").fetchone()[0]
        self.assertEqual(s, "성공")
        cd = dict(self.con.execute("SELECT * FROM candidates").fetchone())
        self.assertEqual((cd["src_uuid"], cd["src_start"], cd["src_end"], cd["proposal_uuid"]), ("u1", 0, 1, "a1"))

    def test_prompt_has_axes_and_folder_hint(self):
        seen = []

        def f(prompt, schema, model, timeout):
            seen.append(prompt)
            return {"items": [], "unresolved": []}, {"cost": 0.01, "session_id": "x"}
        self.c["extract_mode"] = "full"
        self.c["folder_axes"] = {"proj": "frontend"}
        seg = dict(self.seg, file="/x/projects/proj/a.jsonl")
        with mock.patch.object(extract, "run_extract", f):
            extract.extract_segment(self.con, self.c, seg)
        for ax in ("backend", "frontend", "tools", "research", "미정"):
            self.assertIn(ax, seen[0])
        self.assertIn("tools = ", seen[0])
        self.assertIn("작업 폴더 proj", seen[0])
        self.assertIn("축 'frontend'", seen[0])

    def test_failure_is_not_zero(self):
        def boom(*a, **k):
            raise ClaudeError("출력 잘림", "max_tokens")
        with mock.patch.object(extract, "run_extract", boom):
            with self.assertRaises(ClaudeError):
                extract.extract_segment(self.con, self.c, self.seg)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 0)
        self.assertEqual(self.con.execute("SELECT status FROM segments").fetchone()[0], "추출 중")  # 성공 아님 → 재시도 대상

    def test_unknown_msg_fails_context_dropped(self):
        with mock.patch.object(extract, "run_extract", fake_extract([self.item(msg="m9")])):
            with self.assertRaises(ClaudeError):
                extract.extract_segment(self.con, self.c, self.seg)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 0)

    def test_rerun_same_segment_no_duplicate(self):
        with mock.patch.object(extract, "run_extract", fake_extract([self.item(), self.item(title="둘째", quote="해")])):
            extract.extract_segment(self.con, self.c, self.seg)
            extract.extract_segment(self.con, self.c, self.seg)  # 후보 저장 직후 중단 → 재실행 가정
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 2)  # 한 메시지 여러 결정은 각각, 중복 0


class TCheck(unittest.TestCase):
    def test_secret_scrub(self):
        key = "sk-ant-api03-" + "A" * 90
        ok, props, content, flags, miss = check.check_payload(
            "decision", {"제목": "키 넣음", "근거": "x", "내용": "키는 %s 이다" % key}, "> %s" % key, "f#1 메시지 u")
        self.assertTrue(ok)
        self.assertNotIn(key, json.dumps(props) + content)
        self.assertEqual(props["원문 생략"], "__YES__")
        self.assertIn("시크릿", props["원문 생략 사유"])
        self.assertIn("원문 위치", content)

    def test_secret_in_source_even_if_quote_skips_it(self):
        key = "ghp_" + "b" * 36
        ok, props, content, flags, miss = check.check_payload(
            "decision", {"제목": "키 사용", "근거": "x"}, "> 키는", "loc", source_text="키는 %s 이거 써" % key)
        self.assertTrue(ok)
        self.assertEqual(flags["secret"], ["github-pat"])
        self.assertIn("원문 생략(시크릿", content)

    def test_word_summary(self):
        ok, props, content, flags, miss = check.check_payload(
            "decision", {"제목": "코덱스 검토 반영", "근거": "x"}, "Codex 가 말했다.", "loc")
        self.assertTrue(ok)
        self.assertTrue(flags["word"])
        self.assertNotRegex(json.dumps(props, ensure_ascii=False) + content, "(?i)codex|코덱스")
        self.assertTrue(props["제목"].endswith("(요약)"))
        self.assertIn("단어", props["원문 생략 사유"])

    def test_required(self):
        ok, _, _, _, miss = check.check_payload("decision", {"제목": "x"}, "", "l")
        self.assertFalse(ok)
        self.assertIn("근거", miss)
        ok, _, _, _, miss = check.check_payload("todo", {"제목": "x", "근거": "y", "상태": "끝남"}, "", "l")
        self.assertIn("끝남 근거", miss)
        ok, _, _, _, miss = check.check_payload("decision", {"제목": "x", "근거": "y", "검토": "확인 필요"}, "", "l")
        self.assertIn("검토 담당", miss)
        ok, _, _, _, miss = check.check_payload("decision", {"상태": "일부 대체"}, None, "l", op="update")
        self.assertIn("남은 범위", miss)

    def test_allowlist(self):
        ids = check.load_allowlist("/nonexistent", ["00000000-0000-4000-8000-0000000000a1"])
        self.assertTrue(check.allowed("000000000000400080000000000000a1", ids))
        self.assertFalse(check.allowed("deadbeef-0000-0000-0000-000000000000", ids))


class TRows(Base):
    def cand(self, **kw):
        d = {"kind": "결정", "req_key": "k1", "quote": "해", "src_uuid": "u1", "src_start": 0, "src_end": 1,
             "session_id": "S1", "ts": "2026-10-12T01:00:00Z", "speaker": "오너", "decider": "오너",
             "certainty": "승인", "axis": "ACME", "proposal_quote": "", "proposal_uuid": None}
        d.update(kw)
        return d

    def test_state_mapping(self):
        db, p = rows.build_props(self.c, self.cand(), {"title": "t", "content": "c"}, ["정산"])
        # 행은 미확정으로 만들고 유효는 make_valid(원문 대조) 한 곳으로 — 오너 승인은 '유효 시도' 표시만
        self.assertEqual((db, p["상태"], p.get("검토"), p.get("_want_valid")), ("decision", "미확정", None, True))
        for kw in ({"certainty": "소감"}, {"certainty": "제안", "speaker": "허브", "decider": "없음"},
                   {"speaker": "타인 인용"}, {"kind": "미결 논의"}, {"decider": "허브"}):
            db, p = rows.build_props(self.c, self.cand(**kw), {"title": "t", "content": "c"}, ["정산"])
            self.assertEqual(p["상태"], "미확정", kw)
            self.assertEqual(p["검토"], "확인 필요")
            self.assertTrue(p["검토 담당"] and p["검토 다음 행동"])
        db, p = rows.build_props(self.c, self.cand(kind="할 일"), {"title": "t", "next_action": "n"}, ["정산"])
        self.assertEqual((db, p["상태"]), ("todo", "열림"))
        self.assertIn("끝남 기준", check.missing_fields(db, p))
        db, p = rows.build_props(self.c, self.cand(kind="지식"), {"title": "t", "symptom": "s"}, ["정산"])
        self.assertEqual((db, p["검증"], p["종류"]), ("knowledge", "초안", "트러블슈팅"))
        db, p = rows.build_props(self.c, self.cand(axis="미정"), {"title": "t"}, ["정산"])
        self.assertIn("축 판정", p["검토 사유"])

    def _insert(self, **kw):
        c = self.cand(**kw)
        self.con.execute("""INSERT INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,axis,data,paths,session_id,ts,status,created_at,proposal_uuid,proposal_quote)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (c["req_key"], c["kind"], c["quote"], c["src_uuid"], c["src_start"], c["src_end"],
                                                             c["speaker"], c["decider"], c["certainty"], c["axis"],
                                                             json.dumps(kw.get("data", {"title": "t", "content": "c"}), ensure_ascii=False),
                                                             json.dumps(kw.get("paths", ["정산"])), "S1", c["ts"], "대기", "x",
                                                             c.get("proposal_uuid"), ""))

    def test_reversal_targets_and_dup_merge(self):
        # 유효(→ 옛 행 전이)는 인용이 오너 원문 메시지에 있을 때만 — 원문 메시지를 넣어 둔다
        self.con.execute("INSERT INTO messages(uuid,file,line,session_id,ts,role,text) VALUES('u1','f',0,'S1','2026-10-12T01:00:00Z','user','해')")
        mkdec(self.con, "DEC-12", {"제목": "첨부 파일 상한 10M", "상태": "유효", "축": "ACME", "내용": "상한 10M",
                                   "date:날짜:start": "2026-10-01"})  # 번복 전이는 원문 선후가 분명할 때만
        self._insert(req_key="k1", kind="번복", data={"title": "파일 상한 없음 유지", "content": "없음 유지", "related": "D-12"})
        self._insert(req_key="k2", kind="결정", src_uuid="u2", data={"title": "x", "content": "y"})
        self._insert(req_key="k3", kind="결정", src_uuid="u2", paths=["승인 신호"], data={"title": "x2", "content": "y2"})
        st = rows.plan_rows(self.con, self.c, send.allow_ids(self.con, self.c))
        new = rp(self.con, "k1")
        self.assertEqual(new["대체한 결정"], ["DEC-12"])
        old = json.loads(self.con.execute("SELECT props FROM records WHERE page_id='DEC-12'").fetchone()[0])
        self.assertEqual(old["상태"], "대체됨")
        self.assertEqual(old["대체된 결정"], [new["표시 ID"]])  # 양쪽 관계
        self.assertEqual(st["묶음"], 1)  # k3 은 같은 원문 위치 → k2 행으로 묶임
        self.assertEqual(sorted(rp(self.con, "k2")["포착 경로"]), ["승인 신호", "정산"])
        self.assertIsNone(rp(self.con, "k3"))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)  # 노션으로 안 감

    def test_one_message_many_decisions_not_merged(self):
        self._insert(req_key="m1", src_uuid="u7", data={"title": "알림은 슬랙", "content": "a"})
        self._insert(req_key="m2", src_uuid="u7", data={"title": "백업은 3시", "content": "b"})
        st = rows.plan_rows(self.con, self.c, send.allow_ids(self.con, self.c))
        self.assertEqual(st["묶음"], 0)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 2)

    def test_conflicting_reversal_target_already_replaced(self):
        mkdec(self.con, "DEC-30", {"제목": "옛 결정", "상태": "대체됨", "축": "ACME"})
        self._insert(req_key="k1", kind="번복", data={"title": "또 바꿈", "content": "c", "related": "D-30"})
        rows.plan_rows(self.con, self.c, send.allow_ids(self.con, self.c))
        old = json.loads(self.con.execute("SELECT props FROM records WHERE page_id='DEC-30'").fetchone()[0])
        self.assertNotIn("대체된 결정", old)  # 옛 행 갱신 없음
        self.assertIn("이미 대체됨", rp(self.con, "k1")["검토 사유"])

    def test_reversal_ambiguous_goes_review(self):
        self._insert(req_key="k1", kind="철회", data={"title": "거둠", "content": "c", "related": "없는 결정"})
        rows.plan_rows(self.con, self.c, send.allow_ids(self.con, self.c))
        self.assertIn("대상 모호", rp(self.con, "k1")["검토 사유"])
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0], 1)

    def test_local_record_and_capture_only(self):
        self._insert(req_key="k1")
        rows.plan_rows(self.con, self.c, set())  # 허용 목록과 무관 — 로컬 원본에 기록
        self.assertTrue(rp(self.con, "k1")["표시 ID"].startswith("DEC-"))
        self._insert(req_key="k9", src_uuid="u9", kind="할 일", data={"title": "t", "next_action": "실행", "done_criteria": "완료"})
        rows.plan_rows(self.con, self.c, set())
        self.assertTrue(rp(self.con, "k9")["표시 ID"].startswith("TSK-"))
        # 훅이 잡았는데 정산이 못 뽑은 승인 신호 → 원문 포착만 보존
        write_tr(self.tmp, "a.jsonl", [line("a5", "assistant", "이대로 진행할까요?"), line("u5", "user", "ㅇㅇ")])
        self.con.execute("INSERT INTO captures(path,session_id,ts,proposal_uuid,proposal_text,answer_text,status) VALUES('승인 신호','S1','2026-10-12T00:59:00Z','a5','이대로 진행할까요?','ㅇㅇ','대기')")
        self.collect_all()
        self.con.execute("UPDATE segments SET status='성공'")
        self.assertEqual(rows.merge_captures(self.con, self.c), 1)
        self.assertIsNone(self.con.execute("SELECT * FROM candidates WHERE src_uuid='u5'").fetchone())
        rows.plan_rows(self.con, self.c, send.allow_ids(self.con, self.c))
        cap = self.con.execute("SELECT * FROM captures WHERE answer_uuid='u5'").fetchone()
        self.assertEqual((cap["status"], cap["proposal_text"], cap["answer_text"]), ("포착만", "이대로 진행할까요?", "ㅇㅇ"))


class TSend(Base):
    def q(self, key, props, status="대기", op="create", target=None, db="decision"):
        self.con.execute("INSERT INTO queue(req_key,op,db,target,payload,status,created_at,updated_at,sent_at) VALUES(?,?,?,?,?,?,?,?,?)",
                         (key, op, db, target or self.c["notion"]["decision_ds"], json.dumps({"props": props, "content": "b"}),
                          status, "x", "x", "2000-01-01T00:00:00Z"))

    def test_create_ok_and_lost_response(self):
        self.enqueue_knowledge("KNW-1")
        self.enqueue_knowledge("KNW-2")
        out = [{"id": "aaaaaaaa-0000-0000-0000-000000000001", "key": "pub:KNW-1", "properties": {}}]  # KNW-2 응답 유실
        with mock.patch.object(send, "create_pages", return_value=out):
            s, f = send.send_creates(self.con, self.c, [])
        st = dict(self.con.execute("SELECT req_key, status FROM queue").fetchall())
        self.assertEqual(st, {"pub:KNW-1": "완료", "pub:KNW-2": "결과 미확인"})
        with open(self.c["allowlist"]) as allowlist:
            self.assertIn("aaaaaaaa-0000-0000-0000-000000000001", allowlist.read())
        calls = []

        def lookup(c, ds, keys, cb):
            calls.append(list(keys))
            return [{"기록 키": "pub:KNW-2", "url": "https://app.notion.com/p/bbbbbbbb000000000000000000000002"}] if len(calls) == 2 else []
        with mock.patch.object(send, "rows_by_keys", lookup):
            r = send.resolve_uncertain(self.con, self.c, [], wait=0)
        self.assertEqual(len(calls), 2)  # 두 번 조회
        self.assertEqual(r["완료"], 1)
        self.assertEqual(self.con.execute("SELECT status FROM queue WHERE req_key='pub:KNW-2'").fetchone()[0], "완료")

    def test_uncertain_not_found_stays_uncertain(self):
        self.q("k1", {"제목": "a", "기록 키": "k1"}, status="결과 미확인")
        with mock.patch.object(send, "rows_by_keys", return_value=[]):
            r = send.resolve_uncertain(self.con, self.c, [], wait=0)
        self.assertEqual(r["결과 미확인"], 1)
        self.assertEqual(self.con.execute("SELECT status FROM queue").fetchone()[0], "결과 미확인")

    def test_stale_sent_marked(self):
        self.q("k1", {"제목": "a"}, status="보냄")
        self.assertEqual(send.mark_stale_sent(self.con, self.c), 1)


class TGithub(unittest.TestCase):
    def gs(self, **kw):
        d = {"kind": "issue", "repo": "o/r", "num": 5, "state": "CLOSED", "reason": "COMPLETED", "merged": False}
        d.update(kw)
        return d

    def test_table(self):
        up, why, ev = github.decide({"상태": "열림", "끝남 기준": "이슈 해결"}, self.gs())
        self.assertNotIn("상태", up)
        self.assertIn("자연어", why)
        up, why, ev = github.decide({"상태": "열림", "끝남 기준": "PR #7 머지"}, self.gs(kind="pr", num=7, state="MERGED", merged=True))
        self.assertEqual((up["상태"], ev), ("끝남", "자동 끝남"))
        self.assertIn("pull/7", up["끝남 근거"])
        up, why, ev = github.decide({"상태": "열림", "끝남 기준": "PR #7 머지"}, self.gs(kind="pr", num=7, state="CLOSED", merged=False))
        self.assertNotIn("상태", up)
        self.assertIn("머지되지 않고", why)
        up, why, ev = github.decide({"상태": "열림"}, self.gs(reason="NOT_PLANNED"))
        self.assertIn("NOT_PLANNED", why)
        up, why, ev = github.decide({"상태": "끝남"}, self.gs(state="OPEN"))
        self.assertEqual((up["상태"], ev), ("열림", "재열림"))

    def test_gh_failure_is_not_done(self):
        temporary = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        c = mk_cfg(temporary.name)
        con = connect(c["db"])
        self.addCleanup(con.close)
        from brain.record import local
        local.create(con, "todo", {"제목": "x", "상태": "열림", "근거": "g", "GitHub 이슈·PR": "https://github.com/o/r/issues/5"})

        class P:
            returncode, stdout, stderr = 1, "", "HTTP 502"
        s = github.sync_github(con, c, runner=lambda cmd: P())
        self.assertEqual(s["실패"], 1)
        self.assertEqual(json.loads(con.execute("SELECT props FROM records").fetchone()[0])["상태"], "열림")  # 완료·부재로 처리 안 함

    def test_merged_pr_updates_local_todo(self):
        temporary = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        c = mk_cfg(temporary.name)
        con = connect(c["db"])
        self.addCleanup(con.close)
        from brain.record import local
        did, _ = local.create(con, "todo", {"제목": "x", "상태": "열림", "근거": "g", "끝남 기준": "PR #7 머지",
                                            "GitHub 이슈·PR": "https://github.com/o/r/pull/7"})

        class P:
            returncode, stdout, stderr = 0, json.dumps({"state": "MERGED", "closed": True, "mergedAt": "x"}), ""
        github.sync_github(con, c, runner=lambda cmd: P())
        p = json.loads(con.execute("SELECT props FROM records WHERE page_id=?", (did,)).fetchone()[0])
        self.assertEqual(p["상태"], "끝남")
        self.assertIn("pull/7", p["끝남 근거"])
        self.assertEqual(con.execute("SELECT COUNT(*) FROM queue").fetchone()[0], 0)  # 노션 호출 없음


class THooks(Base):
    def test_approval_signals(self):
        sig = hooks.load_signals(self.c["approval_signals"])
        for t in ("해", "ㅇㅇ", "ㄱㄱ", "진행해", "맞아", "ㅇㅇ ㄱㄱ", "그렇게 해", "좋아 그 설계대로 만들고 보고해",
                  "A안으로 가", "가로 해", "하지 마", "그대로 둬."):
            self.assertTrue(hooks.is_approval(t, sig, 60), t)
        for t in ("검토해봐", "확인해", "왜 이렇게 했어?", "폴더 구조는 어떻게 할 거야", "이거 설명해줘",
                  "첫째 안으로 하고 나머지 셋도 진행하고 노션 전송 오류도 함께 확인한다"):
            self.assertFalse(hooks.is_approval(t, sig, 60), t)

    def test_prompt_capture_and_inject(self):
        tr = write_tr(self.tmp, "s.jsonl", [line("a1", "assistant", "폴더 이름을 Demotool 로 바꿀까요?")])
        for i in range(30):  # 실제 원본 규모 비슷하게(BM25 idf)
            mkdec(self.con, "DEC-%d" % (100 + i), {"제목": "다른 결정 %d 배포 순서" % i, "상태": "유효", "축": "ACME", "내용": "화면 색 %d" % i})
        mkdec(self.con, "DEC-40", {"제목": "폴더 새 이름 Demotool", "상태": "유효", "축": "ACME", "내용": "폴더 이름은 Demotool"})
        ctx = hooks.on_prompt(self.con, self.c, {"prompt": "해", "session_id": "S1", "transcript_path": tr})
        cap = dict(self.con.execute("SELECT * FROM captures").fetchone())
        self.assertEqual((cap["proposal_uuid"], cap["answer_text"]), ("a1", "해"))
        ctx = hooks.on_prompt(self.con, self.c, {"prompt": "폴더 이름 뭘로 하기로 했지", "session_id": "S1", "transcript_path": tr})
        self.assertIn("DEC-40", ctx)
        self.assertIn("Demotool", ctx)

    def test_start_context_and_never_fail(self):
        mkdec(self.con, "DEC-1", {"제목": "전역 규칙", "상태": "유효", "축": "전역", "내용": "커밋에 서명 금지"})
        s = hooks.start_context(self.con, self.c)
        self.assertIn("전역 규칙", s)
        self.assertIn("작업자", s)
        env = dict(os.environ, BRAIN_REC_CONFIG=os.path.join(self.tmp, "bad.json"))
        with open(env["BRAIN_REC_CONFIG"], "w") as f:
            json.dump({"db": "/nonexistent-dir/x/y.db", "log": os.path.join(self.tmp, "hook.log"),
                       "hook_fail_file": os.path.join(self.tmp, "hook-fail.txt")}, f)  # 운영 로그·표식 파일에 가짜 실패를 쓰지 않게
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for ev in ("session-start", "prompt", "ask-answer", "config-change"):
            p = subprocess.run([sys.executable, "-m", "brain.record.hooks", ev], input="{broken", capture_output=True,
                               text=True, env=dict(env, PYTHONPATH=root), cwd=root, timeout=20)
            self.assertEqual(p.returncode, 0, ev)

    def test_ask_answer_capture_links(self):
        hooks.on_ask_answer(self.con, self.c, {"session_id": "S1", "tool_use_id": "t1",
                                               "tool_input": {"questions": [{"question": "축?", "options": [{"label": "ACME"}]}]},
                                               "tool_response": {"answers": {"축?": "ACME"}}})
        ask = {"type": "assistant", "uuid": "aq", "sessionId": "S1", "timestamp": "2026-10-12T01:00:00Z",
               "message": {"content": [{"type": "tool_use", "id": "t1", "name": "AskUserQuestion", "input": {"questions": [{"question": "축?", "options": []}]}}]}}
        ans = {"type": "user", "uuid": "ar", "sessionId": "S1", "timestamp": "2026-10-12T01:00:05Z", "toolUseResult": {"answers": {"축?": "ACME"}},
               "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}}
        write_tr(self.tmp, "a.jsonl", [json.dumps(ask) + "\n", json.dumps(ans) + "\n"])
        self.collect_all()
        cap = dict(self.con.execute("SELECT * FROM captures").fetchone())
        self.assertEqual((cap["proposal_uuid"], cap["answer_uuid"]), ("aq", "ar"))


class TWorker(Base):
    def setUp(self):
        super().setUp()
        self.c["since"] = SINCE

    def test_no_new_conversation_no_calls_and_lock(self):
        calls = []

        def ex(*a, **k):
            calls.append(1)
            return {"items": [], "unresolved": []}, {"cost": 0}
        with mock.patch.object(extract, "run_extract", ex), mock.patch.object(send, "create_pages", return_value=[]):
            r = worker.run(self.c, no_sync=True)
            self.assertEqual(r.get("model_calls"), 0)
            p = write_tr(self.tmp, "a.jsonl", [line("u1", "user", "새 대화 " * 400)])
            os.utime(p, (time.time() - 3600, time.time() - 3600))
            r = worker.run(self.c, no_sync=True)
            self.assertGreaterEqual(len(calls), 1)
            n = len(calls)
            r = worker.run(self.c, no_sync=True)
            self.assertEqual(len(calls), n)  # 같은 대화 재실행 → 추가 호출 0
        fd = worker.acquire(self.c)
        try:
            self.assertEqual(worker.run(self.c), {"skip": "이미 실행 중"})
        finally:
            os.close(fd)

    def test_no_subscription_no_calls(self):
        self.c["require_subscription"] = True
        write_tr(self.tmp, "a.jsonl", [line("u1", "user", "새 대화 " * 400)])
        os.utime(os.path.join(self.tmp, "projects", "-Users-x-proj", "a.jsonl"), (time.time() - 3600,) * 2)
        with mock.patch("brain.record.claude.auth_method", return_value="api_key"), \
                mock.patch.object(extract, "run_extract", side_effect=AssertionError("호출하면 안 됨")):
            r = worker.run(self.c, no_sync=True)
        self.assertEqual(r["auth"], "api_key")
        self.assertEqual(self.con.execute("SELECT err_kind FROM worker_state WHERE stage='작업자'").fetchone()[0], "인증")

    def test_interrupted_run_is_visible(self):
        from brain.record.db import meta_set, connect as cn
        meta_set(self.con, "run_open", "999 2026-10-12T00:00:00Z")
        worker.run(self.c, no_sync=True, send=False)
        r = dict(self.con.execute("SELECT * FROM worker_state WHERE stage='작업자'").fetchone())
        self.assertEqual(r["err_kind"], "중단")

    def test_daily_cap_backlog(self):
        self.c["cap_mode"] = "segments"
        self.c["daily_extract_cap"] = 1
        write_tr(self.tmp, "a.jsonl", [line("u%d" % i, "user", "말 %d " % i * 100) for i in range(4)])
        p = os.path.join(self.tmp, "projects", "-Users-x-proj", "a.jsonl")
        os.utime(p, (time.time() - 3600, time.time() - 3600))
        with mock.patch.object(extract, "run_extract", fake_extract([])):
            r = worker.run(self.c, no_sync=True, send=False)
        self.assertIn("하루 상한", r.get("backlog", ""))
        left = self.con.execute("SELECT COUNT(*) FROM segments WHERE status='대기'").fetchone()[0]
        self.assertGreater(left, 0)  # 버리지 않고 밀린 분량


class TConfigGit(Base):
    def setUp(self):
        super().setUp()
        d = self.c["config_git"]["dir"]
        os.makedirs(os.path.join(d, "hooks", "state"))
        os.makedirs(os.path.join(d, "projects", "p", "memory"))
        for rel, body in (("settings.json", "{}"), ("CLAUDE.md", "규칙"), ("hooks/a.sh", "echo a"),
                          ("hooks/state/reads.tsv", "x"), ("projects/p/s.jsonl", "{}"), ("projects/p/memory/m.md", "m"),
                          ("history.jsonl", "h")):
            with open(os.path.join(d, rel), "w") as f:
                f.write(body)
        from brain.record import cfggit
        self.cg = cfggit
        cfggit.init_repo(d, self.c["config_git"]["author"])
        self.d = d

    def tracked(self):
        return set(self.cg.git(self.d, "ls-files").split())

    def test_excludes_and_change_row(self):
        t = self.tracked()
        self.assertTrue({"settings.json", "CLAUDE.md", "hooks/a.sh", ".gitignore"} <= t)
        self.assertFalse(any(x.startswith(("projects/", "hooks/state", "history")) for x in t))
        ids = send.allow_ids(self.con, self.c)
        with open(os.path.join(self.d, "hooks", "a.sh"), "a") as f:
            f.write("\necho changed\n")
        with open(os.path.join(self.d, "hooks", "leak.sh"), "w") as f:
            f.write("TOKEN=ghp_" + "a" * 36 + "\n")
        self.con.execute("INSERT INTO config_changes(ts,session_id,source,file_path) VALUES(?,?,?,?)",
                         (time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()), "S9", "user_settings", "x"))
        r = self.cg.run(self.con, self.c, ids)
        self.assertEqual(r["files"], ["hooks/a.sh"])
        self.assertEqual(r["excluded"], ["hooks/leak.sh"])
        self.assertNotIn("hooks/leak.sh", self.tracked())
        p = json.loads(self.con.execute("SELECT props FROM records").fetchone()[0])
        self.assertEqual(p["종류"], "설정 변경")
        self.assertIn("이유 기록 없음", p["검토 사유"])
        self.assertIn("S9", p["근거"])
        self.assertIsNone(self.cg.run(self.con, self.c, ids)["commit"])  # 변경 없으면 커밋·행 없음

    def test_links_owner_decision_in_window(self):
        now = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        self.con.execute("""INSERT INTO candidates(req_key,kind,decider,ts,session_id,status,quote,src_uuid) VALUES('kd','결정','오너',?,'S1','행됨','훅 지워','u1')""", (now,))
        mkdec(self.con, "DEC-9", {"제목": "훅 지워", "상태": "유효", "기록 키": "kd"})
        with open(os.path.join(self.d, "settings.json"), "w") as f:
            f.write('{"hooks":{}}')
        r = self.cg.run(self.con, self.c, send.allow_ids(self.con, self.c))
        p = rp(self.con, "cfg:" + r["commit"][:20])
        self.assertEqual(p["관련 결정"], ["DEC-9"])
        self.assertNotIn("검토", p)


class TRecCli(Base):
    """rec 명령: 기본 상태 규칙·종료 코드·confirm. 임시 DB 만 쓴다."""
    def rec(self, *extra, title="t1"):
        import argparse
        from brain.record import __main__ as m
        a = argparse.Namespace(kind="결정", title=title, content="내용 " + title, evidence="세션 S · 메시지 m", quote="", axis="미정",
                               status=None, decider="오너", reason="", scope="", alternatives="", next="", done="", related="",
                               withdraw_reason="", ktype="", remaining="", always=False, no_wake=True, session="S", message_uuid=None)
        for k, v in zip(extra[::2], extra[1::2]):
            setattr(a, k, v)
        with mock.patch("sys.stdout"):
            return m.cmd_rec(a, self.c)

    def status_of(self, title):
        r = self.con.execute("SELECT status FROM records WHERE title=?", (title,)).fetchone()
        return r["status"]

    def test_default_status_and_exit_code(self):
        write_tr(self.tmp, "S.jsonl", [line("ou1", "user", "오너 원문 그대로 둔다", sid="S")])  # 유효 = 인용이 오너 원문에 있을 때만
        self.assertEqual(self.rec("quote", "오너 원문", title="a"), 0)  # 기록 → 성공(0)
        self.assertEqual(self.status_of("a"), "유효")
        self.assertEqual(self.rec(title="b"), 0)  # 인용 없음 → 미확정
        self.assertEqual(self.status_of("b"), "미확정")
        self.rec("quote", "원문", "decider", "허브", title="c")
        self.assertEqual(self.status_of("c"), "미확정")
        self.rec("quote", "원문", "status", "미확정", title="d")  # 명시한 --status 는 그대로
        self.assertEqual(self.status_of("d"), "미확정")
        self.assertEqual(self.rec("quote", "오너 원문", title="a"), 0)  # 중복 요청도 성공

    def test_rec_takes_new_axes(self):
        self.rec("axis", "tools", "quote", "q", title="ax1")
        self.assertEqual(self.con.execute("SELECT axis FROM records WHERE title='ax1'").fetchone()[0], "tools")
        self.rec("axis", "없는축", title="ax2")
        self.assertEqual(self.con.execute("SELECT axis FROM records WHERE title='ax2'").fetchone()[0], "미정")

    def test_set_axis(self):
        from brain.record import __main__ as m
        import argparse
        self.rec("axis", "없는축", title="sx")
        did = self.con.execute("SELECT page_id FROM records WHERE title='sx'").fetchone()[0]
        self.assertIn("축 판정 안 됨", rp(self.con, self.con.execute("SELECT record_key FROM records WHERE title='sx'").fetchone()[0])["검토 사유"])
        with mock.patch("sys.stdout"):
            self.assertEqual(m.cmd_set_axis(argparse.Namespace(id=did, axis="없는축"), self.c), 1)  # 목록 밖 거부
            self.assertEqual(m.cmd_set_axis(argparse.Namespace(id=did, axis="backend"), self.c), 0)
        r = self.con.execute("SELECT axis, props, record_key FROM records WHERE title='sx'").fetchone()
        p = json.loads(r["props"])
        self.assertEqual((r["axis"], p["축"]), ("backend", "backend"))
        self.assertNotIn("축 판정 안 됨", p["검토 사유"])  # 다른 사유(오너 인용 없음 — make_valid)는 남는다
        self.assertIn("오너 인용 없음", p["검토 사유"])
        self.assertEqual(self.con.execute("SELECT kind FROM changelog ORDER BY id DESC LIMIT 1").fetchone()[0], "로컬 행 축 변경(set-axis)")

    def test_confirm(self):
        from brain.record import __main__ as m
        import argparse
        self.rec(title="e")
        did = self.con.execute("SELECT page_id FROM records WHERE title='e'").fetchone()[0]
        ns = dict(id=did, quote="", decider="오너", evidence="", session="", message_uuid="")
        with mock.patch("sys.stdout"):  # 오너 확정은 인용 필수, 아니면 결정자 허브 + 근거
            self.assertEqual(m.cmd_confirm(argparse.Namespace(**ns), self.c), 1)
            ns.update(decider="허브", evidence="허브 확인: 문서 기준")
            self.assertEqual(m.cmd_confirm(argparse.Namespace(**ns), self.c), 0)
            self.assertEqual(m.cmd_confirm(argparse.Namespace(**ns), self.c), 1)  # 이미 유효
        p = rp(self.con, self.con.execute("SELECT record_key FROM records WHERE title='e'").fetchone()[0])
        self.assertEqual((p["상태"], p["결정자"]), ("유효", ["허브"]))
        self.assertEqual(self.status_of("e"), "유효")
        self.assertEqual(self.con.execute("SELECT kind FROM changelog ORDER BY id DESC LIMIT 1").fetchone()[0], "로컬 행 유효(결정자 허브)")


class TFlags(unittest.TestCase):
    def test_official_flags(self):
        e = extract_cmd("sonnet", {"type": "object"})
        for f in ("--safe-mode", "--no-session-persistence", "--json-schema", "--disallowedTools"):
            self.assertIn(f, e)
        self.assertEqual(e[e.index("--tools") + 1], "")
        self.assertIn('{"disableAllHooks":true}', e)
        n = notion_cmd("haiku", ["mcp__claude_ai_Notion__notion-fetch"])
        self.assertNotIn("--safe-mode", n)
        self.assertIn("--no-session-persistence", n)
        self.assertEqual(n[n.index("--allowedTools") + 1], "mcp__claude_ai_Notion__notion-fetch")
        from brain.record.claude import child_env
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "x", "ANTHROPIC_AUTH_TOKEN": "y"}):
            env = child_env()
        self.assertNotIn("ANTHROPIC_API_KEY", env)
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN", env)


def load_tests(loader, suite, pattern):
    suite.addTests(loader.loadTestsFromName("tests.test_fix_core_b"))
    return suite


if __name__ == "__main__":
    unittest.main()
