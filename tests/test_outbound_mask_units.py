import tests  # 기본 저장 경로 격리
import json
import os
from pathlib import Path
from unittest import mock

from brain import audit, maintain
from brain.record import check, extract, review
from tests import test_record_reduction
from tests.test_record import Base

# 누가 봐도 가짜인 값
TOKEN = "gh" + "p_" + "A" * 36
ASSIGN = "api_key = " + "0123456789abcdef" * 2
message = test_record_reduction.message


def unit(uuid, role, start, end):
    return {"uuid": uuid, "role": role, "ts": "2026-10-12T01:00:00Z", "start": start, "end": end}


class CutBoundary(Base):
    """자르기 전에 메시지 단위로 가리므로 경계에 걸린 비밀 조각이 평문으로 나가지 않는다."""

    def seg(self, *units):
        return {"id": 1, "session_id": "S1", "units": json.dumps(list(units)), "context": "[]", "file": "/x/S.jsonl"}

    def test_extract_slim_unit_cut_inside_a_secret(self):
        text = "앞말 %s 뒷말" % TOKEN
        message(self.con, "u1", "user", text)
        cut = text.index(TOKEN) + 10
        body, _, _ = extract.render_slim(self.con, self.seg(unit("u1", "user", cut, len(text))))
        self.assertNotIn("AAAAAAAA", body)
        self.assertIn("뒷말", body)

    def test_extract_slim_hub_tail_cut_inside_a_secret(self):
        hub = "허브 %s 끝" % TOKEN
        message(self.con, "a1", "assistant", hub, "2026-10-12T00:59:00Z")
        message(self.con, "u1", "user", "해")
        body, _, _ = extract.render_slim(self.con, self.seg(unit("u1", "user", 0, 1)), hub_tail=len(hub) - hub.index(TOKEN) - 10)
        self.assertNotIn("AAAAAAAA", body)

    def test_extract_full_render_unit_cut_inside_a_secret(self):
        text = "앞말 %s 뒷말" % TOKEN
        message(self.con, "u1", "user", text)
        cut = text.index(TOKEN) + 10
        body, _ = extract.render(self.con, self.seg(unit("u1", "user", cut, len(text))))
        self.assertNotIn("AAAAAAAA", body)

    def test_locate_finds_a_masked_quote_and_returns_the_original_text(self):
        text = "결정이다. %s 를 쓴다." % ASSIGN
        message(self.con, "u1", "user", text)
        seen = check.mask_secrets(text)
        quote = seen[0:len(seen) - 2]
        a, b, exact, saved = extract.locate(self.con, unit("u1", "user", 0, len(text)), quote)
        self.assertEqual((a, b, exact), (0, len(quote), True))
        self.assertEqual(saved, text[:len(quote)])
        self.assertIn("0123456789abcdef", saved)

    def test_extract_segment_keeps_the_owner_decision_confirmed_with_a_masked_quote(self):
        text = "결정: %s 로 정한다" % ASSIGN
        message(self.con, "u1", "user", text)
        seg = dict(id=1, session_id="S1", units=json.dumps([unit("u1", "user", 0, len(text))]), context="[]",
                   file="/x/S.jsonl", status="대기", attempts=0, updated_at="", cost=0, reason=None)
        self.con.execute("INSERT INTO segments(id, session_id, file, units, context, status, attempts, updated_at) "
                         "VALUES(1, 'S1', '/x/S.jsonl', ?, '[]', '대기', 0, '')", (seg["units"],))
        seen = []

        def fake(prompt, schema, model, timeout):
            seen.append(prompt)
            quote = check.mask_secrets(text)
            return {"items": [dict(kind="결정", msg="m1", quote=quote, speaker="오너", decider="오너", certainty="명시",
                                   axis="미정", title="시험", content="시험")], "unresolved": []}, {"cost": 0}

        with mock.patch.object(extract, "run_extract", fake):
            extract.extract_segment(self.con, self.c, dict(self.con.execute("SELECT * FROM segments").fetchone()))
        self.assertNotIn("0123456789abcdef", seen[0])
        row = self.con.execute("SELECT quote, src_start, src_end, data FROM candidates").fetchone()
        self.assertEqual(row["quote"], text)
        self.assertEqual((row["src_start"], row["src_end"]), (0, len(text)))
        self.assertNotIn("_quote_mismatch", json.loads(row["data"]))

    def test_review_windows_cut_inside_a_secret(self):
        text = "x" * 20 + " " + TOKEN + " " + "y" * 20
        message(self.con, "u1", "user", text)
        window = review.source_window(self.con, "u1", max_chars=30)
        self.assertNotIn("AAAAAAAA", window)
        rows = [dict(uuid="u1", role="user", ts="2026-10-12T01:00:00Z", text=text)]
        self.assertNotIn("AAAAAAAA", review._fmt_window(rows, "u1", max_chars=30))
        pieces = review._pieces([dict(uuid="u1", text=text)], 30)
        self.assertNotIn("AAAAAAAA", "".join(p[3] for p in pieces))

    def test_review_missed_hub_tail_and_saved_quote(self):
        hub = "허브 %s 끝" % TOKEN
        message(self.con, "a1", "assistant", hub, "2026-10-12T00:59:00Z")
        owner = "정했다. %s 를 쓴다" % ASSIGN
        message(self.con, "u1", "user", owner)
        msg = dict(self.con.execute("SELECT rowid AS collect_id, * FROM messages WHERE uuid='u1'").fetchone())
        prompts = []

        def fake(prompt, schema, model, timeout, c=None):
            prompts.append(prompt)
            return {"results": [dict(msg="o1", missed=True, kind="할 일", title="시험 할 일",
                                     quote=check.mask_secrets(owner)[:-1])]}, {"cost": 0}

        c = dict(self.c, review_missed_piece_chars=10000)
        with mock.patch.object(review, "run_extract", fake):
            review.find_missed(self.con, c, [], msgs=[msg])
        self.assertNotIn("0123456789abcdef", prompts[0])
        self.assertNotIn("AAAAAAAA", prompts[0])
        saved = self.con.execute("SELECT quote FROM candidates").fetchone()["quote"]
        self.assertEqual(saved, owner[:-1])

    def test_owner_quote_in_window_matches_masked_text_and_returns_original(self):
        text = "결정: %s 로 한다" % ASSIGN
        message(self.con, "u1", "user", text)
        quote = check.mask_secrets(text)
        found = review.owner_quote_in_window(self.con, self.c, quote, [dict(uuid="u1", role="user")])
        self.assertTrue(found and found["ok"])
        self.assertEqual(found["quote"], text)
        self.assertIsNone(review.owner_quote_in_window(self.con, self.c, "원문에 없는 말입니다", [dict(uuid="u1", role="user")]))


class CutBoundaryOthers(Base):
    def test_audit_turns_are_masked_before_the_length_cap(self):
        path = os.path.join(self.tmp, "t.jsonl")
        body = "$ env\nX=%s" % TOKEN
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": "<bash-stdout>" + body}}) + "\n")
        turns = audit.parse_transcript(path, None, 1000, len("<bash-stdout>$ env\nX=ghp_") + 10)
        self.assertNotIn("AAAAAAAA", turns[0][1])

    def test_maintain_group_text_masks_before_the_cut(self):
        doc = Path(self.tmp) / "메모.md"
        doc.write_text("앞 " + TOKEN + " 뒤", encoding="utf-8")
        text = maintain._group_text("g1", [dict(path=str(doc), mtime=0)], per=2 + 10)
        self.assertNotIn("AAAAAAAA", text)
