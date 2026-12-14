import tests  # 기본 저장 경로 격리
from brain.record import check, extract, review, rows
from tests import test_record_reduction
from tests.test_record import Base

# 누가 봐도 가짜인 값 — 같은 모양(길이)의 서로 다른 비밀
SECRET_A = "api_key = " + "0123456789abcdef" * 2
SECRET_B = "api_key = " + "fedcba9876543210" * 2
TOKEN = "gh" + "p_" + "A" * 36
message = test_record_reduction.message


def pair(text):
    return (check.mask_secrets(text), text)


class FindMasked(Base):
    def test_unique_masked_quote_is_accepted_and_returns_the_original(self):
        text = "결정한다. %s 로 쓴다" % SECRET_A
        hit = check.find_masked([pair(text)], check.mask_secrets(text))
        self.assertEqual(hit[3], text)

    def test_star_only_or_short_quotes_are_not_accepted_when_they_cover_masked_text(self):
        text = "앞 %s 뒤" % SECRET_A
        masked = check.mask_secrets(text)
        star_run = masked[masked.index("*"):masked.rindex("*") + 1].split(" ")[-1]
        for quote in (star_run, "*", "** 뒤", "앞 *"):
            self.assertIsNone(check.find_masked([pair(text)], quote), quote)

    def test_same_shaped_secrets_in_different_places_are_ambiguous(self):
        text = "정한 대로 %s 로 한다. 정한 대로 %s 로 한다." % (SECRET_A, SECRET_B)
        quote = "정한 대로 %s 로 한다." % check.mask_secrets(SECRET_A)
        self.assertIsNone(check.find_masked([pair(text)], quote))
        self.assertIsNone(check.find_masked([pair("정한 대로 %s 로 한다." % SECRET_A), pair("정한 대로 %s 로 한다." % SECRET_B)], quote))

    def test_quote_without_masked_text_behaves_as_before(self):
        text = "평문 결정 하나. 평문 결정 하나."
        self.assertEqual(check.find_masked([pair(text)], "평문 결정 하나.", 1)[1], 10)
        self.assertEqual(check.find_masked([pair(text)], "평문 결정 하나.", 0, 5)[1], 0)
        self.assertIsNone(check.find_masked([pair(text)], "없는 말입니다"))


class UsersShareIt(Base):
    def unit(self, text, uuid="u1"):
        return {"uuid": uuid, "role": "user", "ts": "2026-10-12T01:00:00Z", "start": 0, "end": len(text)}

    def test_locate_sends_ambiguous_quotes_to_the_mismatch_path(self):
        text = "정한 대로 %s 로 한다. 정한 대로 %s 로 한다." % (SECRET_A, SECRET_B)
        message(self.con, "u1", "user", text)
        quote = "정한 대로 %s 로 한다." % check.mask_secrets(SECRET_A)
        a, b, exact, saved = extract.locate(self.con, self.unit(text), quote)
        self.assertFalse(exact)
        self.assertEqual((a, b), (0, len(text)))
        self.assertEqual(saved, quote)

    def test_locate_unique_masked_quote_still_exact(self):
        text = "결정: %s 로 한다" % SECRET_A
        message(self.con, "u1", "user", text)
        a, b, exact, saved = extract.locate(self.con, self.unit(text), check.mask_secrets(text))
        self.assertEqual((a, b, exact, saved), (0, len(text), True, text))

    def test_verify_owner_quote_counts_originals_across_messages(self):
        for uuid, secret in (("u1", SECRET_A), ("u2", SECRET_B)):
            message(self.con, uuid, "user", "결정: %s 로 한다" % secret)
        quote = check.mask_secrets("결정: %s 로 한다" % SECRET_A)
        msgs = rows.owner_messages(self.con, self.c, uuid="u1") + rows.owner_messages(self.con, self.c, uuid="u2")
        self.assertIsNone(rows.match_owner_quote(msgs, quote, masked=True))
        found = rows.match_owner_quote(msgs[:1], quote, masked=True)
        self.assertEqual((found["uuid"], found["quote"]), ("u1", "결정: %s 로 한다" % SECRET_A))
        for bad in ("****", "*", "************************"):
            self.assertIsNone(rows.match_owner_quote(msgs[:1], bad, masked=True), bad)

    def test_owner_quote_in_window_spans_all_window_messages(self):
        for uuid, secret in (("u1", SECRET_A), ("u2", SECRET_B)):
            message(self.con, uuid, "user", "결정: %s 로 한다" % secret)
        quote = check.mask_secrets("결정: %s 로 한다" % SECRET_A)
        win = [dict(uuid="u1", role="user"), dict(uuid="u2", role="user")]
        self.assertIsNone(review.owner_quote_in_window(self.con, self.c, quote, win))
        self.assertTrue(review.owner_quote_in_window(self.con, self.c, quote, win[:1]))

    def test_unmasked_verification_is_unchanged(self):
        message(self.con, "u1", "user", "문서는 폴더에 둔다")
        ok = rows.verify_owner_quote(self.con, self.c, "문서는 폴더에", uuid="u1")
        self.assertTrue(ok["ok"])
        self.assertFalse(rows.verify_owner_quote(self.con, self.c, "없는 말입니다", uuid="u1")["ok"])
        message(self.con, "u2", "user", "문서는 %s" % SECRET_A)
        stars = check.mask_secrets("문서는 %s" % SECRET_A)
        self.assertFalse(rows.verify_owner_quote(self.con, self.c, stars, uuid="u2")["ok"])  # 가리지 않은 경로는 별표를 원문으로 보지 않는다

    def test_original_quote_searches_from_the_piece_offset(self):
        text = "정한 대로 %s 로 한다. 정한 대로 %s 로 한다." % (SECRET_A, SECRET_B)
        m = {"text": text}
        quote = "정한 대로 %s 로 한다." % check.mask_secrets(SECRET_A)
        self.assertEqual(review._original_quote(m, quote, 0), quote)  # 모양이 같은 두 자리 — 못 정하면 모델이 준 그대로
        second = text.index("정한 대로", 5)
        self.assertEqual(review._original_quote(m, quote, second), "정한 대로 %s 로 한다." % SECRET_B)  # offset 뒤에는 한 곳뿐
        unique = "첫째 말씀 %s 로 한다." % SECRET_A
        m2 = {"text": unique + " 둘째 말씀 %s 로 한다." % SECRET_B}
        self.assertEqual(review._original_quote(m2, check.mask_secrets(unique), 0), unique)
        self.assertEqual(review._original_quote(m, "", 5), text[5:205])
