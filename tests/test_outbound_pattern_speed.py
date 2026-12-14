import tests  # 기본 저장 경로 격리
import time

from brain.record import check
from tests.test_record import Base


class Speed(Base):
    def test_patterns_stay_fast_on_long_runs(self):
        samples = [" " * 100000, "a" * 100000, "\n" * 100000, "0" * 100000,
                   "비번" + " " * 100000, "키" + " " * 100000, "토큰" + " " * 100000, "비번 " * 30000, "a=" * 50000]
        for name, rx in check._SECRET_RX:
            for sample in samples:
                started = time.time()
                rx.search(sample)
                self.assertLess(time.time() - started, 1.0, (name, sample[:6]))
        started = time.time()
        check.mask_secrets("비번 " + " " * 100000 + "x")
        self.assertLess(time.time() - started, 1.0)

    def test_korean_keyword_assignments_are_still_caught(self):
        for text in ("비번: hunter2abc", "비밀번호는 abc12345", "비밀번호  은  :  abc12345", "토큰 = abcdef1234567890",
                     "API 키: AKz8x9y0zzzzzz", "키 : abcdef1234567890", "토큰은 : abcdef1234567890"):
            self.assertTrue(check.find_secrets(text), text)
