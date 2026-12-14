import tests  # 기본 저장 경로 격리
import json
import os
from unittest import mock

from brain import llm
from brain.record import check, claude, search_text
from tests.test_record import Base

# 누가 봐도 가짜인 값
FAKE_TOKEN = "ghp_" + "A" * 36
FAKE_PW = "api_key = " + "0123456789abcdef" * 2


class MaskSecrets(Base):
    def test_mask_keeps_length_and_whitespace_and_leaves_plain_text(self):
        text = "앞 %s 중간\n%s\n뒤 평문 그대로" % (FAKE_TOKEN, FAKE_PW)
        masked = check.mask_secrets(text)
        self.assertEqual(len(masked), len(text))
        self.assertEqual([i for i, ch in enumerate(masked) if ch.isspace()],
                         [i for i, ch in enumerate(text) if ch.isspace()])
        self.assertEqual(check.find_secrets(masked), [])
        self.assertTrue(masked.endswith("뒤 평문 그대로"))
        self.assertEqual(check.mask_secrets("비밀 없음"), "비밀 없음")
        self.assertEqual(check.mask_secrets(""), "")
        self.assertIsNone(check.mask_secrets(None))

    def test_extract_runner_sends_masked_prompt(self):
        sent = []

        def fake_run(cmd, prompt, timeout):
            sent.append(prompt)
            raise claude.ClaudeError("시험", "호출 막음")

        prompt = "맥락 전용 셸 출력: %s\n사용자: %s" % (FAKE_TOKEN, FAKE_PW)
        with mock.patch.object(claude, "_run", fake_run), self.assertRaises(claude.ClaudeError):
            claude.run_extract(prompt, {}, "haiku", 5)
        self.assertEqual(len(sent[0]), len(prompt))
        self.assertEqual(check.find_secrets(sent[0]), [])
        self.assertNotIn(FAKE_TOKEN, sent[0])

    def test_llm_call_sends_masked_prompt(self):
        seen = []

        def fake_run(cmd, input=None, **kw):
            seen.append(input)
            return mock.Mock(stdout=json.dumps({"type": "result", "result": "[]"}), stderr="", returncode=0)

        prompt = "$ env\nTOKEN=%s\n%s" % (FAKE_TOKEN, FAKE_PW)
        with mock.patch.object(llm.subprocess, "run", fake_run), \
                mock.patch.object(claude, "CWD", os.path.join(self.tmp, "cwd")), \
                mock.patch("brain.record.usage.guard_call"), mock.patch("brain.record.usage.record_call"):
            llm.call_claude(prompt, c={"llm_extract": True})
        self.assertEqual(len(seen[0]), len(prompt))
        self.assertEqual(check.find_secrets(seen[0]), [])

    def test_search_text_prompt_masks_secret_before_json_escaping(self):
        source = 'password="%s"' % ("0123456789abcdef" * 2)
        with mock.patch.object(search_text, "source", return_value=source):
            prompt = search_text.prompt_for([{"display_id": "D1"}])
        self.assertNotIn("0123456789abcdef", prompt)
        self.assertIn("D1", prompt)
