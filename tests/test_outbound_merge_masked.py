import tests  # 기본 저장 경로 격리
import json
from pathlib import Path
from unittest import mock

from brain import maintain
from tests.test_record import Base

TOKEN = "gh" + "p_" + "A" * 36


class MergeMasked(Base):
    def test_merge_report_tells_to_copy_masked_values_from_the_original(self):
        doc = Path(self.tmp) / "메모.md"
        doc.write_text("메모 %s 끝" % TOKEN, encoding="utf-8")
        plain = Path(self.tmp) / "평문.md"
        plain.write_text("평문 메모", encoding="utf-8")
        cfg = dict(merge_max_chars=10000, merges_per_week=5, merge_batch=5)

        def run(path):
            m = dict(key="k", name="n", dirs=["d"], members=[dict(path=str(path), mtime="", type="")], merged=None, status="pending")
            budget = mock.Mock(ask=mock.Mock(return_value=json.dumps([{"id": "m1", "merged": "합친 문안 ****"}])))
            maintain.run_merges([m], budget, cfg, set(), {str(path): dict(path=str(path), mtime=0)})
            return m

        self.assertTrue(run(doc)["masked"])
        self.assertFalse(run(plain)["masked"])
