"""대화 수집·대화 색인이 새 발화를 잃거나 사라진 발화를 남기지 않는지 본다."""
import tests
import json
import os
from unittest import mock

from brain import conv
from brain.record import collect, worker
from tests.test_record import Base, SINCE, line, write_tr


class CollectOnce(Base):
    def test_worker_collects_with_start_time_and_error_count_when_semantic_tick_is_on(self):
        write_tr(self.tmp, "a.jsonl", [line("old", "user", "기준보다 옛 말", ts="2026-09-01T00:00:00Z"),
                                       "깨진 줄\n", line("new", "user", "기준 뒤의 말")])
        c = dict(self.c, since=SINCE, retro_run={"enabled": False}, semantic_tick=True, night_hours=[0, 0],
                 semantic_dir=os.path.join(self.tmp, "conv"))
        with mock.patch("brain.load_config", return_value={"embed": {"model": "fake"}}), \
                mock.patch("brain.embed.ollama_embed", side_effect=lambda ts, *a, **k: [[1, 0] for _ in ts]):
            res = worker.run(c, send=False)
        self.assertNotIn("record_vectors_error", res)
        self.assertEqual((res["new_messages"], res["parse_errors"]), (1, 1))
        self.assertEqual([r["uuid"] for r in self.con.execute("SELECT uuid FROM messages")], ["new"])
