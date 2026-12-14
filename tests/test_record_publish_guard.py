"""노션 발행 직전 확인: 무엇을·지금 어떤 내용으로·어디로 보내나."""
import json
from unittest import mock

from tests.test_record import Base
from brain.record import local, notion, rows, send
from brain.record.db import tx

PAGE = "11111111-1111-1111-1111-111111111111"


class TPublishGuard(Base):
    def queue(self, key="pub:KNW-1"):
        return self.con.execute("SELECT * FROM queue WHERE req_key=?", (key,)).fetchone()

    def send(self, **over):
        """노션 생성만 가짜로 바꿔 한 회차 보낸다. → 실제로 나가려던 페이지 목록(호출마다)."""
        sent = []

        def create(c, ds, pages, cost_box):
            sent.append((ds, pages))
            return [{"id": PAGE, "key": p["properties"]["기록 키"], "properties": {}} for p in pages]
        with mock.patch.object(send, "create_pages", side_effect=over.get("create", create)):
            send.send_creates(self.con, self.c, [])
        return sent

    def old_request(self, db, key="old"):
        self.con.execute("""INSERT INTO queue(req_key,op,db,target,payload,status,created_at,updated_at)
          VALUES(?,'create',?,?,?,'대기','t','t')""",
                         (key, db, self.c["notion"][db + "_ds"],
                          json.dumps({"props": {"제목": "옛 요청", "기록 키": key, "축": "전역"}, "content": "본문"})))

    def test_only_knowledge_publish_requests_leave(self):
        self.enqueue_knowledge("KNW-1")
        for db in ("decision", "todo", "knowledge"):
            self.old_request(db, "old-" + db)
        (_, pages), = self.send()
        self.assertEqual([p["properties"]["기록 키"] for p in pages], ["pub:KNW-1"])
        for db in ("decision", "todo", "knowledge"):
            row = self.queue("old-" + db)
            self.assertEqual((row["status"], row["attempts"]), ("노션 제외", 0))
            self.assertIn("지식 발행 요청이 아님", row["last_error"])
            self.assertIn("지식 발행 요청이 아님", send.retry_blocked_create(self.con, self.c, row["id"], "다시"))
            self.assertEqual(self.queue("old-" + db)["status"], "노션 제외")
