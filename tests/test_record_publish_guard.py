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

    def test_waiting_request_follows_the_current_row(self):
        self.enqueue_knowledge("KNW-1")
        local.update(self.con, "KNW-1", {"내용": "고친 내용"})
        (_, (page,)), = self.send()
        self.assertIn("고친 내용", page["content"])
        self.assertEqual(json.loads(self.queue()["payload"])["content"], page["content"])  # 결과 확인 때도 보낸 내용을 쓴다

    def test_withdrawn_rows_are_not_sent_and_return_when_verified_again(self):
        changes = {"반려": lambda: rows.reject_note(self.con, "KNW-1", "틀림"),
                   "초안": lambda: local.update(self.con, "KNW-1", {"검증": "초안"}),
                   "종류": lambda: local.update(self.con, "KNW-1", {"종류": "조사"}),
                   "이미 발행": lambda: self.con.execute("UPDATE records SET notion_page_id='x'")}
        for label, change in changes.items():
            with self.subTest(label), mock.patch("brain.record.usage.gate") as gate:
                self.con.execute("DELETE FROM queue")
                self.con.execute("DELETE FROM records")
                self.enqueue_knowledge("KNW-1")
                change()
                self.assertEqual(self.send(), [])
                gate.assert_not_called()
                row = self.queue()
                self.assertEqual((row["status"], row["attempts"], row["last_error"]), ("노션 제외", 0, send.NOT_CURRENT))
        self.con.execute("UPDATE records SET notion_page_id=NULL")
        self.assertEqual(send.publish_verified(self.con, self.c)["대기"], 1)
        self.assertEqual(len(self.send()), 1)

    def test_rejection_between_batches_stops_the_next_batch(self):
        self.c["notion_batch"] = 1
        self.enqueue_knowledge("KNW-1")
        self.enqueue_knowledge("KNW-2")
        sent = []

        def create(c, ds, pages, cost_box):
            sent.append(pages[0]["properties"]["기록 키"])
            with tx(self.con):
                rows.reject_note(self.con, "KNW-2", "보내는 사이 반려")
            return [{"id": PAGE, "key": sent[-1], "properties": {}}]
        self.send(create=create)
        self.assertEqual(sent, ["pub:KNW-1"])
        self.assertEqual(self.queue("pub:KNW-2")["status"], "노션 제외")

    def test_request_in_flight_stays_for_result_check(self):
        self.enqueue_knowledge("KNW-1")
        for status in ("보냄", "결과 미확인"):
            with self.subTest(status):
                self.con.execute("UPDATE queue SET status=?", (status,))
                local.update(self.con, "KNW-1", {"검증": "검증됨"})
                ok, msg = rows.reject_note(self.con, "KNW-1", "틀림")
                self.assertTrue(ok)
                self.assertIn("노션 전송 결과를 기다리는 중", msg)
                self.assertEqual(self.send(), [])
                self.assertEqual(self.queue()["status"], status)
        url = "https://app.notion.com/p/" + PAGE.replace("-", "")
        with mock.patch.object(send, "rows_by_keys", return_value=[{"url": url, "기록 키": "pub:KNW-1"}]):
            send.resolve_uncertain(self.con, self.c, [], wait=0)
        self.assertEqual((self.queue()["status"], local.get(self.con, "KNW-1")["notion_page_id"]), ("완료", PAGE))
