"""로컬 md → 노션 사본: 허용 목록·오너 편집·연락처 가림. 노션은 전부 가짜."""
import os
from unittest import mock

from tests.test_record import Base
from brain.record import notion, policy, send
from brain.record.db import meta_get, meta_set

PAGE = "11111111-1111-1111-1111-111111111111"
OLD, LATER = "2000-01-01T00:00:00.000Z", "2099-01-01T00:00:00.000Z"


class CopyBase(Base):
    def setUp(self):
        super().setUp()
        self.path = os.path.join(self.tmp, "POLICY.md")
        self.source("첫 문단\n\n둘째 문단\n")
        self.c["policy"] = {"enabled": True, "path": self.path, "chunk_chars": 5}
        self.page = {"edited": OLD, "props": {"검토": "없음"}}
        self.writes = []
        self.fail_at = None
        for target, name, fake in ((policy, "create_pages", self.create), (policy, "relay", self.relay),
                                   (policy, "update_page", self.update), (notion, "fetch_page", self.fetch)):
            p = mock.patch.object(target, name, fake)
            p.start()
            self.addCleanup(p.stop)

    def source(self, text):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)

    def wrote(self, what):
        self.writes.append(what)
        if self.fail_at == len(self.writes):
            raise notion.NotionError("노션 호출 실패", "시간 초과", uncertain=True)

    def create(self, c, ds, pages, cost_box=None):
        self.wrote("create")
        return [{"id": PAGE}]

    def relay(self, c, tool, args, paginate=False, cost_box=None):
        self.wrote(args["command"])
        return [{"result": "{}", "is_error": False}]

    def update(self, c, pid, props, cost_box=None):
        self.wrote("review" if props.get("검토") else "props")

    def fetch(self, c, pid, cost_box=None):
        return dict(self.page)

    def run_copy(self):
        return policy.run(self.con, self.c, send.allow_ids(self.con, self.c), [])

    def publish(self):
        self.assertIn("published", self.run_copy())
        self.writes.clear()


class TCopyAllowlist(CopyBase):
    def test_no_write_before_the_allowlist_check(self):
        self.publish()
        self.source("바뀐 원본\n")
        self.page["edited"] = LATER
        ds = self.c["notion"]["knowledge_ds"]
        for label, ids in (("페이지 빠짐", {ds.replace("-", "")}), ("자료 모음 빠짐", {PAGE.replace("-", "")})):
            with self.subTest(label), mock.patch.object(notion, "fetch_page", side_effect=self.fetch) as fetch:
                self.assertIn("대상 거부", policy.run(self.con, self.c, ids, [])["error"])
                self.assertEqual(self.writes, [])
                fetch.assert_not_called()
        self.assertIsNone(meta_get(self.con, "policy_review_sent"))
