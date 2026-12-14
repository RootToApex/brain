import json
from unittest import mock

from tests.test_record import Base
from brain.record import notion

VIEW = "view://x"


def page(n, more=False, cursor=None, **over):
    return json.dumps(dict({"results": [{"url": "https://app.notion.com/p/%032x" % n, "기록 키": "k"}],
                            "has_more": more, "next_cursor": cursor}, **over), ensure_ascii=False)


def call(args, result, is_error=False):
    return {"name": notion.T_QUERY, "input": args, "result": result, "is_error": is_error}


class TReadView(Base):
    def read(self, calls, direct=()):
        """calls = 모델이 한 번에 이어 부른 호출, direct = 그 뒤 커서로 직접 이어 읽을 때의 응답."""
        runs = [calls] + [[call(notion.view_args(VIEW, 50, cur), text)] for cur, text in direct]
        with mock.patch.object(notion, "run_notion", side_effect=[
                {"calls": c, "cost": 0, "denials": []} for c in runs]) as run:
            out = notion.read_view(self.c, VIEW, [])
        self.assertEqual(run.call_count, len(runs))
        return out

    def test_pages_must_continue_from_the_previous_cursor(self):
        first = call(notion.view_args(VIEW, 50), page(1, True, "c2"))
        for label, args in (("다른 보기", notion.view_args("view://other", 50, "c2")),
                            ("다른 커서", notion.view_args(VIEW, 50, "c9")),
                            ("커서 없음", notion.view_args(VIEW, 50))):
            with self.subTest(label):
                rows, complete = self.read([first, call(args, page(9))], [("c2", page(2, True, "c3")), ("c3", page(3))])
                self.assertEqual([int(r["url"][-32:], 16) for r in rows], [1, 2, 3])
                self.assertTrue(complete)

    def test_matching_chain_needs_no_extra_call(self):
        rows, complete = self.read([call(notion.view_args(VIEW, 50), page(1, True, "c2")),
                                    call(notion.view_args(VIEW, 50, "c2"), page(2))])
        self.assertEqual((len(rows), complete), (2, True))

    def test_response_without_required_fields_is_not_an_empty_view(self):
        for text in ("{}", "[]", '{"results": []}', page(1, results=None), page(1, results=["행"]), page(1, "false"),
                     page(1, True), page(1, True, 3)):
            with self.subTest(text), self.assertRaisesRegex(notion.NotionError, "응답 형식 오류"):
                self.read([call(notion.view_args(VIEW, 50), text)])
