"""로컬 md → 노션 사본: 허용 목록·오너 편집·연락처 가림. 노션은 전부 가짜."""
import os
import time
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


class TCopyOwnerEdit(CopyBase):
    def last_write(self):
        return meta_get(self.con, "policy_last_write")

    def plus(self, seconds):
        """마지막 작업자 쓰기에서 seconds 뒤의 노션 편집 시각."""
        import datetime
        t = datetime.datetime.strptime(self.last_write(), "%Y-%m-%dT%H:%M:%S.%fZ") + datetime.timedelta(seconds=seconds)
        return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def interrupted(self):
        """둘째 조각을 쓰다 끊긴 게시."""
        self.fail_at = 2
        with self.assertRaises(notion.NotionError):
            self.run_copy()
        self.fail_at = None
        self.writes.clear()
        self.assertTrue(meta_get(self.con, "policy_progress"))

    def test_edit_soon_after_publish_is_kept(self):
        self.publish()
        self.source("바뀐 원본\n")
        self.page["edited"] = self.plus(0.5)
        self.assertEqual(self.run_copy()["review"], "올림")
        self.assertEqual(self.writes, ["review"])

    def test_own_write_is_not_an_owner_edit(self):
        self.publish()
        self.source("바뀐 원본\n")
        self.page["edited"] = self.plus(-2)
        self.assertIn("published", self.run_copy())

    def test_edit_before_resume_is_kept(self):
        self.interrupted()
        self.page["edited"] = self.plus(60)
        self.assertEqual(self.run_copy()["review"], "올림")
        self.assertEqual(self.run_copy()["review"], "대기(덮지 않음)")
        self.assertEqual(self.writes, ["review"])
        self.assertEqual(policy.pending(self.con, self.c), [])  # 검토를 기다리는 동안 회차마다 다시 잡지 않는다

    def test_resume_without_edit_republishes_from_the_start(self):
        self.interrupted()
        self.page["edited"] = self.plus(-1)  # 끊긴 쓰기가 노션에는 반영된 경우
        self.assertIn("published", self.run_copy())
        self.assertEqual(self.writes[0], "replace_content")

    def test_recovered_page_edited_before_resume_is_kept(self):
        self.fail_at = 1
        with self.assertRaises(notion.NotionError):
            self.run_copy()
        self.fail_at = None
        self.writes.clear()
        self.page["edited"] = self.plus(60)
        found = [{"기록 키": policy.KEY, "url": "https://app.notion.com/p/" + PAGE.replace("-", "")}]
        with mock.patch.object(notion, "rows_by_keys", return_value=found):
            self.assertEqual(self.run_copy()["review"], "올림")
        self.assertEqual(self.writes, ["review"])

    def test_page_without_a_recorded_write_goes_to_review(self):
        self.publish()
        self.source("바뀐 원본\n")
        self.con.execute("DELETE FROM meta WHERE k='policy_last_write'")
        self.assertEqual(self.run_copy()["review"], "올림")

    def test_unreadable_edit_time_does_not_overwrite(self):
        self.publish()
        self.source("바뀐 원본\n")
        for edited in (None, "", "어제"):
            self.page["edited"] = edited
            with self.subTest(edited), self.assertRaisesRegex(notion.NotionError, "편집 시각"):
                self.run_copy()
        self.assertEqual(self.writes, [])

    def reviewed(self):
        self.publish()
        self.source("바뀐 원본\n")
        self.page["edited"] = LATER
        self.run_copy()
        self.writes.clear()
        meta_set(self.con, "policy_review_sent", OLD)

    def test_only_an_explicit_release_allows_overwrite(self):
        self.reviewed()
        for props in ({}, {"검토": None}, {"검토": ""}, {"검토": "모르는 값"}):
            with self.subTest(props):
                self.page["props"] = props
                self.con.execute("DELETE FROM meta WHERE k='policy_review_checked'")
                self.assertIn("검토 값을 확인할 수 없음", self.run_copy()["error"])
                self.assertEqual(self.writes, [])
                self.assertTrue(meta_get(self.con, "policy_review_sent"))
        self.page["props"] = {"검토": "없음"}
        self.con.execute("DELETE FROM meta WHERE k='policy_review_checked'")
        self.assertIn("published", self.run_copy())

    def test_release_survives_a_failed_republish(self):
        self.reviewed()
        self.page["props"] = {"검토": "없음"}
        with mock.patch.object(policy, "relay", side_effect=notion.NotionError("노션 호출 실패", "사용량 예산")), \
                self.assertRaises(notion.NotionError):
            self.run_copy()
        self.assertIn("published", self.run_copy())

    def test_failed_review_mark_is_tried_again(self):
        self.publish()
        self.source("바뀐 원본\n")
        self.page["edited"] = self.plus(0.5)
        self.fail_at = 1
        with self.assertRaises(notion.NotionError):
            self.run_copy()
        self.fail_at = None
        self.assertEqual(self.run_copy()["review"], "올림")
        self.assertEqual(self.writes, ["review", "review"])


class TMaskAddress(CopyBase):
    LEFT = ("테헤란로", "123", "101동", "202호", "래미안", "역삼동", "강남", "3층")

    def masked(self, text):
        out = policy.mask_contacts(text)[0]
        for part in self.LEFT:
            self.assertNotIn(part, out)
        self.assertIn("[주소 가림]", out)
        return out

    def test_table_cells_are_masked_whole(self):
        road = "서울특별시 강남구 테헤란로 123, 래미안 101동 202호 (역삼동)"
        out = self.masked("| 항목 | 내용 |\n|---|---|\n| 이름 | 홍길동 |\n| **주소** | %s |\n| 학력 | 어느대학교 |\n" % road)
        for kept in ("이름", "홍길동", "학력", "어느대학교", "주소"):
            self.assertIn(kept, out)
        out = self.masked("| 이름 | 주소 | 학력 |\n|:--|:-:|--:|\n| 홍길동 | 강남 래미안 | 어느대학교 |\n")  # 열 머리
        self.assertIn("| 홍길동 | [주소 가림] | 어느대학교 |", out)
        out = self.masked("| 주소 | %s |\n|---|---|\n| 학력 | 어느대학교 |\n" % road)  # 첫 쌍이 머리행 자리에 있는 표
        self.assertIn("| 학력 | 어느대학교 |", out)
        self.masked("| 구분 | 값 |\n|---|---|\n| 주소 | 서울 강남 |\n| | 래미안 101동 202호 |\n")  # 다음 행으로 이어짐
        self.masked("| 구분 | 값 | 상세 |\n|---|---|---|\n| Address | 서울 강남 | 래미안 3층 |\n")
        self.masked("이름 | 홍길동\n주소 | 강남 래미안 3층")  # 구분선 없는 표

    def test_multi_line_fields_are_masked_whole(self):
        for text in ("주소: 서울 강남구\n테헤란로 123\n래미안 101동 202호\n전화: 없음",
                     "- **주소:** 서울 강남\n  래미안 3층\n- 전화: 없음",
                     "- 거주지 주소(자택):\n  - 서울 강남\n  - 래미안 3층\n- 전화: 없음",
                     "이름: 홍길동 / 주소: 강남 래미안 3층\n전화: 없음"):
            with self.subTest(text):
                self.assertIn("전화: 없음", self.masked(text))

    def test_detail_after_an_unlabeled_address_is_masked(self):
        out = self.masked("사는 곳은 서울특별시 강남구 테헤란로 123, 래미안 1차 101동 202호 (역삼동) 입니다. 그 밖에 101동 202호")
        self.assertIn("입니다. 그 밖에", out)

    def test_phone_numbers_of_every_kind_are_masked(self):
        for tel in ("02-123-4567", "02-1234-5678", "031-123-4567", "(02) 123-4567", "02)123-4567", "02.123.4567", "02 123 4567",
                    "070-1234-5678", "0505-123-4567", "050-1234-5678", "080-123-4567", "+82-2-123-4567", "+82 70-1234-5678",
                    "+82 (0)2-123-4567", "0212345678", "0311234567", "(010) 1234-5678", "+82 10 1234 5678"):
            with self.subTest(tel):
                self.assertEqual(policy.mask_contacts("전화 %s 입니다" % tel), ("전화 [전화 가림] 입니다", 1))
                self.assertEqual(policy.mask_contacts("| 전화 | %s |" % tel), ("| 전화 | [전화 가림] |", 1))
        self.assertEqual(policy.mask_contacts("(02-123-4567, 070-1234-5678)"), ("([전화 가림], [전화 가림])", 2))

    def test_unlabeled_addresses_are_masked_whole(self):
        for place in ("서울 강남구 테헤란로 123", "서울시 강남구 테헤란로 123", "서울특별시 강남구 테헤란로 123", "강남구 테헤란로 123",
                      "서울 강남구 역삼동 123-4", "서울 강남구 역삼동 테헤란로 123", "서울 강남구 테헤란로 12길 34", "서울 중구 을지로 3가 45",
                      "서울 성동구 성수동2가 12-3번지", "부산 해운대구 센텀중앙로 9999", "세종특별자치시 한누리대로 9999", "세종시 한누리대로 9999",
                      "경기 양평군 양평읍 중앙로 9999", "경북 안동시 풍천면 도청대로 9999", "경기도 양평군 용문면 다문리 123",
                      "경기도 양평군 용문면 다문리 산 12-3", "경기도 성남시 분당구 정자일로 9999", "성남시 분당구 정자일로 999번길 99",
                      "서울 마포구 월드컵북로 9999 101동 1202호", "서울 마포구 상암동 101동 1202호", "서울 강남구 테헤란로 123,101동 202호",
                      "서울 강남구 테헤란로 123, 래미안 1차 101동 202호 (역삼동)"):
            with self.subTest(place):
                self.assertEqual(policy.mask_contacts("집은 %s 입니다" % place), ("집은 [주소 가림] 입니다", 1))
        self.assertEqual(policy.mask_contacts("강남구 테헤란로 123에서"), ("[주소 가림]에서", 1))

    def test_numbers_that_are_not_contacts_are_kept(self):
        for text in ("2026-12-25", "2024.02.1234", "2026-02-1234-5678", "203.0.113.10", "0.02-0.031", "0.0212345678", "02:30-04:40",
                     "ABC-3987 02-12", "1027-1234-5678", "070건 처리", "a0212345678f", "전략으로 3배", "시간대로 2배", "서울 회사 기준으로 3",
                     "다시 처음으로 3", "동시 작업을 병렬로 3", "연구 자료를 새로 2", "강남구 기준으로 3", "강남구 매장별로 3곳",
                     "서울 강남구 활동 12건", "중구 관리 3", "세종 기준으로 3", "강남구 새로 2026-12-25", "강남구 새로 3,000"):
            with self.subTest(text):
                self.assertEqual(policy.mask_contacts(text), (text, 0))

    def test_long_text_is_masked_quickly(self):
        for piece in ("가", "0", "02-", "서울 강남구 ", "강남구 테헤란로 ", "가나시 다라구 ", "풍천면 "):
            with self.subTest(piece):
                start = time.perf_counter()
                policy.mask_contacts(piece * (100_000 // len(piece)))
                self.assertLess(time.perf_counter() - start, 5)

    def test_other_uses_of_the_word_are_kept(self):
        text = "- 배송 주소 검증\n- 주소 검색 API 응답 시간\n| 기능 | 설명 |\n|---|---|\n| 주소록 | 연락처 12건 |\n"
        self.assertEqual(policy.mask_contacts(text), (text, 0))

    def test_unknown_range_holds_the_copy_without_leaking(self):
        path = os.path.join(self.tmp, "sample.md")
        for text in ("## 주소\n\n강남 래미안\n", "주소:\n\n강남 래미안\n", "<tr><td>주소</td><td>강남 래미안</td></tr>",
                     "| 항목 | 내용 |\n|---|---|\n| 주소 | |\n\n강남 래미안\n"):
            with self.subTest(text):
                self.con.execute("DELETE FROM meta")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                spec = policy.pcfg(self.c, {"key": "report:r", "path": path, "kind": "보고서", "axis": "notes", "title": "보고서",
                                            "record_key": "report:r", "mask_contacts": True})
                out = policy.run(self.con, self.c, send.allow_ids(self.con, self.c), [], spec=spec)
                self.assertIn("주소 가림 범위", out["error"])
                self.assertNotIn("래미안", out["error"])
                self.assertIn("rejected", policy.run(self.con, self.c, send.allow_ids(self.con, self.c), [], spec=spec))
        self.assertEqual(self.writes, [])
