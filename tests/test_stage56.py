"""기록 체계 단위 시험: 로컬 원본·가져오기 · 지식 발행 · 백업·복원 · POLICY 사본 · 대화 검색(시험 틀).
모델·노션 호출은 전부 가짜. 실제 POLICY.md·노션·~/.claude 를 건드리지 않는다."""
import tests  # 공통 기본 저장 경로 격리: brain 모듈보다 먼저 불러온다.
import io
import sqlite3
from contextlib import closing
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_record import Base, line, write_tr  # noqa: E402
from brain.record import backup, hooks, importer, local, notion, policy, send, worker  # noqa: E402
from brain.record.claude import ClaudeError, limit_hit  # noqa: E402
from brain.record.db import connect, meta_get, meta_set  # noqa: E402
from brain import conv, t4  # noqa: E402

P1 = "11111111-1111-1111-1111-111111111111"
P2 = "22222222-2222-2222-2222-222222222222"
P3 = "33333333-3333-3333-3333-333333333333"


def U(pid):
    return "https://app.notion.com/p/" + pid.replace("-", "")


class TLocal(Base):
    def test_ids_continue_and_duplicates(self):
        local.create(self.con, "decision", {"제목": "a", "근거": "g"}, display_id="DEC-30")
        did, new = local.create(self.con, "decision", {"제목": "b", "근거": "g", "기록 키": "k"})
        self.assertEqual((did, new), ("DEC-31", True))
        self.assertEqual(local.create(self.con, "decision", {"제목": "b2", "근거": "g", "기록 키": "k"}), ("DEC-31", False))
        self.assertEqual(local.create(self.con, "todo", {"제목": "t", "근거": "g"})[0], "TSK-1")
        self.assertEqual(local.create(self.con, "knowledge", {"제목": "n", "근거": "g", "검증": "초안"})[0], "KNW-1")
        local.update(self.con, "DEC-31", {"상태": "유효", "검토": "확인 필요"})
        r = local.get(self.con, "DEC-31")
        self.assertEqual((r["status"], r["review"]), ("유효", "확인 필요"))

    def test_relay_multi_matches_by_args(self):
        items = [(notion.T_QUERY, {"data": {"v": 1}}), (notion.T_QUERY, {"data": {"v": 2}})]
        fake = {"calls": [{"name": notion.T_QUERY, "input": {"data": {"v": 2}}, "result": "B", "is_error": False}],
                "cost": 0.01, "denials": []}
        with mock.patch.object(notion, "run_notion_multi", return_value=fake):
            out = notion.relay_multi(self.c, items, [])
        self.assertIsInstance(out[0], notion.NotionError)  # 안 된 호출은 그 자리만 실패
        self.assertEqual(out[1]["result"], "B")

    def test_unpersist_reads_saved_tool_result(self):
        home = Path(self.tmp)
        cwd = "/example/claude-cwd"
        saved = home / ".claude/projects/-example-claude-cwd/session/tool-results"
        saved.mkdir(parents=True)
        f = saved / "toolu_x.json"
        with open(f, "w") as fh:
            json.dump([{"type": "text", "text": json.dumps({"results": [{"a": 1}], "has_more": True, "next_cursor": "c2"})}], fh)
        with mock.patch.object(notion, "CWD", cwd), mock.patch.object(Path, "home", return_value=home):
            d = notion.jresult("<persisted-output>\nOutput too large (57.3KB). Full output saved to: %s\n\nPreview" % f)
        self.assertEqual((len(d["results"]), d["next_cursor"]), (1, "c2"))
        # 모델이 커서를 못 보고 멈춰도 남은 쪽은 커서로 이어 읽는다
        first = [{"name": notion.T_QUERY, "input": {}, "result": json.dumps({"results": [{"url": U(P1)}], "has_more": True,
                                                                            "next_cursor": "c2"}), "is_error": False}]
        with mock.patch.object(notion, "relay", return_value=first), \
                mock.patch.object(notion, "read_view_page", return_value=([{"url": U(P2)}], False, None)) as rp:
            rows, complete = notion.read_view(self.c, "view://x", [], page_size=100)
        self.assertEqual((len(rows), complete), (2, True))
        rp.assert_called_once()


class TImport(Base):
    def data(self):
        return {"decision": ([{"url": U(P1), "표시 ID": "30", "제목": "레포 [결정.md:1](http://결정.md:1)", "근거": "\\~/x",
                               "대체한 결정": json.dumps([U(P2)]), "결정자": '["오너"]', "상태": "유효", "마지막 편집": "t", "출처": "정산"},
                              {"url": U(P2), "표시 ID": "12", "제목": "옛", "상태": "대체됨", "근거": "g", "출처": "옮기기"},
                              {"url": U(P3), "표시 ID": "13", "제목": "[시험] x", "근거": "g", "출처": "옮기기"}], True),
                "todo": ([{"url": U("44444444-4444-4444-4444-444444444444"), "표시 ID": "5", "제목": "할", "근거": "q",
                           "관련 결정": json.dumps([U(P1), U(P3)]), "출처": "옮기기", "기록 키": "dupkey"},
                          {"url": U("66666666-6666-6666-6666-666666666666"), "표시 ID": "6", "제목": "할2", "근거": "q",
                           "출처": "옮기기", "기록 키": "dupkey"}], True),
                "knowledge": ([{"url": U("55555555-5555-5555-5555-555555555555"), "표시 ID": "7", "제목": "조사", "종류": "조사",
                                "근거": "z", "출처": "옮기기"},
                               {"url": U("77777777-7777-7777-7777-777777777777"), "표시 ID": "8", "제목": "til", "종류": "TIL", "근거": "z"}], True)}

    def test_import_plan_apply_verify(self):
        data = self.data()
        keep, skipped, idmap = importer.plan(data)
        self.assertEqual(skipped, {"시험": 1, "지식 다른 종류": 1})
        self.assertEqual([importer.need_body(r) for r in keep["decision"]], [True, False])  # 옮기기 행은 본문 안 받음
        st = importer.apply(self.con, keep, idmap, {P1: "본문 인용 전문"})
        self.assertEqual((st["rows"], len(st["dangling"]), st["dup_keys"]), (5, 1, 1))  # [시험] 행으로 가는 관계 1 · 겹친 기록 키 1
        rep = importer.verify(self.con, data, keep, idmap)
        self.assertTrue(rep["ok"], rep)
        p = json.loads(self.con.execute("SELECT props FROM records WHERE page_id='DEC-30'").fetchone()[0])
        self.assertEqual((p["제목"], p["근거"], p["대체한 결정"], p["결정자"]), ("레포 결정.md:1", "~/x", ["DEC-12"], ["오너"]))
        self.assertEqual(local.get(self.con, "DEC-30")["body"], "본문 인용 전문")
        self.assertEqual(local.get(self.con, "KNW-7")["db"], "note")
        self.assertEqual(json.loads(local.get(self.con, "TSK-5")["props"])["관련 결정"], ["DEC-30", "notion:" + P3.replace("-", "")])
        # 새 행 번호는 가져온 번호 다음
        self.assertEqual(local.create(self.con, "decision", {"제목": "새", "근거": "g"})[0], "DEC-31")
        # 대조가 틀린 걸 잡는다
        self.con.execute("UPDATE records SET props=? WHERE page_id='DEC-12'", (json.dumps({"제목": "바뀜"}),))
        self.assertFalse(importer.verify(self.con, data, keep, idmap)["ok"])


class TPublish(Base):
    def test_only_verified_publishable_knowledge_goes_to_notion(self):
        a, _ = local.create(self.con, "knowledge", {"제목": "초안", "종류": "TIL", "검증": "초안", "근거": "g"})
        b, _ = local.create(self.con, "knowledge", {"제목": "조사", "종류": "조사", "검증": "검증됨", "근거": "g"})
        c_, _ = local.create(self.con, "knowledge", {"제목": "트슈 codex 로 확인", "종류": "트러블슈팅", "검증": "검증됨", "근거": "g",
                                                     "증상": "s", "원인": "c", "포착 경로": ["정산"]}, body="본문")
        n = send.publish_verified(self.con, self.c)
        self.assertEqual(n["대기"], 1)
        q = dict(self.con.execute("SELECT * FROM queue").fetchone())
        self.assertEqual(q["req_key"], "pub:" + c_)
        pl = json.loads(q["payload"])
        self.assertNotIn("포착 경로", pl["props"])  # 노션 지식 DB 에 없는 칸은 안 보냄
        self.assertNotRegex(json.dumps(pl, ensure_ascii=False).lower(), "codex")  # 쓰기 직전 검사(단어)
        out = [{"id": "aaaaaaaa-0000-0000-0000-000000000001", "key": "pub:" + c_, "properties": {}}]
        with mock.patch.object(send, "create_pages", return_value=out):
            send.send_creates(self.con, self.c, [])
        self.assertEqual(local.get(self.con, c_)["notion_page_id"], "aaaaaaaa-0000-0000-0000-000000000001")
        self.assertEqual(send.publish_verified(self.con, self.c)["대기"], 0)  # 다시 안 보냄


class TBackup(Base):
    def _fill(self):
        local.create(self.con, "decision", {"제목": "결정 하나", "근거": "세션 S1 · 메시지 u1 · 인용", "상태": "유효"},
                     body="원문 인용 전문", display_id="DEC-1")
        local.create(self.con, "decision", {"제목": "번복", "근거": "세션 S1 · u2", "대체한 결정": ["DEC-1"]}, display_id="DEC-2")
        local.create(self.con, "todo", {"제목": "할 일", "근거": "u3", "관련 결정": ["DEC-1"]}, display_id="TSK-1")

    def test_make_restore_verify(self):
        self._fill()
        d, man = backup.make(self.con, self.c, day="2026-10-12")
        self.assertEqual(man["counts"], {"decision": 2, "todo": 1})
        self.assertTrue(os.path.exists(os.path.join(d, "records.json")))
        self.assertTrue(os.path.exists(os.path.join(d, "record.db")))
        tgt = os.path.join(self.tmp, "restore.db")
        con2, n = backup.restore_local(d, tgt)
        self.assertEqual(n, 3)
        rep = backup.verify(d, con2)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual((rep["relations"], rep["relations_ok"], rep["evidence_ok"], rep["bodies_ok"]), (2, 2, 3, 1))
        with self.assertRaises(FileExistsError):
            backup.restore_local(d, tgt)  # 덮어쓰지 않음
        # 복원본이 틀리면 잡는다
        con2.execute("UPDATE records SET body='x' WHERE page_id='DEC-2'")
        con2.execute("DELETE FROM records WHERE page_id='DEC-1'")
        rep = backup.verify(d, con2)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["missing"], ["DEC-1"])
        self.assertTrue(rep["relations_dangling"])

    def test_make_builds_json_and_db_from_one_snapshot(self):
        self._fill()
        live = self.con

        class Proxy:
            def __getattr__(self, name):
                return getattr(live, name)

            def backup(self, dst):
                local.create(live, "todo", {"제목": "백업 도중 추가", "근거": "u9"}, display_id="TSK-9")
                live.backup(dst)

        d, _ = backup.make(Proxy(), self.c, day="2026-10-12")
        with closing(sqlite3.connect(os.path.join(d, "record.db"))) as db:
            in_db = {r[0] for r in db.execute("SELECT page_id FROM records")}
        in_json = {r["page_id"] for rows in backup.load(d)["dbs"].values() for r in rows}
        self.assertEqual(in_json, in_db)
        self.assertIn("TSK-9", in_json)

    def test_interrupted_remake_keeps_previous_generation_whole(self):
        self._fill()
        d, _ = backup.make(self.con, self.c, day="2026-10-12")
        before = {n: open(os.path.join(d, n), "rb").read() for n in os.listdir(d)}
        local.create(self.con, "todo", {"제목": "새 할 일", "근거": "u4"}, display_id="TSK-2")
        with mock.patch.object(backup.json, "dump", side_effect=OSError("중단")):
            with self.assertRaises(OSError):
                backup.make(self.con, self.c, day="2026-10-12")
        self.assertEqual({n: open(os.path.join(d, n), "rb").read() for n in os.listdir(d)}, before)
        self.assertEqual(os.listdir(backup.bdir(self.c)), ["2026-10-12"])
        d2, _ = backup.make(self.con, self.c, day="2026-10-12")
        self.assertEqual(d2, d)
        self.assertEqual(backup.load(d)["counts"], {"decision": 2, "todo": 2})
        self.assertEqual(os.listdir(backup.bdir(self.c)), ["2026-10-12"])

    def test_damaged_backup_is_refused_and_old_format_still_restores(self):
        self._fill()
        d, _ = backup.make(self.con, self.c, day="2026-10-12")
        snap = backup.load(d)
        snap["dbs"]["todo"].pop()
        with open(os.path.join(d, "records.json"), "w", encoding="utf-8") as f:
            json.dump(snap, f, ensure_ascii=False)
        self.assertEqual(backup.check_manifest(d)[0], "불일치")
        with self.assertRaisesRegex(ValueError, "명세"):
            backup.restore_local(d, os.path.join(self.tmp, "bad.db"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "bad.db")))
        # 옛 형식(명세 없음)은 복원되고 지문 없음을 알린다
        d, _ = backup.make(self.con, self.c, day="2026-10-13")
        os.remove(os.path.join(d, "manifest.json"))
        con2, n = backup.restore_local(d, os.path.join(self.tmp, "old.db"))
        self.assertEqual(n, 3)
        rep = backup.verify(d, con2)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["fingerprint"], "없음")

    def test_verify_catches_extra_rows_and_deleted_history_both_ways(self):
        self._fill()
        self.con.execute("INSERT INTO notion_deleted(page_id,db,title,props,deleted_at,last_seen) VALUES('n1','decision','t','{}','a','b')")
        d, _ = backup.make(self.con, self.c, day="2026-10-12")
        con2, _ = backup.restore_local(d, os.path.join(self.tmp, "r.db"))
        self.assertTrue(backup.verify(d, con2)["ok"])
        local.create(con2, "todo", {"제목": "복원본에만", "근거": "u"}, display_id="TSK-7")
        con2.execute("DELETE FROM notion_deleted")
        con2.execute("INSERT INTO notion_deleted(page_id,db,title,props,deleted_at,last_seen) VALUES('n2','decision','t','{}','a','b')")
        rep = backup.verify(d, con2)
        self.assertFalse(rep["ok"])
        self.assertEqual((rep["extra"], rep["deleted_missing"], rep["deleted_extra"]), (["TSK-7"], ["n1"], ["n2"]))

    def test_backup_folder_has_three_files_and_db_opens_alone(self):
        self._fill()
        d, _ = backup.make(self.con, self.c, day="2026-10-12")
        self.assertEqual(sorted(os.listdir(d)), ["manifest.json", "record.db", "records.json"])
        with closing(sqlite3.connect(os.path.join(d, "record.db"))) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM records").fetchone()[0], 3)
        self.assertEqual(sorted(os.listdir(d)), ["manifest.json", "record.db", "records.json"])

    def test_previous_generation_survives_failed_make_after_crash_mid_publish(self):
        self._fill()
        d, _ = backup.make(self.con, self.c, day="2026-10-12")
        root = backup.bdir(self.c)
        hidden = os.path.join(root, ".2026-10-12.old-crash")
        os.makedirs(hidden)
        os.rename(d, os.path.join(hidden, "prev"))  # 공개 도중 죽어 날짜 폴더가 없다
        old = time.time() - 7200
        os.utime(hidden, (old, old))
        with mock.patch.object(backup.json, "dump", side_effect=OSError("중단")):
            with self.assertRaises(OSError):
                backup.make(self.con, self.c, day="2026-10-12")
        self.assertTrue(os.path.exists(os.path.join(hidden, "prev", "records.json")))
        backup.make(self.con, self.c, day="2026-10-12")  # 성공한 뒤에야 낡은 작업 폴더를 지운다
        self.assertEqual(os.listdir(root), ["2026-10-12"])

    def test_empty_or_broken_manifest_is_refused_with_reason(self):
        self._fill()
        d, _ = backup.make(self.con, self.c, day="2026-10-12")
        for text in ("", "{깨짐", "[]"):
            with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
                f.write(text)
            status, problems = backup.check_manifest(d)
            self.assertEqual(status, "손상")
            self.assertIn("manifest.json", problems[0])
            with self.assertRaisesRegex(ValueError, "manifest.json"):
                backup.restore_local(d, os.path.join(self.tmp, "m.db"))
        with open(os.path.join(d, "records.json"), "w", encoding="utf-8") as f:
            f.write("")
        with self.assertRaisesRegex(ValueError, "records.json"):
            backup.restore_local(d, os.path.join(self.tmp, "m.db"))
        self.assertFalse(backup.verify(d, self.con)["ok"])

    def test_prune_keeps_daily_weekly_monthly(self):
        root = os.path.join(self.tmp, "bk")
        import datetime
        d0 = datetime.date(2026, 10, 12)
        for i in range(120):
            os.makedirs(os.path.join(root, (d0 - datetime.timedelta(days=i)).isoformat()))
        os.makedirs(os.path.join(root, "not-a-day"))
        keep, gone = backup.prune(root, 7, 5, 12)
        self.assertIn("2026-10-12", keep)
        self.assertIn("2026-10-06", keep)  # 최근 7일
        self.assertEqual(len(gone), 120 - len(keep))
        self.assertTrue(os.path.isdir(os.path.join(root, "not-a-day")))  # 날짜 폴더만 지움
        months = {k[:7] for k in keep}
        self.assertGreaterEqual(len(months), 4)  # 120일 → 달마다 하나씩 남음
        self.assertLessEqual(len(keep), 7 + 5 + 12)

    def test_restored_record_db_resumes_interrupted_publish(self):
        """노션 발행 도중(보냄) 멈춘 SQLite 를 백업에서 되살려도 이어서 완료 — 기록 키로 확인."""
        did, _ = local.create(self.con, "knowledge", {"제목": "트슈", "종류": "트러블슈팅", "검증": "검증됨", "근거": "g"})
        send.publish_verified(self.con, self.c)
        self.con.execute("UPDATE queue SET status='보냄', sent_at='2026-10-12T00:00:00Z'")
        d, _ = backup.make(self.con, self.c, day="2026-10-12")
        import shutil
        os.makedirs(os.path.join(self.tmp, "r"))
        shutil.copy(os.path.join(d, "record.db"), os.path.join(self.tmp, "r", "record.db"))
        con2 = connect(os.path.join(self.tmp, "r", "record.db"))
        N = "44444444-4444-4444-4444-444444444444"
        with mock.patch.object(send, "rows_by_keys", return_value=[{"url": U(N), "기록 키": "pub:" + did}]):
            send.mark_stale_sent(con2, self.c)
            send.resolve_uncertain(con2, self.c, [], wait=0)
        self.assertEqual(con2.execute("SELECT status FROM queue").fetchone()[0], "완료")
        self.assertEqual(local.get(con2, did)["notion_page_id"], N)


class TPolicy(Base):
    def setUp(self):
        super().setUp()
        self.pol = os.path.join(self.tmp, "POLICY.md")
        with open(self.pol, "w") as f:
            f.write("# 정책\n\n## 1\n문단 하나.\n\n```\n코드\n\n안\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n## 2\n검토는 codex 가 한다. 다음 문장.\n")
        self.c["policy"] = {"enabled": True, "path": self.pol, "chunk_chars": 20, "own_write_slack_sec": 60}

    def test_split_md_respects_fence_and_table(self):
        text = open(self.pol).read()
        parts = policy.split_md(text, 20)
        self.assertEqual("\n\n".join(parts).replace("\n", ""), text.replace("\n", ""))
        for p in parts:
            self.assertEqual(p.count("```") % 2, 0)  # 코드 블록이 조각을 넘지 않음
        self.assertTrue(any("| a | b |" in p and "| 1 | 2 |" in p for p in parts))

    def test_build_word_rule_and_header(self):
        text, sha = policy.source(self.c)
        ok, props, chunks, flags, miss = policy.build(self.c, text, sha)
        self.assertTrue(ok, miss)
        body = "\n".join(chunks)
        self.assertNotRegex(body.lower(), "codex|코덱스")
        self.assertIn("(요약)", body)
        self.assertIn("AI 관리 — 원본은", body)
        self.assertEqual(props["원문 생략"], "__YES__")
        self.assertIn("단어", props["원문 생략 사유"])
        self.assertEqual(props["종류"], "정책 사본(POLICY)")

    def test_publish_then_owner_edit_review_then_release(self):
        calls = []

        def fake_relay(c, tool, args, paginate=False, cost_box=None):
            calls.append((tool, args.get("command")))
            return [{"result": "{}", "is_error": False}]
        page = {"edited": "2000-01-01T00:00:00.000Z", "props": {"검토": "없음"}}
        with open(self.c["allowlist"], "a") as f:
            f.write(P1 + "\n")
        ids = send.allow_ids(self.con, self.c)
        with mock.patch.object(policy, "create_pages", return_value=[{"id": P1}]) as cp, \
                mock.patch.object(policy, "relay", fake_relay), mock.patch.object(policy, "update_page") as up, \
                mock.patch("brain.record.notion.fetch_page", side_effect=lambda *a, **k: page):
            r = policy.run(self.con, self.c, ids, [])
            cp.assert_called_once()
            self.assertTrue(all(cmd == "insert_content" for _, cmd in calls))
            self.assertEqual(len(calls), r["chunks"] - 1)
            self.assertEqual(policy.run(self.con, self.c, ids, []), {"same": r["published"]})  # 원본 그대로 → 호출 0
            # 원본이 바뀜 + 노션 사본이 작업자 쓰기 뒤에 고쳐져 있음 → 덮지 않고 확인 필요
            with open(self.pol, "a") as f:
                f.write("\n## 3\n원본이 바뀜\n")
            page["edited"] = "2099-01-01T00:00:00.000Z"
            n0 = len(calls)
            r = policy.run(self.con, self.c, ids, [])
            self.assertEqual(r["review"], "올림")
            self.assertEqual(up.call_args[0][2]["검토"], "확인 필요")
            page["props"] = {"검토": "확인 필요"}
            self.assertEqual(policy.run(self.con, self.c, ids, [])["review"], "대기(덮지 않음)")
            self.assertEqual(len(calls), n0)  # 덮지 않았다
            # 오너가 검토를 내림 → 재확인 간격이 지난 뒤 원본으로 덮음(본문 교체부터)
            page["props"] = {"검토": "없음"}
            meta_set(self.con, "policy_review_sent", "2000-01-01T00:00:00.000Z")
            r = policy.run(self.con, self.c, ids, [])
            self.assertIn("published", r)
            self.assertEqual(calls[n0][1], "replace_content")

    def test_interrupted_publish_restarts(self):
        n = {"i": 0}

        def flaky(c, tool, args, paginate=False, cost_box=None):
            n["i"] += 1
            if n["i"] == 2:
                raise notion.NotionError("노션 호출 실패", "시간 초과", uncertain=True)
            return [{"result": "{}", "is_error": False}]
        with open(self.c["allowlist"], "a") as f:
            f.write(P1 + "\n")
        with mock.patch.object(policy, "create_pages", return_value=[{"id": P1}]), \
                mock.patch.object(policy, "relay", flaky), mock.patch.object(policy, "update_page"), \
                mock.patch("brain.record.notion.fetch_page", return_value={"edited": None, "props": {}}):
            with self.assertRaises(notion.NotionError):
                policy.run(self.con, self.c, send.allow_ids(self.con, self.c), [])
            self.assertTrue(meta_get(self.con, "policy_progress"))
            r = policy.run(self.con, self.c, send.allow_ids(self.con, self.c), [])
        self.assertIn("published", r)
        self.assertIsNone(meta_get(self.con, "policy_progress"))

    def test_secret_blocks_publish(self):
        with open(self.pol, "a") as f:
            f.write("\nkey ghp_" + "a" * 36 + "\n")
        with mock.patch.object(policy, "create_pages") as cp:
            r = policy.run(self.con, self.c, send.allow_ids(self.con, self.c), [])
        cp.assert_not_called()
        self.assertIn("error", r)


class TCopies(Base):
    def test_mask_contacts(self):
        t = "연락: hong.gil@example.com · 010-1234-5678 · +82 10 9876 5432\n주소: 서울특별시 강남구 테헤란로 123\n- github.com/RootToApex"
        m, n = policy.mask_contacts(t)
        self.assertNotIn("example.com", m)
        self.assertNotIn("1234-5678", m)
        self.assertNotIn("테헤란로", m)
        self.assertIn("github.com/RootToApex", m)  # 공개 링크는 둠
        self.assertGreaterEqual(n, 4)

    def test_specs_and_report_masked_build(self):
        d = os.path.join(self.tmp, "blog", "초안")
        os.makedirs(d)
        with open(os.path.join(d, "글1.md"), "w") as f:
            f.write("# 글\n본문\n")
        r = os.path.join(self.tmp, "r.md")
        with open(r, "w") as f:
            f.write("# 보고서\n메일 a.b@c.com · 전화 010-1111-2222\n")
        c = dict(self.c, policy={"enabled": False}, blog={"enabled": True, "globs": [os.path.join(self.tmp, "blog", "*", "*.md")]},
                 report={"enabled": True, "files": [r]})
        sp = policy.specs(c)
        self.assertEqual([x["key"] for x in sp], ["blog:글1", "report:r"])
        self.assertTrue(sp[0]["draft"])
        text, sha = policy.source(c, sp[1])
        ok, props, chunks, flags, miss = policy.build(c, text, sha, sp[1])
        self.assertTrue(ok, miss)
        body = "\n".join(chunks)
        self.assertNotIn("a.b@c.com", body)
        self.assertNotIn("1111-2222", body)
        self.assertEqual((props["종류"], props["기록 키"]), ("보고서", "report:r"))
        ok, props, chunks, flags, miss = policy.build(c, *policy.source(c, sp[0]), sp[0])
        self.assertEqual((props["종류"], props["검증"]), ("블로그 글", "초안"))
        self.assertEqual(len(policy.pending(self.con, c)), 2)


class TReview(Base):
    def test_judge_and_missed(self):
        from brain.record import review
        write_tr(self.tmp, "a.jsonl", [line("a1", "assistant", "빌드 실패. 원인은 캐시 경로. 고쳤다."),
                                       line("u1", "user", "앞으로 캐시는 /tmp 말고 홈 아래로 해"),
                                       line("u2", "user", "ㅋㅋ")])
        self.collect_all()
        good, _ = local.create(self.con, "knowledge", {"제목": "빌드 실패", "종류": "트러블슈팅", "검증": "초안",
                                                       "근거": "세션 S1 · 메시지 a1 · 10-12", "증상": "빌드 실패", "원인": "캐시 경로"})
        bad, _ = local.create(self.con, "knowledge", {"제목": "지어냄", "종류": "TIL", "검증": "초안", "근거": "세션 S1 · 메시지 a1"})
        local.create(self.con, "knowledge", {"제목": "조사", "종류": "조사", "검증": "초안", "근거": "g"})  # 판정 대상 아님
        seen = {}

        def fake(prompt, schema, model, timeout, **k):
            seen.setdefault(id(schema), 0)
            seen[id(schema)] += 1
            if schema is review.JUDGE_SCHEMA:
                self.assertIn("★근거", prompt)
                return {"results": [{"id": good, "verdict": "검증됨", "reason": "원문 일치"},
                                    {"id": bad, "verdict": "반려", "reason": "원문에 없음"}]}, {"cost": 0.001}
            self.assertIn("[o1", prompt)
            return {"results": [{"msg": "o1", "missed": True, "kind": "결정", "title": "캐시는 홈 아래", "content": "c",
                                 "quote": "앞으로 캐시는"}, {"msg": "o2", "missed": False}]}, {"cost": 0.001}
        msgs = [dict(r) for r in self.con.execute("SELECT * FROM messages WHERE role='user' ORDER BY ts")]
        with mock.patch.object(review, "run_extract", fake):
            st = review.judge_notes(self.con, self.c, [])
            mi = review.find_missed(self.con, self.c, [], msgs=msgs)
        self.assertEqual((st["검증됨"], st["반려"], st["want"]), (1, 1, 2))
        self.assertEqual(local.get(self.con, good)["status"], "검증됨")
        b = json.loads(local.get(self.con, bad)["props"])
        self.assertEqual((b["검증"], b["검토"]), ("반려", "확인 필요"))  # 반려는 상태도 반려
        self.assertIn("원문에 없음", b["주간 검토 판정"])
        self.assertEqual(mi["missed"], 1)
        r = self.con.execute("SELECT props FROM records WHERE record_key LIKE 'miss:%'").fetchone()
        p = json.loads(r[0])
        self.assertEqual((p["상태"], p["검토"], p["포착 경로"]), ("미확정", "확인 필요", ["주간 검토"]))
        # 검증된 트러블슈팅은 노션 발행 대기열로
        self.assertEqual(send.publish_verified(self.con, self.c)["대기"], 1)


class TConv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        d = os.path.join(self.tmp, "p")
        os.makedirs(d)
        self.f1 = os.path.join(d, "s1.jsonl")
        self.f2 = os.path.join(d, "s2.jsonl")
        with open(self.f1, "w") as f:
            f.write(line("u1", "user", "폴더 이름은 Demotool 로 하자", ts="2026-10-01T00:00:00Z", sid="S1"))
            f.write(line("a1", "assistant", "네 Demotool 로 바꾸겠습니다. " + "긴 설명 " * 600, ts="2026-10-01T00:01:00Z", sid="S1"))
            f.write(json.dumps({"type": "user", "uuid": "t1", "sessionId": "S1", "timestamp": "2026-10-01T00:02:00Z",
                                "message": {"content": [{"type": "tool_result", "tool_use_id": "x", "content": "폴더 이름 도구 출력"}]}}) + "\n")
            f.write(line("u2", "user", "점심 메뉴 얘기", ts="2026-10-01T00:03:00Z", sid="S1"))
        with open(self.f2, "w") as f:  # 재개 세션 — 같은 UUID 복사
            f.write(line("u1", "user", "폴더 이름은 Demotool 로 하자", ts="2026-10-01T00:00:00Z", sid="S2"))
            f.write(line("u3", "user", "옛날 얘기 폴더", ts="2026-08-01T00:00:00Z", sid="S2"))
        self.out = os.path.join(self.tmp, "conv")
        now = time.mktime(time.strptime("2026-10-12", "%Y-%m-%d"))
        self.meta = conv.build(days=30, out_dir=self.out, files=[self.f1, self.f2], now=now)

    def test_build_dedupes_and_splits(self):
        self.assertEqual(self.meta["messages"], 3)  # u1(한 번) a1 u2. 도구 결과·30일 밖 u3 제외
        self.assertGreater(self.meta["pieces"], 3)  # 긴 a1 은 2000자씩 조각
        self.assertTrue(self.meta["built_at"])

    def test_search_returns_location_and_index_time(self):
        cp = conv.Corpus(self.out)
        rs = conv.search("폴더 이름 뭐로 하기로 했지", 5, mode="bm25", corpus=cp)
        self.assertEqual(rs[0]["uuid"], "u1")
        self.assertEqual(len({r["uuid"] for r in rs}), len(rs))  # 메시지 단위(같은 UUID 조각 하나로)
        self.assertEqual((rs[0]["file"], rs[0]["line"], rs[0]["session_id"]), (self.f1, 1, "S1"))
        self.assertEqual(rs[0]["indexed_at"], self.meta["built_at"])
        self.assertIn("메시지 u1", conv.fmt(rs[0]))
        # 임베딩 없으면 hybrid 도 BM25 로 폴백(via 로 보임)
        self.assertEqual(conv.search("폴더", 3, mode="hybrid", corpus=cp)[0]["via"], "bm25")

    def test_hybrid_uses_vectors_when_present(self):
        cp = conv.Corpus(self.out)

        def emb(texts):
            return [[1.0, 0.0] if "점심" in t else [0.0, 1.0] for t in texts]
        conv.embed_sync(cp, cfg={"embed": {"model": "fake", "max_chars": 2000}}, embed_fn=emb)
        cp = conv.Corpus(self.out)  # 벡터는 새 세대로 공개된다
        rs = conv.search("밥", 3, mode="vec", corpus=cp, cfg={"embed": {"topn": 10}}, qvec=[1.0, 0.0])
        self.assertEqual(rs[0]["uuid"], "u2")
        e = conv.estimate(cp)
        self.assertEqual(e["need"], 0)

    def test_rg_and_keywords(self):
        self.assertEqual(conv.keywords("노션 승인 훅 왜 뺐지"), ["노션", "승인"])
        self.assertEqual(conv.keywords("폴더 이름 뭐로 하기로 했지"), ["폴더", "이름"])
        output = []
        for path in (self.f1, self.f2):
            with open(path, 'rb') as source:
                output.extend(os.fsencode(path) + b':' + str(n).encode() + b':' + raw
                              for n, raw in enumerate(source, 1))
        process = mock.Mock(stdout=io.BytesIO(b''.join(output)))
        with mock.patch.object(conv, 'rg_binary', return_value=(['rg'], None)), \
             mock.patch.object(conv.subprocess, 'Popen', return_value=process):
            rs = conv.rg_search("폴더 이름", 5, files=[self.f1, self.f2], since_iso="2026-09-12T00:00:00")
        self.assertEqual(rs[0]["uuid"], "u1")
        self.assertNotIn("t1", [r["uuid"] for r in rs])  # 도구 결과는 메시지가 아님
        self.assertNotIn("u3", [r["uuid"] for r in rs])  # 기준 시각 밖

    def test_t4_window_judge(self):
        cp = conv.Corpus(self.out)
        gw = t4.gold_windows([{"gold": ["u1"]}], cp)
        q = {"gold": ["u1"], "answer_rx": "Demotool"}
        pos, loose, win = t4._hit_conv(q, [{"uuid": "a1", "session_id": "S1", "ts": "2026-10-01T00:01:00Z", "text": "Demotool"}], gw)
        self.assertEqual((pos, loose, win), (None, True, 1))
        pos, loose, win = t4._hit_conv(q, [{"uuid": "u2", "session_id": "S1", "ts": "2026-10-01T03:00:00Z", "text": ""}], gw)
        self.assertEqual((pos, win), (None, None))


class TRecordIndex(Base):
    def test_record_chunks_and_hook_knowledge(self):
        local.create(self.con, "decision", {"제목": "폴더 새 이름 = Demotool", "상태": "유효", "내용": "폴더 이름은 Demotool",
                                            "축": "ACME", "근거": "g"}, display_id="DEC-30")
        local.create(self.con, "knowledge", {"제목": "backend 함정 모음", "종류": "조사", "근거 상세": "ALTER 없이 컬럼 유실",
                                             "근거": "g"})
        cfgp = os.path.join(self.tmp, "rc.json")
        with open(cfgp, "w") as f:
            json.dump({"db": self.c["db"]}, f)
        from brain import indexer
        from brain.search import fmt, search
        with mock.patch.dict(os.environ, {"BRAIN_REC_CONFIG": cfgp}):
            ch = indexer.record_chunks({})
        self.assertEqual(len(ch), 2)
        rs = search("폴더 이름", 3, axis="기록", chunks=ch, cfg={"recency_days": 30, "recency_boost": 0.1}, mode="bm25")
        self.assertTrue(rs[0]["heading"].startswith("DEC-30"))
        self.assertIn("로컬 원본", fmt(rs[0]))
        hits = hooks.relevant(self.con, dict(self.c, inject_min_score=0.1), "ALTER 컬럼 유실 함정")
        self.assertTrue(any(h[0].startswith("KNW-") for h in hits))
        self.assertIn("로컬 원본 갱신", hooks.copy_time(self.con))


class TWorker56(Base):
    def setUp(self):
        super().setUp()
        self.c["since"] = "2026-10-01T00:00:00Z"
        self.c["night_hours"] = [0, 24]  # 시각과 무관하게 야간 일을 돌려 본다(시간대 조건은 test_record_fix_ops)

    def test_night_runs_github_backup_conv_without_notion_sync(self):
        with mock.patch("brain.record.github.sync_github", return_value={"실패": 0}) as gh, \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}), \
                mock.patch.object(send, "create_pages") as cp:
            r = worker.run(self.c)
        gh.assert_called_once()
        cp.assert_not_called()  # 결정·할 일은 노션으로 안 감
        self.assertTrue(os.path.exists(os.path.join(r["backup"]["dir"], "records.json")))
        self.assertEqual(r.get("model_calls"), 0)
        with mock.patch("brain.record.github.sync_github") as gh:
            worker.run(self.c)
        gh.assert_not_called()  # 하루 1회


class TSlim(Base):
    def _seg(self, lines):
        write_tr(self.tmp, "s.jsonl", lines)
        self.collect_all()
        return dict(self.con.execute("SELECT * FROM segments ORDER BY id DESC").fetchone())

    def test_no_owner_message_no_call(self):
        seg = self._seg([line("a1", "assistant", "진행 보고만 " * 50), line("a2", "assistant", "계속 " * 50)])
        from brain.record import extract
        with mock.patch.object(extract, "run_extract") as rx:
            k, m = extract.extract_segment(self.con, self.c, seg, mode="slim")
        rx.assert_not_called()
        self.assertEqual((k, m["calls"]), (0, 0))
        self.assertIn("모델 안 부름", self.con.execute("SELECT reason FROM segments WHERE id=?", (seg["id"],)).fetchone()[0])

    def test_slim_render_owner_plus_hub_tail_and_ts_path(self):
        from brain.record import extract
        hub = "앞부분 " * 500 + "폴더 이름을 Demotool 로 할까요?"
        fix = "빌드가 실패했다. 원인은 캐시 경로였다. 경로를 고쳤다."
        seg = self._seg([line("a0", "assistant", "조사 " * 300), line("a1", "assistant", hub), line("u1", "user", "해"),
                         line("a2", "assistant", fix)])
        body, idmap, owners = extract.render_slim(self.con, seg, 200)
        self.assertEqual(owners, 1)
        self.assertNotIn("조사 조사", body)  # 오너 말과 무관한 허브 응답은 안 넣음
        self.assertIn("Demotool", body)
        self.assertLess(len(body), 600)
        self.assertEqual([u["uuid"] for u, _ in extract.ts_units(self.con, seg)], ["a2"])
        prompts = []

        def fake(prompt, schema, model, timeout):
            prompts.append(schema)
            if schema is extract.SCHEMA_TS:
                return {"items": [{"kind": "지식", "msg": "t1", "quote": "원인은 캐시 경로였다", "speaker": "허브", "decider": "없음",
                                   "certainty": "제안", "axis": "전역", "title": "빌드 실패", "content": "c", "symptom": "빌드 실패",
                                   "cause": "캐시 경로", "fix": "경로 고침"},
                                  {"kind": "지식", "msg": "t1", "quote": "빌드가 실패했다", "speaker": "허브", "decider": "없음",
                                   "certainty": "제안", "axis": "전역", "title": "원인 없음", "content": "c", "symptom": "s",
                                   "cause": "", "fix": ""}], "unresolved": []}, {"cost": 0.001, "in_tokens": 10, "out_tokens": 5}
            mm = [k for k, v in idmap.items() if v["uuid"] == "u1"][0]
            pm = [k for k, v in idmap.items() if v["uuid"] == "a1"][0]
            return {"items": [{"kind": "결정", "msg": mm, "quote": "해", "proposal_msg": pm, "proposal_quote": "Demotool",
                               "speaker": "오너", "decider": "오너", "certainty": "승인", "axis": "ACME", "title": "폴더 이름",
                               "content": "Demotool"}], "unresolved": []}, {"cost": 0.002, "in_tokens": 20, "out_tokens": 7}
        with mock.patch.object(extract, "run_extract", fake):
            k, m = extract.extract_segment(self.con, dict(self.c, slim_hub_chars=200), seg, mode="slim")
        self.assertEqual((m["calls"], m["in_tokens"], k), (2, 30, 2))  # 원인 없는 트러블슈팅은 버림
        kinds = sorted(r[0] for r in self.con.execute("SELECT kind FROM candidates"))
        self.assertEqual(kinds, ["결정", "지식"])
        cd = dict(self.con.execute("SELECT * FROM candidates WHERE kind='결정'").fetchone())
        self.assertEqual((cd["src_uuid"], cd["proposal_uuid"]), ("u1", "a1"))


class TBudget(Base):
    def test_gate(self):
        from brain.record import usage
        c = dict(self.c, budget={"enabled": True, "five_hour_max": 60, "weekly_max": 85})
        with mock.patch.object(usage, "current", return_value={"f_pct": 61, "w_pct": 10, "src": "x"}):
            self.assertFalse(usage.gate(c)[0])
        with mock.patch.object(usage, "current", return_value={"f_pct": 20, "w_pct": 90, "src": "x"}):
            self.assertFalse(usage.gate(c)[0])
        with mock.patch.object(usage, "current", return_value={"f_pct": 20, "w_pct": 30, "src": "x"}):
            self.assertTrue(usage.gate(c)[0])
        with mock.patch.object(usage, "current", return_value=None), mock.patch.object(usage, "probe", return_value=None):
            self.assertFalse(usage.gate(c)[0])  # 모르면 막는다(값이 낡으면 probe, 그것도 안 되면 쉼)
            self.assertFalse(usage.gate(dict(c, budget=dict(c["budget"], probe_stale=False)))[0])  # probe 를 꺼도 모르면 막는다
        with mock.patch.object(usage, "current", return_value=None), \
                mock.patch.object(usage, "probe", return_value={"f_pct": 10, "w_pct": 20, "src": "직접 조회", "saved_at": 1}):
            self.assertTrue(usage.gate(c)[0])  # 낡았으면 probe 로 갱신해서 판단
        with mock.patch.object(usage, "current", return_value=None), \
                mock.patch.object(usage, "probe", return_value={"f_pct": 10, "w_pct": 90, "src": "직접 조회", "saved_at": 1}):
            self.assertFalse(usage.gate(c)[0])
        noon = time.mktime(time.strptime("2026-10-12 12:00", "%Y-%m-%d %H:%M"))
        night = time.mktime(time.strptime("2026-10-13 03:00", "%Y-%m-%d %H:%M"))
        with mock.patch.object(usage, "current", return_value={"f_pct": 20, "w_pct": 30, "src": "x"}):
            self.assertFalse(usage.gate(dict(c, retro=True), now=noon)[0])
            self.assertTrue(usage.gate(dict(c, retro=True), now=night)[0])

    def test_current_ignores_stale_and_reset(self):
        from brain.record import usage
        now = 2000000000
        d = os.path.join(self.tmp, "u.json")
        with open(d, "w") as f:
            json.dump({"f_pct": 50, "f_rst": now + 100, "w_pct": 30, "saved_at": now - 60}, f)
        with mock.patch.object(usage, "LAST", d), mock.patch.object(usage, "STATUSLINE", "/nonexistent"):
            self.assertEqual(usage.current(30, now)["f_pct"], 50)
            self.assertIsNone(usage.current(30, now + 200))  # 5시간 창 리셋 지남
            self.assertIsNone(usage.current(0.5, now))  # 오래됨

    def test_worker_skips_extraction_over_budget(self):
        from brain.record import usage
        c = dict(self.c, budget={"enabled": True, "five_hour_max": 60}, since="2026-10-01T00:00:00Z")
        p = write_tr(self.tmp, "a.jsonl", [line("u1", "user", "새 대화 " * 400)])
        os.utime(p, (time.time() - 3600, time.time() - 3600))
        with mock.patch.object(usage, "current", return_value={"f_pct": 75, "w_pct": 10, "src": "x"}), \
                mock.patch("brain.record.extract.run_extract") as rx:
            r = worker.run(c, no_sync=True)
        rx.assert_not_called()
        self.assertIn("사용량 예산", r["backlog"])
        self.assertEqual(self.con.execute("SELECT status FROM segments").fetchone()[0], "대기")

    def test_stream_rate_saved(self):
        from brain.record import claude
        d = os.path.join(self.tmp, "last.json")
        ev = json.dumps({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "unifiedWindows": {
            "five_hour": {"utilization": 0.15, "resetsAt": 1}, "seven_day": {"utilization": 0.37, "resetsAt": 2}}}})
        with mock.patch.object(claude, "RATE_FILE", d):
            final, rate = claude._stream(ev + "\n" + json.dumps({"type": "result", "x": 1}))
        self.assertEqual(final["x"], 1)
        self.assertEqual({k: json.load(open(d))[k] for k in ("f_pct", "w_pct")}, {"f_pct": 15, "w_pct": 37})


class TRetro(Base):
    def rate(self, w, f=0.1):
        return {"unifiedWindows": {"seven_day": {"utilization": w, "resetsAt": int(time.time()) + 86400}, "five_hour": {"utilization": f}}}

    def test_week_usage_and_cap(self):
        from brain.record import usage
        for k, w in (("live", 0.30), ("retro", 0.30), ("retro", 0.31), ("live", 0.31), ("retro", 0.33)):
            usage.log_call(self.con, k, self.rate(w))
        u = usage.week_usage(self.con, self.c)
        self.assertEqual((u["retro"]["calls"], u["retro"]["measured"]), (3, 3.0))  # 0.30→0.31(+1), 0.31→0.33(+2)
        self.assertEqual(u["live"]["measured"], 0.0)
        self.assertEqual(u["live"]["estimate"], 0.12)
        night = time.mktime(time.strptime("2026-10-13 03:00", "%Y-%m-%d %H:%M"))
        noon = time.mktime(time.strptime("2026-10-13 12:00", "%Y-%m-%d %H:%M"))
        c = dict(self.c, budget={"enabled": False}, retro_run={"weekly_cap_pct": 10})
        self.assertFalse(usage.retro_gate(self.con, c, now=noon)[0])
        self.assertTrue(usage.retro_gate(self.con, c, now=night)[0])
        c2 = dict(c, retro_run={"weekly_cap_pct": 2})
        self.assertIn("상한", usage.retro_gate(self.con, c2, now=night)[1])

    def test_worker_retro_waits_and_skips_no_owner(self):
        from brain.record import usage, status
        meta_set(self.con, "since", "2026-10-10T00:00:00Z")
        c = dict(self.c, since=None, retro_run={"since": "2026-09-01T00:00:00Z", "weekly_cap_pct": 10})
        p = write_tr(self.tmp, "old.jsonl", [line("o1", "user", "옛 결정 " * 300, ts="2026-09-05T00:00:00Z"),
                                             line("o2", "assistant", "옛 응답 " * 300, ts="2026-09-05T00:01:00Z")])
        q = write_tr(self.tmp, "hub.jsonl", [line("h1", "assistant", "허브만 " * 400, ts="2026-09-06T00:00:00Z")], proj="-Users-x-p2")
        for f in (p, q):
            os.utime(f, (time.time() - 3600, time.time() - 3600))
        calls = []

        def fake(*a, **k):
            calls.append(1)
            return {"items": [], "unresolved": []}, {"cost": 0, "in_tokens": 1, "out_tokens": 1}
        with mock.patch.object(usage, "retro_gate", return_value=(False, "소급은 밤(01~07시)에만")), \
                mock.patch("brain.record.extract.run_extract", fake):
            r = worker.run(c, no_sync=True)
        self.assertEqual(calls, [])
        self.assertGreaterEqual(r["retro_waiting"], 2)
        line_ = [x for x in status.summary_lines(self.con, c) if x.startswith("소급:")][0]
        self.assertIn("남은 구간", line_)
        with mock.patch.object(usage, "retro_gate", return_value=(True, "ok")), \
                mock.patch("brain.record.extract.run_extract", fake):
            worker.run(c, no_sync=True)
        segs = [json.loads(r[0]) for r in self.con.execute("SELECT units FROM segments")]
        with_owner = sum(1 for u in segs if any(x["role"] == "user" for x in u))
        self.assertEqual(len(calls), with_owner)  # 오너 말 있는 구간만 — 허브만 있는 구간은 모델 안 부름
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM segments WHERE reason LIKE '소급: 오너 발화 없음%'").fetchone()[0],
                         len(segs) - with_owner)
        self.assertGreater(len(segs) - with_owner, 0)
        self.assertEqual(self.con.execute("SELECT kind FROM usage_log").fetchone()[0], "retro")


class TLimit(unittest.TestCase):
    def test_session_limit_is_its_own_failure(self):
        with self.assertRaises(ClaudeError) as e:
            limit_hit({"terminal_reason": "api_error"}, '"text":"You\'ve hit your session limit · resets 6:10pm"')
        self.assertEqual(e.exception.kind, "사용 한도")
        limit_hit({"terminal_reason": "completed"}, "hit your session limit")  # 정상 종료면 문구가 있어도 무시


if __name__ == "__main__":
    unittest.main()


class TConvLocalSearch(unittest.TestCase):
    """기본 혼합 검색 · 교차 재정렬(섞기·실패 시 원래 순서)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        d = os.path.join(self.tmp, "p")
        os.makedirs(d)
        f = os.path.join(d, "s1.jsonl")
        with open(f, "w") as fh:
            fh.write(line("u1", "user", "폴더 이름은 Demotool 로 하자", ts="2026-10-01T00:00:00Z", sid="S1"))
            fh.write(line("u2", "user", "점심 메뉴 얘기", ts="2026-10-01T00:03:00Z", sid="S1"))
            fh.write(line("u3", "assistant", "folder naming decided: Demotool", ts="2026-10-01T00:05:00Z", sid="S1"))
            fh.write(line("u4", "assistant", "폴더 정리는 내일", ts="2026-10-01T00:06:00Z", sid="S1"))
        self.out = os.path.join(self.tmp, "conv")
        now = time.mktime(time.strptime("2026-10-12", "%Y-%m-%d"))
        conv.build(days=30, out_dir=self.out, files=[f], now=now)
        self.cp = conv.Corpus(self.out)
        self.cfg = {"embed": {"topn": 50}, "rerank": {"url": "http://127.0.0.1:9", "autostart": False}}

    def test_default_matches_hybrid(self):
        q = "폴더 이름 뭐로 하기로 했지"
        rs = conv.deep_search(q, 5, corpus=self.cp, cfg=self.cfg)
        base = conv.search(q, 5, mode="hybrid", corpus=self.cp, cfg=self.cfg)
        self.assertEqual(rs, base)

    def test_ce_rerank_blend_and_failure(self):
        rs = [{"uuid": "x%d" % i, "text": "t%d" % i, "role": "assistant", "via": "hybrid"} for i in range(4)]
        rs[3]["role"] = "user"

        def post(body):
            self.assertEqual(len(body["documents"]), 3)  # top=3 만 넘김
            return {"results": [{"index": 0, "relevance_score": -5.0}, {"index": 1, "relevance_score": 0.0},
                                {"index": 2, "relevance_score": 9.0}]}
        out = conv.ce_rerank("q", rs, self.cfg, top=3, post=post)
        # 섞기(k=10): x0 = 1/11+1/13 = x2 > x1 = 2/12 → 동점은 앞 단계 순서. 4번째(top 밖)는 뒤에 그대로
        self.assertEqual([r["uuid"] for r in out], ["x0", "x2", "x1", "x3"])
        self.assertTrue(out[0]["via"].endswith("+교차"))
        pure = conv.ce_rerank("q", rs, self.cfg, top=3, post=post, blend=False)
        self.assertEqual([r["uuid"] for r in pure][:3], ["x2", "x1", "x0"])

        def bad(body):
            raise OSError("연결 거부")
        self.assertIs(conv.ce_rerank("q", rs, self.cfg, top=3, post=bad), rs)
        self.assertIs(conv.ce_rerank("q", rs, self.cfg, top=3, post=lambda b: {"results": []}), rs)
        # 서버 없음 + autostart 끔 → 그대로
        self.assertIs(conv.ce_rerank("q", rs, self.cfg, top=3), rs)

    def test_deep_search_survives_no_model_no_server(self):
        rs = conv.deep_search("폴더 이름 뭐로 하기로 했지", 3, corpus=self.cp, cfg=self.cfg)
        self.assertEqual(rs[0]["uuid"], "u1")
