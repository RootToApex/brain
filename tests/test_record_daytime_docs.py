import datetime
import os
from unittest import mock

from brain import indexer, maintain, text
from brain.record import cfg, semantic, worker
from brain.record.__main__ import _worker_exit_code
from brain.record.db import meta_get
from tests.test_record import Base


class DaytimeDocuments(Base):
    def setUp(self):
        super().setUp()
        self.c.update(llm_extract=False, night_hours=[1, 6])
        self.c.pop("daytime_docs", None)
        self.c.pop("daytime_docs_max_sec", None)
        self.noon = datetime.datetime(2026, 11, 28, 12).timestamp()
        self.clock = self.start_patch(mock.patch("time.time", return_value=self.noon))
        self.start_patch(mock.patch("time.monotonic", return_value=1000))
        self.start_patch(mock.patch("brain.load_config", return_value={}))
        self.start_patch(mock.patch.object(indexer, "DATA", self.tmp))
        self.build = self.start_patch(mock.patch.object(indexer, "build", return_value={"chunks": 5}))
        self.embed_documents = indexer.embed_documents
        self.embed = self.start_patch(mock.patch.object(indexer, "embed_documents", return_value={"pending": 2}))

    def start_patch(self, patch):
        self.addCleanup(patch.stop)
        return patch.start()

    def run_worker(self, **kwargs):
        return worker.run(self.c, send=False, **kwargs)

    def state(self):
        return self.con.execute("SELECT * FROM worker_state WHERE stage=?", (worker.DAYTIME_DOCS_STAGE,)).fetchone()

    def test_old_settings_default_to_one_build_and_one_bounded_drain(self):
        with mock.patch("brain.record.load_config", return_value={"record": {}}), \
                mock.patch.dict(os.environ, {"BRAIN_REC_CONFIG": ""}):
            defaults = cfg()
        self.assertTrue(defaults["daytime_docs"])
        self.assertEqual(defaults["daytime_docs_max_sec"], 90)
        result = self.run_worker()
        conf = {"record": self.c}
        self.build.assert_called_once_with(conf, daytime=True, record_db=self.c["db"])
        self.embed.assert_called_once_with(conf, all_pending=True, deadline=1090, daytime=True)
        self.assertEqual(result["daytime_docs"], {"index": {"chunks": 5}, "embed": {"pending": 2}})
        self.assertIsNone(self.state()["err_kind"])
        self.assertIsNone(meta_get(self.con, "night_embed_backlog"))

    def test_drain_budget_is_capped_after_build(self):
        self.c["run_max_sec"] = 20

        def build(*args, **kwargs):
            self.clock.return_value = self.noon + 7
            return {"chunks": 5}

        self.build.side_effect = build
        for cap, expected in ((10, 1010), (90, 1013)):
            with self.subTest(cap=cap):
                self.c["daytime_docs_max_sec"] = cap
                self.clock.return_value = self.noon
                self.embed.reset_mock()
                self.run_worker()
                self.assertEqual(self.embed.call_count, 1)
                self.assertEqual(self.embed.call_args.kwargs["deadline"], expected)

        self.clock.return_value = self.noon
        self.c["run_max_sec"] = 5
        self.embed.reset_mock()
        self.assertEqual(self.run_worker()["daytime_docs"]["embed"], {"skipped": "budget"})
        self.embed.assert_not_called()

    def test_disabled_and_no_sync_do_not_run_daytime_docs(self):
        self.c["daytime_docs"] = False
        disabled = self.run_worker()
        self.c["daytime_docs"] = True
        no_sync = self.run_worker(no_sync=True)
        for result in (disabled, no_sync):
            self.assertNotIn("daytime_docs", result)
        self.build.assert_not_called()
        self.embed.assert_not_called()
        self.assertIsNone(self.state())

    def test_locks_skip_quietly_and_preserve_round(self):
        self.build.return_value = {"skipped": "locked"}
        result = self.run_worker()
        self.assertEqual(result["daytime_docs"]["index"], {"skipped": "locked"})
        self.embed.assert_not_called()
        self.assertIsNone(self.state())
        self.assertIn("rows", result)
        self.assertIsNotNone(meta_get(self.con, "last_run"))

        self.build.return_value = {"chunks": 5}
        self.embed.return_value = {"new": 0, "skipped": "locked"}
        result = self.run_worker()
        self.assertEqual(result["daytime_docs"]["embed"]["skipped"], "locked")
        self.assertIsNone(self.state())

    def test_failures_are_recorded_without_failing_the_round(self):
        for step, fail in (("index", self.build), ("embed", self.embed)):
            with self.subTest(step=step):
                fail.side_effect = OSError("시험 오류")
                result = self.run_worker()
                self.assertIn("시험 오류", result["daytime_docs"][step]["error"])
                self.assertIsNotNone(self.state()["err_kind"])
                self.assertIsNone(meta_get(self.con, "run_open"))
                self.assertEqual(_worker_exit_code(self.c, result, "1970-01-01"), 0)
                fail.side_effect = None
        self.embed.return_value = {"error": "서버 오류", "pending": 2}
        self.run_worker()
        self.assertIn("서버 오류", self.state()["detail"])
        self.embed.return_value = {"pending": 0}
        self.run_worker()
        self.assertIsNone(self.state()["err_kind"])

    def test_night_drains_and_marks_completion_once(self):
        self.clock.return_value = datetime.datetime(2026, 11, 28, 2).timestamp()
        self.c["conv_embed"] = True
        self.embed.return_value = {"pending": 0}
        with mock.patch("brain.record.github.sync_github", return_value={"실패": 0}), \
                mock.patch("brain.conv.build", return_value={"pieces": 0, "messages": 0}), \
                mock.patch("brain.record.semantic.drain_night", return_value={"pending": 0}) as conv:
            result = self.run_worker()
            self.assertNotIn("daytime_docs", result)
            self.assertEqual(result["embed_backlog"], {"docs": {"pending": 0}, "conv": {"pending": 0}})
            self.assertEqual(meta_get(self.con, "night_embed_backlog"), "2026-11-28")
            self.assertNotIn("embed_backlog", self.run_worker())
        self.build.assert_not_called()
        self.embed.assert_called_once_with({"record": self.c}, all_pending=True,
                                          deadline=1000 + self.c["run_max_sec"] / 2)
        conv.assert_called_once()

    def test_only_current_completed_generation_clears_backlog_warning(self):
        conf = dict(splitter_version=2, embed={"model": "fake"}, roots=[], files=[], exclude_dirs=[],
                    memory_glob="", chunk_max_lines=80, max_file_bytes=61440, index_md_max_lines=300)
        chunks = [text.split_to_budget(dict(path="fixture-%d.md" % i, heading="제목",
                                           text="고유 입력 %d" % i, start=1, end=1), conf)[0] for i in range(10)]
        indexer._publish_v2([], chunks, [], conf, False, None, self.noon)
        directory = indexer.document_generation()
        meta_path = os.path.join(directory, "vectors_meta.json")
        warning_path = os.path.join(self.tmp, "maintain", "index_refresh.json")
        os.makedirs(os.path.dirname(warning_path))
        detail = "밀린 문서 조각 2개 · 야간 처리 대기"
        maintain._save_json(warning_path, {"index": "success", "embed": "skipped", "detail": detail,
                                         "result": {"embed": {"pending": 2, "skipped": detail}}})
        with mock.patch.object(maintain, "DATA", self.tmp), \
                mock.patch.object(semantic, "_request", side_effect=[[[1, 0]] * 8, TimeoutError(), [[0, 1]] * 2]):
            self.assertIn(detail, maintain.index_refresh_warning())
            first = self.embed_documents(conf, all_pending=True, deadline=1090, daytime=True)
            self.assertEqual((first["new"], first["pending"]), (8, 2))
            self.assertEqual(len(maintain._load(meta_path)["pending_hashes"]), 2)
            self.assertIn(detail, maintain.index_refresh_warning())
            indexer._publish_v2([], chunks, [], conf, False, None, self.noon)
            second = self.embed_documents(conf, all_pending=True, deadline=1090, daytime=True)
            self.assertEqual((second["new"], second["pending"]), (2, 0))
            self.assertIsNone(maintain.index_refresh_warning())
            indexer._publish_v2([], chunks, [], conf, False, None, self.noon)
            self.assertIn(detail, maintain.index_refresh_warning())
            maintain._save_json(warning_path, {"index": "failed", "embed": "skipped", "detail": "색인 오류"})
            self.assertIn("색인 오류", maintain.index_refresh_warning())
