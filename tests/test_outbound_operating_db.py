import tests  # 기본 저장 경로 격리
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brain.record import search_text_hub
from brain.record.db import is_operating_db


class OperatingDb(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=tests.TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.operating = self.root / "operating.db"
        self.operating.write_bytes(b"db")
        self.c = {"db": str(self.operating)}

    def test_symlink_and_hard_link_are_the_operating_file_but_a_copy_is_not(self):
        symlink, hardlink, copy = self.root / "s.db", self.root / "h.db", self.root / "c.db"
        symlink.symlink_to(self.operating)
        os.link(self.operating, hardlink)
        copy.write_bytes(b"db")
        for path in (self.operating, symlink, hardlink):
            self.assertTrue(is_operating_db(path, self.c), path)
        self.assertFalse(is_operating_db(copy, self.c))
        self.assertFalse(is_operating_db(self.root / "없음.db", self.c))

    def test_default_operating_location_is_checked_even_if_config_points_elsewhere(self):
        home = self.root / "home"
        default = home / ".local" / "state" / "brain" / "record.db"
        default.parent.mkdir(parents=True)
        default.write_bytes(b"db")
        alias = self.root / "alias.db"
        os.link(default, alias)
        with mock.patch.dict(os.environ, {"HOME": str(home)}):
            self.assertTrue(is_operating_db(alias, self.c))

    def test_fill_stops_before_connecting_when_the_copy_is_a_hard_link(self):
        hardlink = self.root / "h.db"
        os.link(self.operating, hardlink)
        with mock.patch.object(search_text_hub, "record_cfg", return_value=dict(self.c)), \
                mock.patch.object(search_text_hub, "connect", side_effect=AssertionError("연결하면 안 됨")), \
                mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit) as stop:
                search_text_hub.main(["fill", "--db", str(hardlink), "--out", str(self.root / "out")])
        self.assertEqual(stop.exception.code, 2)

    def test_usage_measure_refuses_the_operating_db_and_its_hard_link_before_connecting(self):
        from brain.record import usage
        hardlink = self.root / "h.db"
        os.link(self.operating, hardlink)
        for path in (self.operating, hardlink):
            with mock.patch("brain.record.cfg", return_value=dict(self.c)), \
                    mock.patch("brain.record.db.connect", side_effect=AssertionError("연결하면 안 됨")), \
                    mock.patch("sys.stderr"), self.assertRaises(SystemExit) as stop:
                usage.measure(str(path), 1)
            self.assertEqual(stop.exception.code, 2)
