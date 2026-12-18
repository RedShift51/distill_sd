import logging
import math

import pytest

from vdbench import io_utils


def test_atomic_write_creates_dirs_overwrites_and_leaves_no_tmp(tmp_path):
    p = tmp_path / "a" / "b" / "f.txt"
    io_utils.atomic_write_text(p, "one")
    io_utils.atomic_write_text(p, "two")
    assert p.read_text() == "two" and not list(tmp_path.rglob("*.tmp"))


def test_atomic_write_bytes_roundtrip(tmp_path):
    io_utils.atomic_write_bytes(tmp_path / "x.bin", b"\x00\x01\xff")
    assert (tmp_path / "x.bin").read_bytes() == b"\x00\x01\xff"


def test_rows_to_csv_text_formats_missing_nan_and_bool():
    text = io_utils.rows_to_csv_text([{"a": 1, "b": None, "c": math.nan, "d": True}], ["a", "b", "c", "d"])
    assert text.splitlines() == ["a,b,c,d", "1,,,1"]


def test_rows_to_csv_text_rejects_unknown_column_and_fills_absent_ones():
    with pytest.raises(ValueError, match="not in the schema"):
        io_utils.rows_to_csv_text([{"a": 1, "typo": 2}], ["a"])
    assert io_utils.rows_to_csv_text([{"a": 1}], ["a", "b"]).splitlines()[1] == "1,"


def test_write_csv_is_atomic_file(tmp_path):
    io_utils.write_csv(tmp_path / "o.csv", [{"a": 1}], ["a"])
    assert (tmp_path / "o.csv").read_text() == "a\n1\n"


def test_setup_logging_writes_file_and_does_not_stack_handlers(tmp_path):
    p = tmp_path / "sub" / "run.log"
    log = io_utils.setup_logging(str(p), name="t_io")
    log = io_utils.setup_logging(str(p), name="t_io")
    log.info("hello %d", 1)
    for h in log.handlers:
        h.flush()
    assert len(log.handlers) == 2 and log.propagate is False
    assert p.read_text().count("hello 1") == 1
    assert log.level == logging.INFO
