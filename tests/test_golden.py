from pathlib import Path

import pytest

from cascade.data import generate
from cascade.golden import GoldenSetChanged, held_out, load, record


def test_a_golden_set_reads_back_exactly(tmp_path):
    lines = generate()[:50]
    record(tmp_path / "v1", {"cases": lines})
    assert load(tmp_path / "v1") == {"cases": lines}


def test_one_changed_byte_is_refused(tmp_path):
    record(tmp_path / "v1", {"cases": generate()[:50]})
    path = tmp_path / "v1" / "cases.jsonl"
    path.write_text(path.read_text().replace('"amount": ', '"amount": 1', 1))
    with pytest.raises(GoldenSetChanged):
        load(tmp_path / "v1")


def test_a_recorded_set_is_never_rewritten(tmp_path):
    record(tmp_path / "v1", {"cases": generate()[:5]})
    with pytest.raises(FileExistsError):
        record(tmp_path / "v1", {"cases": generate()[:5]})


def test_the_generator_is_deterministic():
    assert generate(7) == generate(7)
    assert generate(7) != generate(8)


def test_golden_v1_is_still_what_the_generator_makes():
    recorded = load(Path(__file__).resolve().parents[1] / "golden" / "v1")
    assert recorded == held_out(generate(2025))[0]


def test_a_folder_that_was_never_recorded_is_refused(tmp_path):
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1" / "cases.jsonl").write_text("{}\n")
    with pytest.raises(GoldenSetChanged, match="no recorded hash"):
        load(tmp_path / "v1")


def test_a_renamed_or_extra_file_breaks_the_hash(tmp_path):
    record(tmp_path / "v1", {"cases": generate()[:20]})
    (tmp_path / "v1" / "cases.jsonl").rename(tmp_path / "v1" / "other.jsonl")
    with pytest.raises(GoldenSetChanged):
        load(tmp_path / "v1")

    record(tmp_path / "v2", {"cases": generate()[:20]})
    (tmp_path / "v2" / "more.jsonl").write_text("")
    with pytest.raises(GoldenSetChanged):
        load(tmp_path / "v2")
