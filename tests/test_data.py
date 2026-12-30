import pytest

from capstone import data
from capstone.data import TARGET, load_raw, select_columns, split


def test_only_the_six_inputs_and_target_are_kept():
    kept = set(select_columns(load_raw()).columns)
    assert kept == {*data.INPUT_COLUMNS.values(), TARGET}


def test_changed_dataset_is_refused(tmp_path):
    changed = tmp_path / "changed.csv"
    changed.write_bytes(data.DATA_FILE.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        load_raw(changed)


def test_split_sizes_and_class_balance(splits):
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 7000, "validation": 1500, "test": 1500,
    }
    for part in splits.values():
        assert part[TARGET].mean() == pytest.approx(0.0339, abs=0.001)


def test_split_has_no_shared_records_and_repeats_exactly(splits):
    ids = [set(part.index) for part in splits.values()]
    assert len(set.union(*ids)) == 10_000
    again = split(select_columns(load_raw()))
    assert all(again[k].index.equals(splits[k].index) for k in splits)
