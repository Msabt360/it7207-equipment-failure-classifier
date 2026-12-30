import json

import numpy as np
import pandas as pd
import pytest

from capstone.data import ROOT
from capstone.features import InvalidReading, Preprocessor

GOOD = {
    "type": "M", "air_temperature_k": 300.0, "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 100,
}
INVALID = json.loads((ROOT / "examples" / "invalid_cases.json").read_text())


def test_feature_order_and_encoding(preprocessor):
    assert preprocessor.feature_order[-3:] == ["type_H", "type_L", "type_M"]
    row = preprocessor.transform(pd.DataFrame([GOOD]))
    assert row.tolist() == [[300.0, 310.0, 1500.0, 40.0, 100.0, 0.0, 0.0, 1.0]]


def test_field_order_in_a_reading_does_not_matter(preprocessor):
    shuffled = dict(reversed(GOOD.items()))
    assert preprocessor.check(shuffled) == preprocessor.check(GOOD)


def test_saved_settings_give_identical_features(preprocessor, splits):
    saved = json.loads(json.dumps(preprocessor.to_dict()))
    loaded = Preprocessor.from_dict(saved)
    sample = splits["validation"]
    assert np.array_equal(loaded.transform(sample), preprocessor.transform(sample))


def test_ranges_come_from_training_data_only(preprocessor, splits):
    assert preprocessor.training_ranges["torque_nm"] == [
        splits["train"]["torque_nm"].min(), splits["train"]["torque_nm"].max(),
    ]


def test_numbers_typed_as_text_are_accepted(preprocessor):
    assert preprocessor.check({**GOOD, "torque_nm": "40.0"})["torque_nm"] == 40.0


@pytest.mark.parametrize("case", INVALID, ids=[c["case"] for c in INVALID])
def test_example_invalid_cases_are_rejected(preprocessor, case):
    with pytest.raises(InvalidReading) as error:
        preprocessor.check(case["reading"])
    assert case["expected"] in str(error.value)


@pytest.mark.parametrize("value", [float("nan"), float("-inf"), "nan", True, [40], 10**400])
def test_other_unusable_numbers_are_rejected(preprocessor, value):
    with pytest.raises(InvalidReading, match="torque_nm"):
        preprocessor.check({**GOOD, "torque_nm": value})


@pytest.mark.parametrize("value", ["m", "", None, ["M"], 1])
def test_other_unusable_types_are_rejected(preprocessor, value):
    with pytest.raises(InvalidReading, match="type"):
        preprocessor.check({**GOOD, "type": value})


def test_celsius_reading_gets_a_warning(preprocessor):
    clean = preprocessor.check({**GOOD, "air_temperature_k": 27})
    assert "air_temperature_k=27" in preprocessor.range_warnings(clean)[0]
    assert preprocessor.range_warnings(preprocessor.check(GOOD)) == []
