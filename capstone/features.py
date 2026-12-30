"""Check raw readings and turn them into the numbers the model expects.

The same Preprocessor is used for training, validation, test and inference.
"""

import math

import numpy as np

NUMERIC_FIELDS = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
INPUT_FIELDS = ["type", *NUMERIC_FIELDS]
UNITS = {
    "type": "L, M or H",
    "air_temperature_k": "kelvin",
    "process_temperature_k": "kelvin",
    "rotational_speed_rpm": "rpm",
    "torque_nm": "Nm",
    "tool_wear_min": "minutes",
}


class InvalidReading(ValueError):
    """A reading that must not be sent to the model."""


class Preprocessor:
    """One-hot encodes Type and fixes the feature order.

    Numeric inputs are left in their original units because decision trees split
    on thresholds, so scaling them would not change the model.
    """

    def __init__(self, type_categories, training_ranges):
        self.type_categories = list(type_categories)
        self.training_ranges = {k: list(v) for k, v in training_ranges.items()}

    @classmethod
    def fit(cls, train):
        """Learn the Type categories and numeric ranges from training data only."""
        return cls(
            type_categories=sorted(train["type"].unique()),
            training_ranges={
                f: [float(train[f].min()), float(train[f].max())] for f in NUMERIC_FIELDS
            },
        )

    @property
    def feature_order(self):
        return NUMERIC_FIELDS + [f"type_{c}" for c in self.type_categories]

    def transform(self, data):
        """DataFrame of checked readings -> 2D array in feature_order."""
        numeric = data[NUMERIC_FIELDS].to_numpy(dtype=float)
        one_hot = np.column_stack(
            [(data["type"] == c).to_numpy(dtype=float) for c in self.type_categories]
        )
        return np.hstack([numeric, one_hot])

    def check(self, reading):
        """Return a clean copy of one raw reading, or raise InvalidReading."""
        if not isinstance(reading, dict):
            raise InvalidReading("a reading must be a set of named fields")
        problems, clean = [], {}
        for field in INPUT_FIELDS:
            value = reading.get(field)
            if value is None or value == "":
                problems.append(f"{field} is missing")
            elif field == "type":
                if value in self.type_categories:
                    clean[field] = value
                else:
                    allowed = ", ".join(self.type_categories)
                    problems.append(f"type must be one of {allowed}, got {value!r}")
            else:
                try:
                    if isinstance(value, bool):
                        raise TypeError
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    problems.append(f"{field} must be a number, got {value!r}")
                    continue
                if math.isfinite(number):
                    clean[field] = number
                else:
                    problems.append(f"{field} must be finite, got {value!r}")
        if problems:
            raise InvalidReading("; ".join(problems))
        return clean

    def range_warnings(self, clean):
        """Name readings outside the training data, such as Celsius sent as kelvin."""
        warnings = []
        for field, (low, high) in self.training_ranges.items():
            if not low <= clean[field] <= high:
                warnings.append(
                    f"{field}={clean[field]:g} is outside the training range "
                    f"{low:g} to {high:g} {UNITS[field]}"
                )
        return warnings

    def to_dict(self):
        return {
            "input_fields": INPUT_FIELDS,
            "units": UNITS,
            "feature_order": self.feature_order,
            "type_encoding": "one-hot",
            "type_categories": self.type_categories,
            "numeric_scaling": "none",
            "training_ranges": self.training_ranges,
        }

    @classmethod
    def from_dict(cls, saved):
        pre = cls(saved["type_categories"], saved["training_ranges"])
        if pre.feature_order != saved["feature_order"]:
            raise ValueError("Saved feature order does not match this code")
        return pre
