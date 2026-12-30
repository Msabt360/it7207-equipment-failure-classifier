"""Load, check and split the UCI AI4I 2020 dataset."""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "ai4i2020.csv"
DATA_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
SEED = 42

# Dataset column -> the short name used everywhere in this project.
INPUT_COLUMNS = {
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
TARGET_COLUMN = "Machine failure"
TARGET = "machine_failure"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw(path=DATA_FILE):
    """Read the original CSV, refusing a file that is not the recorded version."""
    actual = file_sha256(path)
    if actual != DATA_SHA256:
        raise ValueError(f"Dataset checksum differs from the recorded one: {actual}")
    return pd.read_csv(path)


def select_columns(raw):
    """Keep the six inputs and the target.

    UDI and Product ID are identifiers. TWF, HDF, PWF, OSF and RNF describe the
    failure itself, so using them as inputs would leak the answer.
    """
    data = raw[[*INPUT_COLUMNS, TARGET_COLUMN]].rename(
        columns={**INPUT_COLUMNS, TARGET_COLUMN: TARGET}
    )
    data.index.name = "record_id"  # row position in the original file
    return data


def split(data, seed=SEED):
    """Stratified 70/15/15 split into training, validation and test sets."""
    train, rest = train_test_split(
        data, test_size=0.30, random_state=seed, stratify=data[TARGET]
    )
    validation, test = train_test_split(
        rest, test_size=0.50, random_state=seed, stratify=rest[TARGET]
    )
    return {"train": train, "validation": validation, "test": test}


def split_summary(splits):
    return pd.DataFrame(
        {
            name: {
                "records": len(part),
                "no_failure": int((part[TARGET] == 0).sum()),
                "failure": int((part[TARGET] == 1).sum()),
                "failure_rate": round(part[TARGET].mean(), 4),
            }
            for name, part in splits.items()
        }
    ).T.astype({"records": int, "no_failure": int, "failure": int})
