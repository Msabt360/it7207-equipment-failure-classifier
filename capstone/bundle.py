"""Package the chosen model with everything inference needs, and load it back."""

import hashlib
import json
import platform
import tarfile
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import xgboost as xgb

from .data import DATA_SHA256, ROOT, SEED, file_sha256
from .features import Preprocessor

BUNDLE_DIR = ROOT / "model_bundle"
MODEL_FILE = "model.tar.gz"
PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "boto3"]


def make_version(model_path, threshold):
    """Version tied to the exact model file and threshold, such as v1-1a2b3c4d."""
    text = f"{file_sha256(model_path)}:{threshold}"
    return "v1-" + hashlib.sha256(text.encode()).hexdigest()[:8]


def save_bundle(preprocessor, threshold, training, folder=BUNDLE_DIR):
    """Write bundle.json next to the model.tar.gz that SageMaker training produced."""
    folder = Path(folder)
    model_path = folder / MODEL_FILE
    details = {
        "model_version": make_version(model_path, threshold),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": threshold,
        "score_meaning": "XGBoost score from 0 to 1. Higher means more like the failures "
        "in the training data. It is not a calibrated probability.",
        "preprocessing": preprocessor.to_dict(),
        "training": training,
        "dataset_sha256": DATA_SHA256,
        "split_seed": SEED,
        "model_file": MODEL_FILE,
        "model_sha256": file_sha256(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
    }
    (folder / "bundle.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    return details


def load_bundle(folder=BUNDLE_DIR):
    """Return (details, preprocessor), checking the model file is the recorded one."""
    folder = Path(folder)
    details = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    if file_sha256(folder / details["model_file"]) != details["model_sha256"]:
        raise ValueError("model.tar.gz does not match the checksum in bundle.json")
    return details, Preprocessor.from_dict(details["preprocessing"])


def load_booster(model_path=BUNDLE_DIR / MODEL_FILE):
    """Load the saved XGBoost model locally. Only use files from your own training job."""
    booster = xgb.Booster()
    with tarfile.open(model_path) as tar, tempfile.TemporaryDirectory() as temp:
        local = Path(temp) / "xgboost-model"
        local.write_bytes(tar.extractfile("xgboost-model").read())
        booster.load_model(str(local))
    return booster


def local_scores(booster, features):
    return booster.predict(xgb.DMatrix(features))
