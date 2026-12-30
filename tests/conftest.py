import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tools")]

import pandas as pd
from fake_aws import CONFIG, FakeSession

from capstone import sagemaker_ops as ops
from capstone.bundle import save_bundle
from capstone.data import TARGET, load_raw, select_columns, split
from capstone.features import Preprocessor


@pytest.fixture(scope="session", autouse=True)
def separate_endpoint_log(tmp_path_factory):
    ops.CREATED_LOG = tmp_path_factory.mktemp("log") / "endpoints_created.txt"


@pytest.fixture(scope="session")
def splits():
    return split(select_columns(load_raw()))


@pytest.fixture(scope="session")
def preprocessor(splits):
    return Preprocessor.fit(splits["train"])


@pytest.fixture(scope="session")
def deployed(tmp_path_factory, splits, preprocessor):
    """Train, package and deploy a small model on the offline AWS stand-in."""
    folder = tmp_path_factory.mktemp("aws")
    session = FakeSession(folder / "s3")
    sm, s3 = session.client("sagemaker"), session.client("s3")
    table = pd.DataFrame(preprocessor.transform(splits["train"]))
    table.insert(0, "label", splits["train"][TARGET].to_numpy())
    table.to_csv(folder / "train.csv", header=False, index=False)
    uri = ops.upload(s3, CONFIG, folder / "train.csv", "prepared/train.csv")
    settings = {"objective": "binary:logistic", "num_round": 10, "max_depth": 3, "seed": 42}
    training, model_uri = ops.train(sm, CONFIG, CONFIG["role_arn"], uri, uri, settings)
    bundle = folder / "bundle"
    ops.download(s3, model_uri, bundle / "model.tar.gz")
    details = save_bundle(preprocessor, 0.4, training, bundle)
    deployment = ops.deploy(sm, CONFIG, CONFIG["role_arn"], model_uri, details["model_version"])
    return {
        "sm": sm, "s3": s3, "runtime": session.client("sagemaker-runtime"), "bundle": bundle,
        "details": details, "deployment": deployment, "model_uri": model_uri, "folder": folder,
    }
