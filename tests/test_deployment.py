"""Training, deployment, client and cleanup against the offline AWS stand-in."""

import json

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError
from fake_aws import CONFIG, FakeSession

from capstone import client as client_module
from capstone import sagemaker_ops as ops
from capstone.bundle import load_booster, load_bundle, local_scores
from capstone.client import FailureClient, parse_scores
from capstone.data import ROOT, TARGET
from capstone.features import InvalidReading

VALID = json.loads((ROOT / "examples" / "valid_cases.json").read_text())


@pytest.fixture
def client(deployed):
    return FailureClient(
        deployed["deployment"]["endpoint_name"], deployed["runtime"], deployed["bundle"]
    )


def test_prediction_has_class_and_model_version(client, deployed):
    result = client.predict(VALID[0]["reading"])
    assert result["predicted_class"] in (0, 1)
    assert result["model_version"] == deployed["details"]["model_version"]


def test_valid_examples_cover_both_classes_and_match_the_dataset(splits):
    assert len(VALID) >= 6 and {c["actual_class"] for c in VALID} == {0, 1}
    for case in VALID:
        row = splits["test"].loc[case["record_id"]]
        assert row[TARGET] == case["actual_class"]
        assert all(row[k] == v for k, v in case["reading"].items())


def test_invalid_reading_never_reaches_aws(client, deployed):
    before = len(deployed["runtime"].requests)
    with pytest.raises(InvalidReading):
        client.predict({**VALID[0]["reading"], "type": "X"})
    assert client.requests_sent == 0
    assert len(deployed["runtime"].requests) == before


def test_whole_test_set_keeps_ids_and_matches_the_saved_model(client, deployed, splits):
    inputs = splits["test"].drop(columns=TARGET)
    predictions = client.predict_table(inputs)
    assert predictions.index.equals(inputs.index)
    local = local_scores(
        load_booster(deployed["bundle"] / "model.tar.gz"), client.preprocessor.transform(inputs)
    )
    assert np.allclose(predictions["score"], local, atol=1e-6)


def test_client_refuses_a_different_model_version(client):
    client.details["model_version"] = "v1-other"
    with pytest.raises(RuntimeError, match="v1-other"):
        client.predict(VALID[0]["reading"])


def test_scores_are_read_from_commas_or_lines():
    assert parse_scores("0.1,0.2\n", 2) == parse_scores("0.1\n0.2\n", 2) == [0.1, 0.2]
    with pytest.raises(RuntimeError, match="received 1"):
        parse_scores("0.1", 2)


def test_altered_model_file_is_refused(deployed, tmp_path):
    for name in ("bundle.json", "model.tar.gz"):
        (tmp_path / name).write_bytes((deployed["bundle"] / name).read_bytes())
    load_bundle(tmp_path)
    with (tmp_path / "model.tar.gz").open("ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(tmp_path)


def test_recreate_and_clean_up_without_training_again(deployed, client):
    sm, version = deployed["sm"], deployed["details"]["model_version"]
    trained = len(sm.jobs)
    second = ops.deploy(sm, CONFIG, CONFIG["role_arn"], deployed["model_uri"], version)
    again = FailureClient(second["endpoint_name"], deployed["runtime"], deployed["bundle"])
    reading = VALID[0]["reading"]
    assert again.predict(reading) == client.predict(reading)
    assert len(sm.jobs) == trained


def start(sm):
    return ops.deploy(sm, CONFIG, CONFIG["role_arn"], "s3://test-bucket/m.tar.gz", "v1-a")


def test_delete_reports_what_the_lab_does_not_permit():
    sm = FakeSession("unused").client("sagemaker")
    outcome = ops.delete_deployment(sm, start(sm))
    assert not (sm.endpoints or sm.configs)
    assert outcome["endpoint"] == outcome["endpoint_configuration"] == "deleted"
    assert outcome["model_record"].startswith("kept")
    sm.denied = set()
    assert ops.delete_deployment(sm, start(sm))["model_record"] == "deleted"


def test_leftovers_are_deleted_without_permission_to_list(tmp_path, monkeypatch):
    monkeypatch.setattr(ops, "CREATED_LOG", tmp_path / "log.txt")
    sm = FakeSession("unused").client("sagemaker")
    sm.endpoints["someone-elses-endpoint"] = {}
    name = start(sm)["endpoint_name"]
    assert ops.running_endpoints(sm) == [name]
    ops.delete_leftovers(sm)
    assert ops.running_endpoints(sm) == []
    assert list(sm.endpoints) == ["someone-elses-endpoint"]


def test_batch_fallback_matches_the_endpoint(deployed, client, splits):
    inputs = splits["test"].drop(columns=TARGET).head(50)
    rows = pd.DataFrame(client.preprocessor.transform(inputs), index=inputs.index)
    rows.to_csv(deployed["folder"] / "batch.csv", header=False)
    uri = ops.upload(deployed["s3"], CONFIG, deployed["folder"] / "batch.csv", "in/batch.csv")
    job = ops.batch_transform(
        deployed["sm"], CONFIG, CONFIG["role_arn"], deployed["model_uri"], uri
    )
    ops.download(deployed["s3"], job["output_uri"], deployed["folder"] / "out.csv")
    out = pd.read_csv(deployed["folder"] / "out.csv", names=["record_id", "score"], index_col=0)
    assert np.allclose(out["score"], client.predict_table(inputs)["score"], atol=1e-6)
    assert list(out.index) == list(inputs.index)


def test_command_line_accepts_and_rejects(deployed, monkeypatch, capsys):
    monkeypatch.setattr(ops, "load_config", lambda: CONFIG)
    monkeypatch.setattr(ops, "session", lambda config: type(
        "S", (), {"client": staticmethod(lambda name: deployed["runtime"])}
    ))
    monkeypatch.setattr(client_module, "load_bundle", lambda: load_bundle(deployed["bundle"]))
    base = ["--endpoint", deployed["deployment"]["endpoint_name"], "--air", "298.1",
            "--process", "308.6", "--speed", "1551", "--torque", "42.8", "--wear", "0"]
    assert client_module.main([*base, "--type", "M"]) == 0
    assert "model_version" in capsys.readouterr().out
    assert client_module.main([*base, "--type", "X"]) == 2
    assert "before calling AWS" in capsys.readouterr().err


def test_role_is_found_when_the_lab_blocks_the_notebook_lookup(tmp_path, monkeypatch):
    account = "0" * 12

    class Blocked:
        def client(self, name):
            return self

        def describe_notebook_instance(self, NotebookInstanceName):
            raise ClientError({"Error": {"Code": "AccessDeniedException"}}, "Describe")

        def get_caller_identity(self):
            return {"Arn": f"arn:aws:sts::{account}:assumed-role/LabRole/SageMaker"}

    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"ResourceName": "MyNotebook"}')
    monkeypatch.setattr(ops, "NOTEBOOK_METADATA", metadata)
    assert ops.execution_role({}, Blocked()) == f"arn:aws:iam::{account}:role/LabRole"
