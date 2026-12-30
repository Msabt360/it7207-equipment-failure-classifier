"""Offline stand-in for AWS, used only by the tests.

Requests are checked against the real AWS API definitions that ship with boto3,
so a misspelt or missing parameter fails here as it would on AWS.
"""

import io
import json
import re
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import botocore.session
import numpy as np
import xgboost as xgb
from botocore import xform_name
from botocore.exceptions import ClientError
from botocore.validate import validate_parameters


def _check(service, method, params):
    model = botocore.session.get_session().get_service_model(service)
    operation = next(o for o in model.operation_names if xform_name(o) == method)
    shape = model.operation_model(operation).input_shape
    validate_parameters(params, shape)
    for name, value in params.items():  # boto3 leaves naming rules to the server
        pattern = shape.members[name].metadata.get("pattern", "")
        pattern = pattern.replace(r"\p{ASCII}", r"[\x00-\x7F]")  # Java syntax used by AWS
        if pattern and isinstance(value, str):
            assert re.fullmatch(pattern, value), f"{name}={value!r} breaks {pattern}"


class FakeS3:
    def __init__(self, folder):
        self.folder = Path(folder)

    def path(self, bucket, key):
        return self.folder / bucket / key

    def upload_file(self, local, bucket, key):
        target = self.path(bucket, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(local).read_bytes())

    def download_file(self, bucket, key, local):
        Path(local).write_bytes(self.path(bucket, key).read_bytes())

    def from_uri(self, uri):
        return self.path(*uri.removeprefix("s3://").split("/", 1))


def _booster(tar_path):
    with tarfile.open(tar_path) as tar:
        data = tar.extractfile("xgboost-model").read()
    booster = xgb.Booster()
    booster.load_model(bytearray(data))
    return booster


class FakeSageMaker:
    """Trains a real, small XGBoost model locally in place of a training job."""

    def __init__(self, s3):
        self.s3 = s3
        self.jobs, self.models, self.configs, self.endpoints, self.batches = {}, {}, {}, {}, {}
        self.requests = []

    # What the AWS Academy sandbox role was refused on 30 December 2026.
    denied = {"delete_model", "list_endpoints"}

    def __getattribute__(self, name):
        attribute = object.__getattribute__(self, name)
        if not name.startswith(("create_", "describe_", "delete_", "list_")):
            return attribute

        def call(**params):
            _check("sagemaker", name, params)
            self.requests.append((name, params))
            if name in self.denied:
                raise ClientError({"Error": {"Code": "AccessDeniedException"}}, name)
            return attribute(**params) or {}

        return call

    def create_training_job(self, **p):
        path = self.s3.from_uri(p["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"])
        table = np.loadtxt(path, delimiter=",")
        settings = dict(p["HyperParameters"])
        rounds = int(settings.pop("num_round"))
        booster = xgb.train(settings, xgb.DMatrix(table[:, 1:], label=table[:, 0]), rounds)
        uri = f"{p['OutputDataConfig']['S3OutputPath']}/{p['TrainingJobName']}/output/model.tar.gz"
        target = self.s3.from_uri(uri)
        target.parent.mkdir(parents=True, exist_ok=True)
        model_file = target.parent / "xgboost-model"
        booster.save_model(str(model_file))
        with tarfile.open(target, "w:gz") as tar:
            tar.add(model_file, "xgboost-model")
        self.jobs[p["TrainingJobName"]] = uri

    def describe_training_job(self, TrainingJobName):
        return {
            "TrainingJobStatus": "Completed",
            "TrainingTimeInSeconds": 1,
            "BillableTimeInSeconds": 1,
            "ModelArtifacts": {"S3ModelArtifacts": self.jobs[TrainingJobName]},
        }

    def create_model(self, **p):
        self.models[p["ModelName"]] = p["PrimaryContainer"]["ModelDataUrl"]

    def create_endpoint_config(self, **p):
        self.configs[p["EndpointConfigName"]] = p["ProductionVariants"][0]

    def create_endpoint(self, **p):
        self.endpoints[p["EndpointName"]] = self.configs[p["EndpointConfigName"]]

    def describe_endpoint(self, EndpointName):
        if EndpointName not in self.endpoints:
            message = f'Could not find endpoint "{EndpointName}".'
            raise ClientError({"Error": {"Code": "ValidationException", "Message": message}}, "Describe")
        return {"EndpointStatus": "InService"}

    def delete_endpoint(self, EndpointName):
        del self.endpoints[EndpointName]

    def delete_endpoint_config(self, EndpointConfigName):
        del self.configs[EndpointConfigName]

    def delete_model(self, ModelName):
        del self.models[ModelName]

    def create_transform_job(self, **p):
        source = p["TransformInput"]["DataSource"]["S3DataSource"]["S3Uri"]
        table = np.loadtxt(self.s3.from_uri(source), delimiter=",")
        booster = _booster(self.s3.from_uri(self.models[p["ModelName"]]))
        scores = booster.predict(xgb.DMatrix(table[:, 1:]))
        out = f"{p['TransformOutput']['S3OutputPath']}/{Path(source).name}.out"
        target = self.s3.from_uri(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"{int(i)},{float(s)}" for i, s in zip(table[:, 0], scores)]
        target.write_text("\n".join(lines))
        self.batches[p["TransformJobName"]] = True

    def describe_transform_job(self, TransformJobName):
        assert TransformJobName in self.batches
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        return {
            "TransformJobStatus": "Completed",
            "TransformStartTime": start,
            "TransformEndTime": start + timedelta(seconds=60),
        }


class FakeRuntime:
    def __init__(self, sagemaker):
        self.sagemaker = sagemaker
        self.requests = []

    def invoke_endpoint(self, **p):
        _check("sagemaker-runtime", "invoke_endpoint", p)
        self.requests.append(p)
        variant = self.sagemaker.endpoints[p["EndpointName"]]
        model_uri = self.sagemaker.models[variant["ModelName"]]
        rows = np.array([[float(v) for v in r.split(",")] for r in p["Body"].splitlines()])
        scores = _booster(self.sagemaker.s3.from_uri(model_uri)).predict(xgb.DMatrix(rows))
        body = "\n".join(str(float(s)) for s in scores) + "\n"
        return {
            "InvokedProductionVariant": variant["VariantName"],
            "Body": io.BytesIO(body.encode()),
        }


class FakeSession:
    def __init__(self, folder):
        s3 = FakeS3(folder)
        sm = FakeSageMaker(s3)
        self.clients = {"s3": s3, "sagemaker": sm, "sagemaker-runtime": FakeRuntime(sm)}

    def client(self, name):
        return self.clients[name]


CONFIG = json.loads(
    (Path(__file__).resolve().parent.parent / "config.example.json").read_text()
) | {"bucket": "test-bucket", "role_arn": "arn:aws:iam::" + "0" * 12 + ":role/TestRole"}
