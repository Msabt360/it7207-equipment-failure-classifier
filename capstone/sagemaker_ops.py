"""SageMaker steps: upload, train, deploy, batch fallback and cleanup.

These use boto3 directly, so they work whichever SageMaker Python SDK version
the notebook has. Printed output leaves out account IDs, roles and bucket names.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from .data import ROOT

NOTEBOOK_METADATA = Path("/opt/ml/metadata/resource-metadata.json")
CREATED_LOG = ROOT / "prepared" / "endpoints_created.txt"
PROJECT = "it7207"  # every resource name starts with this
XGBOOST_VERSION = "1.7-1"
# AWS's own public registry accounts for the built-in XGBoost image, not ours.
XGBOOST_REGISTRY = {"us-east-1": "683313688378", "us-west-2": "246618743249"}


def load_config(path=ROOT / "config.json"):
    if not Path(path).exists():
        raise FileNotFoundError("Copy config.example.json to config.json and fill it in")
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if "YOUR" in config["bucket"]:
        raise ValueError("Set your lab's S3 bucket name in config.json")
    return config


def session(config):
    return boto3.Session(region_name=config["region"])


def execution_role(config, aws):
    """Use the role in config.json, or the role this SageMaker notebook runs with."""
    if config.get("role_arn"):
        return config["role_arn"]
    if not NOTEBOOK_METADATA.exists():
        raise ValueError("Set role_arn in config.json to the execution role supplied by the lab")
    details = json.loads(NOTEBOOK_METADATA.read_text())
    if details.get("ExecutionRoleArn"):  # SageMaker Studio
        return details["ExecutionRoleArn"]
    try:
        notebook = aws.client("sagemaker").describe_notebook_instance(
            NotebookInstanceName=details["ResourceName"]
        )
        return notebook["RoleArn"]
    except (ClientError, KeyError):  # the lab may not allow that request
        identity = aws.client("sts").get_caller_identity()["Arn"]
        return role_from_identity(identity)


def role_from_identity(identity_arn):
    """arn:aws:sts::ID:assumed-role/NAME/SESSION -> arn:aws:iam::ID:role/NAME"""
    prefix, _, rest = identity_arn.partition(":assumed-role/")
    if not rest:
        raise ValueError("Set role_arn in config.json to the execution role supplied by the lab")
    return f"{prefix.replace(':sts:', ':iam:')}:role/{rest.split('/')[0]}"


def image_uri(config):
    if config.get("xgboost_image_uri"):
        return config["xgboost_image_uri"]
    region = config["region"]
    if region not in XGBOOST_REGISTRY:
        raise ValueError("Set xgboost_image_uri in config.json for this region")
    account = XGBOOST_REGISTRY[region]
    return f"{account}.dkr.ecr.{region}.amazonaws.com/sagemaker-xgboost:{XGBOOST_VERSION}"


def unique_name(label):
    return f"{PROJECT}-{label}-{datetime.now(timezone.utc):%m%d-%H%M%S}"


def upload(s3, config, local_path, key):
    """Upload one file under the project prefix and return its S3 address."""
    full_key = f"{config['prefix']}/{key}"
    s3.upload_file(str(local_path), config["bucket"], full_key)
    return f"s3://{config['bucket']}/{full_key}"


def download(s3, uri, local_path):
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, key, str(local_path))


def train(sm, config, role, train_uri, validation_uri, hyperparameters):
    """Run one training job with the built-in XGBoost container and wait for it."""
    name = unique_name("train")

    def channel(channel_name, uri):
        return {
            "ChannelName": channel_name,
            "ContentType": "text/csv",
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": uri,
                    "S3DataDistributionType": "FullyReplicated",
                }
            },
        }

    sm.create_training_job(
        TrainingJobName=name,
        RoleArn=role,
        AlgorithmSpecification={"TrainingImage": image_uri(config), "TrainingInputMode": "File"},
        HyperParameters={k: str(v) for k, v in hyperparameters.items()},
        InputDataConfig=[channel("train", train_uri), channel("validation", validation_uri)],
        OutputDataConfig={"S3OutputPath": f"s3://{config['bucket']}/{config['prefix']}/training"},
        ResourceConfig={
            "InstanceType": config["training_instance"],
            "InstanceCount": 1,
            "VolumeSizeInGB": 5,
        },
        StoppingCondition={"MaxRuntimeInSeconds": 900},
    )
    print("Training job started:", name)
    while True:
        job = sm.describe_training_job(TrainingJobName=name)
        status = job["TrainingJobStatus"]
        if status in ("Completed", "Failed", "Stopped"):
            break
        print(" ", status, "-", job.get("SecondaryStatus", ""))
        time.sleep(20)
    if status != "Completed":
        raise RuntimeError(f"Training {status}: {job.get('FailureReason', 'no reason given')}")
    summary = {
        "job_name": name,
        "status": status,
        "container": f"sagemaker-xgboost:{XGBOOST_VERSION}",
        "instance_type": config["training_instance"],
        "training_seconds": job.get("TrainingTimeInSeconds"),
        "billable_seconds": job.get("BillableTimeInSeconds"),
        "hyperparameters": hyperparameters,
    }
    return summary, job["ModelArtifacts"]["S3ModelArtifacts"]


def create_model(sm, config, role, model_uri):
    """Register the saved model file with SageMaker. Nothing is trained here."""
    name = unique_name("model")
    sm.create_model(
        ModelName=name,
        ExecutionRoleArn=role,
        PrimaryContainer={"Image": image_uri(config), "ModelDataUrl": model_uri},
    )
    return name


def deploy(sm, config, role, model_uri, model_version):
    """Create an endpoint from the saved model file and wait until it is ready."""
    started = time.time()
    model_name = create_model(sm, config, role, model_uri)
    endpoint = unique_name("endpoint")
    sm.create_endpoint_config(
        EndpointConfigName=endpoint,
        ProductionVariants=[
            {
                "VariantName": model_version,  # returned with every prediction
                "ModelName": model_name,
                "InstanceType": config["endpoint_instance"],
                "InitialInstanceCount": 1,
            }
        ],
    )
    CREATED_LOG.parent.mkdir(exist_ok=True)
    with CREATED_LOG.open("a") as log:  # written first, so cleanup can always find it
        log.write(f"{endpoint},{model_name}\n")
    sm.create_endpoint(EndpointName=endpoint, EndpointConfigName=endpoint)
    print("Endpoint starting:", endpoint)
    while True:
        info = sm.describe_endpoint(EndpointName=endpoint)
        status = info["EndpointStatus"]
        if status in ("InService", "Failed"):
            break
        print(" ", status)
        time.sleep(20)
    if status == "Failed":
        raise RuntimeError(f"Endpoint failed: {info.get('FailureReason', 'no reason given')}")
    print("Endpoint ready:", endpoint)
    return {
        "endpoint_name": endpoint,
        "model_name": model_name,
        "model_version": model_version,
        "instance_type": config["endpoint_instance"],
        "startup_seconds": round(time.time() - started),
    }


def endpoint_status(sm, name):
    """Current status, or None if the endpoint no longer exists."""
    try:
        return sm.describe_endpoint(EndpointName=name)["EndpointStatus"]
    except ClientError as error:
        if "Could not find" in str(error):
            return None
        raise


def delete_if_allowed(delete, **name):
    """Some labs do not let this role delete every kind of resource."""
    try:
        delete(**name)
        return "deleted"
    except ClientError as error:
        if error.response["Error"]["Code"] != "AccessDeniedException":
            raise
        return "kept: the lab does not permit deletion"


def delete_deployment(sm, deployment):
    """Delete an endpoint and what was created with it. The S3 files stay."""
    endpoint = deployment["endpoint_name"]
    while endpoint_status(sm, endpoint) == "Creating":  # AWS refuses to delete until ready
        time.sleep(20)
    if endpoint_status(sm, endpoint) not in (None, "Deleting"):
        sm.delete_endpoint(EndpointName=endpoint)
    for _ in range(30):
        if endpoint_status(sm, endpoint) is None:
            break
        time.sleep(5)
    else:
        raise RuntimeError(f"{endpoint} still exists. Delete it in the SageMaker console.")
    outcome = {
        "endpoint": "deleted",
        "endpoint_configuration": delete_if_allowed(
            sm.delete_endpoint_config, EndpointConfigName=endpoint
        ),
        "model_record": delete_if_allowed(sm.delete_model, ModelName=deployment["model_name"]),
    }
    print(endpoint, outcome)
    return outcome


def created_deployments():
    """Every endpoint this project has started, from the log that deploy() writes."""
    if not CREATED_LOG.exists():
        return []
    rows = [line.split(",") for line in CREATED_LOG.read_text().splitlines()]
    return [{"endpoint_name": endpoint, "model_name": model} for endpoint, model in rows]


def running_endpoints(sm):
    """Names of this project's endpoints that still exist."""
    names = [d["endpoint_name"] for d in created_deployments()]
    return [name for name in names if endpoint_status(sm, name) is not None]


def delete_leftovers(sm):
    """Safety net: delete every endpoint of this project that is still running."""
    running = running_endpoints(sm)
    for deployment in created_deployments():
        if deployment["endpoint_name"] in running:
            delete_deployment(sm, deployment)
    print("Project endpoints still running:", running_endpoints(sm))


def batch_transform(sm, config, role, model_uri, input_uri):
    """Fallback if endpoints are blocked. Input rows are record_id then the features.

    SageMaker drops record_id before scoring and joins it back to each score.
    """
    model_name = create_model(sm, config, role, model_uri)
    job_name = unique_name("batch")
    output = f"s3://{config['bucket']}/{config['prefix']}/batch-output/{job_name}"
    sm.create_transform_job(
        TransformJobName=job_name,
        ModelName=model_name,
        TransformInput={
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": input_uri}},
            "ContentType": "text/csv",
            "SplitType": "Line",
        },
        TransformOutput={
            "S3OutputPath": output,
            "Accept": "text/csv",
            "AssembleWith": "Line",
        },
        TransformResources={"InstanceType": config["endpoint_instance"], "InstanceCount": 1},
        DataProcessing={"InputFilter": "$[1:]", "JoinSource": "Input", "OutputFilter": "$[0,-1]"},
    )
    print("Batch job started:", job_name)
    while True:
        job = sm.describe_transform_job(TransformJobName=job_name)
        status = job["TransformJobStatus"]
        if status in ("Completed", "Failed", "Stopped"):
            break
        print(" ", status)
        time.sleep(20)
    if status != "Completed":
        raise RuntimeError(f"Batch job {status}: {job.get('FailureReason', 'no reason given')}")
    seconds = (job["TransformEndTime"] - job["TransformStartTime"]).total_seconds()
    file_name = os.path.basename(input_uri) + ".out"
    return {
        "job_name": job_name,
        "model_name": model_name,
        "output_uri": f"{output}/{file_name}",
        "job_seconds": seconds,
        "instance_type": config["endpoint_instance"],
    }
