"""Client: raw readings in, predicted failure class and model version out.

Invalid readings are rejected here, before anything is sent to AWS.

    python -m capstone.client --type M --air 298.1 --process 308.6 \
        --speed 1551 --torque 42.8 --wear 0
"""

import argparse
import json
import re
import sys

import pandas as pd

from .bundle import load_bundle
from .data import ROOT
from .evaluate import classify
from .features import InvalidReading

LABELS = {0: "no failure", 1: "failure"}
DEPLOYMENT_FILE = ROOT / "results" / "deployment.json"


def to_csv(features):
    """Feature rows as headerless CSV text, the format the XGBoost container reads."""
    return "\n".join(",".join(repr(float(v)) for v in row) for row in features)


def parse_scores(text, expected):
    scores = [float(part) for part in re.split(r"[,\s]+", text.strip()) if part]
    if len(scores) != expected:
        raise RuntimeError(f"Sent {expected} rows but received {len(scores)} scores")
    return scores


class FailureClient:
    def __init__(self, endpoint_name, runtime, bundle_dir=None):
        self.endpoint_name = endpoint_name
        self.runtime = runtime  # boto3 "sagemaker-runtime" client
        self.requests_sent = 0  # shows that rejected readings never reach AWS
        self.details, self.preprocessor = (
            load_bundle(bundle_dir) if bundle_dir else load_bundle()
        )

    def score(self, clean_data):
        """Send checked readings to the endpoint and return one score per row."""
        features = self.preprocessor.transform(clean_data)
        self.requests_sent += 1
        response = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="text/csv",
            Accept="text/csv",
            Body=to_csv(features),
        )
        # The endpoint variant is named after the model version, so the response
        # shows which model answered.
        answered = response["InvokedProductionVariant"]
        if answered != self.details["model_version"]:
            raise RuntimeError(
                f"Endpoint runs {answered}, but this bundle is {self.details['model_version']}"
            )
        return parse_scores(response["Body"].read().decode("utf-8"), len(clean_data))

    def predict(self, reading):
        """Check one raw reading, then return its prediction."""
        clean = self.preprocessor.check(reading)
        score = self.score(pd.DataFrame([clean]))[0]
        predicted = int(classify([score], self.details["threshold"])[0])
        return {
            "predicted_class": predicted,
            "meaning": LABELS[predicted],
            "score": round(score, 6),
            "threshold": self.details["threshold"],
            "model_version": self.details["model_version"],
            "warnings": self.preprocessor.range_warnings(clean),
        }

    def predict_table(self, data, batch_size=500):
        """Score many checked rows. The record_id index is kept so rows can be matched."""
        scores = []
        for start in range(0, len(data), batch_size):
            scores += self.score(data.iloc[start : start + batch_size])
        return pd.DataFrame(
            {"score": scores, "predicted_class": classify(scores, self.details["threshold"])},
            index=data.index,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict equipment failure from six readings.")
    parser.add_argument("--type", help="L, M or H")
    parser.add_argument("--air", help="air temperature in kelvin")
    parser.add_argument("--process", help="process temperature in kelvin")
    parser.add_argument("--speed", help="rotational speed in rpm")
    parser.add_argument("--torque", help="torque in Nm")
    parser.add_argument("--wear", help="tool wear in minutes")
    parser.add_argument("--endpoint", help="endpoint name (default: the last one deployed)")
    args = parser.parse_args(argv)
    reading = {
        "type": args.type,
        "air_temperature_k": args.air,
        "process_temperature_k": args.process,
        "rotational_speed_rpm": args.speed,
        "torque_nm": args.torque,
        "tool_wear_min": args.wear,
    }

    from .sagemaker_ops import load_config, session  # only needed for real calls

    endpoint = args.endpoint or json.loads(DEPLOYMENT_FILE.read_text())["endpoint_name"]
    client = FailureClient(endpoint, session(load_config()).client("sagemaker-runtime"))
    try:
        print(json.dumps(client.predict(reading), indent=2))
    except InvalidReading as error:
        print(f"Rejected by the client before calling AWS: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
