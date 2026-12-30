# Equipment-failure classifier on Amazon SageMaker

A prototype for a workshop technician: enter six equipment readings and get a predicted class, **failure** or **no failure**. The model is trained and served on Amazon SageMaker. Built for IT7207 Cloud ML Fundamentals, Bahrain Polytechnic.

The prediction describes the record entered. It does not say whether equipment will fail days later.

```mermaid
flowchart LR
    A[ai4i2020.csv] --> B[Check and split<br/>70/15/15]
    B --> C[Fit preprocessing<br/>on training data]
    C --> D[(S3)]
    D --> E[SageMaker<br/>training job]
    E --> F[Choose threshold<br/>on validation data]
    F --> G[Model bundle<br/>in S3]
    G --> H[SageMaker<br/>endpoint]
    I[Raw readings] --> J[Client checks and<br/>preprocesses]
    J --> H
    H --> K[Class and<br/>model version]
```

## Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, 2020. [DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It has 10,000 synthetic records, of which 339 are failures. An unmodified copy is in `data/`.

SHA-256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`

The [data dictionary](docs/data_dictionary.md) lists the inputs, the target and the columns left out.

## What is here

| Path | Contents |
|---|---|
| `capstone.ipynb` | The full run, from data checks to cleanup |
| `capstone/` | Data, preprocessing, evaluation, SageMaker and client code |
| `model_bundle/` | Saved model, preprocessing settings, threshold and versions |
| `examples/` | Eight valid and four invalid example readings |
| `results/` | Metrics, predictions, plots and timings written by the notebook |
| `tests/` | Offline tests, which need no AWS account |
| `run.sh`, `tools/` | One-command run, example builder, secret check and submission zip |

## Set up

Run on SageMaker with Python 3.10; the offline tests also pass on Python 3.11. Package versions are in `requirements.txt`; `xgboost` 1.7.6 matches the SageMaker XGBoost 1.7-1 container.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

## Train and deploy

In a terminal on a SageMaker notebook instance:

```bash
bash run.sh
```

It installs the packages in `.venv`, creates `config.json` with the lab's bucket and runs `capstone.ipynb` from the top. The notebook trains the model, deploys an endpoint, runs the tests, recreates the endpoint from the saved model, then deletes it. If a step fails, the script tries to delete the project's endpoints before it stops, and says so if it cannot.

To run the notebook by hand instead, copy `config.example.json` to `config.json`, set `bucket`, and run each cell. Leave `role_arn` empty to use the notebook's own role. Git ignores `config.json`. If you stop early, run the **Emergency cleanup** cell, because an endpoint costs money while it exists.

## Predict

While an endpoint is running:

```bash
source .venv/bin/activate
python -m capstone.client --type M --air 298.1 --process 308.6 --speed 1551 --torque 42.8 --wear 0
```

The reply gives `predicted_class` (1 is failure), `score`, `threshold`, `model_version` and any `warnings`. The client rejects missing fields, unsupported types, non-numeric values and non-finite values before anything is sent to AWS. Readings outside the training range are accepted with a warning.

## Model

- **Algorithm:** SageMaker built-in XGBoost, binary classification, 100 rounds, maximum depth 5.
- **Inputs:** five numeric readings in their original units, plus Type as three one-hot columns.
- **Baseline:** always predict the most common class in the training data.
- **Controlled change:** the decision threshold, chosen by the highest F1 for failures on validation data. The original threshold is 0.5.
- **Version:** derived from the model file and the threshold. The endpoint returns it with every prediction, and the client checks it.

## Results

The notebook writes these files from the SageMaker run:

- [Validation comparison](results/validation_comparison.csv): baseline, original model and changed threshold
- [Test metrics](results/test_metrics.json) and [confusion matrix](results/confusion_matrix.csv) from the deployed endpoint
- [Valid](results/valid_cases.csv) and [invalid](results/invalid_cases.csv) test cases
- [Endpoint and local model comparison](results/consistency.csv)
- [Timings and model size](results/resources.json)
- [Recreated deployment](results/recreation.json) and [cleanup](results/cleanup.json)

## Limits

- The records are synthetic, so the results do not show how the model would perform on real equipment.
- The random split may place related records in different sets, which can make results look better than they would be in practice.
- The score is not a calibrated probability.
- There are only 51 failures in each of the validation and test sets, so small changes in the metrics may be chance.
- The client has no user accounts or monitoring. It is a demonstration, not a safety system.

## Cleanup

The notebook deletes the endpoint and its configuration. It also tries to delete the SageMaker model record. The AWS Academy sandbox role is not allowed to, so that record stays; it is only a pointer to the saved model and runs nothing. `results/cleanup.json` records what was deleted. The training data and saved model stay in S3 so the endpoint can be recreated. Delete the `it7207-capstone` folder in the bucket when it is no longer needed.

## Acknowledgements

Generative AI was used, with the tutor's approval, to write and debug the code and draft this README. SageMaker's built-in XGBoost container is provided by AWS.
