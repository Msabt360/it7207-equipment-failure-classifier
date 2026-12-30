# Data dictionary

Source file: `data/ai4i2020.csv`, 10,000 rows, no missing values.

## Inputs

| Dataset column | Name in this project | Type | Unit or values | Range in the dataset |
|---|---|---|---|---|
| Type | `type` | text | L, M or H (product quality: low, medium, high) | L 6,000; M 2,997; H 1,003 |
| Air temperature [K] | `air_temperature_k` | number | kelvin | 295.3 to 304.5 |
| Process temperature [K] | `process_temperature_k` | number | kelvin | 305.7 to 313.8 |
| Rotational speed [rpm] | `rotational_speed_rpm` | number | rpm | 1,168 to 2,886 |
| Torque [Nm] | `torque_nm` | number | Nm | 3.8 to 76.6 |
| Tool wear [min] | `tool_wear_min` | number | minutes | 0 to 253 |

## Target

| Dataset column | Name in this project | Values |
|---|---|---|
| Machine failure | `machine_failure` | 1 = failure (339 records), 0 = no failure (9,661 records) |

## Columns left out

| Column | Reason |
|---|---|
| UDI, Product ID | Identifiers, not readings |
| TWF, HDF, PWF, OSF, RNF | Failure modes. They describe the failure itself, so they would give away the answer |

## Added by this project

`record_id` is the row position in the original file, starting at 0. It matches predictions to records and is never a model input.
