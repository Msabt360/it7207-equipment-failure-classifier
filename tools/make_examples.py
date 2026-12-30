"""Write examples/valid_cases.json from held-out test records of both classes."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from capstone.data import ROOT, SEED, TARGET, load_raw, select_columns, split
from capstone.features import INPUT_FIELDS

test = split(select_columns(load_raw()))["test"]
cases = []
for label in (1, 0):
    for record_id, row in test[test[TARGET] == label].sample(4, random_state=SEED).iterrows():
        reading = {f: row[f] if f == "type" else float(row[f]) for f in INPUT_FIELDS}
        cases.append({"record_id": int(record_id), "actual_class": label, "reading": reading})
path = ROOT / "examples" / "valid_cases.json"
path.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {len(cases)} cases to {path.name}")
