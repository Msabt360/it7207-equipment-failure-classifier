#!/usr/bin/env bash
# Runs the whole capstone from a SageMaker notebook terminal:  bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

python=""
for candidate in /home/ec2-user/anaconda3/envs/python3/bin/python python3.11 python3.12 python3.10 python3; do
  if command -v "$candidate" >/dev/null &&
    "$candidate" -c 'import sys; sys.exit(not (3, 9) <= sys.version_info[:2] <= (3, 12))'; then
    python="$candidate"
    break
  fi
done
if [ -z "$python" ]; then
  echo "No Python 3.9 to 3.12 found"
  exit 1
fi

echo "Setting up packages (a few minutes the first time)..."
[ -x .venv/bin/python ] || "$python" -m venv .venv
.venv/bin/python -m pip install -q --prefer-binary --disable-pip-version-check -r requirements.txt
exec .venv/bin/python tools/run_notebook.py "$@"
