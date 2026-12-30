"""Run capstone.ipynb from start to finish, save it, and build the export zip.

It pauses before the endpoint is deleted, so screenshots can be taken. If any
step fails, it deletes this project's endpoints and still saves the notebook.
"""

import json
import re
import select
import sys
from pathlib import Path

import boto3
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import make_submission

from capstone import sagemaker_ops as ops

NOTEBOOK = ROOT / "capstone.ipynb"
PAUSE_BEFORE = "ops.delete_deployment(sm, deployment)"
PAUSE_MINUTES = 15


def choose_bucket(names):
    """Pick the lab's bucket if it is obvious, otherwise return None."""
    labelled = [n for n in names if "labbucket" in n.lower()]
    if len(labelled) == 1:
        return labelled[0]
    return names[0] if len(names) == 1 else None


def ensure_config():
    path = ROOT / "config.json"
    if path.exists():
        return ops.load_config()
    config = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    try:
        s3 = boto3.Session(region_name=config["region"]).client("s3")
        names = [b["Name"] for b in s3.list_buckets()["Buckets"]]
    except Exception as error:
        print("Could not list the S3 buckets:", type(error).__name__)
        names = []
    bucket = choose_bucket(names)
    if not bucket:
        print("Buckets found:", *(names or ["none"]), sep="\n  ")
        bucket = input("Paste the name of your lab's S3 bucket: ").strip()
    config["bucket"] = bucket
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def wait_for_enter(minutes):
    try:
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], minutes * 60)[0]:
            sys.stdin.readline()
    except OSError:  # no usable keyboard input, so carry on without a pause
        pass


def main():
    config = ensure_config()
    notebook = nbformat.read(NOTEBOOK, as_version=4)

    def announce(cell, cell_index):
        before = notebook.cells[cell_index - 1]
        if before.cell_type == "markdown" and before.source.startswith("## "):
            print(before.source.splitlines()[0].removeprefix("## "), flush=True)
        if PAUSE_BEFORE in cell.source:
            print(
                "\n>>> PAUSED: the endpoint is running. Take your screenshots now.\n"
                f">>> Press Enter to continue. It continues by itself after {PAUSE_MINUTES} minutes.",
                flush=True,
            )
            wait_for_enter(PAUSE_MINUTES)

    client = NotebookClient(
        notebook,
        timeout=3600,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        on_cell_start=announce,
    )
    failed = False
    try:
        client.execute()
    except (Exception, KeyboardInterrupt) as error:  # clean up whatever went wrong
        failed = True
        message = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).strip() or type(error).__name__
        print("\nSTOPPED. Last lines of the error:\n" + "\n".join(message.splitlines()[-8:]))
        print("\nDeleting anything this run left on AWS...")
        try:
            ops.delete_leftovers(ops.session(config).client("sagemaker"))
        except Exception as cleanup_error:
            print("CLEANUP FAILED. Delete the endpoint in the SageMaker console now.")
            print(cleanup_error)
    finally:
        nbformat.write(notebook, NOTEBOOK)
    target, count = make_submission.build()
    print(f"\n{'FAILED' if failed else 'FINISHED'}. Download {target.name} ({count} files).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
