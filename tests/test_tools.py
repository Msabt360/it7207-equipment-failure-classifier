import zipfile

import check_public
import make_submission
import run_notebook


def test_secret_patterns_are_found():
    assert check_public.scan("id " + "ASIA" + "A1B2C3D4E5F6G7H8") == ["AWS access key"]
    assert check_public.scan("arn:aws:iam::" + "1" * 12 + ":role/x") == ["AWS account ID"]
    assert check_public.scan("my-lab-bucket", ["my-lab-bucket"]) == ["value from config.json"]


def test_ordinary_results_are_not_flagged():
    text = "score 0.123456789012, sha dc6630cd9b1f0f853922, 683313688378.dkr.ecr"
    assert check_public.scan(text) == []


def test_submission_zip_leaves_out_private_settings(tmp_path):
    target, count = make_submission.build(tmp_path / "test.zip")
    names = zipfile.ZipFile(target).namelist()
    assert len(names) == count
    assert "IT7207-Capstone/capstone/client.py" in names
    assert not [n for n in names if "config.json" in n or ".venv" in n or ".git/" in n]


def test_lab_bucket_is_chosen_only_when_obvious():
    assert run_notebook.choose_bucket(["logs", "abc-labbucket-1"]) == "abc-labbucket-1"
    assert run_notebook.choose_bucket(["only-one"]) == "only-one"
    assert run_notebook.choose_bucket(["a", "b"]) is None
    assert run_notebook.choose_bucket([]) is None
