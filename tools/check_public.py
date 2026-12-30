"""Look for AWS secrets and account details before publishing.

    python tools/check_public.py             files Git would publish
    python tools/check_public.py --history   also every earlier commit
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_AWS_ACCOUNTS = {"683313688378", "246618743249"}  # AWS's own image registries
PATTERNS = {
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "AWS secret or session token": re.compile(
        r"aws_(?:secret_access_key|session_token)[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9/+=]{20,}", re.I
    ),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "AWS account ID": re.compile(r"(?<![\w.])\d{12}(?!\w)"),
}


def scan(text, private_values=()):
    """Return the kinds of private detail found in text."""
    found = set()
    for kind, pattern in PATTERNS.items():
        if any(match not in PUBLIC_AWS_ACCOUNTS for match in pattern.findall(text)):
            found.add(kind)
    if any(value and value in text for value in private_values):
        found.add("value from config.json")
    return sorted(found)


def git(*args):
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None


def main():
    config = ROOT / "config.json"
    settings = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    private = [settings.get("bucket"), settings.get("role_arn")]
    listed = git("ls-files", "-co", "--exclude-standard") if (ROOT / ".git").exists() else None
    if listed is None:
        print("This folder is not a Git repository yet. Run 'git init' first.")
        return 1
    problems = 0
    names = [n for n in listed.splitlines() if (ROOT / n).is_file()]
    for name in names:
        for kind in scan((ROOT / name).read_text(encoding="utf-8", errors="replace"), private):
            print(f"FOUND {kind} in {name}")
            problems += 1
    if "--history" in sys.argv:
        for kind in scan(git("log", "-p", "--all") or "", private):
            print(f"FOUND {kind} in Git history")
            problems += 1
    print(f"Checked {len(names)} files: {problems} problem(s). Also check images by eye.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
