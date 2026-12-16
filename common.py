import json
import hashlib
from pathlib import Path

C = json.loads(Path("config.json").read_text())
R = Path("reports")
A = Path("artifacts")


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf8", newline="\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_id():
    files = sorted(Path(".").glob("*.py")) + [Path("config.json")]
    return hashlib.sha256("".join(sha(p) for p in files).encode()).hexdigest()
