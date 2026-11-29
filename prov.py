"""Provenance: append what produced each result to runs/log.jsonl at run time."""
import datetime
import hashlib
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent
LOG = ROOT / "runs/log.jsonl"


def log_run(name, result, seed=None, model="none"):
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        cli = subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        cli = "unknown"
    rec = {"run": name, "model": model, "agent_cli": cli or "unknown",
           "lockfile": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
           "evaluator": (git("rev-parse", "HEAD") or "uncommitted") + ("-dirty" if git("status", "--porcelain") else ""),
           "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "seed": seed,
           "result": result}
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
