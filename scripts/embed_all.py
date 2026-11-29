"""Compute frozen MLIP embeddings for every task on the materials-framework server.

Needs the SSH tunnel to the server on :8300 (see README). Resumable: each batch is cached in data/emb_cache/,
and finished tasks are written to data/emb_<task>.npz with one array per model.
Run: uv run python scripts/embed_all.py
"""
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mf import run  # noqa: E402
from prov import log_run  # noqa: E402

TASKS = ["matbench_jdft2d", "matbench_phonons", "matbench_dielectric", "matbench_log_kvrh"]
BATCH = 500
CACHE = ROOT / "data/emb_cache"
CACHE.mkdir(parents=True, exist_ok=True)

for task in TASKS:
    out = ROOT / f"data/emb_{task}.npz"
    if out.exists():
        continue
    df = pd.read_pickle(ROOT / f"data/{task}.pkl")
    parts, info = [], None
    for b in range(0, len(df), BATCH):
        f = CACHE / f"{task}_{b:06d}.json"
        if not f.exists():
            t = time.time()
            r = run(ROOT / "jobs/embed.py", timeout_s=3600, structures=[s.as_dict() for s in df.structure.iloc[b:b + BATCH]])
            f.write_text(json.dumps(r))
            print(f"{task} {b}/{len(df)} {time.time() - t:.0f}s", flush=True)
        r = json.loads(f.read_text())
        parts.append(r["emb"])
        info = r["info"]
    arrays = {m: np.concatenate([np.asarray(p[m]) for p in parts]) for m in parts[0]}
    assert all(len(a) == len(df) for a in arrays.values())
    np.savez(out, **arrays)
    log_run(f"embed_{task}", {k: v for k, v in info.items() if not k.endswith("_s")}, model="none (frozen MLIPs, see result)")
    print("wrote", out, {m: a.shape for m, a in arrays.items()}, flush=True)
