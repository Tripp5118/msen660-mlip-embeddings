"""Download the four Matbench v0.1 tasks (via matminer) to data/<task>.pkl.

Run: uv run python scripts/fetch_data.py
"""
import pathlib

from matminer.datasets import load_dataset

ROOT = pathlib.Path(__file__).resolve().parents[1]
TASKS = ["matbench_jdft2d", "matbench_phonons", "matbench_dielectric", "matbench_log_kvrh"]

if __name__ == "__main__":
    (ROOT / "data/matminer").mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        out = ROOT / f"data/{t}.pkl"
        if out.exists():
            continue
        df = load_dataset(t, data_home=str(ROOT / "data/matminer"))
        df.to_pickle(out)
        print(t, df.shape)
