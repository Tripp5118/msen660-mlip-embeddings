"""Learning curves: test MAE vs. training-set size for each feature set x regressor x task.

Outer split: Matbench's 5-fold KFold (shuffle, random_state=18012019). Each training fold is subsampled to N
(3 seeds per N; one at full size); the test fold is never subsampled or seen in fitting.
Writes results/lc.csv (one row per fit) and appends a provenance line to runs/log.jsonl.
Run: uv run python scripts/learning_curves.py   (after featurize.py and embed_all.py)
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prov import log_run  # noqa: E402

TASKS = ["matbench_jdft2d", "matbench_phonons", "matbench_dielectric", "matbench_log_kvrh"]
TASKS = sys.argv[1:] or TASKS  # optional subset, e.g. matbench_jdft2d
SIZES = [50, 100, 200, 400, 800, 1600, 3200, 6400]
SEEDS = [0, 1, 2]
MATBENCH_SEED = 18012019
MASS_COLS = list(range(12, 18))  # MagpieData {min,max,range,mean,avg_dev,mode} AtomicWeight (checked against feature_labels)
Z_COLS = list(range(0, 6))  # MagpieData {...} Number: atomic number, r = 0.998 with mass, so it carries mass too


def features(task):
    f, e = np.load(ROOT / f"data/feat_{task}.npz"), np.load(ROOT / f"data/emb_{task}.npz")
    F = {"magpie": f["magpie"], "magpie_struct": f["magpie_struct"], **{m: e[m] for m in e.files}}
    F["mace+magpie"] = np.hstack([e["mace"], f["magpie"]])
    # mass ablation: an interatomic potential never sees atomic mass, but vibrational frequencies scale as m^-1/2
    mass = f["magpie"][:, MASS_COLS]
    F["magpie_nomass"] = np.delete(f["magpie"], MASS_COLS, axis=1)
    F["magpie_noZmass"] = np.delete(f["magpie"], MASS_COLS + Z_COLS, axis=1)
    F["orb+mass"] = np.hstack([e["orb"], mass])
    F["mace+mass"] = np.hstack([e["mace"], mass])
    return F


def regressor(name, seed):
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, max_features=1 / 3, n_jobs=1, random_state=seed)
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))


def fit_one(X, y, tr, te, reg, seed):
    m = regressor(reg, seed).fit(X[tr], y[tr])
    return float(np.abs(m.predict(X[te]) - y[te]).mean())


def jobs():
    for task in TASKS:
        y = pd.read_pickle(ROOT / f"data/{task}.pkl").iloc[:, -1].to_numpy(float)
        F = features(task)
        for fold, (tr_all, te) in enumerate(KFold(5, shuffle=True, random_state=MATBENCH_SEED).split(y)):
            dummy = float(np.abs(y[te] - y[tr_all].mean()).mean())
            sizes = [n for n in SIZES if n < len(tr_all)] + [len(tr_all)]
            for n in sizes:
                for seed in (SEEDS if n < len(tr_all) else [0]):
                    tr = np.random.default_rng([seed, fold, n]).choice(tr_all, n, replace=False)
                    for feat, X in F.items():
                        for reg in ("rf", "ridge"):
                            meta = dict(task=task, fold=fold, n=n, seed=seed, features=feat, regressor=reg,
                                        dummy_mae=dummy)
                            yield meta, (X, y, tr, te, reg, seed)


if __name__ == "__main__":
    J = list(jobs())
    print(len(J), "fits", flush=True)
    maes = Parallel(n_jobs=-1, verbose=5)(delayed(fit_one)(*a) for _, a in J)
    df = pd.DataFrame([{**m, "mae": e} for (m, _), e in zip(J, maes)])
    (ROOT / "results").mkdir(exist_ok=True)
    for task, d in df.groupby("task"):
        d.to_csv(ROOT / f"results/lc_{task}.csv", index=False)
    full = df[df.n == df.groupby(["task", "fold"]).n.transform("max")]
    table = full.groupby(["task", "features", "regressor"]).mae.mean().round(4)
    log_run("learning_curves", {"fits": len(df), "full_data_mae": {"|".join(k): v for k, v in table.items()}},
            seed=SEEDS)
    print(table.unstack())
