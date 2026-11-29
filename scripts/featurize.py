"""Hand-built baseline features, modeled on Matbench's RF-SCM/Magpie baseline.

  magpie        ElementProperty(magpie): 132 composition statistics
  magpie_struct magpie + DensityFeatures(density, vpa) + GlobalSymmetryFeatures + SineCoulombMatrix eigenvalues (zero-padded)

Writes data/feat_<task>.npz with arrays magpie, magpie_struct.
Run: uv run python scripts/featurize.py
"""
import pathlib
import warnings

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures, SineCoulombMatrix

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
TASKS = ["matbench_jdft2d", "matbench_phonons", "matbench_dielectric", "matbench_log_kvrh"]


def featurize(df):
    comp = [s.composition for s in df.structure]
    magpie = np.array(ElementProperty.from_preset("magpie", impute_nan=True).featurize_many(comp, pbar=False, ignore_errors=True), float)
    dens = np.array(DensityFeatures(["density", "vpa"]).featurize_many(df.structure, pbar=False, ignore_errors=True), float)
    sym = GlobalSymmetryFeatures(["spacegroup_num", "crystal_system_int", "is_centrosymmetric", "n_symmetry_ops"])
    sym = np.array(sym.featurize_many(df.structure, pbar=False, ignore_errors=True), float)
    scm = SineCoulombMatrix(flatten=True).fit(df.structure)
    scm = np.array(scm.featurize_many(df.structure, pbar=False), float)
    print("  rows with a NaN feature (zero-filled):", int(np.isnan(np.hstack([magpie, dens, sym])).any(1).sum()))
    X = np.nan_to_num(np.hstack([magpie, dens, sym, scm]))
    return {"magpie": np.nan_to_num(magpie), "magpie_struct": X}


if __name__ == "__main__":
    for task in TASKS:
        out = ROOT / f"data/feat_{task}.npz"
        if out.exists():
            continue
        F = featurize(pd.read_pickle(ROOT / f"data/{task}.pkl"))
        np.savez(out, **F)
        print(task, {k: v.shape for k, v in F.items()}, flush=True)
