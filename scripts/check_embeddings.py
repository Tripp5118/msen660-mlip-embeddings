"""Sanity check: a mean-pooled embedding must not depend on the choice of cell.

For three crystals, embed the primitive cell, the conventional cell, and a 2x2x2 supercell (with the atom order
shuffled) and report the largest relative difference to the primitive-cell vector, per model.
Run: uv run --group embed python scripts/check_embeddings.py   (needs the tunnel; see README)
"""
import json
import pathlib
import sys

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mf import run  # noqa: E402
from prov import log_run  # noqa: E402

conv = {
    "NaCl": Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
    "Si": Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]]),
    "TiO2": Structure.from_spacegroup("P4_2/mnm", Lattice.tetragonal(4.59, 2.96), ["Ti", "O"],
                                      [[0, 0, 0], [0.305, 0.305, 0]]),
}
cells, keys = [], []
rng = np.random.default_rng(0)
for name, c in conv.items():
    prim = SpacegroupAnalyzer(c).get_primitive_standard_structure()
    sup = c * (2, 2, 2)
    sup = Structure.from_sites([sup[i] for i in rng.permutation(len(sup))])
    for kind, s in (("primitive", prim), ("conventional", c), ("supercell_shuffled", sup)):
        cells.append(s.as_dict()), keys.append((name, kind, len(s)))

emb = run(ROOT / "jobs/embed.py", structures=cells)["emb"]
out = {}
for m, V in emb.items():
    V = np.asarray(V)
    for i, (name, kind, n) in enumerate(keys):
        if kind == "primitive":
            ref = V[i]
            continue
        out[f"{m}|{name}|{kind}({n} atoms)"] = float(np.abs(V[i] - ref).max() / (np.abs(ref).max() + 1e-12))
worst = {m: max(v for k, v in out.items() if k.startswith(m + "|")) for m in emb}
print(json.dumps(out, indent=1))
print("worst relative difference per model:", worst)
log_run("check_embeddings_cell_invariance", {"per_case": out, "worst": worst})
assert all(w < 1e-3 for w in worst.values()), worst
