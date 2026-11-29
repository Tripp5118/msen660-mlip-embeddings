"""Server-side job: frozen MLIP embeddings for a batch of structures.

Input  structures: list of pymatgen Structure dicts; models: subset of MODELS.
Output {model: [[float]*d per structure]}, mean over atoms of the last message-passing layer's per-atom features
(MACE: invariant descriptors of all layers, its own get_descriptors). No relaxation: the structures are already
DFT-relaxed, and the frozen model only reads them.
"""
MODELS = ("mace", "chgnet", "orb", "m3gnet")


def run(structures, models=MODELS):
    import time
    import numpy as np
    import torch
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = [Structure.from_dict(s) for s in structures]
    A = [AseAtomsAdaptor.get_atoms(s) for s in S]
    out, info = {}, {"device": dev, "n": len(S)}

    def pool(x):
        return np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=np.float64).mean(0).tolist()

    for m in models:
        t = time.time()
        if m == "mace":
            from materialsframework.calculators import MACECalculator
            c = MACECalculator(device=dev).calculator
            out[m] = [pool(c.get_descriptors(a, invariants_only=True)) for a in A]
            info["mace_model"] = MACECalculator(device=dev).model
        elif m == "chgnet":
            from chgnet.model import CHGNet
            c = CHGNet.load(use_device=dev, verbose=False)
            out[m] = [pool(c.predict_structure(s, return_atom_feas=True)["atom_fea"]) for s in S]
            info["chgnet_model"] = c.version
        elif m == "orb":
            from materialsframework.calculators import ORBCalculator
            w = ORBCalculator(device=dev)
            c = w.calculator
            vecs = []
            for a in A:
                b = c.adapter.from_ase_atoms(atoms=a, max_num_neighbors=c.max_num_neighbors, edge_method=c.edge_method,
                                             half_supercell=c.half_supercell, device=c.device).to(c.device)
                with torch.no_grad():
                    r = c.model.model(b)
                vecs.append(pool(r["node_features"]))
            out[m], info["orb_model"] = vecs, w.model
        elif m == "m3gnet":
            from materialsframework.calculators import M3GNetCalculator
            w = M3GNetCalculator()
            mdl = w.calculator.potential.model
            last = f"gc_{len(mdl.graph_layers)}"
            vecs = []
            for s in S:
                with torch.no_grad():
                    mdl.predict_structure(s)
                vecs.append(pool(mdl.feature_dict[last]["node_feat"]))
            out[m], info["m3gnet_model"] = vecs, w.model
        info[f"{m}_s"] = round(time.time() - t, 2)
        info[f"{m}_dim"] = len(out[m][0])
    return {"emb": out, "info": info}
