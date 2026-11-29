def run():
    import torch, traceback, inspect
    from ase.build import bulk
    import materialsframework.calculators as mc
    atoms = bulk("NaCl", "rocksalt", a=5.64)
    out = {}
    # ORB
    try:
        c = mc.ORBCalculator(device="cuda").calculator
        m = c.model
        out["orb_types"] = [type(m).__name__, [n for n, _ in m.named_children()]]
        from orb_models.forcefield import atomic_system
        sig = inspect.signature(atomic_system.ase_atoms_to_atom_graphs)
        out["orb_sig"] = str(sig)
        g = atomic_system.ase_atoms_to_atom_graphs(atoms, system_config=m.system_config, device=torch.device("cuda"))
        with torch.no_grad():
            r = m.model(g) if hasattr(m, "model") else m(g)
        out["orb_out"] = {k: list(v.shape) for k, v in r.items()} if isinstance(r, dict) else str(type(r))
    except Exception:
        out["orb_err"] = traceback.format_exc()[-900:]
    # M3GNet
    try:
        p = mc.M3GNetCalculator().calculator.potential
        mdl = p.model
        out["m3g_types"] = [type(mdl).__name__, [n for n, _ in mdl.named_children()]]
        out["m3g_fwd"] = str(inspect.signature(mdl.forward))
        from pymatgen.io.ase import AseAtomsAdaptor
        s = AseAtomsAdaptor.get_structure(atoms)
        out["m3g_has"] = [a for a in dir(mdl) if "predict" in a or "embed" in a or "structure" in a]
    except Exception:
        out["m3g_err"] = traceback.format_exc()[-900:]
    # CHGNet native
    try:
        from chgnet.model import CHGNet
        from pymatgen.io.ase import AseAtomsAdaptor
        cm = CHGNet.load(use_device="cuda", verbose=False)
        r = cm.predict_structure(AseAtomsAdaptor.get_structure(atoms), return_crystal_feas=True, return_atom_feas=True)
        out["chg_out"] = {k: list(getattr(v, "shape", [])) for k, v in r.items()}
    except Exception:
        out["chg_err"] = traceback.format_exc()[-900:]
    # MACE
    try:
        c = mc.MACECalculator(device="cuda").calculator
        out["mace_desc"] = list(c.get_descriptors(atoms, invariants_only=True).shape)
    except Exception:
        out["mace_err"] = traceback.format_exc()[-900:]
    return out
