def run():
    import torch, importlib, traceback
    out = {"cuda": torch.cuda.is_available(), "torch": torch.__version__}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import materialsframework.calculators as mc
    out["calculators"] = [n for n in dir(mc) if n.endswith("Calculator")]
    for name, kw in [("MACECalculator", {"device": dev}), ("CHGNetCalculator", {"device": dev}),
                     ("ORBCalculator", {"device": dev}), ("M3GNetCalculator", {}), ("GraceCalculator", {})]:
        try:
            c = getattr(mc, name)(**kw)
            d = {"attrs": [a for a in vars(c)]}
            for a, v in vars(c).items():
                d[a] = type(v).__module__ + "." + type(v).__name__
            # look one level down for torch modules / ase calculators
            for a, v in vars(c).items():
                if hasattr(v, "__dict__") and not isinstance(v, (str, int, float)):
                    d[a + ".attrs"] = [k + ":" + type(x).__name__ for k, x in list(vars(v).items())[:25]]
            out[name] = d
        except Exception:
            out[name] = traceback.format_exc()[-600:]
    for pkg in ["mace", "chgnet", "orb_models", "matgl", "tensorpotential", "matminer", "pymatgen"]:
        try:
            m = importlib.import_module(pkg); out["v_" + pkg] = getattr(m, "__version__", "?")
        except Exception as e:
            out["v_" + pkg] = "MISSING " + str(e)[:80]
    return out
