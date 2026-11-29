def run():
    import torch, traceback
    import materialsframework.calculators as mc
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"cuda": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for name, kw in [("MACECalculator", {"device": dev}), ("CHGNetCalculator", {"device": dev}),
                     ("ORBCalculator", {"device": dev}), ("M3GNetCalculator", {}), ("GraceCalculator", {})]:
        c = getattr(mc, name)(**kw)
        out[name] = {"model": c.model, "device": getattr(c, "device", None)}
        try:
            calc = c.calculator if hasattr(type(c), "calculator") else None
            out[name]["calculator_type"] = type(calc).__module__ + "." + type(calc).__name__
            out[name]["calculator_attrs"] = sorted(a for a in dir(calc) if not a.startswith("__"))[:80]
        except Exception:
            out[name]["err"] = traceback.format_exc()[-400:]
    return out
