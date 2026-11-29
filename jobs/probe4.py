def run():
    import inspect
    from orb_models.forcefield.inference.calculator import ORBCalculator
    from matgl.models import M3GNet
    import orb_models.forcefield as of, pkgutil
    return {"orb_calc": inspect.getsource(ORBCalculator.calculate)[:2500],
            "orb_mods": [m.name for m in pkgutil.walk_packages(of.__path__, "orb_models.forcefield.")][:60],
            "m3g_pred": inspect.getsource(M3GNet.predict_structure)[:2500],
            "m3g_fwd_tail": inspect.getsource(M3GNet.forward)[-1800:]}
