"""Published Matbench v0.1 numbers we check against (matbench.materialsproject.org per-task leaderboards, read 2026-11-29).

task: (RF-SCM/Magpie mean MAE, its sd over folds, Dummy mean MAE)
"""
MATBENCH = {
    "matbench_jdft2d": (50.0440, 8.6271, 67.2851),
    "matbench_phonons": (67.6126, 8.9900, 323.9822),
    "matbench_dielectric": (0.4196, 0.0750, 0.8088),
    "matbench_log_kvrh": (0.0820, 0.0027, 0.2897),
}
TASKS = list(MATBENCH)
EMBEDDINGS = ["mace", "chgnet", "orb", "m3gnet"]
HANDBUILT = ["magpie", "magpie_struct"]
