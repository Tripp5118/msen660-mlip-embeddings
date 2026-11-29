# Frozen MLIP embeddings vs. hand-built features for small materials datasets

MSEN 660 final project. Do the per-atom features learned by universal machine-learning interatomic potentials
(MACE, CHGNet, ORB, M3GNet), used frozen and mean-pooled, predict materials properties better than the hand-built
composition and structure features that Matbench uses as its baseline? And how does the answer change with the
number of training structures?

The write-up is `paper/main.pdf`. What each reference is used for is in `CITATIONS.md`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`.

```sh
uv sync                                  # analysis environment
uv sync --group embed                    # also installs the compute-server client (only needed to recompute embeddings)
```

## Reproduce

| Step | Command | Writes | Where it ran for the paper |
|---|---|---|---|
| 1 Data | `uv run python scripts/fetch_data.py` | `data/matbench_*.pkl` | laptop |
| 2 Baseline features | `uv run python scripts/featurize.py` | `data/feat_*.npz` | laptop (~2 min) |
| 3 MLIP embeddings | `uv run --group embed python scripts/embed_all.py` | `data/emb_*.npz` | compute server (GPU), ~40 min |
| 4 Embedding check | `uv run --group embed python scripts/check_embeddings.py` | `runs/log.jsonl` | compute server |
| 5 Learning curves | `uv run python scripts/learning_curves.py` | `results/lc_*.csv` | 20-core workstation, ~20 min |
| 6 Figures, table | `uv run python scripts/figures.py` | `figures/` | laptop |
| 7 Paper | `cd paper && latexmk -pdf main.tex` | `paper/main.pdf` | laptop |

`results/lc_*.csv` (every fit) is committed, so step 6 regenerates every figure and number in the paper without
steps 1–5. `data/` is not committed (about 150 MB). Step 5 accepts task names to run a subset:
`uv run python scripts/learning_curves.py matbench_jdft2d`.

### Step 3: the compute server

Embeddings are computed by `jobs/embed.py`, which runs inside the
[materials-framework](https://github.com/ArroyaveLab/autoBO-materials-framework) container (server release
`611ac16`) through the [compute-service](https://github.com/Tripp5118/compute-service) client (`v0.6.5`).
The container wraps [MaterialsFramework](https://github.com/dogusariturk/MaterialsFramework) and its MLIP
calculators. `mf.py` expects:

- an SSH tunnel to the container: `ssh -N -L 8300:127.0.0.1:8300 <server>`
- a job token in `~/.config/msen660/mf.token` (mode 600; issued by the lab dashboard, never committed)

Without access to that server, steps 3–4 can be rerun anywhere the same packages are installed. `jobs/embed.py` is
plain Python with one entry point, `run(structures, models)`. Checkpoints: MACE `medium-mpa-0`, CHGNet `0.3.0`,
ORB `orb-v3-conservative-inf-omat`, M3GNet `M3GNet-PES-MatPES-r2SCAN-2025.2`.

## Data

The Matbench v0.1 tasks (Dunn et al., 2020), downloaded by matminer from the Materials Project's ML server:
`matbench_jdft2d` (636 structures, exfoliation energy, from JARVIS-DFT), `matbench_phonons` (1,265, last phonon
DOS peak), `matbench_dielectric` (4,764, refractive index), `matbench_log_kvrh` (10,987, log10 bulk modulus).
Sources and licenses are those of Matbench and its parent databases; see `CITATIONS.md`.

## Provenance

Every script that produces a result appends a record to `runs/log.jsonl` at run time: the model (none for the fits;
the MLIP checkpoints for embeddings), agent CLI version, `uv.lock` hash, git commit, date, and seeds.

## Layout

```
scripts/   fetch_data, featurize, embed_all, check_embeddings, learning_curves, figures
jobs/      code that runs on the compute server (embed.py; probe*.py were used to find each model's feature hook)
mf.py      submits a job file to the compute server
prov.py    provenance log
results/   one row per fit (task, fold, n, seed, features, regressor, MAE)
figures/   paper figures and the full-data table
paper/     LaTeX source and references.bib
```
