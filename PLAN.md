# Plan: what we test, why, and how each piece is validated

Written 2026-11-29. The project went from idea to results in one day, so this plan was written while the work was in
progress, not entirely before it. Each hypothesis is marked with **when it was formed**: *a priori* (before seeing any
result it is tested on) or *post hoc* (after seeing a result that suggested it). Post hoc hypotheses are reported as
explanations to be tested, never as confirmed predictions.

---

## 1. Everything we are testing, and the motivation

**The setting.** Most materials property datasets are small (hundreds to a few thousand compounds), because each label
costs a DFT perturbation calculation or an experiment. At that size the representation matters more than the
regressor. The default today is hand-built features: Magpie composition statistics, sometimes with simple structure
descriptors, under a random forest. This is Matbench's reference baseline.

**The candidate.** Universal machine-learning interatomic potentials (MACE, CHGNet, ORB, M3GNet) are graph networks
trained on millions of DFT energies, forces and stresses. To predict an energy, each one computes a learned feature
vector for every atom. Those vectors can be read out of the frozen model in one forward pass, averaged over the cell,
and handed to any regressor. If they describe bonding better than tabulated elemental properties, they should be a
better and nearly free default for small-data property prediction.

**What could go wrong with that idea.** An energy model only needs to encode what the energy depends on. Properties
that depend on something else will not be served by its features. The clearest example is atomic mass: the potential
energy surface does not depend on it, but every vibrational frequency does (ω ∝ √(k/m)).

**What we test:**

1. That our pipeline measures what Matbench measures (same splits, baseline reproduced, embeddings well defined).
2. Whether frozen MLIP embeddings beat hand-built features at the full training size, task by task.
3. How that comparison changes with the number of training structures (learning curves, N = 50 to full).
4. Whether the information in the embeddings is linearly accessible (ridge vs. random forest).
5. Whether the four MLIPs differ from each other.
6. Whether embeddings and hand-built features are complementary (concatenation).
7. Why embeddings lose on the task where they lose (the mass ablation).

**Scope (what we do not test):** fine-tuning MLIPs, training graph networks on the targets, pooling other than the mean,
hyperparameter search beyond ridge's α, relaxing structures with the MLIPs, beating the Matbench leaderboard.

---

## 2. Research questions and hypotheses

### RQ0: Does our pipeline measure correctly? (validity)

The tolerances for H0a and H0b were written after the `jdft2d`, `phonons` and `dielectric` runs had been seen; only `log_kvrh`
had not been run. They are sanity checks, not findings.

- **H0a:** Our 5-fold split is Matbench's: the Dummy (train-mean) MAE equals Matbench's published Dummy MAE to 4
  decimals on all four tasks.
- **H0b:** Our hand-built baseline (Magpie+struct, RF) is within one fold standard deviation of Matbench's published
  RF-SCM/Magpie MAE on every task.
- **H0c:** A mean-pooled embedding does not depend on the choice of cell: primitive, conventional, and shuffled
  supercell agree to < 1e-3 relative difference, for every model.
- **H0d:** Fits are deterministic: rerunning a task reproduces every MAE exactly.

### RQ1: At full training size, do embeddings beat hand-built features? (a priori)

- **H1:** At least one MLIP embedding, under RF, has lower full-data MAE than the better hand-built set on tasks whose
  target is governed by bonding energetics (exfoliation energy `jdft2d`, bulk modulus `log_kvrh`).
- **Decision rule:** "beats" = the difference in fold-mean MAE exceeds the standard error of that difference over the
  5 folds (paired by fold). Otherwise, "no detectable difference".

### RQ2: How does the comparison depend on N? (a priori)

- **H2:** The relative advantage of embeddings, MAE(embedding)/MAE(Magpie), is largest at small N and shrinks toward
  1 as N grows, because a pretrained representation matters most when the regressor has little data to learn its own.
- **Measured by:** the ratio curve vs. N (Fig. 4), and its slope.

### RQ3: Is the information linearly accessible? (a priori)

- **H3:** Ridge on embeddings comes much closer to RF on embeddings than ridge on Magpie comes to RF on Magpie. Learned
  features should be closer to linear in the target than raw elemental statistics.
- **Measured by:** MAE(ridge)/MAE(RF) per representation and task at full size.

### RQ4: Do the MLIPs differ? (exploratory, no directional hypothesis)

- Reported as the spread across the four models. We do not rank-order them a priori, because they differ in
  architecture, training data (MPtrj, sAlex, OMat24, MatPES r2SCAN) and embedding width (64 vs. 256) all at once, and
  four models cannot separate those causes.

### RQ5: Are embeddings and hand-built features complementary? (a priori)

- **H5:** MACE+Magpie (concatenated) is at least as good as the better of the two alone on every task.

### RQ6: Why do embeddings lose on phonons? (post hoc: formed after seeing the phonon result)

- **Observation that prompted it:** on `phonons`, every embedding was 30–60% worse than Magpie at full size.
- **H6a (weak form):** MLIP embeddings lack atomic mass. Adding Magpie's six atomic-weight statistics to an embedding
  closes a large part of the gap on `phonons` and does little on the other three tasks.
- **H6b (strong form):** Magpie's advantage on `phonons` comes from its mass information. Removing mass (and atomic
  number, which correlates with mass at r = 0.998) from Magpie makes it much worse on `phonons`.
- **Status after testing on phonons:** H6a supported (MACE 104.9 → 73.9, ORB 90.7 → 72.0). H6b **not supported**
  (Magpie 64.8, Magpie−mass 64.3, Magpie−Z−mass 62.8). Magpie appears to carry mass redundantly through other
  correlated elemental properties, so the strong form cannot be tested by deleting columns. Both are reported.

---

## 3. Development steps, each with its validation

Each step has one check that fails if the step is implemented wrong. `scripts/validate.py` runs the automated ones.

| # | Step | Implementation | Validation (pass/fail) | Status |
|---|---|---|---|---|
| S1 | Get data | `scripts/fetch_data.py` | 4 tasks with 636 / 1,265 / 4,764 / 10,987 rows; refetch equals cached | done |
| S2 | Baseline features | `scripts/featurize.py` | shapes (n, 132) and (n, 138 + max atoms); no NaN rows | done |
| S3 | Reach the compute server | `mf.py`, tunnel, token | `/health` ok; authenticated `jobs()` returns | done |
| S4 | Find each model's feature hook | `jobs/probe*.py` | each model returns a per-atom array on GPU for NaCl | done |
| S5 | Embed all structures | `jobs/embed.py`, `scripts/embed_all.py` | one row per structure per model; dims 256/64/256/64; finite | done |
| S6 | Embedding check (H0c) | `scripts/check_embeddings.py` | max relative difference < 1e-3 for all models | done: pass |
| S7 | Split check (H0a) | `scripts/validate.py` | Dummy MAE equals Matbench's to 4 decimals | done: pass on 4/4 |
| S8 | Baseline check (H0b) | `scripts/validate.py` | Magpie+struct RF within 1 fold sd of published RF-SCM/Magpie | done: pass on 3/4; log_kvrh is a documented deviation (our baseline is better; Magpie alone passes) |
| S9 | Learning curves | `scripts/learning_curves.py` | row count = expected product of tasks × folds × sizes × seeds × features × regressors; no missing cell | done: 8,360 fits, complete |
| S10 | Determinism (H0d) | rerun one task | identical MAE in every row | done: pass (phonons) |
| S11 | Statistics for RQ1–RQ6 | `scripts/stats.py` | paired fold differences and their s.e.; each hypothesis gets a verdict line in `results/verdicts.md` | done |
| S12 | Figures and tables | `scripts/figures.py` | every figure regenerates from `results/*.csv` alone | done |
| S13 | Paper | `paper/` | builds with no undefined references; every number traces to `results/` | done (10 pages) |
| S14 | One-command reproduction | `reproduce.sh` | fresh clone + `./reproduce.sh` regenerates figures, verdicts and PDF | see commit log |
| S15 | Provenance | `prov.py` | every result-producing script appended a line to `runs/log.jsonl` | done |

---

## 4. One-command reproduction

```sh
./reproduce.sh          # from committed results: validate, statistics, figures, paper (minutes, laptop)
./reproduce.sh --all    # from scratch: data, features, embeddings (needs the compute server), fits, then the above
```

The default path does not need the GPU server, because the embeddings are the only step that does, and their
outputs (`results/lc_*.csv`, every fit) are committed.

---

## 5. Outcomes (final run, 2026-11-29; details in `results/verdicts.md`)

| Hypothesis | Verdict |
|---|---|
| H0a same splits | supported, 4/4 tasks |
| H0b baseline reproduces Matbench | 3/4; on log_kvrh ours is better (extra structure features), Magpie alone reproduces |
| H0c cell invariance | supported |
| H0d determinism | supported (phonons rerun identical) |
| H1 embeddings beat hand-built (jdft2d, log_kvrh) | not supported; embeddings beat composition-only Magpie on 3/4 tasks but never Magpie+struct |
| H2 advantage largest at small N | rejected (4 of 16 pairs) |
| H3 embeddings linearly accessible | supported, 4/4 tasks |
| RQ4 MLIP spread | best model differs per task; spread 6-21% |
| H5 concatenation not worse | supported (-1% to -6%) |
| H6a (post hoc) embeddings lack mass | supported (phonons -30% MACE, -21% ORB; others within 2%) |
| H6b (post hoc) Magpie's edge is its mass columns | not supported (cannot remove mass from Magpie by deleting columns) |
