# Citation ledger

Everything this project uses, what it is used for, and its reference (`paper/references.bib` key).
Each reference was checked against the publisher, arXiv, or the project's own page on 2026-11-29.

## Data

| Item | Used for | Key |
|---|---|---|
| Matbench v0.1 (via matminer `load_dataset`) | the four tasks, their structures and targets; the 5-fold split | `dunn2020matbench` |
| Matbench leaderboard | published RF-SCM/Magpie and Dummy MAEs used as reference values (Table 1) | `matbenchlb` |
| JARVIS-DFT exfoliation energies | source of `matbench_jdft2d` | `choudhary2017jdft2d` |
| DFPT phonon database | source of `matbench_phonons` | `petretto2018phonons` |
| DFPT dielectric database | source of `matbench_dielectric` | `petousis2017dielectric` |
| Materials Project elastic database | source of `matbench_log_kvrh` | `dejong2015elastic`, `jain2013mp` |

## Features and models

| Item | Used for | Key |
|---|---|---|
| Magpie elemental-property statistics | composition baseline | `ward2016magpie` |
| matminer featurizers (ElementProperty, DensityFeatures, GlobalSymmetryFeatures, SineCoulombMatrix) | baseline features | `ward2018matminer` |
| Sine Coulomb matrix | structure part of the baseline | `faber2015sine` |
| MACE architecture | embedding model | `batatia2022mace` |
| MACE-MP foundation models; MACE-MPA-0 checkpoint (`medium-mpa-0`) | embedding checkpoint | `batatia2023foundation`, `macefoundations` |
| CHGNet 0.3.0 (trained on MPtrj, introduced in the same paper) | embedding model | `deng2023chgnet` |
| ORB v3 (`orb-v3-conservative-inf-omat`) | embedding model | `rhodes2025orbv3` |
| OMat24 (ORB training data) and sAlex (part of MACE-MPA-0 training data) | training-data provenance | `barrosoluque2024omat24` |
| M3GNet (`M3GNet-PES-MatPES-r2SCAN-2025.2`, via matgl) | embedding model | `chen2022m3gnet` |
| MatPES (M3GNet checkpoint's training data) | training-data provenance | `kaplan2025matpes` |
| MaterialsFramework | calculator wrappers on the compute server | `sariturk2025mf` |
| Random forest | regressor | `breiman2001rf` |
| Ridge regression | regressor | `hoerl1970ridge` |

## Related work (cited in Background, not used as code)

| Item | Key |
|---|---|
| franken: transfer learning from frozen MLIP features | `novelli2025franken` |
| MLIP intermediate outputs as descriptors (NMR shifts) | `shiota2024unnp` |
| MODNet (small-data property prediction; Matbench leader on dielectric) | `debreuck2021modnet` |

## Software

| Item | Key |
|---|---|
| scikit-learn | `pedregosa2011sklearn` |
| pymatgen | `ong2013pymatgen` |
| ASE | `larsen2017ase` |
| PyTorch | `paszke2019pytorch` |
| NumPy | `harris2020numpy` |
| Matplotlib | `hunter2007matplotlib` |

Not cited as papers (no paper of their own; named with version in the README and the AI-use statement):
pandas, joblib, uv, `compute-service` (Tripp5118/compute-service v0.6.5),
`autoBO-materials-framework` (ArroyaveLab, server release 611ac16), Claude Code.
