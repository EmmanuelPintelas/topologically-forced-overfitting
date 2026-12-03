# Topologically Forced Overfitting: Cohomological Obstructions to Lipschitz Interpolation

This repository contains the complete code, the raw results and the figure and table generators for the paper

> Emmanuel Pintelas, *Topologically Forced Overfitting: Cohomological Obstructions to Lipschitz Interpolation*.
> Manuscript submitted for publication, 2026.

Every table, figure and number of the paper is produced by the scripts in `code/` from the raw outputs in
`results/`. The script `code/check_paper_numbers.py` recomputes each number that the text quotes and reports
whether it matches. The raw outputs in `results/` are the files from which the paper was made, unchanged.

## Contents

| Path | Content |
|---|---|
| `code/cohom.py` | Core algorithms: exact threshold $L^\ast$ (bisection with Floyd–Warshall negative-cycle detection), loop thresholds, cohomological threshold $L_{\mathrm{coh}}$ (Kruskal order with a weighted union–find), vorticity, fractional magnetic Laplacian |
| `code/cohom_graph.py` | Sparse versions: $L^\ast_G$ by Bellman–Ford, kNN and Delaunay graphs, stretch factors |
| `code/verify_theorems.py`, `code/verify2.py` | Brute-force verification of the exact results (Table 1) |
| `code/exp_orbit.py` | Rotation orbits of an MNIST digit (Sec. 7.2, Fig. 1, Table 2) |
| `code/exp_extra.py` | Exact $L^\ast$ on the GPU up to $n=4096$ (Fig. 2a) and the Monte Carlo test of the vortex law (Fig. 3a) |
| `code/exp_noise2d.py` | Label noise on the unit square (Sec. 7.3, Fig. 3, Table 3) |
| `code/download_coil20.py`, `code/coil_data.py`, `code/exp_coil.py` | COIL-20 object poses (Sec. 7.4, Fig. 5, Table 6) |
| `code/exp_cohreg.py` | Cohomological regularisation versus uniform Lipschitz penalties (Sec. 7.5, Fig. 6, Table 4) |
| `code/exp_kclass.py` | Forced confusion of $K$-class classifiers, continuous Sperner lemma (Sec. 7.6) |
| `code/exp_timing.py` | Wall-clock times of the diagnostics (Sec. 7.7, Table 5) |
| `code/make_figures.py`, `code/make_figures2.py`, `code/fig_fields.py` | Figures and table rows |
| `code/check_paper_numbers.py` | Recomputes and checks every number quoted in the paper |
| `reproduce_all.py` | Runs everything from scratch, stage by stage, with logs |
| `results/` | Raw outputs (JSON, NPZ) and console logs of the runs reported in the paper |
| `outputs/figures/`, `outputs/tables/` | The figures and table rows as they appear in the paper |
| `outputs/published_tables.json` | Copy of the table rows printed in the paper, used by the checker |
| `LICENSE` | MIT License |

## Installation

The paper was produced with Python 3.13.5 on Windows 10 with an NVIDIA RTX 3070 Laptop GPU (8 GB) and CUDA 11.8.
Python 3.11 or newer is required by the pinned NumPy and SciPy versions.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For the CUDA 11.8 build of PyTorch that was used for the paper, install PyTorch first with
`pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118`.
All scripts also run on a CPU, but the network experiments are then much slower.

## Quick check from the included raw results (under a minute, no GPU needed)

```bash
python code/make_figures.py
python code/make_figures2.py
python code/check_paper_numbers.py
```

The first two commands regenerate the table rows in `outputs/tables/` and five of the six figures from `results/`.
Figure 1 shows the rotated MNIST digit, so the first command downloads MNIST (about 12 MB) through torchvision
on first use. The third command recomputes every number quoted in the paper and compares the regenerated table
rows with those printed in the paper. Its last line should read `93 claims checked: 93 pass, 0 fail.`
Figure 4 (`fig_fields.py`) retrains two networks and is best run on a GPU.

## Data

* **MNIST** is downloaded automatically by torchvision into `code/data/MNIST` on first use.
* **COIL-20** (S. A. Nene, S. K. Nayar and H. Murase, Columbia University technical report CUCS-005-96, 1996)
  is not redistributed here. `python code/download_coil20.py` downloads `coil-20-proc.zip` from the
  [Columbia CAVE page](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php), verifies its SHA-256
  checksum, extracts the 1440 images and builds `code/data/coil20.npz`. If you already have the zip file, pass its
  path: `python code/download_coil20.py path/to/coil-20-proc.zip`.
* All other data are synthetic and generated from fixed seeds.

## Full reproduction from scratch

```bash
python reproduce_all.py            # all stages, in order
python reproduce_all.py --list     # the stages and the commands they run
python reproduce_all.py noise check
```

Each stage writes its raw output to `results/`, the console output of every command to `logs/`, and the
regenerated figures and table rows to `outputs/`. The last stage runs the checker on the new raw outputs. A re-run
overwrites the published files in `results/` and `outputs/`. Since they are under version control, `git status`
then lists every file that changed, and `git diff` shows how.

| Stage | Paper items | Minutes (RTX 3070 Laptop) |
|---|---|---|
| `verify` | Table 1 | 8 |
| `orbit` | Sec. 7.2, Fig. 1, Table 2 | 4 |
| `scaling` | Sec. 7.2, Fig. 2a | 4 |
| `noise` | Sec. 7.3, Fig. 3, Table 3 | 7 |
| `vortex` | Table 1, Fig. 3a | < 1 |
| `coil` | Sec. 7.4, Fig. 5, Table 6 | 10 |
| `cohreg` | Sec. 7.5, Fig. 6, Table 4 | 18 |
| `kclass` | Sec. 7.6 | 6 |
| `timing` | Sec. 7.7, Table 5 | 1 |
| `figures` | all figures and table rows | < 1 |
| `check` | every quoted number | < 1 |

## Determinism

All random numbers come from seeded generators (`numpy.random.default_rng(seed)` and `torch.manual_seed(seed)`),
and every seed is fixed in the scripts. To test the pipeline, a copy of this repository was made in which
`results/` and `outputs/` were deleted (except `outputs/published_tables.json`), and `python reproduce_all.py` was
run on the machine used for the paper. It took 59 minutes. MNIST and the COIL-20 zip file were placed in the copy
beforehand, so nothing was downloaded, and `download_coil20.py` verified the checksum of the zip file. The re-run
reproduced 44 of the 54 raw output files bit for bit, and the other 10 differ only in wall-clock times. The four
table-row files and the six figures were identical to those of the paper (the figures pixel for pixel). The checker
passed 92 of its 93 claims. The remaining claim, the 21 time entries of Table 5, was reported on a TIME line: the
new times were between 0.52 and 1.34 times the published ones.

Wall-clock times are the only outputs that change from run to run: the timing fields of the JSON files, the
times printed in some logs, and Table 5. The two logs in `results/verify/` also end with the output of the shell's
`time` command, which recorded their run time for the paper and is not printed by the scripts themselves. On other
hardware, or with other library versions, floating-point results (in particular those of network training on a
GPU) can differ in the last digits. The checker then reports every quoted number that changes, with both values,
so that the size of each difference is visible.

## What the checker verifies

`code/check_paper_numbers.py` evaluates 93 claims. They include the verification results of Table 1,
the exactness statements of Sec. 7.2 (one wild edge per scalar network, the Lipschitz constant of trained networks
relative to $L^\ast$, the Kirszbraun constant of vector heads, zeros on cone fillings), the vortex statistics and
defect counts of Sec. 7.3, all COIL-20 statements of Sec. 7.4 (including the parity law), every comparison of
Sec. 7.5, the Sperner statistics of Sec. 7.6, and the graph sizes and wall-clock times of Table 5 and Sec. 7.7.
For three claims it regenerates the training sets from their seeds to recompute $L_{\mathrm{coh}}$ and pairwise
slopes. It also compares the regenerated table rows in `outputs/tables/` with the rows printed in the paper
(`outputs/published_tables.json`).

Each line of its output starts with PASS or FAIL, followed by the place in the paper, the claim and the recomputed
value. Wall-clock times are the one exception. With the raw results of this repository they match the paper and
pass. After a re-run, a time that differs from the paper is reported on a TIME line and is not counted as a failure.

## Citation

```bibtex
@unpublished{pintelas2026topologically,
  author = {Pintelas, Emmanuel},
  title  = {Topologically Forced Overfitting: Cohomological Obstructions to {L}ipschitz Interpolation},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}
```

## License

The code and the raw results in this repository are released under the MIT License (see `LICENSE`). The MNIST and
COIL-20 data sets are not part of this repository. They are downloaded from their original sources and remain
subject to their own terms of use.

## Contact

Emmanuel Pintelas, Department of Statistics and Insurance Science, University of Piraeus, Greece
(e.pintelas@unipi.gr).
