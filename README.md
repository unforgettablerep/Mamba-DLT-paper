# DLTNet — conference draft v0.5 (all experiments of the configuration are in)

Draft of **DLTNet: Lag-Aware Neighbour Corrections on a Closed-Form Anchor for Multivariate Time Series Forecasting**,
in the format of ICML. DLTNet is the stand-alone forecaster of the code repository `unforgettablerep/Mamba-DLT`
(branch `main`); this draft describes its default configuration, the one used on all thirteen datasets. It is the only
manuscript of this repository.

v0.5 (23 December 2026) fills in the experiments that were open: all sixteen variants of the ablation on all 52
settings, the curve of `kappa`, the attention of the mixer, the sensitivity, the robustness and the cost. Two of the
outcomes go against what the draft set out to show, and the text says so:

- **The lags do not pay.** Without any use of the lags (p), the errors change by +0.3 ± 0.5% on validation and
  -0.3 ± 0.6% on test. The abstract, the second contribution, Sections 4.3 and 4.4 and the conclusion state it. Open is
  whether the lag-aligned loss, which does help, needs the lags or only the pairs: the control (q) has not run.
- **The transfer hurts.** Without it (f), the validation MSE is 0.8 ± 0.4% lower and the test MSE 1.4 ± 0.6%. By the
  paper's own rule (Appendix E: a change is kept when it lowers the mean validation MSE) it cannot stay in the
  configuration. Taking it out changes the model, so the authors decide; the question is a TODO in Section 4.3 and in
  Appendix E. Until then every number of the draft is that of the configuration *with* the transfer.
- **What holds:** the closed-form anchor (8.3% on validation, the cycle alone 16.6%), the neighbours in the mixer (4.3%,
  from the eight datasets with 21 or more variables), the lag-aligned loss (1.3% on validation, 1.8% on test) and
  `kappa` = 15 (0.37% of the validation MSE, 0.39% at best).

New in the paper: Table 2 with the mean changes over all settings, their standard errors over the datasets, and the
means for few (8 or fewer) and many (21 or more) variables; Table 3 with the cost by the number of variables; Figure 2(c)
with (o) and (p); the full results of (f) and (o) beside those of DLTNet (Tables 10 and 11); Appendix I with the ablation
by dataset, the attention, the sensitivity, the robustness and more of the cost (Tables 12 to 16).

Earlier versions:

- **v0.4** rewrote the abstract, the introduction and the related work after a review of 63 comments, each checked
  against the code, the data and the cited papers. The model has three learned corrections (the MLP, the mixer with its
  core token, the transfer); the draft no longer says that the ranks on PEMS and Traffic come from the lags, that the
  corrections cannot do harm, or that neighbours are causes; it discloses that the first two versions of the model were
  judged by test errors.
- **v0.3** made the two data rules part of the configuration (`--fill_sentinel 1 --clock_phase 1`: the missing values of
  the Weather file are filled and the phase of the cycle comes from the time stamps; Appendix A), and dropped the
  DLT-Mamba journal manuscript: this draft does not cite it, and the lag-aligned loss (Eq. 11) is a contribution of this
  paper, as a form of CvLoss. If that manuscript is submitted anywhere after all, the citation has to come back
  (Section 3, Appendix G).
- **v0.2** filled in the first GPU runs of the configuration.

The text still to write, or to decide, is a red `[TODO: ...]` in the PDF ([TODO before
submission](#todo-before-submission)).

## Where the paper is edited

All work on the paper, this draft and every later version, is edited and committed in this repository, on the branch
`main`. The code and the experiment results stay in `unforgettablerep/Mamba-DLT`; a commit that fills in results names
the results file and the code commit they come from.

## Format

- **Style:** `icml2026.sty` and `icml2026.bst`, the official files of the ICML 2026 site (the latest the site offers on
  20 December 2026; the ICML 2027 files are not published yet). When they are, replace the two files and the package
  name in `main.tex`: the commands of the style are the same from year to year.
- **Blind submission:** `\usepackage{icml2026}` hides the authors. `\usepackage[preprint]{icml2026}` gives the arXiv
  version, `\usepackage[accepted]{icml2026}` the camera-ready version.
- **Length:** ICML allows 8 pages for the main body (9 in the camera-ready version); the Impact Statement, the
  references and the appendix do not count. The main body of v0.5 ends at the bottom of page 8 with no line to spare:
  new text has to replace text (the TODO notes of Sections 4.1, 4.3 and 4.4 are about 5 lines). Table 1, Figure 2 and
  Table 3 are input a little before the text that cites them, so that they float to the pages of that text.
- **Required parts:** the Impact Statement (unnumbered, before the references) is there. The DLT manuscript under review
  is cited as *Anonymous (2026)*; ICML asks for an anonymised copy of it in the supplementary material.

## Build

```
latexmk -pdf main.tex
```

TeX Live 2023 or later (the packages of `texlive-latex-extra`, `texlive-science` and `texlive-pictures`; Figure 2 needs
`pgfplots`). `main.pdf` is committed: 22 pages; the main body ends on page 8, then the Impact Statement, the
references and, from page 12, the appendix (A–I).

The tables of results and Figure 2 are written by a script; run it before the build when a results file changes:

```
python3 tables/src/make_tables.py
```

## Files

| File | Content |
| --- | --- |
| `main.tex` | preamble, title, abstract, Impact Statement; inputs the sections |
| `sections/introduction.tex` | what a variable's forecast may read of the others; what a lag offers at which lead time (a hypothetical example); the model in the order of its forecast; contributions; evaluation |
| `sections/related.tex` | how variables share information; when neighbours are chosen and how lags enter; cycles and linear forecasts; objectives and long horizons |
| `sections/method.tex` | setup; neighbours and lags (Eq. 1); the anchor: weekly cycle with split-half shrinkage (Eq. 2), normalisation (Eq. 3), ridge map (Eq. 4); the corrections: MLP, sparse delay-aware mixer (Eq. 6), forward lead-lag transfer (Eqs. 7–8); lead-time shrinkage (Eq. 9, Proposition 1); objective (Eqs. 10–11); complexity |
| `sections/experiments.tex` | setup; main results (Table 1); ablation (Table 2): what helps, what does not; analysis: why the lags add little, the weekly cycle, the corrections and their shrinkage (Figure 2), cost (Table 3), robustness and sensitivity |
| `sections/conclusion.tex` | conclusion and limitations |
| `sections/appendix.tex` | A datasets (Table 4), the data rules, and the neighbours, lags and cycles (Table 5); B derivations (ridge weights, Lemma 1 on the split-half share, proof of Proposition 1, the two parts of the transfer, Figure 3); C implementation (Table 6, Algorithm 1); D sources of the baseline results (Table 7); E selection protocol, where test errors entered, the decisions of the configuration, the shrinkage constant (Table 8), what the ablation says about the configuration, and the options of the variants (Table 9); F reproducibility; G relation to the companion manuscript (DLT); H full results (Tables 10 and 11); I further experiments: the ablation by dataset, attention, sensitivity, robustness and cost (Tables 12 to 16) |
| `figures/architecture.tex` | Figure 1 (TikZ, drawn at the text width): the whole pipeline in one figure, with the mixer and the transfer drawn open and the parts computed on the training split in grey |
| `figures/analysis.tex` | Figure 2 (pgfplots), written by `tables/src/make_tables.py` |
| `tables/*.tex` | Tables 1–3, 5, 8 and 10–16, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references |

## What the paper claims and what it cites

- **Claimed:** the closed-form anchor (a weekly cycle shrunk toward the daily cycle by split-half reliability, a ridge
  map fitted under the window normalisation), on which the corrections start at zero; the use of one neighbour graph with
  its peak lags in a sparse delay-aware mixer, in the transfer and in a lag-aligned form of CvLoss; the lead-time
  shrinkage. The evaluation with one configuration on all datasets is a protocol, not a method. What the parts are worth
  is what the ablation says: the anchor, the neighbours and the loss lower the error; the lags do not, and the transfer
  raises it.
- **Cited, not claimed:** the distributed-lag kernels of the transfer, their input-dependent coefficients and the
  selection of neighbours by lagged cross-correlation (the DLT manuscript, *Anonymous 2026*); preliminary forecasts beyond
  the window (LIFT, and a variant in the code of the DLT study); the penalty on the differences between the errors of
  variables (CvLoss). Appendix G lists what DLTNet adds to the kernels (moves relative to the aligned step instead of
  levels, the split into an observed and a predicted part with per-step gains, log-spaced initial profiles); two TODOs ask
  the authors to check the list against the DLT manuscript.

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables
and Figure 2 from them and prints the numbers the text quotes: the ranks and first places of Table 1 (also with (f) in
the place of DLTNet), the changes of every variant with their standard errors and by dataset, the corrections against
the anchor, the curve of `kappa`, the attention, the robustness, the variation between two runs and the training time.
It stops when the curve of `kappa` was not taken on the runs of `v4`.

| File | Content | Source |
| --- | --- | --- |
| `results_gpu_v4.tsv` | the GPU runs of the configuration (`v4`), of the daily cycle (`day`, variant c) and of the attention over all variables (`global`, variant j), 52 settings each, seed 2021 (code eaa137f), and Weather again with the data rules (codes 004ea82, 981ad93): of a setting the last row counts | a copy of the file of the code repository |
| `results_gpu_v5.tsv` | the other variants (`abl_a` to `abl_p`), 52 settings each, seed 2021 (codes 3e2e64e, 981ad93) | `python scripts/experiments.py ablation`; a copy of the file of the code repository |
| `kappa_v4.tsv`, `attention_v4.tsv` | the checkpoints of `v4` scored at seven values of `kappa`, and the attention of their mixer | `python scripts/experiments.py analysis`; from its `results.zip` of 23 December 2026, as the next three |
| `sensitivity.tsv` | one hyperparameter at a time at horizon 96 on five datasets | `python scripts/experiments.py sensitivity` |
| `robustness.tsv` | the checkpoints of `v4`, (o) and (p) on perturbed test windows | `python scripts/experiments.py robustness --labels v4 abl_o abl_p` |
| `efficiency.tsv` | time and memory on one RTX 4090 | `python scripts/experiments.py efficiency` |
| `results_gpu_v3.tsv`, `results_gpu_v3b.tsv` | two GPU runs of an earlier configuration (codes 1004d69 and f0fe48b): the variation between runs | copies of the files of the code repository |
| `neighbours.tsv` | the neighbours, peak lags and weekly shares of every dataset, Weather with the data rules | `python scripts/neighbour_check.py --out neighbours.tsv` in the code repository |
| `reported.py` | the results that the baselines' papers report, with their sources | `REPORTED` of `scripts/compare_latest.py` of the code repository |

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `L = 48`, `kappa = 15`, the loss weights,
the training schedule), dataset statistics (the table of the README of the code repository), the venues and table
numbers of the baseline sources, and arithmetic on them: 8,640 / 720 = 12 independent 720-step moves in the training
split of ETTh1, 883 × 10 attention scores on PEMS07, and the weights of Figure 3 for the training splits of ETTm1
(34,560 steps), ETTh1 (8,640) and Exchange (5,311), from the split rules of `src/data_provider/data_loader.py`. The
72% of Section 2 is the share of settings in which the closed-form solutions of Toner and Darlow (2024) forecast better
than the trained models, from their paper.

## The next runs

The commands are those of the code repository (its README, *What is left to run*).

- **(r), a lighter transfer** (`experiments.py ablation --variants r`): one tap per pair at its peak lag, in place of
  seven kernels per pair. It keeps the lags of the transfer. On four settings run on the CPU its validation MSE is lower
  than that of the configuration on three, and than that of (f) on three. Of the configuration, (f), (h) and (r), the
  rule of Appendix E takes the one with the lowest mean validation MSE.
- **(q), the lag-aligned loss on the same pairs at lag 0** (`experiments.py ablation --variants q`): the control that
  Section 4.3 leaves open. With its rows in `results_gpu_v5.tsv` add `("q", ..., "abl_q")` to the objective group of
  `GROUPS` in `make_tables.py`, and its options to Table 9. If (q) does as well as DLTNet, the loss does not need the
  lags either, and the title and the second contribution have to change.
- **The error by lead time** (`experiments.py analysis`, no training): whether the lags help at the first steps, which a
  mean over the horizon hides; for the first paragraph of Section 4.4.
- **The rest again on the new configuration**, if the transfer goes or is replaced: its 52 runs are there (`abl_f`, or
  `abl_r` once it has run); the variants that keep the mixer, the curve of `kappa`, the attention, the sensitivity, the
  robustness and the cost then have to run again.
- **The baselines on the same card:** the framework that holds their records timed them on an RTX 4090 D, and our runs
  are on an RTX 4090.
- **Other seeds** (optional): the spread of Table 1.

## TODO before submission

Every `\todo{...}` prints in red; none may remain in the submission.

1. **The transfer** (Section 4.3, Appendix E): in, out or replaced by (r). If it goes, Figure 1, Sections 3.4 and
   3.6, the contributions, Appendices B, C and G and every result change with it.
2. The control of the lag-aligned loss, variant (q) (Section 4.3).
3. Cost of the baselines on the same card (Section 4.4, Appendix I).
4. Baselines: decide whether the strongest are rerun with one configuration (Section 4.1); fill the n/r cells from
   other published tables (Appendix D); add the strongest baselines at every horizon (Appendix H).
5. Appendix G: whether the DLT manuscript reports the kernels on a window continued by a backbone's forecast, and whether
   it contains any of the three additions listed there. What it contains is cited, not claimed (also in the second
   contribution of the introduction).
6. An anonymous link to the code (Appendix F), and an anonymised copy of the DLT manuscript.
