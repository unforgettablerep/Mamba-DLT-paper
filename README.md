# DLTNet — conference draft v0.4 (abstract, introduction and related work revised)

Draft of **DLTNet: Lag-Aware Neighbour Corrections on a Closed-Form Anchor for Multivariate Time Series Forecasting**,
in the format of ICML. DLTNet is the stand-alone forecaster of the code repository `unforgettablerep/Mamba-DLT`
(branch `main`); this draft describes its default configuration, the one used on all thirteen datasets. It is the only
manuscript of this repository.

v0.2 filled in the GPU runs of that configuration (`results_gpu_v4.tsv` of the code repository, seed 2021, all 52
settings): the main comparison (Table 1), two of the ablation variants (Table 2), the analysis of the neighbours, lags
and cycles (Figure 2, Table 5), the full results (Tables 9 and 10), the abstract, the contributions, the conclusion and
the decisions of Appendix E. v0.3 followed two changes of 22 December 2026:

- **The data rules are part of the configuration.** The missing values of the Weather file are filled and the phase of
  the cycle comes from the time stamps (`--fill_sentinel 1 --clock_phase 1`, defaults of the code now). Table 1, Table 5,
  Table 9, Figure 2, the ranks and the text have the Weather results with the rules; Appendix A states the rules and
  what the results are without them, and Appendix E the validation errors that decided. The variants (c) and (j) have no
  Weather results with the rules yet, so their Weather cells are open and their means are over the other 48 settings.
- **The DLT-Mamba journal manuscript is dropped.** This draft no longer cites it, and the lag-aligned loss (Eq. 11) is
  now a contribution of this paper, as a form of CvLoss. If that manuscript is submitted anywhere after all, the
  citation has to come back (Section 3, Appendix G).

v0.4 rewrites the abstract, the introduction and the related work after a review of the same day (63 comments), each
checked against the code, the data and the cited papers, and carries the corrections into the other sections:

- **What the model is.** Three learned corrections, not two: the MLP on the variable's own window, the sparse mixer over
  the variable itself, its neighbours *and* a core token of all variables, and the transfer, which reads the neighbours'
  windows up to the forecast time and the model's own preliminary forecasts after it. The peak lag is a bucket in the
  mixer and an offset in the loss; it is not the kernel of the transfer.
- **What is no longer said.** That the ranks on PEMS and Traffic come from the lags of the sensors; that the anchor and
  the shrinkage keep the corrections from doing harm (3 of 52 settings end above the anchor on validation); that a
  closed-form fit cannot overfit; that other models owe their results to tuning per dataset; that the neighbours are
  causes. The 7.8% against the anchor is the joint effect of the three corrections. What the neighbours and their lags
  add is left to the ablation.
- **What is disclosed.** The first two versions of the model were judged by test errors, all decisions since the anchor
  by validation errors (Section 4.1, Appendix E). The baselines' results are published ones, with other tuning budgets
  (Section 4.1). Ranks are given with the number of models that report a dataset (12, 11 on PEMS, 6 on Exchange).
- **What belongs to whom.** S-Mamba, LIFT, CvLoss, LagTS, DeMa, PDFormer, PRReg and the closed forms of Toner and Darlow
  are described by what they do. Appendix G separates what comes from the DLT manuscript, what is added to its kernels
  and what is new; reading preliminary forecasts beyond the window is not claimed, since LIFT and the code of the DLT
  study do it too.

What still needs runs prints a grey dash (`\tbd`) in the tables, and the text still to write is a red `[TODO: ...]`
that says what to write ([TODO before submission](#todo-before-submission)).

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
  references and the appendix do not count. The main body of v0.4 ends three quarters down the second column of page 8
  (Figure 1 and its caption take the top 40% of page 4). The text still to write (the other ablation variants, the
  attention on the lags, the curve of `kappa`, the cost) replaces its `\todo` notes, about 25 lines, and has the 14
  lines below them; if it needs more, the numbers of (c) and (j) in Section 4.3 can move to Appendix E. Table 1, Figure
  2 and Table 3 are input a little before the text that cites them, so that they float to the pages of that text.
- **Required parts:** the Impact Statement (unnumbered, before the references) is there. The DLT manuscript under review
  is cited as *Anonymous (2026)*; ICML asks for an anonymised copy of it in the supplementary material.

## Build

```
latexmk -pdf main.tex
```

TeX Live 2023 or later (the packages of `texlive-latex-extra`, `texlive-science` and `texlive-pictures`; Figure 2 needs
`pgfplots`). `main.pdf` is committed: 18 pages; the main body ends on page 8, then the Impact Statement, the
references and, from page 12, the appendix (A–H).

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
| `sections/experiments.tex` | setup, main results (Table 1), ablation (Table 2), analysis (Figure 2) and cost (Table 3) |
| `sections/conclusion.tex` | conclusion and limitations |
| `sections/appendix.tex` | A datasets (Table 4), the data rules, and the neighbours, lags and cycles (Table 5); B derivations (ridge weights, Lemma 1 on the split-half share, proof of Proposition 1, the two parts of the transfer, Figure 3); C implementation (Table 6, Algorithm 1); D sources of the baseline results (Table 7); E selection protocol, where test errors entered, the decisions of the configuration and the options of the ablation variants (Table 8); F reproducibility; G relation to the companion manuscript (DLT); H full results (Tables 9 and 10) |
| `figures/architecture.tex` | Figure 1 (TikZ, drawn at the text width): the whole pipeline in one figure, with the mixer and the transfer drawn open and the parts computed on the training split in grey |
| `figures/analysis.tex` | Figure 2 (pgfplots), written by `tables/src/make_tables.py` |
| `tables/*.tex` | Tables 1–3, 5, 9 and 10, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references |

## What the paper claims and what it cites

- **Claimed:** the closed-form anchor (a weekly cycle shrunk toward the daily cycle by split-half reliability, a ridge
  map fitted under the window normalisation), on which the corrections start at zero; the use of one neighbour graph with
  its peak lags in a sparse delay-aware mixer, in the transfer and in a lag-aligned form of CvLoss; the lead-time
  shrinkage. The evaluation with one configuration on all datasets is a protocol, not a method.
- **Cited, not claimed:** the distributed-lag kernels of the transfer, their input-dependent coefficients and the
  selection of neighbours by lagged cross-correlation (the DLT manuscript, *Anonymous 2026*); preliminary forecasts beyond
  the window (LIFT, and a variant in the code of the DLT study); the penalty on the differences between the errors of
  variables (CvLoss). Appendix G lists what DLTNet adds to the kernels (moves relative to the aligned step instead of
  levels, the split into an observed and a predicted part with per-step gains, log-spaced initial profiles); two TODOs ask
  the authors to check the list against the DLT manuscript.

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables
and Figure 2 from them and prints the numbers the text quotes: the ranks and first places of Table 1, the changes of the
variants, the corrections against the anchor, the variation between two runs and the training time.

| File | Content | Source |
| --- | --- | --- |
| `results_gpu_v4.tsv` | the GPU runs of the configuration (`v4`), of the daily cycle (`day`, variant c) and of the attention over all variables (`global`, variant j), 52 settings each, seed 2021 (code eaa137f), and Weather with the first data rule (`sentinel`) and with both (`clock`; code 004ea82), whose rows are again the last `v4` rows of Weather | a copy of the file of the code repository |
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

The README of the code repository (*The experiments of the paper*) gives their design, the commands
(`scripts/experiments.py`) and what is left to run; `scripts/experiment_tables.py` there turns their files into tables.
When the files arrive:

- `results_gpu_v4.tsv`: copy it into `tables/src` and run `make_tables.py`. The Weather cells of (c) and (j) (labels
  `day` and `global`) fill in, and their means go from 48 to 52 settings; then the numbers of (c) and (j) in Section 4.3
  and the paragraph on the weekly cycle in Section 4.4 change with what the script prints.
- `results_gpu_v5.tsv`, the ablation variants (labels `abl_a` to `abl_p`): copy it into `tables/src`, and in `GROUPS`
  of `make_tables.py` give each variant its label in place of `None`, read from that file. Two variants are new and
  still need their rows in Table 2 and in the table of the options in Appendix E: (o) without the neighbours, no path
  between the variables, and (p) without the lags, the neighbours at lag 0 in the mixer and the transfer and no
  lag-aligned loss. Seven of them have run (o, p, e, f, g, h, i), on Weather before the data rules; they run there again.
- `kappa_v4.tsv`: the variant without the lead-time shrinkage (k, `kappa` = 0) and the validation curve of `kappa`
  (Section 4.4, Appendix E, and the confirmation of `kappa` = 15 in Section 3).
- `attention_v4.tsv`: the attention of the mixer on every lag bucket (Section 4.4).
- `sensitivity.tsv`: one hyperparameter at a time at horizon 96 on ETTh1, ETTm1, Weather, ECL and PEMS08.
- `robustness.tsv`: the runs of `v4`, and of (o) and (p), on test windows with noise, missing values, failed
  variables and delayed clocks.
- `efficiency.tsv`: the protocol of the paperlib framework (ETTm1 96, Weather 96, ECL 336 and PEMS08 12, batch 16)
  beside the framework's records of its baselines, and the cost of DLTNet and three variants by the number of variables
  on PEMS07 and Traffic. Table 3 still shows the earlier design, iTransformer, SOFTS, TQNet, S-Mamba and TimeFilter on
  Traffic and PEMS07; the framework holds iTransformer and S-Mamba but not SOFTS, TQNet or TimeFilter, and its
  efficiency runs do not cover Traffic or PEMS07.

## TODO before submission

Every `\todo{...}` prints in red, and every `\tbd` as a grey dash; none may remain in the submission.

1. Ablation (Section 4.3, Table 2): the variants other than (c) and (j), and these two on Weather with the data rules
   (also Figure 2b, Tables 5 and 9, and the paragraph on the weekly cycle in Section 4.4).
2. Lead-time shrinkage: the curve of `kappa` (Section 4.4, Appendix E) and its confirmation in Section 3.
3. The attention of the mixer on the lag buckets (Section 4.4).
4. Cost (Section 4.4, Table 3): Table 3 in the design of `efficiency.tsv` (above), then its numbers. The runs of the
   paper are on an RTX 4090 (Section 4.1 and Table 3); the framework's records of the baselines were timed on an RTX
   4090 D, so time them again on the 4090 (the README of the code, *Efficiency*) or name both cards.
5. Baselines: decide whether the strongest are rerun with one configuration (Section 4.1); fill the n/r cells from
   other published tables (Appendix D); add the strongest baselines at every horizon (Appendix H).
6. Appendix G: whether the DLT manuscript reports the kernels on a window continued by a backbone's forecast, and whether
   it contains any of the three additions listed there. What it contains is cited, not claimed (also in the second
   contribution of the introduction).
7. An anonymous link to the code (Appendix F), and an anonymised copy of the DLT manuscript.
8. Hyperparameter sensitivity and robustness: their parts of Section 4 and of the appendix, from `sensitivity.tsv` and
   `robustness.tsv`.
