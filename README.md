# DLTNet — conference draft v0.6 (results complete)

Draft of **DLTNet: Lag-Aware Neighbour Corrections on a Closed-Form Anchor for Multivariate Time Series Forecasting**,
in the format of ICML. DLTNet is the stand-alone forecaster of the code repository `unforgettablerep/Mamba-DLT`
(branch `main`); this draft describes its default configuration, the one used on all thirteen datasets. It is the only
manuscript of this repository.

v0.6 (23 December 2026) takes over the authors' new abstract and introduction, which ask how much a forecast gains from
other series and how much more from modelling their delays. The last runs answer the second half: the variants (q) and
(r) and the errors by lead time. The other sections now follow that question, and no TODO is left in the PDF.

- **Other series: yes.** Without the neighbours (o) the validation MSE is 4.3 ± 1.2% higher, 6.4% on the eight datasets
  with 21 or more variables. There the gain grows with the lead time, from 3.6% at the first step to 8.6% at steps 25
  to 48 (Figure 2c, Table 13).
- **Their delays: no measurable gain.** With the lags at zero in the attention (g), the transfer (h) or the loss (q),
  the validation MSE changes by -0.1, -0.7 and +0.1%. The lags do not help at the steps where the move of a leader has
  already been observed either. The one exception is three radiation variables of Weather (Appendix I).
- **The transfer raises the error:** without it (f) the validation MSE is 0.8 ± 0.4% lower. With one tap per pair, at the
  peak lag (r) or at lag 0 (h), it is level with none. It stays in the model because the paper examines it. Section 4.2
  and Appendix E give the mean ranks without it: 3.8 by MSE and 3.6 by MAE, instead of 4.2 and 4.1.

Changed in the paper: Table 2 has the rows (q) and (r); Figure 2(b) shows (o) and (p) by dataset and Figure 2(c) the
errors by lead time; Section 4.3 has *What the lags add* and Section 4.4 *When the neighbours help*; the conclusion
answers the question; Table 13 is new; Appendices E and G state what was open. In the introduction one sentence was added
to the authors' text (the lags at zero raise the validation MSE by at most 0.1%); the abstract is theirs.

Earlier versions:

- **v0.5** filled in the ablation on all 52 settings, the curve of `kappa`, the attention, the sensitivity, the
  robustness and the cost. The closed-form anchor is worth 8.3% of the validation MSE (the cycle alone 16.6%), the
  lag-aligned loss 1.3% and `kappa` = 15 0.37%.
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

What remains for the authors is listed [at the end](#before-submission).

## Where the paper is edited

All work on the paper, this draft and every later version, is edited and committed in this repository, on the branch
`main`. The branch `claude/admiring-brahmagupta-qs8w84` holds only the files that the PDF is built from. It is brought up
to date from `main`, and edits made there are merged into `main`. The code and the experiment results stay in
`unforgettablerep/Mamba-DLT`; a commit that fills in results names the results file and the code commit they come from.

## Format

- **Style:** `icml2026.sty` and `icml2026.bst`, the official files of the ICML 2026 site (the latest the site offers on
  20 December 2026; the ICML 2027 files are not published yet). When they are, replace the two files and the package
  name in `main.tex`: the commands of the style are the same from year to year.
- **Blind submission:** `\usepackage{icml2026}` hides the authors. `\usepackage[preprint]{icml2026}` gives the arXiv
  version, `\usepackage[accepted]{icml2026}` the camera-ready version.
- **Length:** ICML allows 8 pages for the main body (9 in the camera-ready version); the Impact Statement, the
  references and the appendix do not count. The main body of v0.6 ends at the bottom of page 8 with one or two lines to
  spare: new text has to replace text. Table 1, Figure 2 and Table 3 are input a little before the text that cites them,
  so that they float to the pages of that text.
- **Required parts:** the Impact Statement (unnumbered, before the references) is there. The DLT manuscript under review
  is cited as *Anonymous (2026)*; ICML asks for an anonymised copy of it in the supplementary material.

## Build

```
latexmk -pdf main.tex
```

TeX Live 2023 or later (the packages of `texlive-latex-extra`, `texlive-science` and `texlive-pictures`; Figure 2 needs
`pgfplots`). `main.pdf` is committed: 23 pages; the main body ends on page 8, then the Impact Statement, the
references and, from page 12, the appendix (A–I).

The tables of results and Figure 2 are written by a script; run it before the build when a results file changes:

```
python3 tables/src/make_tables.py
```

## Files

| File | Content |
| --- | --- |
| `main.tex` | preamble, title, abstract, Impact Statement; inputs the sections |
| `sections/introduction.tex` | an example of a lead of three steps and the two questions it raises, on access to other series and on their delays; the model in the order of its forecast; what the parts are worth; contributions; the comparison with published results |
| `sections/related.tex` | how variables share information; when neighbours are chosen and how lags enter; cycles and linear forecasts; objectives and long horizons |
| `sections/method.tex` | setup; neighbours and lags (Eq. 1); the anchor: weekly cycle with split-half shrinkage (Eq. 2), normalisation (Eq. 3), ridge map (Eq. 4); the corrections: MLP, sparse delay-aware mixer (Eq. 6), forward lead-lag transfer (Eqs. 7–8); lead-time shrinkage (Eq. 9, Proposition 1); objective (Eqs. 10–11); complexity |
| `sections/experiments.tex` | setup; main results (Table 1); ablation (Table 2): what helps, what the lags add; analysis (Figure 2): why the lags add little, when the neighbours help, the weekly cycle, the corrections and their shrinkage, cost (Table 3), robustness and sensitivity |
| `sections/conclusion.tex` | conclusion and limitations |
| `sections/appendix.tex` | A datasets (Table 4), the data rules, and the neighbours, lags and cycles (Table 5); B derivations (ridge weights, Lemma 1 on the split-half share, proof of Proposition 1, the two parts of the transfer, Figure 3); C implementation (Table 6, Algorithm 1); D sources of the baseline results (Table 7); E selection protocol, where test errors entered, the decisions of the configuration, the shrinkage constant (Table 8), what the ablation says about the configuration, and the options of the variants (Table 9); F reproducibility; G relation to the companion manuscript (DLT); H full results (Tables 10 and 11); I further experiments: the ablation by dataset, the error by lead time, attention, sensitivity, robustness and cost (Tables 12 to 17) |
| `figures/architecture.tex` | Figure 1 (TikZ, drawn at the text width): the whole pipeline in one figure, with the mixer and the transfer drawn open and the parts computed on the training split in grey |
| `figures/analysis.tex` | Figure 2 (pgfplots), written by `tables/src/make_tables.py` |
| `tables/*.tex` | Tables 1–3, 5, 8 and 10–17, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references |

## What the paper claims and what it cites

- **Claimed:** the closed-form anchor (a weekly cycle shrunk toward the daily cycle by split-half reliability, a ridge
  map fitted under the window normalisation), on which the corrections start at zero; the use of one neighbour graph with
  its peak lags in a sparse delay-aware mixer, in the transfer and in a lag-aligned form of CvLoss; the lead-time
  shrinkage. The evaluation with one configuration on all datasets is a protocol, not a method. What the parts are worth
  is what the ablation says: the anchor, the neighbours and the loss lower the error; the lags do not, and the transfer
  raises it. That finding is limited to these benchmarks and to one lag per pair, estimated by linear correlation on the
  training split.
- **Cited, not claimed:** the distributed-lag kernels of the transfer, their input-dependent coefficients and the
  selection of neighbours by lagged cross-correlation (the DLT manuscript, *Anonymous 2026*); preliminary forecasts beyond
  the window (LIFT, and a variant in the code of the DLT study); the penalty on the differences between the errors of
  variables (CvLoss). Appendix G lists where the transfer differs from the kernels in the code of the DLT study (moves
  relative to the aligned step, the split into an observed and a predicted part with per-step gains, log-spaced initial
  profiles) and claims no gain for the differences.

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables
and Figure 2 from them and prints the numbers the text quotes: the ranks and first places of Table 1 (also with (f) in
the place of DLTNet), the changes of every variant with their standard errors and by dataset, the corrections against
the anchor, the curve of `kappa`, the attention, the robustness, the variation between two runs and the training time.
It stops when the curve of `kappa` was not taken on the runs of `v4`.

| File | Content | Source |
| --- | --- | --- |
| `results_gpu_v4.tsv` | the GPU runs of the configuration (`v4`), of the daily cycle (`day`, variant c) and of the attention over all variables (`global`, variant j), 52 settings each, seed 2021 (code eaa137f), and Weather again with the data rules (codes 004ea82, 981ad93): of a setting the last row counts | a copy of the file of the code repository |
| `results_gpu_v5.tsv` | the other variants (`abl_a` to `abl_r`), 52 settings each, seed 2021 (codes 3e2e64e, 981ad93 and, for (q) and (r), d0bf7ca) | `python scripts/experiments.py ablation`; a copy of the file of the code repository |
| `leads.tsv` | the errors by lead time of `v4`, (o), (p), (f), (h), (r) and (q) on validation and test, over all variables and over the led ones | `python scripts/experiments.py analysis`; from its `results.zip` (commit faf884a of the code repository) |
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

## What could still run

Nothing in the paper waits for a run. Three would strengthen it; the commands are in the README of the code repository
(*What is left to run*).

- **(s), every lag at zero at once, the pairs kept** (`experiments.py ablation --variants s`, about 2.7 hours on the
  RTX 4090). (g), (h) and (q) remove one use of the lags at a time, and (p) removes the loss with them; (s) would answer
  the question of the paper with a single number.
- **The baselines on the same card:** the framework that holds their records timed them on an RTX 4090 D, and our runs
  are on an RTX 4090. The paper says that they were not timed.
- **Other seeds:** the spread of Table 1.

## Before submission

1. **The title** still promises lag-aware corrections, while the abstract finds little evidence for explicit delays. A
   title that asks the question would fit the text better.
2. **Appendix G** compares the transfer with the *code* of the DLT study. If the DLT manuscript itself reports the kernels
   on a window continued by a forecast, or one of the three differences listed there, it has to be cited for it.
3. **An anonymous link to the code** (Appendix F says that it will be released), and an anonymised copy of the DLT
   manuscript in the supplementary material (Appendix G says that it is there).
4. **The style files of ICML 2027**, once they are published.
