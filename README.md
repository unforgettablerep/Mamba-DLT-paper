# CloCo: conference draft v0.10 (a figure of the idea on page 1; the first stage of the runs is in)

Draft of **CloCo: Neighbour Corrections to a Closed-Form Forecaster for Multivariate Time Series**, in the format of
ICML. CloCo, a **clo**sed-form forecaster with learned **co**rrections, is the stand-alone forecaster of the code
repository `unforgettablerep/Mamba-DLT` (branch `main`); this draft describes its default configuration, the one used on
all thirteen datasets. It is the only manuscript of this repository.

v0.10 (24 December 2026) changes the figures and no number:

- **A new Figure 1** opens the paper: the idea of the model in one picture. The forecast is the closed form (computed,
  not trained) plus a correction that is learned from the `k` neighbours and weighted by `w(h)`, which falls with the
  lead time.
- **The former Figure 2 is gone** (the correlations inside the windows, the weekly cycle, the closed-form forecaster
  against the published results). With both figures the main body ran on to page 9. Its numbers are in Tables 1 and 5,
  which the text cites instead.

## Results so far

The first stage of the GPU runs, the configuration and four variants of the ablation (220 runs, seed 2021, commit b428614
of the code, which still has the former names):

- **Main results (Table 1).** The lowest average MSE on six of the thirteen datasets and the lowest MAE on four; mean
  rank 3.5 by MSE and 3.7 by MAE. Training lowers the validation MSE of the closed-form forecaster on all 52 settings, by
  8.7% on average.
- **Selection.** Random neighbours raise the validation MSE by 0.8% ± 0.4 on the eight datasets with at least 21
  variables and leave the test MSE as it is; the core token alone costs 1.0% ± 0.3 and 0.3% ± 0.4. The draft therefore
  claims no gain from the selection of the neighbours.
- **Access.** Without the neighbours the validation MSE is 8.0% ± 1.2 higher on these datasets and 1.3% on the other
  five. This variant also loses the network of the mixer, with most of the trained weights and the phase of the day and
  the week, so the change is not the worth of the other series alone. The draft says so and leaves that number open until
  the control is there: a mixer of the same size in which every variable reads itself only (`self_only`).

What the second stage has to bring is still blank: grey bars in the tables, red TODOs in the text and an empty panel in
Figure 3. No number of the version with the lags stands in for it.

## What the runs fill in

The commands and the GPU time are in the README of the code repository (*What has to run next*).

| `experiments.py` | File in `tables/src/v6/` | Fills | |
| --- | --- | --- | --- |
| `main` | `main.tsv` | Tables 1, 11 and 12 | **in** |
| `ablation`: `no_neighbours`, `random_neighbours`, `diff_neighbours`, `core_only` | `ablation.tsv` | Tables 2 and 11 to 13; Figure 3a | **in** |
| `ablation`: `self_only` first, then the other variants | `ablation.tsv` | Tables 2 and 13; `self_only` also in Figure 3a | open |
| `analysis` | `kappa.tsv`, `attention.tsv`, `leads.tsv` | Tables 8, 14 and 15; Figure 3b; the row without the shrinkage in Tables 2 and 13 | open |
| `robustness`, `sensitivity` | `robustness.tsv`, `sensitivity.tsv` | Tables 17 and 16 | open |
| `efficiency` | `efficiency.tsv` | Tables 3 and 18 | open |

When results have arrived:

1. Copy `results/v6/` of the code repository to `tables/src/v6/`. A part of the files is enough: the rest stays blank.
2. `python3 tables/src/make_tables.py` writes the tables and the source of Figure 3, and prints the numbers for the text.
3. `bash figures/src/build.sh` writes the PDF files of the figures.
4. Replace the TODOs in the text, and name the new variant in the caption of Figure 3a. The answer to the first question
   in the abstract, the introduction, Section 4.3 and the conclusion depends on `self_only`: only what the model gains
   against it may be claimed for the access to other series.
5. `latexmk -pdf main.tex`

## Figures

| File | Figure | Source |
| --- | --- | --- |
| `figures/teaser.pdf` | 1: the idea of the model in one picture; schematic, no data | `figures/src/teaser.tex` (TikZ) |
| `figures/architecture.pdf` | 2: the forecast of the model as one pipeline, without the training objective | `figures/src/architecture.tex` (TikZ) |
| `figures/results.pdf` | 3: the variants of the neighbours by dataset (a) and by lead time (b) | `figures/src/results.tex`, written by `tables/src/make_tables.py`; (a) takes `self_only` as soon as its runs are there, (b) is an empty frame until `leads.tsv` is |
| `figures/weights.pdf` | 4: the weights by lead time (appendix) | `figures/src/weights.tex` (pgfplots) |

`bash figures/src/build.sh` builds all of them, `bash figures/src/build.sh architecture` only one. They are vector
graphics with the fonts of the paper embedded, at the size at which the paper shows them (Figures 1 and 3 at the width of
a column), and can be used elsewhere as they are. They carry no name of the model, no author and no date. Figures 1 and 2
use the same signs: grey with a snowflake is computed and stays fixed, orange with a flame is learned across variables,
a dashed outline marks what acts at inference only.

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
  references and the appendix do not count. The main body of v0.10 ends on page 8, about 14 lines above the end of the
  second column (the Impact Statement stands there): what replaces the TODOs may be longer than they are by that much in
  all.
- **Floats:** Figure 1 stands before the abstract in `main.tex`, with `\suppressfloats` before it, so that it opens the
  right column of page 1 and the footnote stays in the left one. Tables 1 and 3 are input a little before the text that
  cites them, so that they float to the pages of that text.
- **Required parts:** the Impact Statement (unnumbered, before the references) is there. The DLT manuscript under review
  is cited once, in Appendix F, as *Anonymous (2026)*; ICML asks for an anonymised copy of it in the supplementary
  material.

## Build

```
latexmk -pdf main.tex
```

TeX Live 2023 or later (the packages of `texlive-latex-extra` and `texlive-science`; the figures also need
`texlive-pictures`, but the paper builds from their PDF files without it). `main.pdf` is committed: 23 pages; the main
body and the Impact Statement end on page 8, then come the references and, from page 12, the appendix (A–I).

## Files

| File | Content |
| --- | --- |
| `main.tex` | preamble, title, Figure 1, abstract, Impact Statement; inputs the sections. `\model` holds the name of the model |
| `sections/introduction.tex` | an example of a sensor and its neighbours; the two questions, on access to other series and on their selection; the model; contributions; the comparison with published results |
| `sections/related.tex` | how variables share information; which variables to read; explicit lags; cycles and linear forecasts; objectives and long horizons |
| `sections/method.tex` | setup; the closed-form forecaster: weekly cycle with split-half shrinkage (Eq. 1), normalisation (Eq. 2), ridge map (Eq. 3); the neighbours (Eq. 4); the corrections: MLP and neighbour mixer (Eqs. 5–6); lead-time shrinkage (Eq. 7, Proposition 1); objective (Eqs. 8–9); complexity |
| `sections/experiments.tex` | setup; main results (Table 1); ablation (Table 2): access, selection, the other parts; analysis (Figure 3, Table 5): what the correlations select, the weekly cycle, when the neighbours help, the corrections and their shrinkage, cost (Table 3), robustness and sensitivity |
| `sections/conclusion.tex` | conclusion and limitations |
| `sections/appendix.tex` | A datasets (Table 4), the data rules, and what is known before training (Table 5); B derivations (ridge weights, Lemma 1 on the split-half share, proof of Proposition 1, Figure 4); C implementation (Table 6, Algorithm 1); D sources of the baseline results (Table 7); E selection protocol: where test errors entered, the decisions of the configuration, the rule for the neighbours, the shrinkage constant (Table 8) and the options of the variants (Table 9); F explicit lags (Table 10); G reproducibility; H full results (Tables 11 and 12); I further experiments: the ablation by dataset, the error by lead time, attention, sensitivity, robustness and cost (Tables 13 to 18) |
| `figures/`, `figures/src/` | the figures as PDF files, and their sources ([Figures](#figures)) |
| `tables/*.tex` | Tables 1–3, 5, 8 and 10–18, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references |

## What the paper claims and what it cites

- **Claimed:** the closed-form forecaster (a weekly cycle shrunk towards the daily cycle by split-half reliability, a
  ridge map fitted under the window normalisation), to which the corrections add, starting at zero; the selection of the
  neighbours on what the mixer reads, with one set of neighbours for the attention and for the loss, and an ablation that
  tells the access to other series from their selection; the lead-time shrinkage. The evaluation with one configuration
  on all datasets is a protocol, not a method. The selection is claimed as a rule, not as a gain: random neighbours do
  about as well.
- **Cited, not claimed:** the core token (SOFTS), the periodic queries (TQNet), the residual cycle forecasting
  (CycleNet), the penalty on the differences between the errors of variables (CvLoss), the frequency error (FreDF),
  correlations as a channel mask (Lee et al.), and the distributed-lag kernels of the version with the lags (the DLT
  manuscript, *Anonymous 2026*).

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables and
the data figure from them and prints the numbers the text quotes. It stops when a file scored other checkpoints than the
runs of `main.tsv`.

| File | Content | Source |
| --- | --- | --- |
| `v6/main.tsv`, `v6/ablation.tsv` | the runs of the model, label `v6`, and of its variants, seed 2021 | `results/v6/` in `results.zip` of the code repository (commit 6b9b0f1); the model is that of commit b428614 |
| `closed_form.tsv` | the closed-form forecaster alone: validation MSE under the daily, the weekly and the shrunk weekly cycle, and the test errors with the last | `python scripts/cycle_check.py --dataset all --horizons all --out closed_form.tsv` in the code repository |
| `closed_form_weather_as_is.tsv` | the same on Weather without the two data rules | the same with `--dataset Weather --fill_sentinel 0 --clock_phase 0` |
| `neighbours.tsv` | the correlations of the neighbours, the copies among them and the weekly shares of every dataset | `python scripts/neighbour_check.py --out neighbours.tsv` in the code repository |
| `reported.py` | the results that the baselines' papers report, with their sources | `REPORTED` of `scripts/compare_latest.py` of the code repository |
| `earlier/results_gpu_v4.tsv`, `earlier/results_gpu_v5.tsv` | the runs of the version with the lags (`v4`) and of its ablation (`abl_<letter>`): Table 10 and the decisions of Appendix E | copies of the files of the code repository |
| `earlier/leads.tsv` | their errors by lead time (Appendix F) | `results.zip` of the code repository (commit faf884a) |
| `earlier/results_gpu_v3.tsv`, `earlier/results_gpu_v3b.tsv` | two GPU runs of an earlier configuration: the variation between runs | copies of the files of the code repository |

The files of the runs keep the names of their time: the column `anchor_val_mse`, the option `dn_anchor` and the labels
`no_anchor` and `trained_anchor` belong to the closed-form forecaster. The script reads them under the present names.

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `kappa = 15`, the loss weights, the training
schedule), dataset statistics (the table of the README of the code repository), the venues and table numbers of the
baseline sources, and arithmetic on them: 8,640 / 720 = 12 independent 720-step moves in the training split of ETTh1,
883 × 10 attention scores on PEMS07, 0.88 to 1.24 million trained parameters for horizons of 12 to 720 steps, and the
weights of Figure 4 for training splits of 34,560, 8,640 and 5,311 steps. Appendix E also quotes the two checks that
compared the rules for the neighbours (the README of the code repository, *Why the lags were removed*). The 72% of
Section 2 is the share of settings in which the closed-form solutions of Toner and Darlow (2024) forecast better than the
trained models, from their paper.

## Before submission

1. **The second stage of the runs**, and with it the TODOs, the grey cells and Figure 3b. `self_only` decides the first
   question of the paper.
2. **The name.** A web search on 24 December 2026 found no forecasting model called CloCo; search again before the
   submission. Another name takes two changes: `\model` in `main.tex`, and the sentence of `sections/introduction.tex`
   that spells the name out in bold letters. The figures do not show it.
3. **An anonymous link to the code** (Appendix G says that it will be released), and an anonymised copy of the DLT
   manuscript in the supplementary material (its entry in the references says that it is there).
4. **The style files of ICML 2027**, once they are published.

## Earlier versions

- **v0.9** (24 December 2026, commit 9e6127a) gave the model its name and the closed-form forecaster its own. The model
  was called DLTNet, after the distributed-lag transfer that it no longer has; the new name holds only what is certain,
  whatever the open runs show about the neighbours. The closed-form forecaster, the weekly cycle and the ridge map
  together, was called the anchor. Its output is the closed-form forecast (`u^cf` in the equations); narrow tables and
  legends say *closed form*. It is the last version with the former Figure 2 (`figures/closed_form.pdf`).
- **v0.8** (24 December 2026, commit c804b4b) filled in the first stage of the GPU runs. Up to this version the paper has
  the former names.
- **v0.7** (24 December 2026, commit 354f5c7) describes the model without the lags, which its ablation did not support,
  with new figures as PDF files and every cell that needs a run left blank. Appendix F gives the ablation that spoke
  against the lags.
- **v0.6** (23 December 2026, commit c090aa1) is the complete paper on the version with the lags: other series lowered the
  validation MSE by 4.3%, their delays by nothing measurable.
- **v0.5** filled in the ablation, the curve of `kappa`, the attention, the sensitivity, the robustness and the cost of
  that version. **v0.4** rewrote the abstract, the introduction and the related work after a review of 63 comments.
  **v0.3** made the two data rules part of the configuration and dropped the DLT-Mamba journal manuscript: this draft
  does not cite it, and the pair loss is a contribution of this paper, as a form of CvLoss. If that manuscript is
  submitted anywhere after all, the citation has to come back. **v0.2** filled in the first GPU runs.
