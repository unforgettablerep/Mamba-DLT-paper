# CloCo: conference draft v0.14 (12 pages in Springer's LNCS format, for ICIC 2027; all runs are in)

Draft of **CloCo: Neighbour Corrections to a Closed-Form Forecaster for Multivariate Time Series**. CloCo, a
**clo**sed-form forecaster with learned **co**rrections, is the stand-alone forecaster of the code repository
`unforgettablerep/Mamba-DLT` (branch `main`); this draft describes its default configuration, the one used on all
thirteen datasets. It is the only manuscript of this repository. `main.pdf` is the paper. `supplement.pdf` goes with the
code: the paper does not refer to it and can be read without it.

v0.14 (27 December 2026) fills in the seeds 2022 and 2023 and follows two rules of the authors: the paper has 12 pages,
and every table of results has the MSE and the MAE side by side.

- **Three seeds** for CloCo, *w/o neighbours*, *itself only* and *random neighbours*; the other variants have seed 2021.
  Every run is compared with the run of CloCo that has its seed. The findings of v0.13 hold, with new numbers in the
  abstract, the introduction, Section 4 and the conclusion.
- **Table 1** has six baselines instead of eleven, chosen by date, not by result: five models of ICLR, ICML and NeurIPS
  since 2025 (GTR, OLinear, TimeFilter, TQNet, TimeMixer++) and iTransformer, whose benchmark it is. CycleNet, SOFTS,
  S-Mamba, PatchTST and DLinear are in Table S5. With them, CloCo has the lowest errors on the same datasets.
- **Table 2** is new: CloCo at every horizon, the closed-form forecaster alone, and the spread over the seeds. It
  replaces the table of what is known before training, which Table S2 gives in full. **Table 3** is the ablation, with
  the changes of the MAE beside those of the MSE.
- **The paper stands on its own.** Its references to the supplement are gone; what it needs from there is in the text.
- **Corrected.** v0.13.1 said that the closed-form forecaster is below every published result on Exchange. It is below
  every baseline of our tables, but Fredformer (KDD 2024) reports 0.333 / 0.391 there, less than CloCo as well. The
  paper now names Fredformer, and PhaseOT (arXiv 2612.26795, 0.357 on ETTm1), as models outside Table 1 that are lower.

## Results so far

Mean relative change of the test MSE against CloCo ± its standard error over the datasets, unless the text says
otherwise:

- **Main results (Tables 1 and 2).** The lowest average MSE of the seven models on six of the thirteen datasets and the
  lowest MAE on four. The MSE is the lowest with every seed on ETTm1, ECL, PEMS04, PEMS07 and PEMS08; on Exchange the
  lead (0.5%) is within the spread over the seeds (1.0%). On the eight datasets that every model reports, CloCo is fifth
  by both errors.
- **Closed form and corrections (Table 3).** The closed-form forecaster alone is 10.0% ± 2.2 worse than the complete
  model, the model without it, everything learned from scratch, 9.8% ± 3.0, and with a closed form that is trained along
  1.5% ± 0.4. Without a cycle the MSE rises by 25%.
- **The neighbour module.** Without it the MSE is 9.2% ± 1.3 higher on the eight datasets with at least 21 variables and
  0.5% on the other five (validation 7.8% ± 1.2 and 1.3%). All of it comes from the mixer.
- **The other series.** The control keeps the mixer and the pair loss, but every variable reads itself only. On the
  eight larger datasets it is 2.9% ± 0.7 worse than CloCo (27 of 32 settings), on validation 3.0% ± 0.6 (31 of 32), on
  PEMS 4.3% ± 0.6 (16 of 16) and on the five small datasets level (-0.2% ± 0.3). So a third of what the removal of the
  module costs is due to reading other series, and two thirds are due to its network. By MAE it is a fifth: 1.2% ± 0.8
  of 6.4% ± 0.9.
- **The choice of the neighbours.** Random neighbours cost 0.5% ± 0.3 on the validation data and nothing on the test
  data (0.0% ± 0.4); only on PEMS does the selection pay, by 1.1% ± 0.2 and 0.8% ± 0.4. The core token alone costs 1.0%
  ± 0.3 and 0.3% ± 0.4. The core token does not hide the worth of the choice: without it, random neighbours are level
  with the selected ones as well (0.3% ± 0.4 on validation, -0.8% ± 0.7 on test). The draft claims no gain from the
  selection.
- **The cycle.** On ECL, Traffic and PEMS a daily cycle costs 10.5% ± 1.8 on validation; on the other seven datasets it
  is 1.3% ± 0.3 better on test. On PEMS03 the week is no better on test: the split holds Thanksgiving, when the traffic
  does not follow the week.
- **The lead-time shrinkage.** Without it the validation MSE is 0.2% ± 0.2 lower and the test MSE 0.4% ± 0.2 higher.

## What the runs fill in

The commands are in the README of the code repository (*The experiments of the paper*). Tables and figures with an S are
those of the supplement.

| `experiments.py` | File in `tables/src/v6/` | Fills | |
| --- | --- | --- | --- |
| `main` | `main.tsv` | Tables 1, 2, S7 and S8 | in |
| `ablation`: 15 variants | `ablation.tsv` | Tables 3, S7, S8 and S11 to S13; Figure 3, left | in |
| `seeds` | `seeds.tsv` | the means and the spread of all of these over three seeds, and Table S10 | in |
| `analysis` | `kappa.tsv`, `attention.tsv`, `leads.tsv` | Tables S6, S15 and S14; Figure 3, right; the row without the shrinkage in Tables 3 and S11 to S13 | in |
| `robustness` | `robustness.tsv` | Table S17 | in |
| `sensitivity`, `efficiency` | `sensitivity.tsv`, `efficiency.tsv` | Tables S16, S18 and S19 | in |

No cell waits for a training run. Three cells of Table 3 have a dash, the MAE without the lead-time shrinkage, which the
script did not record. One command of about five minutes on the checkpoints of seed 2021 gives it (*What can still run*
in the README of the code repository). With its file `kappa_mae.tsv` in `tables/src/v6/`, `python3
tables/src/make_tables.py` fills in the cells here and in the supplement.

## Figures

| File | Figure | Source |
| --- | --- | --- |
| `figures/teaser.pdf` | 1: the idea of the model in one picture; schematic, no data | `figures/src/teaser.tex` (TikZ) |
| `figures/architecture.pdf` | 2: the forecast of the model as one pipeline, without the training objective | `figures/src/architecture.tex` (TikZ) |
| `figures/results.pdf` | 3: the variants of the neighbours by dataset (left) and by lead time (right) | `figures/src/results.tex`, written by `tables/src/make_tables.py` |
| `figures/weights.pdf` | S1: the weights by lead time (supplement) | `figures/src/weights.tex` (pgfplots) |

`bash figures/src/build.sh` builds all of them, `bash figures/src/build.sh architecture` only one. They are vector
graphics with the fonts of the paper embedded, drawn for the text width of LNCS (122 mm), and can be used elsewhere as
they are. They carry no name of the model, no author and no date. Figures 1 and 2 use the same signs: grey with a
snowflake is computed once and then fixed, orange with a flame is learned across variables, a dashed outline marks what
acts at inference only.

## Where the paper is edited

All work on the paper, this draft and every later version, is edited and committed in this repository, on the branch
`main`. The branch `claude/admiring-brahmagupta-qs8w84` holds only the files that the two documents are built from. It
is brought up to date from `main`, and edits made there are merged into `main`. The code and the experiment results stay
in `unforgettablerep/Mamba-DLT`; a commit that fills in results names the results file and the code commit they come
from.

## Format

- **Conference:** ICIC 2027, Jinan, 24 to 28 July 2027. Papers are due on 15 March 2027, the decisions come on 22 April,
  the final versions are due on 8 May (<http://www.ic-icc.cn/2027/index.php>, *Important Dates*). Oral papers appear in
  Springer's LNCS, LNAI or LNBI.
- **Style:** `llncs.cls` (version 2.26) and `splncs04.bst`, Springer's files of 25 February 2025, unchanged, with Times,
  the font of the Word template of ICIC. References are numbered and sorted by author.
- **Length:** 12 pages, by the authors' word (27 December 2026). We could not read the rule itself: the page with the
  call for papers of 2027 answers with an error. The draft takes it in the strict sense, 12 pages with the references
  and without a supplement. If the references do not count, about 1.6 pages are free. As it is, the last page has room
  for three more lines.
- **Final version in Word:** the registration page of ICIC 2027 asks for Word files and not to use LaTeX. The LaTeX
  sources serve the review; the accepted paper has to be moved to Springer's Word template, which has the same text area.
- **Blind review:** the draft names no authors. We could not find out whether ICIC 2027 reviews blind.
- **Declarations:** LNCS wants a *Disclosure of Interests* before the references. The draft has the usual sentence as a
  TODO, which the authors have to confirm.

| Part | Pages | Plan of the review |
| --- | ---: | ---: |
| Abstract and Introduction | 1.68 | 1.50 |
| Related Work | 0.74 | 0.75 |
| Methodology, with Figure 2 | 2.86 | 3.00 |
| Experiments and Analysis | 4.41 | 4.50 |
| Conclusion and Limitations | 0.43 | 0.50 |
| Declarations and references | 1.81 | 1.75 |
| **Together** | **11.93** | **12** |

## Build

```
latexmk                 # main.pdf, then supplement.pdf (.latexmkrc)
```

or `latexmk -pdf main.tex` and then `latexmk -pdf supplement.tex`, which reads the numbers of the paper's equations and
tables from `main.aux`. TeX Live 2023 or later (the packages of `texlive-latex-extra` and `texlive-science`; the figures
also need `texlive-pictures`, but the documents build from their PDF files without it). Both PDF files are committed:
the paper has 12 pages, the supplement 14.

## Files

| File | Content |
| --- | --- |
| `main.tex` | the paper: preamble, title, abstract, keywords, declarations; inputs the sections |
| `sections/introduction.tex` | a road sensor and those that move with it; what comparisons of whole models leave open; the model; contributions; Figure 1 |
| `sections/related.tex` | periodic decomposition and linear forecasting; cross-variable dependency modeling; residual correction and forecast shrinkage |
| `sections/method.tex` | overview (Figure 2); the closed-form forecaster: weekly cycle (Eq. 1), normalisation (Eq. 2), ridge map (Eq. 3); neighbour selection (Eq. 4); learned corrections: the sum (Eq. 5), the neighbour mixer (Eq. 6); lead-time shrinkage (Eq. 7); training objective (Eq. 8) |
| `sections/experiments.tex` | setup; main results (Tables 1 and 2); ablation (Table 3); analysis (Figure 3) |
| `sections/conclusion.tex` | conclusion and limitations |
| `supplement.tex`, `sections/supplement.tex` | A datasets (Table S1), the data rules, and what is known before training (Table S2); B derivations: ridge weights, Lemma 1 on the split-half share, Proposition 2 on the shrinkage (Figure S1); C implementation (Table S3, Algorithm S1), complexity, commands; D sources of the baseline results (Table S4) and the baselines that Table 1 leaves out (Table S5); E selection protocol: where test errors entered, the decisions of the configuration, the rule for the neighbours, the shrinkage constant (Table S6); F results at every horizon (Tables S7 and S8), the mean ranks and the spread over the seeds; G the options of the variants (Table S9), their changes seed by seed (Table S10) and by dataset (Tables S11 to S13), and the weekly cycle on holidays; H further experiments: the error by lead time, attention, sensitivity, robustness and cost (Tables S14 to S19); I explicit lags (Table S20) |
| `macros.tex` | the notation of both documents. `\model` holds the name of the model |
| `figures/`, `figures/src/` | the figures as PDF files, and their sources ([Figures](#figures)) |
| `tables/*.tex` | Tables 1 to 3, S2, S5 to S8 and S10 to S20, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references of both documents |
| `llncs.cls`, `splncs04.bst` | Springer's style files |
| `algorithm.sty`, `algorithmic.sty` | the packages of Algorithm S1, which not every TeX Live has |

## What the paper claims and what it cites

- **Claimed:** the closed-form forecaster (a weekly cycle that keeps the share of the weekly pattern that recurs between
  the odd and the even weeks, and a ridge map fitted under the window normalisation), to which the corrections add,
  starting at zero; the selection of the neighbours on what the mixer reads, with one set of neighbours for the
  attention and for the loss; the lead-time shrinkage. The evaluation with one configuration on all datasets is a
  protocol, not a method. The selection and the shrinkage are claimed as rules, not as gains: random neighbours do about
  as well, and validation does not support the shrinkage. It is part of the configuration all the same, as it was fixed
  before the runs (decided on 26 December 2026).
- **Claimed for the other series:** about 3% of MSE on the datasets with at least 21 variables, for this design and
  three seeds: what CloCo gains against the control, not what it gains against the model without the module. The paper
  says that they bring less by MAE and nothing on Weather, ETT and Exchange. The finding that carries over
  to other models is the comparison itself: a module that reads other series against the same network that does not.
- **Cited, not claimed:** the core token (SOFTS), the periodic queries (TQNet), the residual cycle forecasting
  (CycleNet), closed-form fits of such models (Toner and Darlow, TS-RSI, FLAIR), corrections of a forecast by correlated
  variables (CRC), the penalty on the differences between the errors of variables (CvLoss), the frequency error (FreDF),
  correlations as a channel mask (Lee et al.), and the distributed-lag kernels of the version with the lags (the DLT
  manuscript, *Anonymous 2026*, in the supplement only).

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables and
the data figure from them and prints the numbers the text quotes. It stops when a file scored other checkpoints than the
runs of `main.tsv`.

| File | Content | Source |
| --- | --- | --- |
| `v6/main.tsv`, `v6/ablation.tsv`, `v6/sensitivity.tsv` | the runs of the model, label `v6`, of its variants and of other hyperparameters, seed 2021 | `v6/` in `v6.zip` of the code repository (commit e0735d7); the runs have commit b428614 of the code, those of `self_only` and `random_no_core` e2667de, which trains the configuration the same |
| `v6/seeds.tsv` | the model, *w/o neighbours*, *itself only* and *random neighbours* with the seeds 2022 and 2023 | the same; the runs have commit e2667de |
| `v6/kappa.tsv`, `v6/attention.tsv`, `v6/leads.tsv`, `v6/robustness.tsv` | what the checkpoints of these runs give without training again | the same |
| `v6/efficiency.tsv` | time, memory and parameters on the RTX 4090 | the same |
| `closed_form.tsv` | the closed-form forecaster alone: validation MSE under the daily, the weekly and the shrunk weekly cycle, and the test errors with the last | `python scripts/cycle_check.py --dataset all --horizons all --out closed_form.tsv` in the code repository |
| `closed_form_weather_as_is.tsv` | the same on Weather without the two data rules | the same with `--dataset Weather --fill_sentinel 0 --clock_phase 0` |
| `neighbours.tsv` | the correlations of the neighbours, the copies among them and the weekly shares of every dataset | `python scripts/neighbour_check.py --out neighbours.tsv` in the code repository |
| `reported.py` | the results that the baselines' papers report, with their sources | `REPORTED` of `scripts/compare_latest.py` of the code repository |
| `ts_rsi.tsv` | the test MSE of the closed-form model of TS-RSI whose cycle is chosen on validation data, for the comparison of Section 4.2 | `CYC*_val` in Table 1 of arXiv 2611.36174 |
| `earlier/results_gpu_v4.tsv`, `earlier/results_gpu_v5.tsv` | the runs of the version with the lags (`v4`) and of its ablation (`abl_<letter>`): Table S16 and the decisions of Supplement E | copies of the files of the code repository |
| `earlier/leads.tsv` | their errors by lead time (Supplement I) | `results.zip` of the code repository (commit faf884a) |
| `earlier/results_gpu_v3.tsv`, `earlier/results_gpu_v3b.tsv` | two GPU runs of an earlier configuration: the variation between runs | copies of the files of the code repository |

The files of the runs keep the names of their time: the column `anchor_val_mse`, the option `dn_anchor` and the labels
`no_anchor` and `trained_anchor` belong to the closed-form forecaster. The script reads them under the present names.

An error of a model with three seeds is the mean over them. A change compares every run with the run of CloCo that has
the same seed; its standard error is over the datasets, since the horizons of a dataset share their data.

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `kappa = 15`, the loss weights, the training
schedule), dataset statistics (the table of the README of the code repository), the venues and table numbers of the
baseline sources, and arithmetic on them: 8,640 / 720 = 12 independent 720-step moves in the training split of ETTh1,
883 × 10 attention scores on PEMS07, 0.88 to 1.24 million trained parameters for horizons of 12 to 720 steps, and the
weights of Figure S1 for training splits of 34,560, 8,640 and 5,311 steps. Supplement E also quotes the two checks that
compared the rules for the neighbours (the README of the code repository, *Why the lags were removed*).

The errors by calendar day in Supplement G come from the code repository:
`python scripts/cycle_check.py --dataset PEMS03 --pred_len 12 --by_day 2018-09-01`. The files of PEMS03 hold no dates:
1 September to 30 November 2018 is from the dataset table of Liu et al. (arXiv 2305.18687), and the flows fit it on the
two holidays, Labor Day and Thanksgiving.

## Before submission

1. **The disclosure statement**, confirmed by the authors, and an **anonymous link** to the code, the result files and
   the supplement (both are TODOs before the references).
2. **The call for papers of ICIC 2027**: whether the references count toward the 12 pages, blind review, and the file
   format of the submission, once its page works.
3. **The MAE without the lead-time shrinkage** (*What the runs fill in*), if Table 3 is to have no dash. No training.
4. **The name.** A web search on 24 December 2026 found no forecasting model called CloCo; search again before the
   submission. Another name takes two changes: `\model` in `macros.tex`, and the sentence of
   `sections/introduction.tex` that spells the name out in bold letters. The figures do not show it.
5. **The dates of PEMS03** (Supplement G only): we read the table of Liu et al. in the web version of their paper;
   compare it with the PDF once.
6. **After acceptance:** the Word version, with authors, affiliations and the acknowledgements.

## Earlier versions

- **v0.13.1** (26 December 2026, commit ec2991c) is the last version on seed 2021 alone, with eleven baselines in Table
  1. It keeps the lead-time shrinkage, with the reason that it was fixed before the runs. **v0.13** (the same day,
  commit d102b67) filled in the control *itself only* and answered with it what the other series contribute: a third of
  what the removal of the neighbour module suggests.
- **v0.12** (25 December 2026, commit eaf75b9) filled in the second upload: nine more variants of the ablation, the
  curve of `kappa`, the attention, the error by lead time, the sensitivity, the robustness and the cost. The validation
  data did not support the lead-time shrinkage, one rule for the cycle had a price on the datasets without a strong
  week, and the weekly cycle failed on holidays; the paper has said so since. What the other series contribute was left
  open.
- **v0.11** (24 December 2026, commit cc761e5) follows a review of the paper and changes no result. It moves the paper
  from the format of ICML to Springer's LNCS, 12 pages with the references, and makes the appendix a document of its
  own. The abstract has under 200 words (before 278), the related work three parts instead of five, *Residual Correction
  and Forecast Shrinkage* being new, and Mamba, which no result uses, is gone but for the baseline S-Mamba. The
  closed-form forecaster is *fitted in closed form on the training split and then fixed*, no longer *without a trained
  weight*. New are the mean ranks on the eight datasets that every model reports, and the comparison with TS-RSI
  (Section 4.2).
- **v0.10** (24 December 2026, commit a9b4b3d) is the last version in the format of ICML: 8 pages in two columns and an
  appendix, with a first figure of the idea of the model.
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
