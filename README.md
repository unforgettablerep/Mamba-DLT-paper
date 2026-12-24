# CloCo: conference draft v0.11 (12 pages in Springer's LNCS format, for ICIC 2027; the first stage of the runs is in)

Draft of **CloCo: Neighbour Corrections to a Closed-Form Forecaster for Multivariate Time Series**. CloCo, a
**clo**sed-form forecaster with learned **co**rrections, is the stand-alone forecaster of the code repository
`unforgettablerep/Mamba-DLT` (branch `main`); this draft describes its default configuration, the one used on all
thirteen datasets. It is the only manuscript of this repository. `main.pdf` is the paper, `supplement.pdf` what the
paper refers to as *Supplement A* to *H*.

v0.11 (24 December 2026) follows a review of the paper and changes no result:

- **Format.** From ICML to Springer's LNCS, 12 pages with the references. The appendix is now a document of its own, the
  supplement.
- **Abstract** (under 200 words, before 278): the problem, the design, the results, the finding with its scope. The
  complete model comes first, with test errors only; the odd and even weeks, the loss and the validation numbers are
  gone. Printed keywords.
- **Introduction.** The example of the road sensors stays; the two questions, the second description of the model and the
  comparison with published results are gone.
- **Related work** in three parts instead of five: *Periodic Decomposition and Linear Forecasting*, *Cross-Variable
  Dependency Modeling*, *Residual Correction and Forecast Shrinkage*. The third is new and compares the model with hybrid
  models, post-hoc corrections and shrinkage estimators. Mamba, which no result uses, is gone but for the baseline
  S-Mamba; explicit lags have one clause.
- **Wording.** The closed-form forecaster is *fitted in closed form on the training split and then fixed*, no longer
  *without a trained weight*: a ridge regression is fitted too. What is said about random neighbours is limited to this
  design, these benchmarks and one run per setting.
- **New comparisons.** The mean ranks also on the eight datasets that every model reports, where CloCo is fifth by MSE
  (Supplement F); the closed-form forecaster against that of TS-RSI, whose cycle is chosen per dataset (Section 4.2).

## Results so far

The first stage of the GPU runs, the configuration and four variants of the ablation (220 runs, seed 2021, commit b428614
of the code, which still has the former names):

- **Main results (Table 1).** The lowest average MSE on six of the thirteen datasets and the lowest MAE on four; mean
  rank 3.5 by MSE and 3.7 by MAE. Training lowers the MSE of the closed-form forecaster by 8.7% on average, on the
  validation data on all 52 settings, on the test data on 47.
- **Selection.** Random neighbours raise the validation MSE by 0.8% ± 0.4 on the eight datasets with at least 21
  variables and leave the test MSE as it is; the core token alone costs 1.0% ± 0.3 and 0.3% ± 0.4. The draft therefore
  claims no gain from the selection of the neighbours.
- **The neighbour module.** Without it the test MSE is 9.2% ± 1.3 higher on these datasets and 1.2% on the other five
  (validation 8.0% ± 1.2 and 1.3%). This variant also loses the network of the mixer, with most of the trained weights
  and the phase of the day and the week, so the change is not the worth of the other series alone. The draft says so and
  leaves that number open until the control is there: a mixer of the same size in which every variable reads itself only
  (`self_only`).

What the second stage has to bring is still blank: grey bars in the tables, red TODOs in the text and an empty panel in
Figure 3. No number of the version with the lags stands in for it.

## What the runs fill in

The commands and the GPU time are in the README of the code repository (*What has to run next*). Tables and figures with
an S are those of the supplement.

| `experiments.py` | File in `tables/src/v6/` | Fills | |
| --- | --- | --- | --- |
| `main` | `main.tsv` | Tables 1, S6 and S7 | **in** |
| `ablation`: `no_neighbours`, `random_neighbours`, `diff_neighbours`, `core_only` | `ablation.tsv` | Tables 2, S6, S7 and S9; Figure 3, left | **in** |
| `ablation`: `self_only` first, then the other variants | `ablation.tsv` | Tables 2 and S9; `self_only` also in Figure 3, left | open |
| `analysis` | `kappa.tsv`, `attention.tsv`, `leads.tsv` | Tables S5, S11 and S10; Figure 3, right; the row without the shrinkage in Tables 2 and S9 | open |
| `robustness`, `sensitivity` | `robustness.tsv`, `sensitivity.tsv` | Tables S13 and S12 | open |
| `efficiency` | `efficiency.tsv` | Tables S14 and S15 | open |

When results have arrived:

1. Copy `results/v6/` of the code repository to `tables/src/v6/`. A part of the files is enough: the rest stays blank.
2. `python3 tables/src/make_tables.py` writes the tables and the source of Figure 3, and prints the numbers for the text.
3. `bash figures/src/build.sh` writes the PDF files of the figures.
4. Replace the TODOs in the text (Sections 4.3, 4.4 and 5, Supplement E, G and H), and name the new variant in the
   caption of Figure 3. What the abstract, the introduction and the conclusion say about the neighbour module depends on
   `self_only`: only what the model gains against it may be claimed for the other series.
5. `latexmk` builds both documents.

## Figures

| File | Figure | Source |
| --- | --- | --- |
| `figures/teaser.pdf` | 1: the idea of the model in one picture; schematic, no data | `figures/src/teaser.tex` (TikZ) |
| `figures/architecture.pdf` | 2: the forecast of the model as one pipeline, without the training objective | `figures/src/architecture.tex` (TikZ) |
| `figures/results.pdf` | 3: the variants of the neighbours by dataset (left) and by lead time (right) | `figures/src/results.tex`, written by `tables/src/make_tables.py`; the left panel takes `self_only` as soon as its runs are there, the right one is an empty frame until `leads.tsv` is |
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
- **Length:** 12 pages with the references is the target of the review, not a rule of ICIC that we could read: the page
  with the call for papers of 2027 answers with a database error (24 December 2026). In 2023 the call asked for at least
  10 pages. The last page has about six lines left: by that much in all may the sentences that replace the TODOs be
  longer than they are.
- **Final version in Word:** the registration page of ICIC 2027 asks for Word files and not to use LaTeX. The LaTeX
  sources serve the review; the accepted paper has to be moved to Springer's Word template, which has the same text area.
- **Blind review:** the draft names no authors. We could not find out whether ICIC 2027 reviews blind.
- **Declarations:** LNCS wants a *Disclosure of Interests* before the references. The draft has the usual sentence as a
  TODO, which the authors have to confirm.

| Part | Pages | Plan of the review |
| --- | ---: | ---: |
| Abstract and Introduction | 1.65 | 1.50 |
| Related Work | 0.77 | 0.75 |
| Methodology | 2.86 | 3.00 |
| Experiments and Analysis | 4.49 | 4.50 |
| Conclusion and Limitations | 0.42 | 0.50 |
| Declarations and references | 1.66 | 1.75 |
| **Together** | **11.85** | **12** |

## Build

```
latexmk                 # main.pdf, then supplement.pdf (.latexmkrc)
```

or `latexmk -pdf main.tex` and then `latexmk -pdf supplement.tex`, which reads the numbers of the paper's equations and
tables from `main.aux`. TeX Live 2023 or later (the packages of `texlive-latex-extra` and `texlive-science`; the figures
also need `texlive-pictures`, but the documents build from their PDF files without it). Both PDF files are committed:
the paper has 12 pages, the supplement 11.

## Files

| File | Content |
| --- | --- |
| `main.tex` | the paper: preamble, title, abstract, keywords, declarations; inputs the sections |
| `sections/introduction.tex` | a road sensor and those that move with it; what comparisons of whole models leave open; the model; contributions; Figure 1 |
| `sections/related.tex` | periodic decomposition and linear forecasting; cross-variable dependency modeling; residual correction and forecast shrinkage |
| `sections/method.tex` | overview (Figure 2); the closed-form forecaster: weekly cycle (Eq. 1), normalisation (Eq. 2), ridge map (Eq. 3); neighbour selection (Eq. 4); learned corrections: the sum (Eq. 5), the neighbour mixer (Eq. 6); lead-time shrinkage (Eq. 7); training objective (Eq. 8) |
| `sections/experiments.tex` | setup; main results (Table 1); ablation (Table 2); analysis (Table 3, Figure 3) |
| `sections/conclusion.tex` | conclusion and limitations |
| `supplement.tex`, `sections/supplement.tex` | A datasets (Table S1), the data rules, and what is known before training (Table S2); B derivations: ridge weights, Lemma 1 on the split-half share, Proposition 2 on the shrinkage (Figure S1); C implementation (Table S3, Algorithm S1), complexity, commands; D sources of the baseline results (Table S4); E selection protocol: where test errors entered, the decisions of the configuration, the rule for the neighbours, the shrinkage constant (Table S5); F results at every horizon (Tables S6 and S7) and the mean ranks on common datasets; G the options of the variants (Table S8) and the ablation by dataset (Table S9); H further experiments: the error by lead time, attention, sensitivity, robustness and cost (Tables S10 to S15); I explicit lags (Table S16). The paper names the sections by their letters (`\supp` in `main.tex`) |
| `macros.tex` | the notation of both documents. `\model` holds the name of the model |
| `figures/`, `figures/src/` | the figures as PDF files, and their sources ([Figures](#figures)) |
| `tables/*.tex` | Tables 1 to 3, S2, S5 to S7 and S9 to S16, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references of both documents |
| `llncs.cls`, `splncs04.bst` | Springer's style files |
| `algorithm.sty`, `algorithmic.sty` | the packages of Algorithm S1, which not every TeX Live has |

## What the paper claims and what it cites

- **Claimed:** the closed-form forecaster (a weekly cycle that keeps the share of the weekly pattern that recurs between
  the odd and the even weeks, and a ridge map fitted under the window normalisation), to which the corrections add,
  starting at zero; the selection of the neighbours on what the mixer reads, with one set of neighbours for the attention
  and for the loss; the lead-time shrinkage. The evaluation with one configuration on all datasets is a protocol, not a
  method. The selection is claimed as a rule, not as a gain: random neighbours do about as well.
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
| `v6/main.tsv`, `v6/ablation.tsv` | the runs of the model, label `v6`, and of its variants, seed 2021 | `results/v6/` in `results.zip` of the code repository (commit 6b9b0f1); the model is that of commit b428614 |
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

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `kappa = 15`, the loss weights, the training
schedule), dataset statistics (the table of the README of the code repository), the venues and table numbers of the
baseline sources, and arithmetic on them: 8,640 / 720 = 12 independent 720-step moves in the training split of ETTh1,
883 × 10 attention scores on PEMS07, 0.88 to 1.24 million trained parameters for horizons of 12 to 720 steps, and the
weights of Figure S1 for training splits of 34,560, 8,640 and 5,311 steps. Supplement E also quotes the two checks that
compared the rules for the neighbours (the README of the code repository, *Why the lags were removed*).

## Before submission

1. **The second stage of the runs**, and with it the TODOs, the grey cells and the right panel of Figure 3. `self_only`
   decides what the paper may say about the other series.
2. **The call for papers of ICIC 2027**: the page limit, blind review and the file format of the submission, once its
   page works.
3. **The disclosure statement**, confirmed by the authors, and an **anonymous link** to the code and the supplement
   (both are TODOs before the references).
4. **The name.** A web search on 24 December 2026 found no forecasting model called CloCo; search again before the
   submission. Another name takes two changes: `\model` in `macros.tex`, and the sentence of
   `sections/introduction.tex` that spells the name out in bold letters. The figures do not show it.
5. **After acceptance:** the Word version, with authors, affiliations and the acknowledgements.

## Earlier versions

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
