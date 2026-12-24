# DLTNet: conference draft v0.7 (waiting for the runs of the new model)

Draft of **DLTNet: Neighbour Corrections on a Closed-Form Anchor for Multivariate Time Series Forecasting**, in the
format of ICML. DLTNet is the stand-alone forecaster of the code repository `unforgettablerep/Mamba-DLT` (branch `main`,
commit b428614); this draft describes its default configuration, the one used on all thirteen datasets. It is the only
manuscript of this repository.

v0.7 (24 December 2026) describes the model without the lags, which its ablation did not support:

- **The question.** How much does a forecast gain from other series, and how much does it matter which ones it reads?
  The delays between the series are no longer a contribution. Appendix F gives the ablation that spoke against them, on
  the version that had them.
- **The method (Section 3).** The transfer and the lags in the attention and in the loss are gone. The neighbours are
  chosen by the correlation inside the normalised windows, which is what the mixer reads (Eq. 4). The pair loss compares
  the errors of the same pairs at the same time step (Eq. 9). The anchor and the shrinkage are as before.
- **The figures** are PDF files now, one per figure ([below](#figures)). Figure 1 is drawn again for the new model,
  Figure 2 is new, and Figure 3 will be drawn from the runs.
- **The authors' abstract and introduction of v0.6** asked about access to other series and about delays. They keep
  their structure and several sentences; what they said about delays is replaced by the selection of the series. The old
  text is in the history (commit c090aa1).

**No run of the new model exists yet.** Its cells in the tables are grey bars and the sentences that need its numbers are
red TODOs. No number of the version with the lags stands in for them. What does not depend on a trained model is filled
in: the errors of the anchor alone, the correlations between the neighbours, and the ablation of the lags.

## What the runs fill in

The commands and the GPU time are in the README of the code repository (*What has to run again*): 9.3 hours for the
first stage and 25 for the second, on one RTX 4090.

| `experiments.py` | File in `tables/src/v6/` | Fills |
| --- | --- | --- |
| `main` | `main.tsv` | Tables 1, 11 and 12; the trained model in Figure 2c |
| `ablation`, the choice of the neighbours (first stage) | `ablation.tsv` | Tables 2 and 11 to 13; Figure 3a |
| `ablation`, the other variants | `ablation.tsv` | Tables 2 and 13 |
| `analysis` | `kappa.tsv`, `attention.tsv`, `leads.tsv` | Tables 8, 14 and 15; Figure 3b; the row without the shrinkage in Tables 2 and 13 |
| `robustness`, `sensitivity` | `robustness.tsv`, `sensitivity.tsv` | Tables 17 and 16 |
| `efficiency` | `efficiency.tsv` | Tables 3 and 18 |

When results have arrived:

1. Copy `results/v6/` of the code repository to `tables/src/v6/`. A part of the files is enough: the rest stays blank.
2. `python3 tables/src/make_tables.py` writes the tables and the sources of Figures 2 and 3, and prints the numbers for
   the text.
3. `bash figures/src/build.sh` writes the PDF files of the figures.
4. Replace the TODOs in the text, and name the trained model in the caption of Figure 2. The answers in the abstract, the
   introduction, Section 4.3 and the conclusion depend on the runs. If random neighbours do as well as the chosen ones,
   the paper may claim the access to other series, but not their selection.
5. `latexmk -pdf main.tex`

## Figures

| File | Figure | Source |
| --- | --- | --- |
| `figures/architecture.pdf` | 1: the forecast of the model as one pipeline, without the training objective | `figures/src/architecture.tex` (TikZ) |
| `figures/closed_form.pdf` | 2: the correlations inside the windows, the weekly cycle, the anchor against the published results | `figures/src/closed_form.tex`, written by `tables/src/make_tables.py` |
| `figures/results.pdf` | 3: what the neighbours add, by dataset and by lead time | `figures/src/results.tex`, written by the script once `main`, `no_neighbours`, `random_neighbours` and the errors by lead time are there; until then the paper shows an empty frame of the same size |
| `figures/weights.pdf` | 4: the weights by lead time (appendix) | `figures/src/weights.tex` (pgfplots) |

`bash figures/src/build.sh` builds all of them, `bash figures/src/build.sh architecture` only one. They are vector
graphics with the fonts of the paper embedded, at the size at which the paper shows them (Figure 3 at the width of a
column), and can be used elsewhere as they are. They carry no name of the model, no author and no date.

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
  references and the appendix do not count. The main body of v0.7 ends on page 8 with a little more than half a column to
  spare. Table 1, Figure 2 and Table 3 are input a little before the text that cites them, so that they float to the
  pages of that text.
- **Required parts:** the Impact Statement (unnumbered, before the references) is there. The DLT manuscript under review
  is cited once, in Appendix F, as *Anonymous (2026)*; ICML asks for an anonymised copy of it in the supplementary
  material.

## Build

```
latexmk -pdf main.tex
```

TeX Live 2023 or later (the packages of `texlive-latex-extra` and `texlive-science`; the figures also need
`texlive-pictures`, but the paper builds from their PDF files without it). `main.pdf` is committed: 22 pages; the main
body ends on page 8, then the Impact Statement, the references and, from page 12, the appendix (A–I).

## Files

| File | Content |
| --- | --- |
| `main.tex` | preamble, title, abstract, Impact Statement; inputs the sections. `\model` holds the name of the method |
| `sections/introduction.tex` | an example of a sensor and its neighbours; the two questions, on access to other series and on their selection; the model; contributions; the comparison with published results |
| `sections/related.tex` | how variables share information; which variables to read; explicit lags; cycles and linear forecasts; objectives and long horizons |
| `sections/method.tex` | setup; the anchor: weekly cycle with split-half shrinkage (Eq. 1), normalisation (Eq. 2), ridge map (Eq. 3); the neighbours (Eq. 4); the corrections: MLP and neighbour mixer (Eqs. 5–6); lead-time shrinkage (Eq. 7, Proposition 1); objective (Eqs. 8–9); complexity |
| `sections/experiments.tex` | setup; main results (Table 1); ablation (Table 2): access, selection, the other parts; analysis (Figures 2 and 3): what the correlations select, the weekly cycle, when the neighbours help, the corrections and their shrinkage, cost (Table 3), robustness and sensitivity |
| `sections/conclusion.tex` | conclusion and limitations |
| `sections/appendix.tex` | A datasets (Table 4), the data rules, and what is known before training (Table 5); B derivations (ridge weights, Lemma 1 on the split-half share, proof of Proposition 1, Figure 4); C implementation (Table 6, Algorithm 1); D sources of the baseline results (Table 7); E selection protocol: where test errors entered, the decisions of the configuration, the rule for the neighbours, the shrinkage constant (Table 8) and the options of the variants (Table 9); F explicit lags (Table 10); G reproducibility; H full results (Tables 11 and 12); I further experiments: the ablation by dataset, the error by lead time, attention, sensitivity, robustness and cost (Tables 13 to 18) |
| `figures/`, `figures/src/` | the figures as PDF files, and their sources ([Figures](#figures)) |
| `tables/*.tex` | Tables 1–3, 5, 8 and 10–18, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references |

## What the paper claims and what it cites

- **Claimed:** the closed-form anchor (a weekly cycle shrunk towards the daily cycle by split-half reliability, a ridge
  map fitted under the window normalisation), on which the corrections start at zero; the selection of the neighbours on
  what the mixer reads, with one set of neighbours for the attention and for the loss, and an ablation that tells the
  access to other series from their selection; the lead-time shrinkage. The evaluation with one configuration on all
  datasets is a protocol, not a method. The draft claims no gain for the neighbours before the runs are there.
- **Cited, not claimed:** the core token (SOFTS), the periodic queries (TQNet), the residual cycle forecasting
  (CycleNet), the penalty on the differences between the errors of variables (CvLoss), the frequency error (FreDF),
  correlations as a channel mask (Lee et al.), and the distributed-lag kernels of the version with the lags (the DLT
  manuscript, *Anonymous 2026*).

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables and
the data figures from them and prints the numbers the text quotes. It stops when a file scored other checkpoints than the
runs of `main.tsv`.

| File | Content | Source |
| --- | --- | --- |
| `v6/` (to come) | the runs of the model, label `v6`, and its variants, seed 2021 | `results/v6/` of the code repository |
| `anchor.tsv` | the anchor alone: validation MSE under the daily, the weekly and the shrunk weekly cycle, and the test errors with the last | `python scripts/cycle_check.py --dataset all --horizons all --out anchor.tsv` in the code repository |
| `anchor_weather_as_is.tsv` | the same on Weather without the two data rules | the same with `--dataset Weather --fill_sentinel 0 --clock_phase 0` |
| `neighbours.tsv` | the correlations of the neighbours, the copies among them and the weekly shares of every dataset | `python scripts/neighbour_check.py --out neighbours.tsv` in the code repository |
| `reported.py` | the results that the baselines' papers report, with their sources | `REPORTED` of `scripts/compare_latest.py` of the code repository |
| `earlier/results_gpu_v4.tsv`, `earlier/results_gpu_v5.tsv` | the runs of the version with the lags (`v4`) and of its ablation (`abl_<letter>`): Table 10 and the decisions of Appendix E | copies of the files of the code repository |
| `earlier/leads.tsv` | their errors by lead time (Appendix F) | `results.zip` of the code repository (commit faf884a) |
| `earlier/results_gpu_v3.tsv`, `earlier/results_gpu_v3b.tsv` | two GPU runs of an earlier configuration: the variation between runs | copies of the files of the code repository |

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `kappa = 15`, the loss weights, the training
schedule), dataset statistics (the table of the README of the code repository), the venues and table numbers of the
baseline sources, and arithmetic on them: 8,640 / 720 = 12 independent 720-step moves in the training split of ETTh1,
883 × 10 attention scores on PEMS07, 0.88 to 1.24 million trained parameters for horizons of 12 to 720 steps, and the
weights of Figure 4 for training splits of 34,560, 8,640 and 5,311 steps. Appendix E also quotes the two checks that
compared the rules for the neighbours (the README of the code repository, *Why the lags were removed*). The 72% of
Section 2 is the share of settings in which the closed-form solutions of Toner and Darlow (2024) forecast better than the
trained models, from their paper.

## Before submission

1. **The runs**, and with them the TODOs, the grey cells and Figure 3.
2. **The name.** *DLT* stood for distributed-lag transfer, which the model no longer has. The draft keeps the name and
   does not spell it out. To rename the method, change `\model` in `main.tex`; the figures do not show it.
3. **An anonymous link to the code** (Appendix G says that it will be released), and an anonymised copy of the DLT
   manuscript in the supplementary material (its entry in the references says that it is there).
4. **The style files of ICML 2027**, once they are published.

## Earlier versions

- **v0.6** (23 December 2026, commit c090aa1) is the complete paper on the version with the lags: other series lowered the
  validation MSE by 4.3%, their delays by nothing measurable.
- **v0.5** filled in the ablation, the curve of `kappa`, the attention, the sensitivity, the robustness and the cost of
  that version. **v0.4** rewrote the abstract, the introduction and the related work after a review of 63 comments.
  **v0.3** made the two data rules part of the configuration and dropped the DLT-Mamba journal manuscript: this draft
  does not cite it, and the pair loss is a contribution of this paper, as a form of CvLoss. If that manuscript is
  submitted anywhere after all, the citation has to come back. **v0.2** filled in the first GPU runs.
