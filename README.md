# CloCo: conference draft v0.15 (one article of 12 pages in Springer's LNCS format, for ICIC 2027)

Draft of **CloCo: Neighbour Corrections to a Closed-Form Forecaster for Multivariate Time Series**. CloCo, a
**clo**sed-form forecaster with learned **co**rrections, is the stand-alone forecaster of the code repository
`unforgettablerep/Mamba-DLT` (branch `main`); this draft describes its default configuration, the one used on all
thirteen datasets. It is the only manuscript of this repository. `main.pdf` is the whole article: there is no supplement.

v0.15 (27 December 2026) merges the paper (12 pages) and its supplement (14 pages) into one article of 12 pages for
double-blind review and follows six points of the authors:

1. **One article.** What the argument needs from the supplement is in the text. The rest stays in commit e73bb75 (v0.14):
   the derivations, the variants at every horizon, by dataset and by seed, the attention, the curve of `kappa`, the
   sources of the baseline results in detail and the ablation of the lags.
2. **The limitations** no longer speak of the design of early versions. The draft makes no claim in its place: it says
   that the checkpoint of a run and `kappa` were chosen on validation errors, and nothing about the rest. The README of
   the code repository describes how the versions came about.
3. **Double-blind.** No names, no links, no name of a repository. The disclosure statement is the one that the authors
   confirmed: no competing interests.
4. **Fewer baselines of one type.** Table 1 has one recent model per type, five instead of six. TQNet is out, as it is
   periodic like the newer GTR. It was the closest one on PEMS07: the lead there is 5.9% in the table and 4.7% against
   TQNet (0.075), which the text names. Everywhere else the lowest baseline is the same.
5. **Figure 3** is new: real forecasts of CloCo, of the control that reads no other series and of iTransformer beside the
   truth, on PEMS08, 24 steps (2 hours) ahead ([The curves of Figure 3](#the-curves-of-figure-3)).
6. **Figures 4 and 5 and Table 4** are new: the look-back, the hyperparameters, the robustness and the cost, the first and
   the last beside four baselines ([Baselines with runs of our own](#baselines-with-runs-of-our-own)).

They take the place of the former Figure 3, the neighbour variants by dataset and by lead time, whose numbers are in the
text of Section 4.3, and of thirteen references that the shorter text does not need.

## Results so far

Mean relative change of the test MSE against CloCo ± its standard error over the datasets, unless the text says
otherwise:

- **Main results (Tables 1 and 2).** The lowest average MSE of the six models on six of the thirteen datasets and the
  lowest MAE on four. The MSE is the lowest with every seed on ETTm1, ECL, PEMS04, PEMS07 and PEMS08; on Exchange the
  lead (0.5%) is within the spread over the seeds (1.0%). On the eight datasets that every model reports, CloCo is fifth
  of six by both errors.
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
  data (0.0% ± 0.4); only on PEMS does the selection pay, by 1.1% ± 0.2 and 0.8% ± 0.4. The core token does not hide the
  worth of the choice: without it, random neighbours are level with the selected ones as well. The draft claims no gain
  from the selection.
- **Sensors that were filled in.** On PEMS04, PEMS07 and PEMS08, 7%, 18% and 15% of the sensors have the same values in
  every week of the file: they were filled in, not measured. The weekly cycle forecasts them without error, iTransformer
  does not (test MSE 0.025 on PEMS08, 24 steps ahead, which spread over all sensors is 4% of the MSE of
  CloCo). So the leads of 2.5% to 5.9% on these datasets may come from them, partly or altogether, and Section 4.2 says
  so. More sensors were filled in from some day on, the whole test split included, and there the other series help more
  than elsewhere: on PEMS08, 8 such sensors of 170 bring 43% of the gain over the control 24 steps ahead and 21% of it 96
  steps ahead (runs on a CPU, seed 2021). So part of the gain on PEMS (4.3%) may come from them as well; the limitations
  say this. The result on random neighbours does not depend on them: without PEMS08, where such sensors are 61% of the
  neighbours of the others, random neighbours cost 0.5% ± 0.3 and -0.2% ± 0.4.
- **Real forecasts (Figure 3, PEMS08, 24 steps, one seed).** CloCo and the control draw nearly the same curve: over all
  pairs of a window and a measured sensor, 88% of the squared difference between their forecasts is a shift of the whole
  curve, and with a slope it is 99%. CloCo has the lower MSE on 57% of the pairs.
- **The cycle.** A daily cycle costs 7.4% ± 2.8 on ECL, Traffic and PEMS and is 1.3% ± 0.3 better on the other seven
  datasets.
- **The lead-time shrinkage.** Without it the validation MSE is 0.2% ± 0.2 lower and the test MSE 0.4% ± 0.2 higher.
- **Look-back (Figure 4, 96 steps ahead).** On ECL the lowest MSE at every length from 48 to 720 steps, by 2.7% to 12.9%;
  on ETTm1 the lowest at 48 and 96 steps, by 14.2% and 6.4%, and level with PatchTST after that; on Weather the lowest at
  96 steps only, and 7.8% above PatchTST at 720. A longer window helps the baselines more than CloCo.
- **Hyperparameters and robustness (Figure 5).** No other value of `k`, `alpha`, the width or the learning rate lowers
  the validation MSE by more than 0.43%. The lead over the control, 1.8% on clean windows, holds under noise and is gone
  when half of the values are missing, a tenth of the variables fail, or the clocks differ by up to 4 steps.
- **Cost (Table 4).** Under one protocol the lowest MSE of five models on ETTm1, Weather and ECL, by 6.1%, 1.4% and
  10.4%, at about twice the training step of iTransformer and, on ECL, 27% and 52% of those of PatchTST and TimeMixer.

## The curves of Figure 3

`tables/src/curves.tsv` holds them: PEMS08, 24 steps (2 hours) ahead, written by `scripts/forecast_curves.py` of the code
repository. The three models were trained for the figure, on a CPU with seed 2021, as the checkpoints of the GPU runs are
not in the repositories. They are to be replaced by the runs of the tables ([Before submission](#before-submission)):

| Model | Configuration | Test MSE / MAE | For comparison |
| --- | --- | --- | --- |
| CloCo | that of the tables | 0.0858 / 0.1743 | 0.0848 to 0.0868 / 0.1728 to 0.1738 (GPU, three seeds) |
| *itself only* | the same | 0.0874 / 0.1779 | 0.0879 to 0.0881 / 0.1780 to 0.1787 (GPU, three seeds) |
| iTransformer | its official script for this setting in the authors' benchmark framework, with a learning rate of 5e-4 | 0.1234 / 0.2276 | 0.115 / 0.219 (its paper) |

- **iTransformer's learning rate.** With the 1e-4 of the official script, the validation MSE stops at 0.158 (test 0.140):
  the rate is halved after every epoch and is too small before the model has converged. With 5e-4, the validation MSE is
  0.138. The figure has the run with the lower one.
- **The windows** are chosen by a rule, not by eye. All pairs of a test window and a measured sensor (3,453 windows, 136 of
  170 sensors) are ordered by the gain of CloCo, the MSE of the control minus its own. The figure shows the pairs at the
  99th and at the 1st percentile, and the pair on which the MSE of every model is nearest to its average (the least sum of
  squared log ratios). The rule changed twice before the final figure. The first version had the quantiles 95, 50 and 5;
  in a preview with unfinished checkpoints, the pair at the median was a sensor without any traffic. The second had all
  170 sensors, and the pair at the 99th percentile was a sensor that was filled in over the test split; since then these
  34 sensors are left out.
- **Why 24 steps.** At 96 steps, iTransformer could not be brought near its published error on PEMS08 (0.221): on the CPU
  its test MSE was 0.470 with the options of the official script, and the records of the framework have 0.484. Its
  curves would have made CloCo look better than it is.

## Baselines with runs of our own

Table 1 quotes the baselines from publications. Figure 4 and Table 4 show runs of iTransformer, S-Mamba, PatchTST and
TimeMixer, which the authors made in their benchmark framework, the project in `main.zip` of `unforgettablerep/paperlib`:

- **Look-back** (`output/lookback/<model>.tsv`, 60 rows): 96 steps ahead, 15 epochs, seed 2023. CloCo has its
  configuration, up to 20 epochs and seed 2021. The settings of the baselines differ between the datasets, and those of
  S-Mamba, TimeMixer and iTransformer also between look-backs on some of them (the columns of the file); TimeMixer treats
  every variable on its own. The loader of the framework drops the last incomplete batch of the test windows, at most
  13 windows. Its runs on PEMS08 are not in the figure: iTransformer has an MSE of 0.431 there at a look-back of 96,
  against the 0.221 that its paper reports, so these runs say nothing about the models.
- **Cost** (`output/efficiency/results_by_dataset/`, 12 records): batches of 16, 10 epochs, seed 2023, as CloCo in
  `v6/efficiency.tsv`. The baselines ran on an RTX 4090 **D**, CloCo on an RTX 4090, which has 128 streaming
  multiprocessors to the 4090 D's 114: the times flatter CloCo somewhat, the errors and the parameters do not depend on
  it. The caption of the table names both cards.

## Figures

| File | Figure | Source |
| --- | --- | --- |
| `figures/teaser.pdf` | 1: the idea of the model in one picture; schematic, no data | `figures/src/teaser.tex` (TikZ) |
| `figures/architecture.pdf` | 2: the forecast of the model as one pipeline, without the training objective | `figures/src/architecture.tex` (TikZ) |
| `figures/forecasts.pdf` | 3: real forecasts of three models and the truth | `figures/src/forecasts.tex` (pgfplots), written by `tables/src/make_tables.py` |
| `figures/lookback.pdf` | 4: the test MSE by the length of the look-back | `figures/src/lookback.tex`, written by the same script |
| `figures/stability.pdf` | 5: hyperparameters (top) and robustness (bottom) | `figures/src/stability.tex`, written by the same script |

`bash figures/src/build.sh` builds all of them, `bash figures/src/build.sh architecture` only one. They are vector
graphics with the fonts of the paper embedded, drawn for the text width of LNCS (122 mm), and can be used elsewhere as
they are. They carry no author and no date. Figures 1 and 2 use the same signs: grey with a snowflake is computed once
and then fixed, orange with a flame is learned across variables, a dashed outline marks what acts at inference only. In
Figures 3 to 5 the colour says what a model reads: orange its own window only, green all variables, blue itself, its
neighbours and the core token.

## Where the paper is edited

All work on the paper, this draft and every later version, is edited and committed in this repository, on the branch
`main`. The branch `claude/admiring-brahmagupta-qs8w84` holds only the files that the PDF is built from. It is brought up
to date from `main`, and edits made there are merged into `main`. The code and the experiment results stay in
`unforgettablerep/Mamba-DLT`; a commit that fills in results names the results file and the code commit they come from.

## Format

- **Conference:** ICIC 2027, Jinan, 24 to 28 July 2027. Papers are due on 15 March 2027, the decisions come on 22 April,
  the final versions are due on 8 May (<http://www.ic-icc.cn/2027/index.php>, *Important Dates*). Oral papers appear in
  Springer's LNCS, LNAI or LNBI.
- **Style:** `llncs.cls` (version 2.26) and `splncs04.bst`, Springer's files of 25 February 2025, unchanged, with Times,
  the font of the Word template of ICIC. References are numbered and sorted by author.
- **Length:** 12 pages, by the authors' word (27 December 2026). We could not read the rule itself: the page with the
  call for papers of 2027 answers with an error. The draft takes it in the strict sense, 12 pages with the references
  and without a supplement. If the references do not count, about 1.2 pages are free. As it is, one more line
  fits on the last page.
- **Final version in Word:** the registration page of ICIC 2027 asks for Word files and not to use LaTeX. The LaTeX
  sources serve the review; the accepted paper has to be moved to Springer's Word template, which has the same text area.
- **Blind review:** the draft is anonymous, the PDF's metadata included. Whether ICIC 2027 reviews blind we could not
  find out; the authors prepare a double-blind version. This repository and that of the code are public, though
  ([Before submission](#before-submission)).

| Part | Pages |
| --- | ---: |
| Title, abstract and introduction, with Figure 1 | 1.7 |
| Related work | 1.0 |
| Methodology, with Figure 2 | 2.2 |
| Experiments and analysis, with Tables 1 to 4 and Figures 3 to 5 | 5.5 |
| Conclusion, limitations and disclosure | 0.4 |
| References (28) | 1.2 |

## Build

```
latexmk                 # main.pdf (.latexmkrc)
```

or `latexmk -pdf main.tex`. TeX Live 2023 or later (the packages of `texlive-latex-extra` and `texlive-science`; the
figures also need `texlive-pictures`, but the document builds from their PDF files without it).

## Files

| File | Content |
| --- | --- |
| `main.tex` | the paper: preamble, title, abstract, keywords, disclosure; inputs the sections |
| `sections/introduction.tex` | a road sensor and those that move with it; what comparisons of whole models leave open; the model; contributions; Figure 1 |
| `sections/related.tex` | periodic decomposition and linear forecasting; cross-variable dependency modeling; residual correction and forecast shrinkage |
| `sections/method.tex` | overview (Figure 2); the closed-form forecaster: weekly cycle (Eq. 1), normalisation (Eq. 2), ridge map (Eq. 3); neighbour selection (Eq. 4); learned corrections: the sum (Eq. 5), the neighbour mixer (Eq. 6), lead-time shrinkage (Eq. 7), training objective (Eq. 8) |
| `sections/experiments.tex` | setup; main results (Tables 1 and 2); ablation (Table 3, Figure 3); look-back, hyperparameters, robustness and efficiency (Figures 4 and 5, Table 4) |
| `sections/conclusion.tex` | conclusion and limitations |
| `macros.tex` | the notation. `\model` holds the name of the model |
| `figures/`, `figures/src/` | the figures as PDF files, and their sources ([Figures](#figures)) |
| `tables/*.tex` | Tables 1 to 4, written by `tables/src/make_tables.py` |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references |
| `llncs.cls`, `splncs04.bst` | Springer's style files |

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
  variables (CRC), the penalty on the differences between the errors of variables (CvLoss) and the frequency error
  (FreDF).

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables and
the data figures from them and prints the numbers the text quotes, also those that only v0.14 shows. It stops when a file
scored other checkpoints than the runs of `main.tsv`.

| File | Content | Source |
| --- | --- | --- |
| `v6/main.tsv`, `v6/ablation.tsv`, `v6/sensitivity.tsv` | the runs of the model, label `v6`, of its variants and of other hyperparameters, seed 2021 | `v6/` in `v6.zip` of the code repository (commit e0735d7); the runs have commit b428614 of the code, those of `self_only` and `random_no_core` e2667de, which trains the configuration the same |
| `v6/seeds.tsv` | the model, *w/o neighbours*, *itself only* and *random neighbours* with the seeds 2022 and 2023 | the same; the runs have commit e2667de |
| `v6/kappa.tsv`, `v6/attention.tsv`, `v6/leads.tsv`, `v6/robustness.tsv` | what the checkpoints of these runs give without training again | the same |
| `v6/efficiency.tsv` | time, memory and parameters on the RTX 4090 | the same |
| `curves.tsv` | the curves of Figure 3 | `scripts/forecast_curves.py` of the code repository ([The curves of Figure 3](#the-curves-of-figure-3)) |
| `baselines_lookback.tsv`, `baselines_cost.tsv` | the runs of four baselines | the benchmark framework ([Baselines with runs of our own](#baselines-with-runs-of-our-own)) |
| `closed_form.tsv` | the closed-form forecaster alone: validation MSE under the daily, the weekly and the shrunk weekly cycle, and the test errors with the last | `python scripts/cycle_check.py --dataset all --horizons all --out closed_form.tsv` in the code repository |
| `closed_form_weather_as_is.tsv` | the same on Weather without the two data rules | the same with `--dataset Weather --fill_sentinel 0 --clock_phase 0` |
| `neighbours.tsv` | the correlations of the neighbours, the copies among them, the variables that repeat one week, their share among the neighbours of the others, and the weekly shares of every dataset | `python scripts/neighbour_check.py --out neighbours.tsv` in the code repository |
| `reported.py` | the results that the baselines' papers report, with their sources | `REPORTED` of `scripts/compare_latest.py` of the code repository |
| `ts_rsi.tsv` | the test MSE of the closed-form model of TS-RSI whose cycle is chosen on validation data, for the comparison of Section 4.2 | `CYC*_val` in Table 1 of arXiv 2611.36174 |
| `earlier/*.tsv` | runs of the versions before this one, with the lags (`v4`, its ablation `abl_<letter>`, errors by lead time) and before (`v3`): one sentence of the limitations rests on them | copies of the files of the code repository (`leads.tsv`: `results.zip`, commit faf884a) |

The files of the runs keep the names of their time: the column `anchor_val_mse`, the option `dn_anchor` and the labels
`no_anchor` and `trained_anchor` belong to the closed-form forecaster. The script reads them under the present names.

An error of a model with three seeds is the mean over them. A change compares every run with the run of CloCo that has
the same seed; its standard error is over the datasets, since the horizons of a dataset share their data.

No cell waits for a training run. Three cells of Table 3 have a dash, the MAE without the lead-time shrinkage, which the
script did not record. One command on the checkpoints of seed 2021 gives it (*What can still run* in the README of the
code repository); with its file `kappa_mae.tsv` in `tables/src/v6/`, `make_tables.py` fills in the cells.

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `kappa = 15`, the loss weights, the training
schedule), dataset statistics (the README of the code repository) and arithmetic on them: 8,640 / 720 = 12 independent
720-step moves in the training split of ETTh1, and 883 × 10 attention scores on PEMS07.

## Before submission

1. **Anonymity of the repositories.** This repository, that of the code and the paper library are public under the
   authors' account. A search for the title or the name of the model can lead a reviewer to them: make them private for
   the time of the review. The paper links to none of them. An anonymous copy of the code can be linked in one line before
   the references, if the authors have one.
2. **The errors on the measured sensors of PEMS,** of CloCo, the control and GTR. They decide what Section 4.2 can say
   about the leads on PEMS, and Section 4.3 about the gain there. The commands are in the README of the code repository,
   *What can still run*, no. 1.
3. **Figure 3 from the runs of the tables** (no. 2 there), on PEMS04 with GTR, the strongest baseline on it.
4. **The MAE without the lead-time shrinkage** (no. 3 there), if Table 3 is to have no dash. No training.
5. **The call for papers of ICIC 2027**: whether the references count toward the 12 pages, blind review, and the file
   format of the submission, once its page works.
6. **The name.** A web search on 24 December 2026 found no forecasting model called CloCo; search again before the
   submission. Another name takes three changes: `\model` in `macros.tex`, `LOOKS` in `tables/src/make_tables.py` for the
   legends, and the sentence of `sections/introduction.tex` that spells the name out in bold letters.
7. **After acceptance:** the Word version, with authors, affiliations and the acknowledgements.

## Earlier versions

- **v0.14** (27 December 2026, commit e73bb75) is the last version with a supplement (14 pages, `supplement.pdf`). It
  filled in the seeds 2022 and 2023, put the MSE and the MAE of every model side by side, reduced Table 1 from eleven
  baselines to six and named Fredformer (0.333 / 0.391 on Exchange) and PhaseOT (0.357 on ETTm1), which are lower than
  CloCo there and not in the table.
- **v0.13.1** (26 December 2026, commit ec2991c) is the last version on seed 2021 alone, with eleven baselines in Table
  1. It keeps the lead-time shrinkage, with the reason that it was fixed before the runs. **v0.13** (the same day,
  commit d102b67) filled in the control *itself only* and answered with it what the other series contribute: a third of
  what the removal of the neighbour module suggests.
- **v0.12** (25 December 2026, commit eaf75b9) filled in nine more variants of the ablation, the curve of `kappa`, the
  attention, the error by lead time, the sensitivity, the robustness and the cost.
- **v0.11** (24 December 2026, commit cc761e5) follows a review of the paper and changes no result. It moves the paper
  from the format of ICML to Springer's LNCS, 12 pages with the references, and makes the appendix a document of its
  own.
- **v0.10** (24 December 2026, commit a9b4b3d) is the last version in the format of ICML: 8 pages in two columns and an
  appendix, with a first figure of the idea of the model.
- **v0.9** (24 December 2026, commit 9e6127a) gave the model its name, CloCo instead of DLTNet, and the closed-form
  forecaster its own; it was called the anchor.
- **v0.8** (24 December 2026, commit c804b4b) filled in the first stage of the GPU runs, **v0.7** (the same day, commit
  354f5c7) described the model without the lags, which its ablation did not support.
- **v0.6** (23 December 2026, commit c090aa1) is the complete paper on the version with the lags: other series lowered the
  validation MSE by 4.3%, their delays by nothing measurable. **v0.2** to **v0.5** built it up; v0.3 dropped the DLT-Mamba
  journal manuscript, which this draft does not cite. If that manuscript is submitted anywhere after all, the citation has
  to come back.
