# CloCo: conference draft v0.16.1 (one article of 12 pages in Springer's LNCS format, for ICIC 2027)

Draft of **CloCo: Neighbour Corrections to a Closed-Form Forecaster for Multivariate Time Series**. CloCo, a
**clo**sed-form forecaster with learned **co**rrections, is the stand-alone forecaster of the code repository
`unforgettablerep/Mamba-DLT` (branch `main`); this draft describes its default configuration, the one used on all
thirteen datasets. It is the only manuscript of this repository. `main.pdf` is the whole article: there is no supplement.

v0.16.1 (28 December 2026) names one card for all of Table 4: the authors ran the four baselines on an RTX 4090 too. The
documents of their benchmark framework name another one, an RTX 4090 D ([Before submission](#before-submission), 2).
v0.16 (the same day, commit 883381a) filled in the last GPU results and followed one point of the authors: every result
of the efficiency part has to come from a GPU.

1. **Efficiency** is a subsection of its own (4.5, Table 4). All its numbers were measured on an RTX 4090. The latency at
   inference is new.
2. **No result of a model trained on a CPU is left in the paper.** Figure 3 shows runs of the tables now, on PEMS04, and
   GTR instead of iTransformer ([The curves of Figure 3](#the-curves-of-figure-3)). What was computed without a GPU is
   the closed-form forecaster alone, which is not trained ([Numbers](#numbers)).
3. **The measured sensors of PEMS** have a paragraph of their own in Section 4.2. We trained GTR with its official code
   and scored it, CloCo and the control on the sensors that were not filled in: the leads over GTR on PEMS04, PEMS07 and
   PEMS08 hold there. The limitation is down to the lead on PEMS08, where OLinear is closer than GTR and its errors on
   these sensors are not known.
4. **Table 3** has no dash any more: the MAE without the lead-time shrinkage is there.
5. **For the 12 pages,** sentences that repeated Table 3 are out, and so is the remark that modelling delays did not help
   an earlier version, for which the paper shows no result. Figures 3 and 4 are lower by 1.5 and 1 mm.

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
  PEMS 4.3% ± 0.6 (16 of 16; 3.8% ± 0.8 on the measured sensors) and on the five small datasets level (-0.2% ± 0.3). So
  a third of what the removal of the module costs is due to reading other series, and two thirds are due to its network.
  By MAE it is a fifth: 1.2% ± 0.8 of 6.4% ± 0.9.
- **The choice of the neighbours.** Random neighbours cost 0.5% ± 0.3 on the validation data and nothing on the test
  data (0.0% ± 0.4); only on PEMS does the selection pay, by 1.1% ± 0.2 and 0.8% ± 0.4. The core token does not hide the
  worth of the choice: without it, random neighbours are level with the selected ones as well. The draft claims no gain
  from the selection.
- **Sensors that were filled in.** On PEMS03, PEMS04, PEMS07 and PEMS08, 6%, 9%, 20% and 20% of the sensors repeat the
  week before at every step of the test split: they were filled in, not measured, which favours a weekly cycle (MSE of
  CloCo on them 0.002 to 0.027, of GTR 0.008 to 0.044). The leads over GTR do not rest on them. On the measured sensors
  alone (mean over the horizons; CloCo and the control with three seeds, GTR trained with its official code):

  | | CloCo, MSE / MAE | *itself only* | GTR | CloCo against GTR, MSE | MAE | the same on all sensors, MSE |
  | --- | --- | --- | --- | ---: | ---: | ---: |
  | PEMS03 | 0.1041 / 0.2091 | 0.1107 / 0.2152 | 0.0937 / 0.1983 | +11.2% | +5.5% | +10.9% |
  | PEMS04 | 0.0928 / 0.2011 | 0.0964 / 0.2067 | 0.0948 / 0.2028 | -2.0% | -0.8% | -2.6% |
  | PEMS07 | 0.0875 / 0.1937 | 0.0902 / 0.1977 | 0.0950 / 0.2004 | -7.9% | -3.3% | -8.6% |
  | PEMS08 | 0.1306 / 0.2207 | 0.1338 / 0.2271 | 0.1715 / 0.2575 | -23.9% | -14.3% | -24.7% |

  All three seeds of CloCo agree with the sign of every difference in MSE. The gain grows with the horizon: at 12 steps
  the MSE of CloCo is 4.6% and 1.3% above that of GTR on PEMS04 and PEMS07, at 96 steps 7.8% and 15.3% below. The gain
  of reading other series, 4.3% on all sensors, is 3.8% ± 0.8 on the measured ones. One question is open: OLinear, the
  closest baseline on PEMS08, has not been scored on these sensors. Without PEMS08, where filled-in sensors are 61% of
  the neighbours of the others, random neighbours cost 0.5% ± 0.3 and -0.2% ± 0.4.
- **Real forecasts (Figure 3, PEMS04, 24 steps, seed 2021).** CloCo and the control draw nearly the same curve: 91% to
  98% of the squared difference between them is a shift of the whole curve. The gain of CloCo is 0.11 at the 99th
  percentile, -0.08 at the 1st and 0.002 on average. In this setting GTR has the lowest MSE of the three (0.0750 against
  0.0768 and 0.0789), CloCo the lowest MAE (0.1748 against 0.1774 and 0.1788).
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
  10.4%, at about twice the training step of iTransformer and, on ECL, 27% and 52% of those of PatchTST and TimeMixer. A
  batch of 16 takes 2.8 to 2.9 ms at inference on all three, against 1.5 to 2.7 ms for iTransformer and S-Mamba, 1.5 to
  25.5 for PatchTST and 3.9 to 14.2 for TimeMixer.

## The curves of Figure 3

`tables/src/curves.tsv` holds them: PEMS04, 24 steps (2 hours) ahead, written by `scripts/forecast_curves.py` of the code
repository on the RTX 4090.

| Model | Run | Test MSE / MAE |
| --- | --- | --- |
| CloCo | that of the tables, seed 2021 | 0.0768 / 0.1748 |
| *itself only* | the same | 0.0789 / 0.1788 |
| GTR | its official code, seed 2024 | 0.0750 / 0.1774 |

- **Why PEMS04 and GTR.** GTR is the strongest baseline there by its published errors, and it comes close to them with
  its official code. v0.15 had PEMS08 and iTransformer, trained on a CPU.
- **The windows** are chosen by a rule, not by eye, the same as in v0.15. All pairs of a test window and a measured sensor
  (3,280 windows, 280 of 307 sensors) are ordered by the gain of CloCo, the MSE of the control minus its own. The figure
  shows the pairs at the 99th and at the 1st percentile, and the pair on which the MSE of every model is nearest to its
  average (the least sum of squared log ratios).
- **What it shows.** The curves of CloCo and of the control are jagged, as the weekly cycle of a sensor is a mean over
  only five training weeks. The published code of GTR reads no other variable (`self.agg = False` in its
  `models/GTR.py`) and learns a daily cycle.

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
  `v6/efficiency.tsv`, in single precision. On both sides a training step is the mean wall-clock time with the batch from
  the loader, the latency at inference the CUDA-synchronised forward pass of a test batch, and the memory the peak that
  CUDA allocated. All of it is from an RTX 4090. For CloCo the records say so, for the baselines the authors do: the
  records of the framework name no card ([Before submission](#before-submission), 2). `make_tables.py` words the caption
  by the column `gpu`.
- **GTR on PEMS** (`v6/measured.tsv`, 16 runs): its official code (`macovaseas/GTR`) with the options of its own scripts
  and seed 2024, on the RTX 4090, for Section 4.2 and Figure 3. The MSE is 2.1%, 0.1%, 3.0% and 2.8% above that of its
  paper on PEMS03, PEMS04, PEMS07 and PEMS08. Table 1 keeps the published errors.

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
neighbours and the core token. GTR reads its own window only as well; beside the control it has a colour of its own,
magenta, in Figure 3.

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
| Title, abstract and introduction, with Figure 1 | 1.6 |
| Related work | 1.1 |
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
| `sections/experiments.tex` | setup; main results (Tables 1 and 2) and the measured sensors; ablation (Table 3, Figure 3); look-back, hyperparameters and robustness (Figures 4 and 5); efficiency (Table 4) |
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
| `v6/measured.tsv` | the test errors on the measured and on the filled-in sensors of PEMS, of the model and of *itself only* with three seeds and of GTR | `results/v6/` in `results.zip` of the code repository (commit 1bcc9cf), `scripts/measured_sensors.py`; over all sensors, the errors are those of the runs |
| `v6/kappa_mae.tsv` | the runs of seed 2021 with and without the lead-time shrinkage, the MAE included | the same archive, `scripts/shrink_check.py` |
| `curves.tsv` | the curves of Figure 3 | the same archive, `scripts/forecast_curves.py` ([The curves of Figure 3](#the-curves-of-figure-3)) |
| `baselines_lookback.tsv`, `baselines_cost.tsv` | the runs of four baselines | the benchmark framework ([Baselines with runs of our own](#baselines-with-runs-of-our-own)) |
| `closed_form.tsv` | the closed-form forecaster alone: validation MSE under the daily, the weekly and the shrunk weekly cycle, and the test errors with the last | `python scripts/cycle_check.py --dataset all --horizons all --out closed_form.tsv` in the code repository |
| `closed_form_weather_as_is.tsv` | the same on Weather without the two data rules | the same with `--dataset Weather --fill_sentinel 0 --clock_phase 0` |
| `neighbours.tsv` | the correlations of the neighbours, the copies among them, the variables that repeat one week, their share among the neighbours of the others, and the weekly shares of every dataset | `python scripts/neighbour_check.py --out neighbours.tsv` in the code repository |
| `reported.py` | the results that the baselines' papers report, with their sources | `REPORTED` of `scripts/compare_latest.py` of the code repository |
| `ts_rsi.tsv` | the test MSE of the closed-form model of TS-RSI whose cycle is chosen on validation data, for the comparison of Section 4.2 | `CYC*_val` in Table 1 of arXiv 2611.36174 |
| `earlier/*.tsv` | runs of the versions before this one, with the lags (`v4`, its ablation `abl_<letter>`, errors by lead time) and before (`v3`): since v0.16 no sentence rests on them | copies of the files of the code repository (`leads.tsv`: `results.zip`, commit faf884a) |

The files of the runs keep the names of their time: the column `anchor_val_mse`, the option `dn_anchor` and the labels
`no_anchor` and `trained_anchor` belong to the closed-form forecaster. The script reads them under the present names.

An error of a model with three seeds is the mean over them. A change compares every run with the run of CloCo that has
the same seed; its standard error is over the datasets, since the horizons of a dataset share their data.

No cell is open. All runs were made on GPUs: the column `device` of `main.tsv`, `ablation.tsv`, `seeds.tsv`,
`sensitivity.tsv` and `efficiency.tsv` says `cuda` in every row, and the other files of `v6/` score the checkpoints of
these runs, with the same errors. One thing was computed without a GPU, the closed-form forecaster alone
(`closed_form.tsv`): the *closed form* columns of Table 2, the row *closed form alone* of Table 3 and the plain weekly
cycle in Section 4.2. It is a solution of linear equations without any training or random number. Its validation errors
with the shrunk weekly cycle and with the daily one are also in the records of the GPU runs, in all 52 settings, and
agree to 1e-7. `scripts/shrink_check.py --kappa inf` of the code repository scores it on the GPU as well (its README,
*What can still run*); `make_tables.py` compares the file with `closed_form.tsv` if it finds it as
`tables/src/v6/closed_form.tsv`.

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `kappa = 15`, the loss weights, the training
schedule), dataset statistics (the README of the code repository) and arithmetic on them: 8,640 / 720 = 12 independent
720-step moves in the training split of ETTh1, and 883 × 10 attention scores on PEMS07.

## Before submission

1. **Anonymity of the repositories.** This repository, that of the code and the paper library are public under the
   authors' account. A search for the title or the name of the model can lead a reviewer to them: make them private for
   the time of the review. The paper links to none of them. An anonymous copy of the code can be linked in one line before
   the references, if the authors have one.
2. **The card of the baselines in Table 4.** The authors ran them on an RTX 4090, and the paper says so. The README, the
   specification, the report and the scripts of their benchmark framework say RTX 4090 D, and its records name no card.
   `nvidia-smi --query-gpu=name --format=csv` on the machine of these runs settles it. Then either the documents of the
   framework need the correction, or the column `gpu` of `tables/src/baselines_cost.tsv` and the two sentences that name
   the card, in *Implementation* and in Section 4.5.
3. **OLinear on PEMS08** (optional), the one baseline that is close there: its errors on the measured sensors would settle
   the last limitation on PEMS. The README of the code repository has the command (*What can still run*).
4. **The call for papers of ICIC 2027**: whether the references count toward the 12 pages, blind review, and the file
   format of the submission, once its page works.
5. **The name.** A web search on 24 December 2026 found no forecasting model called CloCo; search again before the
   submission. Another name takes three changes: `\model` in `macros.tex`, `LOOKS` in `tables/src/make_tables.py` for the
   legends, and the sentence of `sections/introduction.tex` that spells the name out in bold letters.
6. **After acceptance:** the Word version, with authors, affiliations and the acknowledgements.

## Earlier versions

- **v0.15** (27 December 2026, commit 0768504) merged the paper (12 pages) and its supplement (14 pages) into one article
  of 12 pages for double-blind review. What the argument needs from the supplement is in the text; the rest stays in
  v0.14: the derivations, the variants at every horizon, by dataset and by seed, the attention, the curve of `kappa`, the
  sources of the baseline results in detail and the ablation of the lags. The limitations no longer speak of the design
  of early versions, and the draft makes no claim in its place: it says that the checkpoint of a run and `kappa` were
  chosen on validation errors, and nothing about the rest. The README of the code repository describes how the versions
  came about. Table 1 went from six baselines to five, one recent model per type: TQNet is out, as it is periodic like
  the newer GTR. It was the closest one on PEMS07; the lead there is 5.9% in the table and 4.7% against TQNet (0.075),
  which the text names. Figures 3 to 5 and Table 4 were new.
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
