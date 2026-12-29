# CloCo: conference draft v0.17 (one article of 11 pages in Springer's LNCS format, for ICIC 2027)

Draft of **CloCo: Neighbour Corrections to a Closed-Form Forecaster for Multivariate Time Series**. CloCo, a
**clo**sed-form forecaster with learned **co**rrections, is the stand-alone forecaster of the code repository
`unforgettablerep/Mamba-DLT` (branch `main`); this draft describes its default configuration, the one used on all
thirteen datasets. It is the only manuscript of this repository. `main.pdf` is the whole article: there is no
supplement.

v0.17 (29 December 2026) takes over the version that the authors uploaded as `CloCo-ICIC-1.zip` (commit bcda4da). It
rewrites the experiments: one subsection per question, every table and figure after the text that introduces it, and the
cost as a plot (Figure 6). On top of it, at the authors' request:

1. **GTR is out.** No sentence, table, figure or reference names it, and no script reads its results. The scores of
   iTransformer and PatchTST came from its paper; they now come from that of S-Mamba, for all thirteen datasets. Five
   MAE cells of Table 1 change, by at most 0.008, and no rank among the first two does ([Comparison and data
   sources](#comparison-and-data-sources)).
2. **No reference is from before 2017.** Four went for that reason, and that of GTR. Three recent ones support the
   sentences that rested on them: Smyl (2020) a network on top of a classical forecast, Blanc and Setzer (2020)
   shrinkage as a trade of variance for bias, Boudoukh et al. (2019) the few independent observations behind long
   horizons. There are 26 references, the oldest from 2019.
3. **Figure 3 follows the figure of S-Mamba's paper:** 96 observed and 96 forecast steps, three datasets in one row. Its
   curves are those of CPU runs for now ([The curves of Figure 3](#the-curves-of-figure-3)).
4. **The table of errors by horizon is out.** Table 1 has the averages and, new, the number of variables. The deviation
   over the seeds and the comparison with OLinear by horizon are in the text of Section 4.2. `tables/horizons.tex` keeps
   the table. The article is a page shorter, with taller panels in Figures 3 to 5.
5. **Corrections to the uploaded text.** The result of Fredformer on Exchange is one that Yue et al. report. The closed
   form is within 3% of a closed-form model in the paper of TS-RSI, not of TS-RSI. The weather file is standardised
   first and filled after that, and the learning rate halves after the third epoch, not in it. Which perturbations take
   the advantage of CloCo away (Section 4.4) and what random neighbours change (Section 4.3) is now said with the
   numbers. The control has one name, *target only*. Figure 6 is drawn at its printed size, with no letter below 6 pt.

## Layout

| Pages | Material |
| --- | --- |
| 1–3 | Introduction with Figure 1, related work, Figure 2 |
| 3–5 | Methodology |
| 5–6 | Experiments: the question; 4.1 setup |
| 6–7 | 4.2 main results: Table 1, Figure 3 |
| 7–8 | 4.3 ablation study: Table 2 |
| 8–9 | 4.4 sensitivity and robustness: Figures 4 and 5 |
| 9–10 | 4.5 computational efficiency: Figure 6 |
| 10 | Conclusion and limitations, disclosure of interests |
| 10–11 | References |

## Comparison and data sources

Table 1 has CloCo and five published models on the same thirteen datasets, with an input of 96 steps and the mean over
four horizons (PEMS: 12, 24, 48 and 96 steps, the others: 96, 192, 336 and 720). The lowest printed value of a row is
bold, the next one underlined; the last row counts the lowest values, ties included.

| Model | Lowest MSE | Lowest MAE | Source |
| --- | ---: | ---: | --- |
| CloCo | 6 | 5 | our runs, three seeds, averaged before rounding |
| OLinear | 1 | 7 | [Yue et al., Table 15](https://arxiv.org/pdf/2505.08550#page=29) |
| TimeMixer++ | 5 | 1 | [Yue et al., Table 15](https://arxiv.org/pdf/2505.08550#page=29) |
| S-Mamba | 1 | 0 | [Wang et al., Tables 2–4](https://arxiv.org/pdf/2403.11144#page=7) |
| iTransformer | 0 | 0 | Wang et al., Tables 2–4 |
| PatchTST | 0 | 0 | Wang et al., Tables 2–4 |

The sources differ in training loss and tuning, often with settings per dataset, so the comparison describes and does
not prove. `tables/src/reported.py` holds the values. Of the models outside the table that we collected
(`scripts/compare_latest.py --all` in the code repository, 20 with those of the table), three have a lower error where
the paper counts one as the lowest: Fredformer on Exchange (0.333 / 0.391), PhaseOT by the MSE on ETTm1 (0.357), and GTR
by the MAE on PEMS03 (0.189, against 0.198 of CloCo). The text names the first two for the MSE ([Before
submission](#before-submission), 4).

## Results so far

Mean relative change of the test MSE against CloCo ± its standard error over the datasets, unless the text says
otherwise:

- **Main results (Table 1).** Of six models, the lowest MSE on ETTm1, ECL, Exchange, PEMS04, PEMS07 and PEMS08 and the
  lowest MAE on Exchange and the four PEMS sets. On five of the six, each seed is below the best baseline. On Exchange
  only one is: the lead (0.002) is smaller than the deviation over the seeds (0.0034). Against OLinear, the closest
  model on PEMS, CloCo is level at 12 steps on PEMS04, PEMS07 and PEMS08 and lower at every longer horizon, by 1.2% to
  13.1%.
- **A. Closed-form forecaster and cycle (Table 2).** The closed form alone is 10.0% ± 2.2 worse; the corrections help in
  44 of 52 settings and on 11 of 13 datasets. A model that learns the cycle and the linear map from scratch is 9.8% ±
  3.0 worse, one that trains the fitted ones along 1.5% ± 0.4. Without any cycle the MSE rises by 24.6% ± 9.6. A daily
  cycle costs 7.4% ± 2.8 on ECL, Traffic and PEMS and is 1.3% ± 0.3 better on the other seven datasets.
- **B. Other variables.** On the eight datasets with at least 21 variables, the MSE is 9.2% ± 1.3 higher without the
  mixer and the pair loss. The control *target only* keeps both, but every variable reads itself only: 2.9% ± 0.7 (27 of
  32 settings; validation 3.0% ± 0.6, 31 of 32). So a third of what the removal of the module costs is due to other
  variables, and two thirds are due to its network. On the five small datasets the control is level (-0.2% ± 0.3).
- **C. The choice of the neighbours.** Random ones change the test MSE by 0.0% ± 0.4: +0.8% on PEMS, -0.8% on the other
  four. The core token does not hide the worth of the choice: without it, random and selected ones are level as well.
- **D. Loss and shrinkage.** Without the frequency term 1.1% ± 0.3, without the pair loss 0.9% ± 0.3. Without the
  lead-time shrinkage the validation MSE is 0.2% ± 0.2 lower and the test MSE 0.4% ± 0.2 higher.
- **Sensors that were filled in.** On PEMS03, PEMS04, PEMS07 and PEMS08, 6%, 9%, 20% and 20% of the sensors repeat the
  week before at every step of the test split: they were filled in, not measured, which favours a weekly cycle (MSE of
  CloCo on them 0.002 to 0.027). What other variables bring does not rest on them (three seeds, mean over the horizons):

  | Measured sensors only | CloCo, MSE / MAE | *Target only* | Its MSE against CloCo | The same on all sensors |
  | --- | --- | --- | ---: | ---: |
  | PEMS03 | 0.1041 / 0.2091 | 0.1107 / 0.2152 | +6.0% | +6.0% |
  | PEMS04 | 0.0928 / 0.2011 | 0.0964 / 0.2067 | +3.7% | +3.7% |
  | PEMS07 | 0.0875 / 0.1937 | 0.0902 / 0.1977 | +3.0% | +3.6% |
  | PEMS08 | 0.1306 / 0.2207 | 0.1338 / 0.2271 | +2.3% | +3.8% |
  | Mean ± standard error | | | +3.8% ± 0.8 | +4.3% ± 0.6 |

  How the published models do on these sensors is not known, and the limitations say so.
- **Input length (Figure 4, 96 steps ahead).** On ECL the lowest MSE at every length from 48 to 720 steps, by 2.7% to
  12.9%; on ETTm1 the lowest at 48 and 96 steps, by 14.2% and 6.4%, and level with PatchTST after that; on Weather the
  lowest at 96 steps only, and 7.8% above PatchTST at 720.
- **Hyperparameters and robustness (Figure 5).** No other value of `k`, `alpha`, the width or the learning rate lowers
  the validation MSE by more than 0.43%. The lead over the control, 1.8% on clean windows, holds under noise. It is
  nearly gone when half of the values are missing or a tenth of the variables fail, and it reverses with clocks up to 4
  steps apart.
- **Cost (Figure 6).** Under one protocol the lowest MSE of five models on ETTm1, Weather and ECL, by 6.1%, 1.4% and
  10.4%, at about twice the training step of iTransformer and, on ECL, 27% and 52% of those of PatchTST and TimeMixer. A
  batch of 16 takes 2.8 to 2.9 ms at inference on all three, against 1.5 to 2.7 ms for iTransformer and S-Mamba, 1.5 to
  25.5 for PatchTST and 3.9 to 14.2 for TimeMixer.

## The curves of Figure 3

The figure has the form of the one in S-Mamba's paper: the last 96 observed steps and the 96 forecast ones on one axis,
the truth beside the forecast, on the standardised scale of the errors. S-Mamba shows five datasets and picks the
variable at random. Here a rule picks: of all pairs of a test window and a variable, the one with the median MSE of the
model, so that half of the forecasts are better and half are worse. On PEMS08 the 34 sensors that were filled in are
left out, and on ECL the one client whose load is zero over the whole test split.

`tables/src/curves.tsv` holds the curves of three runs on a CPU, with the options of the runs in Table 1 and seed 2021.
Those on ECL and Weather used a copy of the code in which the attention of the mixer is written as dense products. It is
faster on a CPU and equal up to rounding: the code of the repository gets the same test errors from their checkpoints.
The test errors differ from those of the GPU runs by at most 1.7%:

| Dataset | This run on a CPU, MSE / MAE | The run of Table 1 on the GPU, seed 2021 | Window, variable (from 0) | Its MSE | Mean over all pairs | Pairs below the mean |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| ECL | 0.1303 / 0.2240 | 0.1311 / 0.2243 | 3804, 78 | 0.063 | 0.131 | 76% |
| Weather | 0.1619 / 0.2143 | 0.1605 / 0.2129 | 6077, 10 | 0.036 | 0.162 | 82% |
| PEMS08 | 0.1689 / 0.2247 | 0.1697 / 0.2209 | 1370, 69 | 0.074 | 0.196 | 85% |

The mean is no typical error, since a minority of hard windows raises it. The first rule tried was the pair whose MSE is
nearest to the mean, which is worse than 76% to 85% of the forecasts. It gave way to the median after a look at its
curves; `curves.tsv` keeps them (`pick` is `average`). Section 4.2 gives the MSEs of the three windows and says how they
compare with the means.

The checkpoints of the runs in Table 1 are on the authors' machine. This line, run there in the code repository, scores
them and writes the same file; it takes the place of `tables/src/curves.tsv`, and the remark on the CPU in the caption
goes:

```bash
git fetch origin main && git checkout FETCH_HEAD -- scripts
python scripts/forecast_curves.py --device cuda --dataset ECL Weather PEMS08 --pred_len 96 --control none --scale standardised --out results/v6/curves_96.tsv
```

`python3 figures/src/plot_forecasts.py` draws the figure from it; any three datasets will do (`--dataset`). The rule may
pick other windows then, so the sentences on the three panels in Section 4.2 have to be read against the new curves.

## Baselines with runs of our own

Table 1 quotes the baselines. Figures 4 and 6 show runs of iTransformer, S-Mamba, PatchTST and TimeMixer, which the
authors made in their benchmark framework, the project in `main.zip` of `unforgettablerep/paperlib`:

- **Input length** (`output/lookback/<model>.tsv`, 60 rows): 96 steps ahead, 15 epochs, seed 2023. CloCo has its
  configuration, up to 20 epochs and seed 2021. The settings of the baselines differ between the datasets, and those of
  S-Mamba, TimeMixer and iTransformer also between input lengths on some of them (the columns of the file); TimeMixer
  treats every variable on its own. The loader of the framework drops the last incomplete batch of the test windows, at
  most 13 windows. Its runs on PEMS08 are not in the figure: iTransformer has an MSE of 0.431 there with 96 steps,
  against the 0.221 that its paper reports, so these runs say nothing about the models.
- **Cost** (`output/efficiency/results_by_dataset/`, 12 records): batches of 16, 10 epochs, seed 2023, as CloCo in
  `v6/efficiency.tsv`, in single precision. On both sides a training step is the mean wall-clock time with the batch
  from the loader, and the time at inference is that of the CUDA-synchronised forward pass of a test batch. The memory
  of CloCo is the peak over the timed steps, that of the baselines the mean of the peaks between two log lines; the
  caption says so. All of it is from an RTX 4090: for CloCo the records say so, for the baselines the authors do
  ([Before submission](#before-submission), 2).

## Figures

| File | Figure | Source |
| --- | --- | --- |
| `figures/teaser.pdf` | 1: the idea of the model in one picture; schematic, no data | `figures/src/teaser.tex` (TikZ) |
| `figures/architecture.pdf` | 2: the forecast of the model as one pipeline, without the training objective | `figures/src/architecture.tex` (TikZ) |
| `figures/forecasts.pdf` | 3: forecasts beside the truth on ECL, Weather and PEMS08 | `figures/src/plot_forecasts.py` (Matplotlib), from `tables/src/curves.tsv` |
| `figures/lookback.pdf` | 4: the test MSE by the input length | `figures/src/lookback.tex`, written by `tables/src/make_tables.py` |
| `figures/stability.pdf` | 5: hyperparameters (top) and robustness (bottom) | `figures/src/stability.tex`, written by the same script |
| `figures/CloCo-efficiency-log.pdf` | 6: the test MSE, the time of a training step and the memory | `figures/src/efficiency_plot.py` (Matplotlib), from the two files of the cost |

`bash figures/src/build.sh` makes all six, `bash figures/src/build.sh forecasts` one of them. Figures 1, 2, 4 and 5 need
TeX with TikZ, 3 and 6 Python with Matplotlib. The two scripts write a PDF file; `--previews` adds SVG and PNG files.
All figures are drawn at the width of the text, 122 mm, and enter the paper unscaled.

## Where the paper is edited

All work on the paper, this draft and every later version, is edited and committed in this repository, on the branch
`main`. The branch `claude/admiring-brahmagupta-qs8w84` holds only the files that the PDF is built from. It is brought
up to date from `main`, and edits made there are merged into `main`. The code and the experiment results stay in
`unforgettablerep/Mamba-DLT`; a commit that fills in results names the results file and the code commit they come from.

## Format

- **Conference:** ICIC 2027, Jinan, 24 to 28 July 2027. Papers are due on 15 March 2027, the decisions come on 22 April,
  the final versions are due on 8 May (<http://www.ic-icc.cn/2027/index.php>, *Important Dates*). Oral papers appear in
  Springer's LNCS, LNAI or LNBI.
- **Style:** `llncs.cls` (version 2.26) and `splncs04.bst`, Springer's files of 25 February 2025, unchanged, with Times,
  the font of the Word template of ICIC. References are numbered and sorted by author.
- **Length:** 11 pages with the references, of at most 12, and no supplement.
- **Final version in Word:** the registration page of ICIC 2027 asks for Word files and not to use LaTeX. The LaTeX
  sources serve the review; the accepted paper has to be moved to Springer's Word template, which has the same text
  area.
- **Blind review:** the draft is anonymous, the PDF's metadata included. Whether ICIC 2027 reviews blind we could not
  find out; the authors prepare a double-blind version. This repository and that of the code are public, though
  ([Before submission](#before-submission)).

## Build

```
python3 tables/src/make_tables.py       # tables/*.tex and the sources of Figures 4 and 5; prints the numbers of the text
bash figures/src/build.sh               # the figures
latexmk                                 # main.pdf (.latexmkrc)
```

The results of the first two are in the repository, so `latexmk` alone builds the paper. It needs TeX Live 2023 or later
with the standard LaTeX and font packages, `float`, `aliascnt`, `cite` and `cleveref` among them.

## Files

| File | Content |
| --- | --- |
| `main.tex` | the paper: preamble, title, abstract, keywords, disclosure; inputs the sections |
| `sections/introduction.tex` | a road sensor and those that move with it; what comparisons of whole models leave open; the model; contributions; Figure 1 |
| `sections/related.tex` | periodic decomposition and linear forecasting; cross-variable dependency modeling; residual correction and forecast shrinkage |
| `sections/method.tex` | overview (Figure 2); the closed-form forecaster: weekly cycle (Eq. 1), normalisation (Eq. 2), ridge map (Eq. 3); neighbour selection (Eq. 4); learned corrections: the sum (Eq. 5), the neighbour mixer (Eq. 6), lead-time shrinkage (Eq. 7), training objective (Eq. 8) |
| `sections/experiments.tex` | setup; main results (Table 1, Figure 3); ablation (Table 2); sensitivity and robustness (Figures 4 and 5); efficiency (Figure 6) |
| `sections/conclusion.tex` | conclusion and limitations |
| `macros.tex` | the notation. `\model` holds the name of the model |
| `figures/`, `figures/src/` | the figures as PDF files, and their sources ([Figures](#figures)) |
| `tables/*.tex` | written by `tables/src/make_tables.py`: Tables 1 and 2 (`main_results.tex`, `ablation.tex`) and two that the paper does not use, the errors by horizon (`horizons.tex`) and the values of Figure 6 (`cost.tex`) |
| `tables/src/` | the script and its inputs ([Numbers](#numbers)) |
| `references.bib` | the references |
| `llncs.cls`, `splncs04.bst` | Springer's style files |
| `CloCo-ICIC-1.zip` | the version that the authors uploaded on 29 December 2026, with its own README |

## What the paper claims and what it cites

- **Claimed:** the closed-form forecaster (a weekly cycle that keeps the share of the weekly pattern that recurs between
  the odd and the even weeks, and a ridge map fitted under the window normalisation), to which the corrections add,
  starting at zero; the selection of the neighbours on what the mixer reads, with one set of neighbours for the
  attention and for the loss; the lead-time shrinkage. The evaluation with one configuration on all datasets is a
  protocol, not a method. The selection and the shrinkage are claimed as rules, not as gains: random neighbours do about
  as well, and validation does not support the shrinkage. It is part of the configuration all the same, as it was fixed
  before the runs (decided on 26 December 2026).
- **Claimed for the other series:** about 3% of MSE on the datasets with at least 21 variables, for this design and
  three seeds: what CloCo gains against the control, not what it gains against the model without the module. The finding
  that carries over to other models is the comparison itself: a module that reads other series against the same network
  that does not.
- **Cited, not claimed:** the core token (SOFTS), the periodic queries (TQNet), the residual cycle forecasting
  (CycleNet), closed-form fits of such models (Toner and Darlow, TS-RSI, FLAIR), corrections of a forecast by correlated
  variables (CRC), the penalty on the differences between the errors of variables (CvLoss) and the frequency error
  (FreDF).
- **Said about the development:** Section 4.1 has the sentence of the authors' version that test errors on these splits
  informed some early design decisions. The README of the code repository describes how the versions came about.

## Numbers

Every result in the draft comes from the files of `tables/src`. `python3 tables/src/make_tables.py` writes the tables
and the TeX sources for Figures 4 and 5 from them and prints the numbers the text quotes. It stops when a file scored
other checkpoints than the runs of `main.tsv`.

| File | Content | Source |
| --- | --- | --- |
| `v6/main.tsv`, `v6/ablation.tsv`, `v6/sensitivity.tsv` | the runs of the model, label `v6`, of its variants and of other hyperparameters, seed 2021 | `v6/` in `v6.zip` of the code repository (commit e0735d7); the runs have commit b428614 of the code, those of `self_only` and `random_no_core` e2667de, which trains the configuration the same |
| `v6/seeds.tsv` | the model, *w/o neighbour module*, *target only* and *random neighbours* with the seeds 2022 and 2023 | the same; the runs have commit e2667de |
| `v6/kappa.tsv`, `v6/attention.tsv`, `v6/leads.tsv`, `v6/robustness.tsv` | what the checkpoints of these runs give without training again | the same |
| `v6/efficiency.tsv` | time, memory and parameters on the RTX 4090 | the same |
| `v6/measured.tsv` | the test errors on the measured and on the filled-in sensors of PEMS, of the model and of *target only* with three seeds; its rows of GTR are not read | `results/v6/` in `results.zip` of the code repository (commit 1bcc9cf), `scripts/measured_sensors.py`; over all sensors, the errors are those of the runs |
| `v6/kappa_mae.tsv` | the runs of seed 2021 with and without the lead-time shrinkage, the MAE included | the same archive, `scripts/shrink_check.py` |
| `curves.tsv` | the curves of Figure 3 | `scripts/forecast_curves.py` of the code repository ([The curves of Figure 3](#the-curves-of-figure-3)) |
| `baselines_lookback.tsv`, `baselines_cost.tsv` | the runs of four baselines | the benchmark framework ([Baselines with runs of our own](#baselines-with-runs-of-our-own)) |
| `closed_form.tsv` | the closed-form forecaster alone: validation MSE under the daily, the weekly and the shrunk weekly cycle, and the test errors with the last | `python scripts/cycle_check.py --dataset all --horizons all --out closed_form.tsv` in the code repository |
| `closed_form_weather_as_is.tsv` | the same on Weather without the two data rules | the same with `--dataset Weather --fill_sentinel 0 --clock_phase 0` |
| `neighbours.tsv` | the correlations of the neighbours, the copies among them, the variables that repeat one week, their share among the neighbours of the others, and the weekly shares of every dataset | `python scripts/neighbour_check.py --out neighbours.tsv` in the code repository |
| `reported.py` | the published results that the paper quotes, with their sources | [Comparison and data sources](#comparison-and-data-sources) |
| `ts_rsi.tsv` | the test MSE of the closed-form model in the paper of TS-RSI whose cycle is chosen on validation data, for the comparison of Section 4.3 | `CYC*_val` in Table 1 of arXiv 2611.36174 |
| `earlier/*.tsv` | runs of the versions before this one, with the lags (`v4`, its ablation `abl_<letter>`, errors by lead time) and before (`v3`): no sentence rests on them | copies of the files of the code repository (`leads.tsv`: `results.zip`, commit faf884a) |

The files of the runs keep the names of their time: the column `anchor_val_mse`, the option `dn_anchor` and the labels
`no_anchor` and `trained_anchor` belong to the closed-form forecaster. The script reads them under the present names.

The deviation over the seeds is that of the mean over the four horizons (three seeds). The standard error of Table 2 is
over the datasets, since the horizons of a dataset share their data.

No cell is open. The runs behind the tables and Figures 4 to 6 were made on GPUs: the column `device` of `main.tsv`,
`ablation.tsv`, `seeds.tsv`, `sensitivity.tsv` and `efficiency.tsv` says `cuda` in every row, and the other files of
`v6/` score the checkpoints of these runs, with the same errors. Two things were computed without a GPU. One is the
closed-form forecaster alone (`closed_form.tsv`, the first row of Table 2): the solution of linear equations, without
any training or random number. Its validation errors with the shrunk weekly cycle and with the daily one are also in the
records of the GPU runs, in all 52 settings, and agree to 1e-7. The other is Figure 3, for now.

The other numbers are configuration values (`T = 96`, `k = min(8, C - 1)`, `kappa = 15`, the loss weights, the training
schedule), dataset statistics (the README of the code repository) and arithmetic on them: 8,640 / 720 = 12 independent
720-step moves in the training split of ETTh1, and 883 × 10 attention scores on PEMS07.

## Before submission

1. **Anonymity of the repositories.** This repository, that of the code and the paper library are public under the
   authors' account. A search for the title or the name of the model can lead a reviewer to them: make them private for
   the time of the review. The paper links to none of them. An anonymous copy of the code can be linked in one line
   before the references, if the authors have one.
2. **The card of the baselines in Figure 6.** The authors ran them on an RTX 4090, and the paper says so. The README,
   the specification, the report and the scripts of their benchmark framework say RTX 4090 D, and its records name no
   card. `nvidia-smi --query-gpu=name --format=csv` on the machine of these runs settles it. Then either the documents
   of the framework need the correction, or the column `gpu` of `tables/src/baselines_cost.tsv` and the sentence of
   Section 4.5.
3. **Figure 3 from the checkpoints of the tables:** one command ([The curves of Figure 3](#the-curves-of-figure-3)).
4. **PEMS03 without GTR.** Table 1 gives CloCo the lowest MAE there, 0.198. The paper of GTR reports 0.189, and an MSE
   of 0.087 against 0.099. "Among six models" is true, but a reviewer who knows GTR may ask for it. v0.16.1 has the
   comparison.
5. **OLinear on the measured sensors of PEMS** (optional), the closest baseline there: it would settle the limitation on
   filled-in sensors. The README of the code repository has the commands (*What can still run*).
6. **The call for papers of ICIC 2027**: whether the references count toward the 12 pages, blind review, and the file
   format of the submission, once its page works.
7. **The name.** A web search on 24 December 2026 found no forecasting model called CloCo; search again before the
   submission. Another name takes four changes: `\model` in `macros.tex`, `LOOKS` in `tables/src/make_tables.py` and the
   legends of the two Python scripts of the figures, and the sentence of `sections/introduction.tex` that spells the
   name out in bold letters.
8. **After acceptance:** the Word version, with authors, affiliations and the acknowledgements.

## Earlier versions

- **v0.16.1** (28 December 2026, commit 8b0cde9) names one card for the cost of all models, as the authors ran the
  baselines on an RTX 4090 too. **v0.16** (the same day, commit 883381a) filled in the last GPU results: the efficiency
  from GPU runs only, the errors on the measured sensors of PEMS, those of GTR with its official code included, and a
  Figure 3 of three windows of PEMS04, 24 steps ahead, with the control and GTR.
- **v0.15** (27 December 2026, commit 0768504) merged the paper (12 pages) and its supplement (14 pages) into one
  article of 12 pages for double-blind review. What the argument needs from the supplement is in the text; the rest
  stays in v0.14: the derivations, the variants at every horizon, by dataset and by seed, the attention, the curve of
  `kappa`, the sources of the baseline results in detail and the ablation of the lags. The limitations no longer speak
  of the design of early versions, and the draft makes no claim in its place: it says that the checkpoint of a run and
  `kappa` were chosen on validation errors, and nothing about the rest. The README of the code repository describes how
  the versions came about. Table 1 went from six baselines to five, one recent model per type: TQNet is out, as it is
  periodic like the newer GTR. It was the closest one on PEMS07; the lead there is 5.9% in the table and 4.7% against
  TQNet (0.075), which the text names. Figures 3 to 5 and Table 4 were new.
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
- **v0.6** (23 December 2026, commit c090aa1) is the complete paper on the version with the lags: other series lowered
  the validation MSE by 4.3%, their delays by nothing measurable. **v0.2** to **v0.5** built it up; v0.3 dropped the
  DLT-Mamba journal manuscript, which this draft does not cite. If that manuscript is submitted anywhere after all, the
  citation has to come back.
