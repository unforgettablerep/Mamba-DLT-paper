"""Writes the tables and the data figures of the paper from the result files, and prints the numbers that the text quotes.

    python3 tables/src/make_tables.py            (from the root of the repository, or from anywhere)
    bash figures/src/build.sh                    then: the figures as PDF files

The runs of the model (label v6: look-back 96, one RTX 4090) are read from tables/src/v6/, a copy of the folder
results/v6/ that scripts/experiments.py of the code repository writes. A file or a run that is missing leaves its cells
blank (\\tbd in the tables, a grey bar), so the script runs at any time and fills in whatever has arrived:
- main.tsv: the configuration on the 13 datasets at their four horizons, label v6, seed 2021;
- ablation.tsv: the variants with the same seed, a label each (VARIANTS); those that choose other neighbours (CHOICE)
  leave out ETT and Exchange, where every other variable is a neighbour whatever the choice;
- seeds.tsv: the configuration and three of the variants (no_neighbours, self_only, random_neighbours) with the seeds 2022
  and 2023;
- kappa.tsv: the runs v6 of seed 2021 scored again with other weights by lead time; kappa 0 is the variant without the
  shrinkage. The file has no MAE; kappa_mae.tsv, the same with the MAE for kappa 0 and 15, fills in the cells of Table 3
  that lack it (scripts/shrink_check.py of the code, no training);
- attention.tsv, leads.tsv, robustness.tsv: the attention of the mixer, the errors by lead time and those on perturbed
  test windows, of the checkpoints of seed 2021; sensitivity.tsv: one option at a time at horizon 96, seed 2021;
  efficiency.tsv: the cost;
- measured.tsv: the test errors on the PEMS sensors that were measured and on those that were filled in, of the model, of
  the control self_only (three seeds each) and of GTR, trained with its official code (scripts/measured_sensors.py);
- closed_form.tsv: optional, the closed form alone scored on the GPU (scripts/shrink_check.py --kappa inf). It has to agree
  with the file of the same name below.

An error of a model with several seeds is the mean over them. A change between two models compares every run with the one
of the same seed and is averaged over the seeds that both have: the variants of seed 2021 alone are compared with the
model of seed 2021. A seed counts for a label once all its settings are there.

What does not depend on a trained model is there already, computed on the training split by scripts of the code:
- closed_form.tsv: the errors of the closed-form forecaster alone, before any gradient step (scripts/cycle_check.py
  --dataset all --horizons all): the validation MSE with the daily, the weekly and the shrunk weekly cycle, and the test
  errors with the last, which the model uses; closed_form_weather_as_is.tsv: the same on Weather without the two data
  rules;
- neighbours.tsv: the correlations inside the windows, the copies among the neighbours and the weekly shares
  (scripts/neighbour_check.py);
- reported.py: the baseline results reported by their sources (REPORTED of scripts/compare_latest.py); ts_rsi.tsv: the
  test MSE of the closed-form model of TS-RSI whose cycle is chosen on validation data (CYC*_val, Table 1 of arXiv
  2611.36174).

Three more files hold runs of our own, all on GPUs:
- baselines_lookback.tsv: four baselines (RIVALS) at five look-backs, horizon 96, in the configurations of a benchmark
  framework, which differ between datasets (15 epochs, seed 2023; its loader drops the last incomplete test batch);
- baselines_cost.tsv: the same four at a batch of 16 for 10 epochs (seed 2023), their cost on one RTX 4090 D and their
  test errors; efficiency.tsv has the model under the same protocol, on an RTX 4090;
- curves.tsv: the forecasts of Figure 3, of the runs v6 and self_only of seed 2021 and of GTR as in measured.tsv
  (scripts/forecast_curves.py of the code).

The earlier version of the model, with explicit lags (label v4), appears in one sentence of the paper only:
earlier/results_gpu_v4.tsv and earlier/results_gpu_v5.tsv (its ablation, labels abl_<letter>) and earlier/leads.tsv (the
errors of those runs by lead time); earlier/results_gpu_v3.tsv and earlier/results_gpu_v3b.tsv are two runs of the version
before it, for the variation between two runs. These numbers are never those of the model of the paper.

The first runs call the closed-form forecaster the anchor, and efficiency.tsv may call the default configuration dltnet;
tsv() reads both under their present names (FORMER, as in src/utils/results.py of the code repository).

Writes tables/{main_results,horizons,ablation,cost}.tex and the sources of the data figures, figures/src/{forecasts,lookback,
stability}.tex, for a text width of 122 mm. A table of results gives the MSE and the MAE of a model side by side,
wherever both were recorded. Means over the four horizons are taken before rounding; results print with three decimals, as
the sources print theirs, and the marks of the best and second-best results compare the printed values. The mean change of a
variant is the mean over the settings of the relative change of the validation MSE, the test MSE or the test MAE; its
standard error is that of the mean over the dataset means, since the four horizons of a dataset share their data.
"""
import csv
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from reported import REPORTED  # noqa: E402

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL", "Traffic", "Exchange", "Solar", "PEMS03", "PEMS04",
            "PEMS07", "PEMS08"]
HOR = {d: ([12, 24, 48, 96] if d.startswith("PEMS") else [96, 192, 336, 720]) for d in DATASETS}
SETTINGS = [(d, h) for d in DATASETS for h in HOR[d]]
FEW = [d for d in DATASETS if d.startswith("ETT") or d == "Exchange"]            # 7 or 8 variables: every other one is a neighbour
MANY = [d for d in DATASETS if d not in FEW]                                     # 21 to 883 variables
OURS, CLOSED_FORM, NO_SHRINK = "v6", "closed_form", "no_shrink"
CHOICE = ("random_neighbours", "random_no_core", "diff_neighbours")              # other neighbours: on MANY only
FORMER = {"anchor_val_mse": "closed_form_val_mse", "no_anchor": "no_closed_form", "trained_anchor": "trained_closed_form", "dltnet": "default"}
# (name and key of REPORTED, citation key). Table 1 has one recent model of each type: a periodic one, a linear one in a
# decorrelated space, a graph filter, multi-scale mixing, and iTransformer, attention over all variables, whose benchmark it is
BASELINES = [("GTR", "cao2026gtr"), ("OLinear", "yue2025olinear"), ("TimeFilter", "hu2025timefilter"),
             ("TimeMixer++", "wang2025timemixerpp"), ("iTransformer", "liu2024itransformer")]
RIVALS = [("iTransformer", "liu2024itransformer"), ("S-Mamba", "wang2025smamba"), ("PatchTST", "nie2023patchtst"),
          ("TimeMixer", "wang2024timemixer")]                                    # the baselines with runs of our own
SEEDS = ("2021", "2022", "2023")
FIRST = SEEDS[0]                                                                 # the seed of every variant and of every checkpoint
# (group, [(name in the tables, label of the runs)])
GROUPS = [
    ("Neighbours", [("w/o neighbours", "no_neighbours"), ("w/o mixer", "no_mixer"), ("w/o pair loss", "no_pair_loss"),
                    ("itself only", "self_only"), ("core token only", "core_only"), ("w/o core token", "no_core"),
                    ("random neighbours", "random_neighbours"), ("random, w/o core", "random_no_core"),
                    ("chosen on differences", "diff_neighbours"), ("$+$ attention over all", "global")]),
    ("Closed form", [("closed form alone", CLOSED_FORM), ("w/o closed form", "no_closed_form"), ("trainable closed form", "trained_closed_form"),
                     ("daily cycle", "daily_cycle"), ("w/o cycle", "no_cycle")]),
    ("Shrinkage and loss", [("w/o shrinkage", NO_SHRINK), ("plain MSE loss", "mse_loss")]),
]
VARIANTS = [v for _, items in GROUPS for v in items]
NR, TBD, NONE = "--", "\\tbd{}", "n/a"               # not reported by the source; still to come; does not exist


# ---------------------------------------------------------------- reading
def tsv(*path):
    """the rows of a result file, their columns and labels under the present names (FORMER); none while the file is missing"""
    path = os.path.join(HERE, *path)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = [{FORMER.get(k, k): v for k, v in row.items()} for row in csv.DictReader(f, delimiter="\t")]
    for row in rows:
        row.update({k: FORMER.get(row[k], row[k]) for k in ("des", "label") if k in row})
    return rows


def same(a, b, tolerance=1e-4):
    return abs(float(a) / float(b) - 1) < tolerance


def check(ok, what):
    if not ok:
        raise SystemExit("make_tables.py: " + what)


def final_runs():
    """{label: {seed: {(dataset, horizon): {val_mse, closed_form_val_mse, mse, mae, ...}}}} of the runs of the model: look-back
    96, on the GPU; of a setting the last row counts"""
    out = {}
    for row in tsv("v6", "main.tsv") + tsv("v6", "ablation.tsv") + tsv("v6", "seeds.tsv"):
        if row["seq_len"] == "96" and row["device"] == "cuda":
            out.setdefault(row["des"], {}).setdefault(row["seed"], {})[(row["dataset"], int(row["pred_len"]))] = row
    return out


RUNS = final_runs()
CLOSED = {(r["dataset"], int(r["pred_len"])): r for r in tsv("closed_form.tsv")}
_closed = {s: {"val_mse": r["shrunk"], "mse": r["test_mse"], "mae": r["test_mae"]} for s, r in CLOSED.items()}
RUNS[CLOSED_FORM] = {seed: _closed for seed in SEEDS}                             # it draws no random number
for _r in tsv("v6", "closed_form.tsv"):                                          # the same on the GPU, once it is there
    _c = CLOSED[(_r["dataset"], int(_r["pred_len"]))]
    check(_r["kappa"] != "inf" or all(same(_r[a], _c[b]) for a, b in (("val_mse", "shrunk"), ("test_mse", "test_mse"), ("test_mae", "test_mae"))),
          "v6/closed_form.tsv: {} {} differs from closed_form.tsv".format(_r["dataset"], _r["pred_len"]))
for _seed, _runs in RUNS.get(OURS, {}).items():
    for _s, _r in _runs.items():
        check(same(_r["closed_form_val_mse"], CLOSED[_s]["shrunk"]), "closed_form.tsv is not the closed-form forecaster of the run {} {}".format(*_s))
KAPPA = {(r["dataset"], int(r["pred_len"]), float(r["kappa"])): r for r in tsv("v6", "kappa.tsv") if r["label"] == OURS}
KAPPAS = sorted({k for _, _, k in KAPPA if k > 0}) or [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]
for (_d, _h, _k), _r in KAPPA.items():                         # the checkpoints scored again are those of the runs
    _run = RUNS.get(OURS, {}).get(FIRST, {}).get((_d, _h))
    check(_k != 15 or _run and same(_r["val_mse"], _run["val_mse"]) and same(_r["test_mse"], _run["mse"]), "kappa.tsv: {} {} is not the run v6".format(_d, _h))
KAPPA_MAE = {(r["dataset"], int(r["pred_len"]), float(r["kappa"])): r for r in tsv("v6", "kappa_mae.tsv") if r["label"] == OURS}
for (_d, _h, _k), _r in KAPPA_MAE.items():
    _run = RUNS.get(OURS, {}).get(FIRST, {}).get((_d, _h))
    check(_k != 15 or _run and same(_r["test_mse"], _run["mse"]) and same(_r["test_mae"], _run["mae"]), "kappa_mae.tsv: {} {} is not the run v6".format(_d, _h))
    check((_d, _h, _k) not in KAPPA or same(_r["test_mse"], KAPPA[(_d, _h, _k)]["test_mse"]), "kappa_mae.tsv and kappa.tsv differ: {} {}".format(_d, _h))
RUNS[NO_SHRINK] = {FIRST: {(d, h): {"val_mse": r["val_mse"], "mse": r["test_mse"], "mae": KAPPA_MAE.get((d, h, k), {}).get("test_mae")}
                           for (d, h, k), r in KAPPA.items() if k == 0}}
NB = {r["dataset"]: r for r in tsv("neighbours.tsv")}
MEASURED = {(r["model"], r["dataset"], int(r["pred_len"]), r["seed"]): r for r in tsv("v6", "measured.tsv")}
for (_m, _d, _h, _s), _r in MEASURED.items():                  # over all sensors, the errors of the runs are those of the tables
    _run = RUNS.get(_m, {}).get(_s, {}).get((_d, _h))
    check(_m not in RUNS or _run and same(_r["mse"], _run["mse"]) and same(_r["mae"], _run["mae"]),
          "measured.tsv: {} {} {} seed {} is not the run of the tables".format(_m, _d, _h, _s))


# ---------------------------------------------------------------- means and changes; None where a run is missing
def value(label, d, h, key, seed=FIRST):
    """an error of one run"""
    row = RUNS.get(label, {}).get(seed, {}).get((d, h))
    return None if row is None or row.get(key) in (None, "") else float(row[key])


def mean(values):
    values = list(values)
    return None if not values or any(v is None for v in values) else statistics.fmean(values)


def seeds_of(*labels):
    """the seeds of which all the labels have every setting"""
    def there(label, seed):
        wanted = [s for s in SETTINGS if label not in CHOICE or s[0] in MANY]
        return all(s in RUNS.get(label, {}).get(seed, {}) for s in wanted)
    return [seed for seed in SEEDS if all(there(label, seed) for label in labels)]


def score(label, d, h, key):
    """an error of a model: the mean over its seeds"""
    return mean(value(label, d, h, key, seed) for seed in seeds_of(label))


def mean_h(label, d, key):
    """the mean over the four horizons of a dataset (and over the seeds)"""
    return mean(score(label, d, h, key) for h in HOR[d])


def by_seed(label, d, key):
    """the mean over the four horizons of a dataset for every seed"""
    return [mean(value(label, d, h, key, seed) for h in HOR[d]) for seed in seeds_of(label)]


def ratio(new, base):
    return None if new is None or base is None else 100 * (new / base - 1)


def relative(new, base, key="val_mse", base_key=None, seeds=None):
    """{setting: the relative change of key of new against base_key (default key) of base (%), every run against the one with
    the same seed, the mean over the seeds that both have (or over the given ones); None where a run is missing}"""
    seeds = seeds or seeds_of(new, base)
    return {(d, h): mean(ratio(value(new, d, h, key, s), value(base, d, h, base_key or key, s)) for s in seeds) for d, h in SETTINGS}


def over(changes, datasets):
    """the mean of the changes over the settings of the datasets"""
    return mean(changes[(d, h)] for d in datasets for h in HOR[d])


def summary(changes, datasets=DATASETS):
    """(the mean over the settings, its standard error over the dataset means), or None"""
    per = [over(changes, [d]) for d in datasets]
    if any(v is None for v in per):
        return None
    return statistics.fmean(per), statistics.stdev(per) / math.sqrt(len(per))


def lower(changes, datasets=DATASETS):
    """the number of settings of the datasets with a lower error"""
    return sum(changes[(d, h)] is not None and changes[(d, h)] < 0 for d in datasets for h in HOR[d])


# ---------------------------------------------------------------- printing
def f3(x):
    return TBD if x is None else "{:.3f}".format(x)


def signed(x, digits=1):
    """a signed change; 0 without a sign where it rounds to zero"""
    if x is None:
        return TBD
    if round(x, digits) == 0:
        return "{:.{}f}".format(0, digits)
    return "{:+.{}f}".format(x, digits).replace("-", "$-$")


def with_se(stats):
    return TBD if stats is None else signed(stats[0]) + "\\,{\\scriptsize$\\pm$" + "{:.1f}".format(stats[1]) + "}"


def mark(cells):
    """bold the lowest printed values, underline the second lowest; NR and TBD stay as they are"""
    numbers = sorted({float(c) for c in cells if c not in (NR, TBD)})
    best, second = numbers[0], (numbers[1] if len(numbers) > 1 else None)
    return [c if c in (NR, TBD) else "\\textbf{" + c + "}" if float(c) == best else "\\underline{" + c + "}" if float(c) == second else c
            for c in cells]


def write(path, lines):
    with open(os.path.join(ROOT, path), "w") as f:
        f.write("\n".join(lines) + "\n")


def comment(what, source):
    return "% {}, written by tables/src/make_tables.py from {}.".format(what, source)


# ---------------------------------------------------------------- Table 1: averages over the four horizons
def reported(d, i, baselines=BASELINES):
    """the results of the baselines on a dataset (i: 0 MSE, 1 MAE), None where a source does not report it"""
    return [REPORTED[key][3][d][i] if d in REPORTED[key][3] else None for key, _ in baselines]


def printed(x):
    return NR if x is None else "{:.3f}".format(x)


def standing(label, baselines=BASELINES):
    """with label as the model of the paper, before the baselines: the first places [MSE, MAE] of every model, and for each
    metric the ranks of every model, [(dataset, rank, models with a result)] on the datasets that it reports"""
    n = 1 + len(baselines)
    firsts, ranks = [[0, 0] for _ in range(n)], {"mse": [[] for _ in range(n)], "mae": [[] for _ in range(n)]}
    for d in DATASETS:
        for i, metric in enumerate(("mse", "mae")):
            cells = [f3(mean_h(label, d, metric))] + [printed(x) for x in reported(d, i, baselines)]
            numbers = [float(c) if c not in (NR, TBD) else None for c in cells]
            there = [c for c in numbers if c is not None]
            for j, c in enumerate(numbers):
                if c is not None:
                    firsts[j][i] += c == min(there)
                    ranks[metric][j].append((d, 1 + sum(x < c for x in there), len(there)))
    return firsts, ranks


def mean_rank(ranks, datasets=DATASETS):
    return statistics.fmean(r for d, r, _ in ranks if d in datasets)


def common(ranks):
    """the datasets that every model reports"""
    return [d for d in DATASETS if all(any(d == e for e, _, _ in rs) for rs in ranks)]


def pairs_head(names, first=2, trim="(lr)"):
    """the head of a table with a pair of columns, MSE and MAE, for every model: the names, the rules under them, the metrics"""
    n = len(names)
    rules = " ".join("\\cmidrule{}{{{}-{}}}".format(trim, first + 2 * i, first + 1 + 2 * i) for i in range(n))
    return [" & ".join("\\multicolumn{{2}}{{c}}{{{}}}".format(x) for x in names), rules, " & ".join(n * ["MSE & MAE"])]


def pairs(n, inner="4pt", before=0):
    """the columns of a table of the paper as wide as its text: a name, some single columns and n pairs, the space left over
    between them, not inside a pair"""
    single, pair = "@{\\extracolsep{\\fill}}r", "@{\\extracolsep{\\fill}}r@{\\extracolsep{0pt}\\hspace{" + inner + "}}r"
    return "\\begin{tabular*}{\\textwidth}{@{}l" + before * single + n * pair + "@{}}"


def slim(name):
    """a name in a head that does not widen the columns under it"""
    return "\\makebox[0pt]{\\scriptsize " + name + "}"


def side_by_side(mse, mae):
    return " & ".join("{} & {}".format(a, b) for a, b in zip(mse, mae))


def main_table():
    """a pair of columns, MSE and MAE, for every model"""
    names, rules, metrics = pairs_head([slim(x) for x in ["\\model{}"] + [name for name, _ in BASELINES]], trim="")
    sources = ["(ours)"] + ["\\cite{" + cite + "}" for _, cite in BASELINES]
    lines = [comment("Table 1: test MSE and MAE averaged over the four horizons (look-back 96)", "v6/main.tsv, v6/seeds.tsv and reported.py"),
             "\\begin{table}[t]",
             "\\caption{Test errors averaged over the four horizons (lowest in \\textbf{bold}, second lowest \\underline{underlined}).",
             "\\model{}: one configuration, mean over three seeds. Baselines: as published (--: not reported). Rank: mean over the",
             "datasets that a model reports (13) and over the eight that all report (8).}",
             "\\label{tab:main}",
             "\\centering",
             "\\fontsize{7.5}{9.2}\\selectfont",
             "\\setlength{\\tabcolsep}{0pt}",
             pairs(1 + len(BASELINES)),
             "\\toprule",
             " & " + names + " \\\\[-1pt]",
             " & " + " & ".join("\\multicolumn{2}{c}{" + s + "}" for s in sources) + " \\\\",
             rules,
             " & " + metrics + " \\\\",
             "\\midrule"]
    firsts, ranks = standing(OURS)
    for d in DATASETS:
        cells = []
        for i, metric in enumerate(("mse", "mae")):
            cells.append(mark([f3(mean_h(OURS, d, metric))] + [printed(x) for x in reported(d, i)]))
        lines.append("{} & {} \\\\".format(d, side_by_side(*cells)))
    complete = all(mean_h(OURS, d, "mse") is not None for d in DATASETS)
    shared = common(ranks["mse"])

    def row(name, cell):
        cells = [[cell(j, metric) if complete else TBD for j in range(1 + len(BASELINES))] for metric in ("mse", "mae")]
        return "{} & {} \\\\".format(name, side_by_side(*cells))

    lines += ["\\midrule", row("Lowest", lambda j, metric: str(firsts[j][metric == "mae"])),
              row("Rank (13)", lambda j, metric: "{:.1f}".format(mean_rank(ranks[metric][j]))),
              row("Rank ({})".format(len(shared)), lambda j, metric: "{:.1f}".format(mean_rank(ranks[metric][j], shared)))]
    write("tables/main_results.tex", lines + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"])


# ---------------------------------------------------------------- Table 2: the results at every horizon
def horizons():
    """Table 2: the errors of the model at every horizon and the spread of their averages over the seeds, beside the number of
    variables, the weekly share and the closed-form forecaster alone"""
    names, rules, metrics = pairs_head(["Closed form", "96 (12)", "192 (24)", "336 (48)", "720 (96)", "Std.\\ dev."], first=4, trim="")
    rows = [comment("Table 2: the errors of the model at every horizon", "v6/main.tsv, v6/seeds.tsv, closed_form.tsv and neighbours.tsv"),
            "\\begin{table}[t]",
            "\\caption{\\model{} at every horizon (in brackets: those of PEMS), mean over three seeds. Std.\\ dev.: standard deviation over",
            "the seeds of its averages in \\cref{tab:main}. Closed form: its closed-form forecaster alone, averaged over the horizons.",
            "$C$: number of variables. $b_i$: median weekly share, \\cref{eq:cycle}.}",
            "\\label{tab:horizons}",
            "\\centering",
            "\\fontsize{7.5}{9.2}\\selectfont",
            "\\setlength{\\tabcolsep}{0pt}",
            pairs(6, before=2),
            "\\toprule",
            " & & & " + names + " \\\\",
            rules,
            " & $C$ & $b_i$ & " + metrics + " \\\\",
            "\\midrule"]
    for d in DATASETS:
        cells = []
        for metric in ("mse", "mae"):
            means = by_seed(OURS, d, metric)
            cells.append([f3(mean_h(CLOSED_FORM, d, metric))] + [f3(score(OURS, d, h, metric)) for h in HOR[d]]
                         + [TBD if len(means) < 2 or None in means else "{:.4f}".format(statistics.stdev(means))])
        rows.append("{} & {} & {:.2f} & {} \\\\".format(d, NB[d]["variables"], float(NB[d]["b_median"]), side_by_side(*cells)))
    write("tables/horizons.tex", rows + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"])


# ---------------------------------------------------------------- Table 3: ablation
LEFT_OUT = ("diff_neighbours",)                              # a variant that only the report has
METRICS = ("val_mse", "mse", "mae")
NOT_RECORDED = set() if all((*s, 0.0) in KAPPA_MAE for s in SETTINGS) else {(NO_SHRINK, "mae")}


def change(label, key, datasets, se=True):
    """a cell: the mean change against the model (%), with its standard error or without"""
    if (label, key) in NOT_RECORDED:
        return NR
    changes = relative(label, OURS, key)
    return with_se(summary(changes, datasets)) if se else signed(over(changes, datasets))


def named(name, label):
    """the name of a variant, with a star if it has the three seeds"""
    return name + ("$^*$" if label != CLOSED_FORM and len(seeds_of(label)) == len(SEEDS) else "")


def ablation():
    val, mse, mae = ("\\multicolumn{1}{c}{" + x + "}" for x in ("val.", "MSE", "MAE"))
    rows = [comment("Table 3: the mean relative changes of the validation MSE, the test MSE and the test MAE against the configuration", "the runs v6"),
            "\\begin{table}[t]",
            "\\caption{Ablation: mean relative change of the validation MSE (val.), test MSE and test MAE against \\model{} (\\%;",
            "positive: worse) $\\pm$ its standard error over the datasets. $^*$: three seeds, else one. $C \\le 8$: ETT and Exchange,",
            "all other variables are neighbours (n/a)." + (" --: not recorded." if NOT_RECORDED else "") + "GREY}",
            "\\label{tab:ablation}",
            "\\centering",
            "\\fontsize{7.5}{9.2}\\selectfont",
            "\\setlength{\\tabcolsep}{0pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrr@{}}",
            "\\toprule",
            " & \\multicolumn{3}{c}{All 13 datasets} & \\multicolumn{2}{c}{$C \\le 8$ (5)} & \\multicolumn{3}{c}{$C \\ge 21$ (8)} \\\\",
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-6} \\cmidrule(l){7-9}",
            "Variant & " + " & ".join([val, mse, mae, mse, mae, val, mse, mae]) + " \\\\"]
    for _, items in GROUPS:
        rows.append("\\midrule")
        for name, lab in items:
            if lab in LEFT_OUT:
                continue
            everywhere = [NONE] * 5 if lab in CHOICE else [change(lab, key, DATASETS) for key in METRICS] + [change(lab, key, FEW, se=False) for key in ("mse", "mae")]
            rows.append("{} & {} \\\\".format(named(name, lab), " & ".join(everywhere + [change(lab, key, MANY) for key in METRICS])))
    grey = " Grey: not yet run." if any("\\tbd" in row for row in rows) else ""
    write("tables/ablation.tex", [row.replace("GREY", grey) for row in rows] + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"])


# ---------------------------------------------------------------- the error by lead time
LEADS = {(r["label"], r["dataset"], int(r["pred_len"]), r["split"], int(r["first"])): r for r in tsv("v6", "leads.tsv")}
BANDS = [(1, 1), (2, 2), (3, 3), (4, 6), (7, 12), (13, 24), (25, 48), (49, 96), (97, 192), (193, 336), (337, 720)]
LEAD_LABELS = [(name, lab) for name, lab in (("w/o neighbours", "no_neighbours"), ("itself only", "self_only"))
               if lab == "no_neighbours" or any(key[0] == lab for key in LEADS)]                       # self_only as soon as it is there
for (_lab, _d, _h, _split, _first), _r in LEADS.items():       # the runs scored by lead time are those of the tables
    check(value(_lab, _d, _h, "mse") and same(_r["test_mse"], value(_lab, _d, _h, "mse")), "leads.tsv: {} {} {} is not the run of the tables".format(_lab, _d, _h))


def band_name(band):
    return str(band[0]) if band[0] == band[1] else "{}--{}".format(*band)


def at_lead(label, first, split, datasets):
    """(the mean over the datasets, its standard error) of the change of the MSE against the configuration (%) in the band of
    the lead time that starts at first, on a dataset the mean over the horizons that reach it; None where a run is missing"""
    per = []
    for d in datasets:
        reach = [h for h in HOR[d] if h >= first]
        pairs = [(LEADS.get((label, d, h, split, first)), LEADS.get((OURS, d, h, split, first))) for h in reach]
        if any(a is None or b is None for a, b in pairs):
            return None
        if pairs:
            per.append(statistics.fmean(ratio(float(a["mse"]), float(b["mse"])) for a, b in pairs))
    return statistics.fmean(per), statistics.stdev(per) / math.sqrt(len(per))


# ---------------------------------------------------------------- Table 4: the cost
COST = {(r["label"], r["dataset"], int(r["n_vars"]), int(r["batch_size"])): r for r in tsv("v6", "efficiency.tsv")}
COST_ROWS = [("the model", "default"), ("+ attention over all", "global"), ("all variables as neighbours", "dense"), ("w/o neighbours", "ci")]
SCALING = {"PEMS07": (100, 200, 400, 883), "Traffic": (100, 200, 400, 862)}
PROTOCOL = (("ETTm1", 7, 96), ("Weather", 21, 96), ("ECL", 321, 336))
RIVAL_COST = {(r["model"], r["dataset"]): r for r in tsv("baselines_cost.tsv")}
for (_m, _d), _r in RIVAL_COST.items():
    check((_d, int(_r["n_vars"]), int(_r["pred_len"])) in PROTOCOL and (_r["batch_size"], _r["epochs"], _r["seed"]) == ("16", "10", "2023"), "baselines_cost.tsv: another protocol")


def cost_table():
    """Table 4: parameters, time of a training step, peak memory and test errors of the model and of RIVALS under one protocol"""
    ours, theirs = ({r["gpu"].replace("NVIDIA GeForce ", "").replace(" ", "~") for r in rows} for rows in (
        [COST[("default", d, c, 16)] for d, c, _ in PROTOCOL], RIVAL_COST.values()))
    check(len(ours) == len(theirs) == 1 and all(ours | theirs), "Table 4: not one GPU for the model and one for the baselines")
    cards = "one GPU (an {})".format(*ours) if ours == theirs else "GPUs (\\model{{}}: {}, baselines: {})".format(*ours, *theirs)
    runs = [("\\model{}", [COST[("default", d, c, 16)] for d, c, _ in PROTOCOL])] \
        + [(name + "~\\cite{" + cite + "}", [RIVAL_COST[(name, d)] for d, _, _ in PROTOCOL]) for name, cite in RIVALS]
    for (d, c, h), r in zip(PROTOCOL, runs[0][1]):
        check((r["status"], int(r["pred_len"]), r["epochs"], json.loads(r["args"])["seed"]) == ("ok", h, "10", 2023), "efficiency.tsv: {}, another protocol".format(d))
    n = len(PROTOCOL)
    lines = [comment("Table 4: the cost and the errors of the model and of four baselines under one protocol", "v6/efficiency.tsv and baselines_cost.tsv"),
             "\\begin{table}[t]",
             "\\caption{Parameters (M), training step (ms), peak memory (MB) and test errors, all measured on " + cards + ",",
             "with batches of 16, 10 epochs and one seed.}",
             "\\label{tab:cost}",
             "\\centering",
             "\\fontsize{7.5}{9.2}\\selectfont",
             "\\setlength{\\tabcolsep}{0pt}",
             "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l@{\\hspace{4pt}}" + "@{\\hspace{7pt}}".join(n * ["rrrrr"]) + "@{}}",
             "\\toprule",
             " & " + " & ".join("\\multicolumn{{5}}{{c{}}}{{{}, $C{{=}}{}$, $H{{=}}{}$}}".format("@{\\hspace{7pt}}" if i < n - 1 else "@{}", *x)
                               for i, x in enumerate(PROTOCOL)) + " \\\\",
             " ".join("\\cmidrule{}{{{}-{}}}".format("(r{7pt})" if i < n - 1 else "", 2 + 5 * i, 6 + 5 * i) for i in range(n)),
             "Model & " + " & ".join(n * ["Par. & Step & Mem. & MSE & MAE"]) + " \\\\",
             "\\midrule"]
    errors = [[mark([f3(float(r[i][key])) for _, r in runs]) for key in ("mse", "mae")] for i in range(n)]
    for j, (name, of) in enumerate(runs):
        cells = []
        for i, r in enumerate(of):
            cells += ["{:.2f}".format(float(r["params"]) / 1e6), "{:.1f}".format(float(r["train_ms"])), "{:.0f}".format(float(r["train_mb"]))] + [column[j] for column in errors[i]]
        lines.append("{} & {} \\\\".format(name, " & ".join(cells)))
    write("tables/cost.tex", lines + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"])


# ---------------------------------------------------------------- the curve of kappa
def kappa_change(kappa, key):
    def cell(d, h, k):
        r = KAPPA.get((d, h, k))
        return None if r is None else float(r[key])
    return {(d, h): ratio(cell(d, h, kappa), cell(d, h, 0.0)) for d, h in SETTINGS}


# ---------------------------------------------------------------- the attention of the mixer
def attention_means():
    """{dataset: the mean over the horizons of the attention on the variable itself, on its neighbours, on the closest and
    on the last of them, and on the core}, for the datasets with all four horizons"""
    rows, out = tsv("v6", "attention.tsv"), {}
    for d in DATASETS:
        mine = [r for r in rows if r["dataset"] == d]
        for r in mine:
            check(same(r["test_mse"], value(OURS, d, int(r["pred_len"]), "mse") or 0.1), "attention.tsv: {} {} is not the run v6".format(d, r["pred_len"]))
        if sorted(int(r["pred_len"]) for r in mine) == HOR[d]:
            last = "n" + NB[d]["k"]
            out[d] = {name: statistics.fmean(float(r[key]) for r in mine) for name, key in (
                ("self", "self"), ("neighbours", "neighbours"), ("first", "n1"), ("last", last), ("core", "core"))}
    return out


ATTENTION = attention_means()


# ---------------------------------------------------------------- hyperparameter sensitivity
SENS_DATASETS = ["ETTh1", "ETTm1", "Weather", "ECL", "PEMS08"]
SENS = {(r["dataset"], r["des"]): r for r in tsv("v6", "sensitivity.tsv") if r["seed"] == FIRST}
SWEEPS = [("dn_k", "neighbours $k$", ("2", "4", "8", "16"), "8"), ("pair_loss", "pair loss $\\alpha$", ("0", "0.25", "0.5", "1"), "0.5"),
          ("d_model", "width", ("64", "128", "256", "512"), "256"),
          ("learning_rate", "learning rate ($10^{-3}$)", ("0.0005", "0.001", "0.003", "0.01"), "0.003"),
          ("seq_len", "look-back $T$", ("48", "96", "192", "336", "720"), "96")]
LOOKBACK = {(r["model"], r["dataset"], r["seq_len"]): r for r in tsv("baselines_lookback.tsv")}        # the runs of RIVALS, H = 96


def sens_run(option, v, d):
    """(the run of a value on a dataset or None, whether it is the configuration): k is at most C - 1 = 6 on ETT, where 8 and
    16 are the configuration, the run of main"""
    default = next(s[3] for s in SWEEPS if s[0] == option)
    if v == default or option == "dn_k" and int(v) >= 6 and d.startswith("ETT"):
        return RUNS.get(OURS, {}).get(FIRST, {}).get((d, 96)), True
    return SENS.get((d, "sens_{}_{}".format(option, v))), False


def sens_change(option, v, key):
    """the mean over the five datasets of the change against the configuration (%)"""
    changes = []
    for d in SENS_DATASETS:
        row, base = sens_run(option, v, d)[0], value(OURS, d, 96, key)
        changes.append(None if row is None else ratio(float(row[key]), base))
    return mean(changes)


# ---------------------------------------------------------------- robustness
ROBUST = {(r["label"], r["dataset"], int(r["pred_len"]), r["mode"], float(r["level"])): r for r in tsv("v6", "robustness.tsv")}
ALONE = "self_only"                                                              # the control: as large as the model, but it reads no other variable
MODES = [("noise", "noise, $\\sigma$", (0.1, 0.2, 0.3, 0.5)), ("missing", "missing values, $p$", (0.1, 0.2, 0.3, 0.5)),
         ("outage", "failed variables, $p$", (0.1, 0.2, 0.3, 0.5)), ("delay", "delayed clocks, $s$", (1, 2, 4, 8))]
for (_lab, _d, _h, _mode, _level), _r in ROBUST.items():
    check(value(_lab, _d, _h, "mse") and same(_r["clean_mse"], value(_lab, _d, _h, "mse")), "robustness.tsv: {} {} {} is not the run of the tables".format(_lab, _d, _h))


def robust(label, mode, level, d, h, key="mse"):
    r = ROBUST.get((label, d, h, mode, float(level)))
    return None if r is None else float(r[key])


def against_clean(label, mode, level, key="mse"):
    """the mean over the 52 settings of the change of a test error against the clean windows (%); key mse_kept: over the
    variables that did not fail"""
    def clean(d, h):
        return robust(label, "clean", 0.0, d, h, "mae") if key == "mae" else robust(label, mode, level, d, h, {"mse": "clean_mse", "mse_kept": "clean_kept"}[key])
    return mean(ratio(robust(label, mode, level, d, h, key), clean(d, h)) for d, h in SETTINGS)


def advantage(mode="clean", level=0.0, key="mse"):
    """{setting: the change of a test error of the configuration against ALONE on the same windows (key mse_kept: the MSE over
    the variables that did not fail)}"""
    return {(d, h): ratio(robust(OURS, mode, level, d, h, key), robust(ALONE, mode, level, d, h, key)) for d, h in SETTINGS}


# ---------------------------------------------------------------- what is known before training: neighbours, cycle, closed form
def cycle_change(name):
    """{setting: the change of the validation MSE of the closed-form forecaster with the cycle name (week, shrunk) against the
    daily one (%)}"""
    return {s: ratio(float(r[name]), float(r["day"])) for s, r in CLOSED.items()}


# ---------------------------------------------------------------- the lags of the earlier version
LAG_ROWS = [("no lag embeddings in the attention", "abl_g"), ("loss at lag 0 instead of the peak lags", "abl_q"),
            ("transfer with one tap per pair, at its peak lag", "abl_r"), ("transfer with one tap per pair, at lag 0", "abl_h"), ("no transfer", "abl_f"),
            ("no lag at all, and no loss on the errors of the neighbours", "abl_p"), ("no loss on the errors of the neighbours", "abl_m"),
            ("no neighbours", "abl_o")]


def earlier_runs(name, label, rules=True):
    """the runs {setting: row} of a label of an earlier version: seed 2021, trained jointly, on the GPU, the last row of a
    setting; with rules, a run on Weather counts when it had both data rules of Section A of the supplement"""
    out = {}
    for row in tsv("earlier", name):
        if row["des"] == label and row["seed"] == "2021" and row["dn_train"] == "joint" and row["device"] == "cuda":
            args = json.loads(row["args"])
            if not rules or row["dataset"] != "Weather" or args.get("fill_sentinel", 0) == 1 == args.get("clock_phase", 0):
                out[(row["dataset"], int(row["pred_len"]))] = row
    check(sorted(out) == sorted(SETTINGS), "earlier/{}: the runs {} are incomplete".format(name, label))
    return out


def lags_by_lead(label):
    """the largest and the smallest change of the validation MSE (%) of a variant of the earlier version by lead time, up to
    step 96, the mean over the datasets with C >= 21"""
    rows = {(r["label"], r["dataset"], int(r["pred_len"]), int(r["first"])): float(r["mse"]) for r in tsv("earlier", "leads.tsv") if r["split"] == "val"}
    means = []
    for first, last in BANDS:
        if last <= 96:
            means.append(statistics.fmean(statistics.fmean(ratio(rows[(label, d, h, first)], rows[("v4", d, h, first)]) for h in HOR[d] if h >= first) for d in MANY))
    return min(means), max(means)


# ---------------------------------------------------------------- the data figures
# the colour says what a model reads, in every figure: blue for the model of the paper, which reads some other series, orange
# for models that read the variable's own window only, green for models that read all variables. GTR, whose published code reads
# no other variable either, stands beside the control in Figure 3 and has a colour of its own there
COLOURS = {"some": "257DE0", "own": "F47230", "all": "00936F", "gtr": "B0307A", "ink": "444444", "grid": "E7E7E7", "axis": "C2C2C2"}
# a model has one look in every figure: (its name, colour, mark, size of the mark, hollow and dashed)
LOOKS = {OURS: ("CloCo", "some", "*", 1.6, False), "self_only": ("itself only", "own", "diamond*", 2.1, False),
         "iTransformer": ("iTransformer", "all", "square*", 1.4, False), "S-Mamba": ("S-Mamba", "all", "square*", 1.4, True),
         "PatchTST": ("PatchTST", "own", "triangle*", 1.9, False), "TimeMixer": ("TimeMixer", "own", "triangle*", 1.9, True)}
STYLE = ["\\pgfplotsset{plotaxes/.style={scale only axis, tick label style={font=\\scriptsize, color=ink}, label style={font=\\scriptsize, color=ink},",
         "  title style={font=\\scriptsize, color=ink, yshift=-5pt}, axis line style={axis}, tick style={draw=none}, major grid style={draw=grid, line width=0.4pt},",
         "  axis x line*=bottom, axis y line*=left, y axis line style={draw=none}, legend cell align=left, scaled y ticks=false, scaled x ticks=false,",
         "  xlabel style={yshift=3pt}, ylabel style={yshift=-4pt}, yticklabel style={/pgf/number format/fixed, xshift=1pt},",
         "  legend style={font=\\scriptsize, draw=none, fill=none, text=ink, column sep=2pt, inner sep=0pt, /tikz/every even column/.append style={column sep=6pt}}}}"]
ZERO = "  \\draw[axis, line width=0.6pt] ({rel axis cs:0,0} |- {axis cs:1,0}) -- ({rel axis cs:1,0} |- {axis cs:1,0});"      # the line at a change of 0


def standalone(what, body):
    """a figure of its own, built by figures/src/build.sh"""
    return ["% {}, written by tables/src/make_tables.py; figures/src/build.sh makes the PDF file of it.".format(what),
            "\\documentclass[border=1pt]{standalone}", "\\input{preamble}"] + ["\\definecolor{{{}}}{{HTML}}{{{}}}".format(k, v) for k, v in COLOURS.items()] \
        + STYLE + ["\\begin{document}", "\\begin{tikzpicture}"] + body + ["\\end{tikzpicture}", "\\end{document}"]


def marks(look):
    _, colour, mark_, size, hollow = LOOKS[look]
    return "mark={}, mark size={}pt, mark options={{solid, fill={}, draw={}, line width={}pt}}".format(mark_, size, *(("white", colour, 0.7) if hollow else (colour, "white", 0.3)))


def curve(look, values, more="", at=None, digits=3):
    """a line with marks through the values, at 1, 2, 3, ... or at the given places"""
    _, colour, _, _, hollow = LOOKS[look]
    return "  \\addplot[draw={}, line width={}pt, {}{}{}] coordinates {{{}}};".format(
        colour, 1.1 if look == OURS else 0.8, "densely dashed, " if hollow else "", marks(look), more,
        " ".join("({},{:.{}f})".format(x, y, digits) for x, y in zip(at or range(1, len(values) + 1), values)))


CURVES = tsv("curves.tsv")
PANELS = (("0.99", "99th percentile of the gain"), ("average", "average errors"), ("0.01", "1st percentile of the gain"))
HOURS_BEFORE = 2                                                                  # of the look-back shown
BASELINE = list(CURVES[0])[-1] if CURVES else "GTR"                               # the last column of the file
# from back to front: (column of curves.tsv, name in the legend, colour, width, dashes): where two forecasts coincide, both lines show
LINES = (("true", "truth", "ink", 0.6, ""), (BASELINE, BASELINE, BASELINE.lower() if BASELINE.lower() in COLOURS else "all", 0.8, ""), ("v6", "CloCo", "some", 1.2, ""),
         ("self_only", "itself only", "own", 0.8, "dash pattern=on 2.4pt off 1.4pt, "))


def forecasts_figure():
    """Figure 3: real forecasts of three models beside the truth, on the pairs of a test window and a variable that
    scripts/forecast_curves.py of the code picks: two at quantiles of the gain over the control, one with average errors"""
    hours = 5 / 60                                                                # a step of the PEMS sets
    ahead = round(max(int(r["lead"]) for r in CURVES) * hours)
    ticks = ",".join(str(t) for t in range(-HOURS_BEFORE, ahead + 1, 1 if ahead <= 4 else 2))
    names = ["v6", "self_only", BASELINE]
    lines = []
    for i, (pick, title) in enumerate(PANELS):
        rows = [r for r in CURVES if r["pick"] == pick and int(r["lead"]) * hours > -HOURS_BEFORE]
        shown = [float(r[k]) for r in rows for k in ["true"] + names if r[k] != ""]
        step = next(s for s in (10, 20, 25, 50, 100, 200) if (max(shown) - min(shown)) / s <= 5)
        lines += ["\\begin{axis}[plotaxes, " + ("name=q0" if i == 0 else "name=q{}, at={{(q{}.south east)}}, anchor=south west, xshift=0.72cm".format(i, i - 1)) + ",",
                  "  width=3.2cm, height=2.15cm, xmin={}, xmax={}, xtick={{{}}}, ymin={}, ymax={}, ytick distance={}, ymajorgrids,".format(
                      -HOURS_BEFORE, ahead, ticks, step * math.floor(min(shown) / step), step * math.ceil(max(shown) / step), step),
                  "  title={" + title + "}, xlabel={hours from the forecast}" + (", ylabel={vehicles in 5 min}" if i == 0 else "") + ("," if i == 1 else "]")]
        if i == 1:
            lines.append("  legend columns=-1, legend style={at={(0.5,-0.32)}, anchor=north}]")
        lines.append("  \\draw[axis, line width=0.6pt] ({axis cs:0,0} |- {rel axis cs:0,0}) -- ({axis cs:0,0} |- {rel axis cs:0,1});")
        for key, _, colour, width, dashes in LINES:
            lines.append("  \\addplot[no marks, {}draw={}, line width={}pt] coordinates {{{}}};".format(
                dashes, colour, width, " ".join("({:.3f},{:.4g})".format(int(r["lead"]) * hours, float(r[key])) for r in rows if r[key] != "")))
        if i == 1:
            lines.append("  \\legend{" + ",".join(x[1] for x in LINES) + "}")
        lines.append("\\end{axis}")
    write("figures/src/forecasts.tex", standalone("Figure 3, from curves.tsv", lines))


def lookback_figure():
    """Figure 4: the test MSE by the length of the look-back, the model beside RIVALS"""
    lengths = next(s for s in SWEEPS if s[0] == "seq_len")[2]
    lines = []
    for i, d in enumerate(("ETTm1", "Weather", "ECL")):
        series = [(OURS, [float(sens_run("seq_len", t, d)[0]["mse"]) for t in lengths])] + [(name, [float(LOOKBACK[(name, d, t)]["mse"]) for t in lengths]) for name, _ in RIVALS]
        values = [v for _, vs in series for v in vs]
        step = 0.05 if max(values) - min(values) > 0.13 else 0.02
        lines += ["\\begin{axis}[plotaxes, " + ("name=l0" if i == 0 else "name=l{}, at={{(l{}.south east)}}, anchor=south west, xshift=0.8cm".format(i, i - 1)) + ",",
                  "  width=3.12cm, height=1.95cm, xmin=0.7, xmax=5.3, xtick={1,...,5}, xticklabels={" + ",".join(lengths) + "}, ymajorgrids,",
                  "  ymin={:.2f}, ymax={:.2f}, ytick distance={}, yticklabel style={{/pgf/number format/precision=2, /pgf/number format/fixed zerofill}},".format(
                      step * math.floor(min(values) / step + 1e-9), step * math.ceil(max(values) / step - 1e-9), step),
                  "  title={" + d + "}, xlabel={look-back $T$}" + (", ylabel={test MSE}" if i == 0 else "") + ("," if i == 1 else "]")]
        if i == 1:
            lines.append("  legend columns=-1, legend style={at={(0.5,-0.32)}, anchor=north}]")
        lines += [curve(name, vs, digits=4) for name, vs in series[1:] + series[:1]]
        if i == 1:
            lines.append("  \\legend{" + ",".join(LOOKS[name][0] for name, _ in series[1:] + series[:1]) + "}")
        lines.append("\\end{axis}")
    write("figures/src/lookback.tex", standalone("Figure 4, from sensitivity.tsv and baselines_lookback.tsv", lines))


def stability_figure():
    """Figure 5: above, the change of the MSE with one hyperparameter at a time; below, that of the test MSE on perturbed
    test windows, for the model and the control"""
    lines = []
    size = "width=2.22cm, height=1.55cm, xmin=0.7, xmax=4.3, xtick={1,...,4}, ymajorgrids,"
    for i, (option, name, values, default) in enumerate(SWEEPS[:4]):
        shown = [("{:g}".format(1000 * float(v)) if option == "learning_rate" else v) for v in values]
        shown = ["\\textbf{" + s + "}" if v == default else s for s, v in zip(shown, values)]
        lines += ["\\begin{axis}[plotaxes, " + ("name=s0" if i == 0 else "name=s{}, at={{(s{}.south east)}}, anchor=south west, xshift=0.78cm".format(i, i - 1)) + ",",
                  "  " + size + " xticklabels={" + ",".join(shown) + "}, xlabel={" + name + "},",
                  "  ymin=-1, ymax=5, ytick={0,2,4}" + (", ylabel={MSE change (\\%)}, legend style={at={(0.03,1)}, anchor=north west}" if i == 0 else "") + "]", ZERO]
        lines.append(curve(OURS, [sens_change(option, v, "mse") for v in values]))
        lines.append("  \\addplot[draw=some, line width=0.8pt, densely dashed, mark=*, mark size=1.4pt, mark options={solid, fill=white, draw=some, line width=0.7pt}] "
                     "coordinates {" + " ".join("({},{:.3f})".format(j + 1, sens_change(option, v, "val_mse")) for j, v in enumerate(values)) + "};")
        if i == 0:
            lines.append("  \\legend{test,validation}")
        lines.append("\\end{axis}")
    for i, (mode, name, levels) in enumerate(MODES):
        series = [(lab, [0.0] + [against_clean(lab, mode, v) for v in levels]) for lab in (ALONE, OURS)]
        top = max(v for _, vs in series for v in vs)
        step = next(s for s in (2, 5, 10, 20, 50, 100, 200) if top / s <= 4)
        lines += ["\\begin{axis}[plotaxes, " + ("name=r0, at={(s0.south west)}, anchor=north west, yshift=-1.0cm" if i == 0 else
                                                "name=r{}, at={{(r{}.south east)}}, anchor=south west, xshift=0.78cm".format(i, i - 1)) + ",",
                  "  width=2.22cm, height=1.55cm, xmin={0:g}, xmax={1:g}, xtick={{0,{2}}}, xticklabels={{0,{3}}}, xlabel={{{4}}}, ymajorgrids,".format(
                      -0.06 * levels[-1], 1.06 * levels[-1], ",".join("{:g}".format(v) for v in levels), ",".join("{:g}".format(v).lstrip("0") for v in levels), name),
                  "  ymin=0, ymax={:g}, ytick distance={}".format(1.08 * top, step)
                  + (", ylabel={test MSE change (\\%)}, legend style={at={(0.03,1)}, anchor=north west}" if i == 0 else "") + "]"]
        lines += [curve(lab, vs, at=(0,) + levels) for lab, vs in series]
        if i == 0:
            lines.append("  \\legend{" + ",".join(LOOKS[lab][0] for lab, _ in series) + "}")
        lines.append("\\end{axis}")
    write("figures/src/stability.tex", standalone("Figure 5, from sensitivity.tsv and robustness.tsv", lines))


# ---------------------------------------------------------------- the numbers the text quotes
def show(changes, datasets=DATASETS):
    stats = summary(changes, datasets)
    n = sum(len(HOR[d]) for d in datasets)
    return "not run" if stats is None else "{:+.2f}% (se {:.2f}; lower on {} of {})".format(*stats, lower(changes, datasets), n)


def report_standing(label, name, baselines=BASELINES):
    firsts, ranks = standing(label, baselines)
    models = [name] + [key for key, _ in baselines]
    print("{}: first places (MSE/MAE): {}".format(name, ", ".join("{} {}/{}".format(m, a, b) for m, (a, b) in zip(models, firsts))))
    for i, metric in enumerate(("mse", "mae")):
        print("  rank by {}: {}".format(metric, ", ".join("{} {}/{}".format(d, r, n) for d, r, n in ranks[metric][0])))
        print("  mean rank by {}, over the datasets that a model reports: {}".format(metric, ", ".join(
            "{} {:.2f}{}".format(m, mean_rank(rs), "" if len(rs) == len(DATASETS) else " ({})".format(len(rs))) for m, rs in zip(models, ranks[metric]))))
        shared = [(m, mean_rank(rs, common(ranks[metric]))) for m, rs in zip(models, ranks[metric])]
        print("  mean rank by {} on the {} datasets that every model reports: {}".format(
            metric, len(common(ranks[metric])), ", ".join("{} {:.3f}".format(*x) for x in sorted(shared, key=lambda x: x[1]))))
        print("  {} against the lowest published: ".format(metric) + ", ".join("{} {:+.1f}%".format(
            d, 100 * (mean_h(label, d, metric) / min(x for x in reported(d, i, baselines) if x is not None) - 1)) for d in DATASETS))
        print("  seeds with a {} below the lowest published: ".format(metric) + ", ".join("{} {}".format(
            d, sum(x < min(y for y in reported(d, i, baselines) if y is not None) for x in by_seed(label, d, metric))) for d in DATASETS))
        below = {}
        for j, (key, _) in enumerate(baselines):
            pairs = [(float(f3(mean_h(label, d, metric))), reported(d, i, baselines)[j]) for d in DATASETS if reported(d, i, baselines)[j] is not None]
            below[key] = "{} of {}".format(sum(a < b for a, b in pairs), len(pairs))
        print("  lower {} than, of the datasets with a result: {}".format(metric, ", ".join("{} {}".format(k, v) for k, v in below.items())))


def report_outside():
    """the collected models that Table 1 leaves out, where they are below the model of the paper or below the table's baselines"""
    outside = [key for key in REPORTED if key not in dict(BASELINES)]
    print("not in Table 1: " + ", ".join(outside))
    for i, metric in enumerate(("mse", "mae")):
        for d in DATASETS:
            ours, table = float(f3(mean_h(OURS, d, metric))), min(x for x in reported(d, i) if x is not None)
            rest = sorted((REPORTED[key][3][d][i], key) for key in outside if REPORTED[key][3].get(d, (None, None))[i] is not None)
            print("  {} {}: the model {:.3f}, the table's lowest baseline {:.3f}; outside: {}".format(metric, d, ours, table, ", ".join(
                "{} {:.3f}{}".format(key, x, " (below the model)" if x < ours else "") for x, key in rest if x < max(ours, table)) or "none lower than both"))


def report_checks():
    """the numbers of the figures and of the sentences on the lead time, the attention, the cost and the perturbed windows"""
    groups = (("C >= 21", MANY), ("C <= 8", FEW), ("PEMS", [d for d in DATASETS if d.startswith("PEMS")]), ("Solar", None))
    for (name, lab), (word, ds) in ((x, y) for x in LEAD_LABELS for y in groups):
        for split in ("val", "test"):
            if ds:
                cells = ["{} {:+.1f} (se {:.1f})".format(band_name(b), *at_lead(lab, b[0], split, ds)) for b in BANDS if any(HOR[d][-1] >= b[0] for d in ds)]
            else:
                cells = ["{} {:+.1f}".format(band_name(b), statistics.fmean(ratio(*(float(LEADS[(x, word, h, split, b[0])]["mse"]) for x in (lab, OURS)))
                                                                         for h in HOR[word] if h >= b[0])) for b in BANDS]
            print("by lead time, {}, {}, {}: {}".format(name, word, split, ", ".join(cells)))
    for word, ds in (("C >= 21", MANY), ("C <= 8", FEW)):
        shares = {n: statistics.fmean(ATTENTION[d][n] for d in ds) for n in ("self", "neighbours", "core")}
        print("attention, mean over the datasets with {}: ".format(word) + ", ".join("{} {:.1%}".format(*x) for x in shares.items()))
    for option, name, values, default in SWEEPS:
        print("{}: {}".format(name, "; ".join("{}{} val {:+.2f}, test {:+.2f}, MAE {:+.2f}".format(
            v, " (the configuration)" if v == default else "", *(sens_change(option, v, key) for key in ("val_mse", "mse", "mae"))) for v in values)))
    lengths = next(s for s in SWEEPS if s[0] == "seq_len")[2]
    for metric in ("mse", "mae"):
        for d in ("ETTm1", "Weather", "ECL"):
            ours = {t: float(sens_run("seq_len", t, d)[0][metric]) for t in lengths}
            best = {t: min((float(LOOKBACK[(name, d, t)][metric]), name) for name, _ in RIVALS) for t in lengths}
            print("look-back, {} {}: {}".format(d, metric, "; ".join("{}: {:.4f} against {} {:.4f} ({:+.1f}%)".format(
                t, ours[t], best[t][1], best[t][0], ratio(ours[t], best[t][0])) for t in lengths)))
            everyone = [("CloCo", ours)] + [(name, {t: float(LOOKBACK[(name, d, t)][metric]) for t in lengths}) for name, _ in RIVALS]
            print("  change from 96 to 48 and to 336 steps: " + ", ".join(
                "{} {:+.1f}/{:+.1f}%".format(name, *(ratio(x[t], x["96"]) for t in ("48", "336"))) for name, x in everyone))
    for dataset, counts in SCALING.items():
        for name, label in COST_ROWS:
            runs = [COST[(label, dataset, c, 32)] for c in counts]
            print("{}, {} at {} variables: {}".format(dataset, name, "/".join(map(str, counts)), ", ".join(
                "{:.1f} ms {:.2f} GB".format(float(r["train_ms"]), float(r["train_mb"]) / 1024) if r["status"] == "ok" else "out of memory" for r in runs)))
    for d, c, h in PROTOCOL:
        r = COST[("default", d, c, 16)]
        print("a test batch of 16, {} H = {}: the model {:.1f} ms, {}".format(d, h, float(r["infer_ms"]), ", ".join(
            "{} {:.1f}".format(n, float(RIVAL_COST[(n, d)]["infer_ms"])) for n, _ in RIVALS)))
    for key in ("mse", "mae"):
        print("the model against the control, {}: clean {:+.2f}%; ".format(key, over(advantage(key=key), DATASETS)) + "; ".join("{} {}".format(mode, ", ".join(
            "{:g} {:+.2f}".format(v, over(advantage(mode, v, key), DATASETS)) for v in levels)) for mode, _, levels in MODES))
        for lab in (OURS, ALONE):
            print("{} against clean windows, {}: ".format(lab, key) + "; ".join("{} {}".format(mode, ", ".join(
                "{:g} {:+.1f}".format(v, against_clean(lab, mode, v, key)) for v in levels)) for mode, _, levels in MODES))
    print("over the variables that did not fail, mse: the model against the control {}; against clean windows, the model {}, the control {}".format(
        ", ".join("{:g} {:+.2f}".format(v, over(advantage("outage", v, "mse_kept"), DATASETS)) for v in MODES[2][2]),
        *(", ".join("{:g} {:+.1f}".format(v, against_clean(lab, "outage", v, "mse_kept")) for v in MODES[2][2]) for lab in (OURS, ALONE))))
    for pick, title in PANELS if CURVES else ():
        rows = [r for r in CURVES if r["pick"] == pick]
        ahead = [r for r in rows if int(r["lead"]) > 0]
        print("Figure 3, {} (window {}, variable {}): mean squared error in the unit of the file: {}".format(title, rows[0]["window"], rows[0]["variable"], ", ".join(
            "{} {:.1f}".format(name, statistics.fmean((float(r[name]) - float(r["true"])) ** 2 for r in ahead)) for name in ("v6", "self_only", BASELINE))))


def report_measured():
    """the numbers of the sentences on the PEMS sensors that were filled in: the shares, GTR trained here against its paper, and
    the errors on the measured sensors"""
    pems, gtr = [d for d in DATASETS if d.startswith("PEMS")], "GTR"

    def error(model, d, key, horizons=None):
        return statistics.fmean(float(r[key]) for (m, x, h, _), r in MEASURED.items() if (m, x) == (model, d) and h in (horizons or HOR[d]))

    print("filled in over the test split: " + ", ".join("{} {filled} of {sensors} ({:.1%})".format(d, int(r["filled"]) / int(r["sensors"]), **r)
                                                       for d in pems for r in [MEASURED[(OURS, d, HOR[d][0], FIRST)]]))
    for key, i in (("mse", 0), ("mae", 1)):
        print("GTR trained here against its paper, {}: ".format(key) + ", ".join("{} {:.4f} {:+.1f}%".format(
            d, error(gtr, d, key), ratio(error(gtr, d, key), REPORTED[gtr][3][d][i])) for d in pems))
        for model, name in ((OURS, "the model"), (ALONE, "the control")):
            print("{} against GTR trained here, {}: ".format(name, key) + "; ".join("{} all {:+.2f}%, measured {:+.2f}% ({})".format(
                d, ratio(error(model, d, key), error(gtr, d, key)), ratio(error(model, d, key + "_measured"), error(gtr, d, key + "_measured")),
                ", ".join("{} {:+.1f}".format(h, ratio(error(model, d, key + "_measured", [h]), error(gtr, d, key + "_measured", [h]))) for h in HOR[d])) for d in pems))
        for part in (key, key + "_measured"):
            per = [statistics.fmean(ratio(float(MEASURED[(ALONE, d, h, s)][part]), float(MEASURED[(OURS, d, h, s)][part])) for h in HOR[d] for s in SEEDS) for d in pems]
            print("the control against the model, {}: PEMS {:+.2f}% (se {:.2f}); {}".format(
                part, statistics.fmean(per), statistics.stdev(per) / 2, ", ".join("{} {:+.2f}".format(*x) for x in zip(pems, per))))


def report():
    print("---- known before training")
    report_standing(CLOSED_FORM, "the closed form alone")
    for name in ("week", "shrunk"):
        c = cycle_change(name)
        print("validation MSE of the closed form, {} against day: {}; by dataset {}".format(name, show(c), ", ".join("{} {:+.2f}".format(d, over(c, [d])) for d in DATASETS)))
    raw = {(r["dataset"], int(r["pred_len"])): r for r in tsv("closed_form_weather_as_is.tsv")}
    print("Weather without the data rules, the closed form alone: test MSE {:.3f}, MAE {:.3f} (with them {:.3f}, {:.3f}); the rules change its validation MSE by {:+.2f}%".format(
        *(mean(float(raw[("Weather", h)][k]) for h in HOR["Weather"]) for k in ("test_mse", "test_mae")), *(mean_h(CLOSED_FORM, "Weather", k) for k in ("mse", "mae")),
        mean(ratio(value(CLOSED_FORM, "Weather", h, "val_mse"), float(raw[("Weather", h)]["shrunk"])) for h in HOR["Weather"])))
    other = {r["dataset"]: float(r["mse"]) for r in tsv("ts_rsi.tsv")}
    diff = {d: ratio(mean_h(CLOSED_FORM, d, "mse"), other[d]) for d in DATASETS if d in other}
    print("the closed form alone against the closed-form model of TS-RSI, test MSE: mean {:+.2f}%, lower on {} of {}, largest difference {:.2f}%; {}".format(
        statistics.fmean(diff.values()), sum(x < 0 for x in diff.values()), len(diff), max(map(abs, diff.values())), ", ".join("{} {:+.1f}".format(*x) for x in diff.items())))
    print("---- the earlier version, with lags")
    first, second = (earlier_runs(*x, rules=False) for x in (("results_gpu_v3.tsv", ""), ("results_gpu_v3b.tsv", "v3")))    # Weather as the file is
    var = {s: abs(ratio(float(second[s]["mse"]), float(first[s]["mse"]))) for s in SETTINGS}
    top = max(var, key=var.get)
    print("two runs of the third version, |test MSE change| per setting: median {:.2f}%, mean {:.2f}%, largest {:.2f}% ({} {})".format(
        statistics.median(var.values()), statistics.fmean(var.values()), var[top], *top))
    for label in ("day", "global"):                                              # keys of their own: global is a variant of v6 too
        RUNS["v4 " + label] = {FIRST: earlier_runs("results_gpu_v4.tsv", label)}
    for name, label in LAG_ROWS + [("daily cycle", "v4 day"), ("attention over all variables", "v4 global")]:
        print("{}: validation {}, test {}; C >= 21: {}, {}".format(name, *(show(relative(label, "v4", k)) for k in ("val_mse", "mse")),
                                                                 *(show(relative(label, "v4", k), MANY) for k in ("val_mse", "mse"))))
    for name, label in (("transfer", "abl_h"), ("loss", "abl_q"), ("no neighbours", "abl_o")):
        print("by lead time up to step 96, C >= 21, {} ({}): validation {:+.2f} to {:+.2f}%".format(name, label, *lags_by_lead(label)))
    print("---- the runs v6: " + ", ".join("seed {}: {} of 52".format(seed, len(runs)) for seed, runs in RUNS.get(OURS, {}).items()))
    if not seeds_of(OURS):
        return
    report_standing(OURS, "the model")
    report_outside()
    for metric in ("mse", "mae"):
        rows = {d: by_seed(OURS, d, metric) for d in DATASETS}
        print("the average over the horizons, {}, standard deviation over the seeds (% of the mean): {}".format(
            metric, ", ".join("{} {:.2f}".format(d, 100 * statistics.stdev(x) / statistics.fmean(x)) for d, x in rows.items())))
    one = [[value(OURS, d, h, "mse", s) for s in seeds_of(OURS)] for d, h in SETTINGS]
    print("one setting, test MSE, standard deviation over the seeds (% of the mean): mean {:.2f}, median {:.2f}, largest {:.2f}".format(
        *(f(100 * statistics.stdev(x) / statistics.fmean(x) for x in one) for f in (statistics.fmean, statistics.median, max))))
    for name, label in VARIANTS:
        if label != CLOSED_FORM and len(seeds_of(label)) > 1:
            for word, ds in (("all", DATASETS), ("C <= 8", FEW), ("C >= 21", MANY), ("PEMS", [d for d in DATASETS if d.startswith("PEMS")])):
                if label not in CHOICE or ds not in (DATASETS, FEW):
                    print("{} by seed, {}: {}".format(name, word, "; ".join("{} {}".format(k, ", ".join("{:+.2f}".format(
                        over(relative(label, OURS, k, seeds=[s]), ds)) for s in seeds_of(label))) for k in METRICS)))
    for name, label in VARIANTS:
        ds = MANY if label in CHOICE else DATASETS
        if label not in CHOICE:
            print("{} against the model, C >= 21: {}; PEMS: {}; C <= 8: {}".format(name, *("; ".join("{} {}".format(k, show(relative(label, OURS, k), x)) for k in METRICS
                  if (label, k) not in NOT_RECORDED) for x in (MANY, [d for d in DATASETS if d.startswith("PEMS")], FEW))))
        if (label, "mae") not in NOT_RECORDED:
            print("{} against the model, test MAE: {}; by dataset {}".format(name, show(relative(label, OURS, "mae"), ds), ", ".join(
                "{} {}".format(d, signed(over(relative(label, OURS, "mae"), [d])).replace("$-$", "-")) for d in ds)))
        print("{} against the model: validation {}, test {}; by dataset {}".format(
            name, *(show(relative(label, OURS, k), ds) for k in ("val_mse", "mse")),
            "; ".join("{} {}".format(word, ", ".join("{} {}".format(d, signed(over(relative(label, OURS, k), [d])).replace("$-$", "-")) for d in ds))
                      for word, k in (("validation", "val_mse"), ("test", "mse")))))
    for metric in ("mse", "mae"):
        trained = relative(OURS, CLOSED_FORM, metric)
        print("the model against its closed form, test {}: {}; by dataset {}".format(
            metric, show(trained), ", ".join("{} {:+.1f}".format(d, over(trained, [d])) for d in DATASETS)))
    gone = relative("no_neighbours", OURS, "mse")
    print("w/o neighbours, test, C >= 21, from the shortest to the longest horizon: " + ", ".join(
        "{:+.1f}%".format(statistics.fmean(gone[(d, HOR[d][i])] for d in MANY)) for i in range(4)))
    corrections = relative(OURS, OURS, "val_mse", "closed_form_val_mse")
    print("the model against its closed form: validation {}; above it: {}".format(show(corrections), ", ".join(
        "{} {} {:+.1f}%".format(*s, v) for s, v in corrections.items() if v > 0)))
    for k in KAPPAS:
        print("kappa {:g} against 0: validation {}, test {}".format(k, show(kappa_change(k, "val_mse")), show(kappa_change(k, "test_mse"))))
    print("attention: " + "; ".join("{} itself {self:.0%}, neighbours {neighbours:.0%}, core {core:.0%}".format(d, **a) for d, a in ATTENTION.items()))
    print("training time of the 52 settings by seed: {} h; mean epochs {:.1f}; parameters {:.2f}M to {:.2f}M".format(
        ", ".join("{:.2f}".format(sum(value(OURS, *s, "train_secs", seed) for s in SETTINGS) / 3600) for seed in seeds_of(OURS)),
        statistics.fmean(value(OURS, *s, "epochs", seed) for s in SETTINGS for seed in seeds_of(OURS)),
        *(f(value(OURS, *s, "n_params") for s in SETTINGS) / 1e6 for f in (min, max))))
    if MEASURED:
        report_measured()
    report_checks()


def main():
    for make in (main_table, horizons, ablation, cost_table, lookback_figure, stability_figure):
        make()
    if CURVES:
        forecasts_figure()
    report()
    print("written" + ("" if CURVES else "; no curves.tsv yet: figures/src/forecasts.tex is not written"))


if __name__ == "__main__":
    main()
