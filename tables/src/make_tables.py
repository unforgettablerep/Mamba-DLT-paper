"""Writes the tables and the data figure of the paper from the result files, and prints the numbers that the text quotes.

    python3 tables/src/make_tables.py            (from the root of the repository, or from anywhere)
    bash figures/src/build.sh                    then: the figures as PDF files

The runs of the model (label v6: seed 2021, look-back 96, one RTX 4090) are read from tables/src/v6/, a copy of the
folder results/v6/ that scripts/experiments.py of the code repository writes. A file or a run that is missing leaves its
cells blank (\\tbd in the tables, a grey bar), so the script runs at any time and fills in whatever has arrived:
- main.tsv: the configuration on the 13 datasets at their four horizons, label v6;
- ablation.tsv: the variants, a label each (VARIANTS); those that choose other neighbours (CHOICE) leave out ETT and
  Exchange, where every other variable is a neighbour whatever the choice;
- kappa.tsv: the runs v6 scored again with other weights by lead time; kappa 0 is the variant without the shrinkage;
- attention.tsv, leads.tsv, robustness.tsv: the attention of the mixer, the errors by lead time and those on perturbed
  test windows, of the checkpoints; sensitivity.tsv: one option at a time at horizon 96; efficiency.tsv: the cost.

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

The earlier version of the model, with explicit lags (label v4), appears in one table of the supplement and in its text
on the selection of the configuration: earlier/results_gpu_v4.tsv and earlier/results_gpu_v5.tsv (its ablation, labels
abl_<letter>) and earlier/leads.tsv (the errors of those runs by lead time); earlier/results_gpu_v3.tsv and
earlier/results_gpu_v3b.tsv are two runs of the version before it, for the variation between two runs. These numbers are
never those of the model of the paper.

The first runs call the closed-form forecaster the anchor, and efficiency.tsv may call the default configuration dltnet;
tsv() reads both under their present names (FORMER, as in src/utils/results.py of the code repository).

Writes tables/*.tex and figures/src/results.tex, the source of Figure 3, whose right panel is an empty frame until the
errors by lead time are there. The paper (main.tex, a text width of 122 mm) takes main_results, ablation and datastats;
the supplement (supplement.tex) takes the others. Means over the four horizons are taken before rounding; results print
with three decimals, as the sources print theirs, and the marks of the best and second-best results compare the printed
values. A change between two runs is the mean over the settings of the relative change of the validation (or test) MSE,
the rule by which the configuration was selected; its standard error is that of the mean over the dataset means, since
the four horizons of a dataset share their data.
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
# (the name on the two lines of the head of a column, citation key, key of REPORTED)
BASELINES = [(("", "GTR"), "cao2026gtr", "GTR"), (("O-", "Linear"), "yue2025olinear", "OLinear"),
             (("Time-", "Filter"), "hu2025timefilter", "TimeFilter"), (("", "TQNet"), "lin2025tqnet", "TQNet"),
             (("Time-", "Mixer++"), "wang2025timemixerpp", "TimeMixer++"), (("Cycle-", "Net"), "lin2024cyclenet", "CycleNet"),
             (("", "SOFTS"), "han2024softs", "SOFTS"), (("iTrans-", "former"), "liu2024itransformer", "iTransformer"),
             (("S-", "Mamba"), "wang2025smamba", "S-Mamba"), (("Patch-", "TST"), "nie2023patchtst", "PatchTST"),
             (("D-", "Linear"), "zeng2023dlinear", "DLinear")]
# (group, [(name in the tables, label of the runs)])
GROUPS = [
    ("Neighbours", [("w/o neighbours", "no_neighbours"), ("w/o mixer", "no_mixer"), ("w/o pair loss", "no_pair_loss"),
                    ("itself only", "self_only"), ("core token only", "core_only"), ("w/o core token", "no_core"),
                    ("random neighbours", "random_neighbours"), ("random, w/o core token", "random_no_core"),
                    ("chosen on differences", "diff_neighbours"), ("$+$ attention over all", "global")]),
    ("Closed form", [("closed form alone", CLOSED_FORM), ("w/o closed form", "no_closed_form"), ("trainable closed form", "trained_closed_form"),
                     ("daily cycle", "daily_cycle"), ("w/o cycle", "no_cycle")]),
    ("Shrinkage and loss", [("w/o shrinkage", NO_SHRINK), ("plain MSE as the loss", "mse_loss")]),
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
    """{label: {(dataset, horizon): {val_mse, closed_form_val_mse, mse, mae, ...}}} of the runs of the model: seed 2021,
    look-back 96, on the GPU; of a setting the last row counts"""
    out = {}
    for row in tsv("v6", "main.tsv") + tsv("v6", "ablation.tsv"):
        if row["seed"] == "2021" and row["seq_len"] == "96" and row["device"] == "cuda":
            out.setdefault(row["des"], {})[(row["dataset"], int(row["pred_len"]))] = row
    return out


RUNS = final_runs()
CLOSED = {(r["dataset"], int(r["pred_len"])): r for r in tsv("closed_form.tsv")}
RUNS[CLOSED_FORM] = {s: {"val_mse": r["shrunk"], "mse": r["test_mse"], "mae": r["test_mae"]} for s, r in CLOSED.items()}
for _s, _r in RUNS.get(OURS, {}).items():
    check(same(_r["closed_form_val_mse"], CLOSED[_s]["shrunk"]), "closed_form.tsv is not the closed-form forecaster of the run {} {}".format(*_s))
KAPPA = {(r["dataset"], int(r["pred_len"]), float(r["kappa"])): r for r in tsv("v6", "kappa.tsv") if r["label"] == OURS}
KAPPAS = sorted({k for _, _, k in KAPPA if k > 0}) or [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]
for (_d, _h, _k), _r in KAPPA.items():                         # the checkpoints scored again are those of the runs
    _run = RUNS.get(OURS, {}).get((_d, _h))
    check(_k != 15 or _run and same(_r["val_mse"], _run["val_mse"]) and same(_r["test_mse"], _run["mse"]), "kappa.tsv: {} {} is not the run v6".format(_d, _h))
RUNS[NO_SHRINK] = {(d, h): {"val_mse": r["val_mse"], "mse": r["test_mse"]} for (d, h, k), r in KAPPA.items() if k == 0}


# ---------------------------------------------------------------- means and changes; None where a run is missing
def value(label, d, h, key):
    row = RUNS.get(label, {}).get((d, h))
    return None if row is None or row.get(key) in (None, "") else float(row[key])


def mean(values):
    values = list(values)
    return None if not values or any(v is None for v in values) else statistics.fmean(values)


def mean_h(label, d, key):
    """the mean over the four horizons of a dataset"""
    return mean(value(label, d, h, key) for h in HOR[d])


def ratio(new, base):
    return None if new is None or base is None else 100 * (new / base - 1)


def relative(new, base, key="val_mse", base_key=None):
    """{setting: the relative change of key of new against base_key (default key) of base (%), or None}"""
    return {(d, h): ratio(value(new, d, h, key), value(base, d, h, base_key or key)) for d, h in SETTINGS}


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


def small_table(caption, label, spec, head, body, size="\\small", tabcolsep=None):
    """a table of the supplement: caption (a list of lines), the header and the body rows"""
    return ["\\begin{table}[!htp]", "\\caption{" + caption[0]] + caption[1:-1] + [caption[-1] + "}"] + ["\\label{" + label + "}", "\\centering", size] \
        + (["\\setlength{\\tabcolsep}{" + tabcolsep + "}"] if tabcolsep else []) \
        + ["\\begin{tabular}{" + spec + "}", "\\toprule"] + head + ["\\midrule"] + body + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]


# ---------------------------------------------------------------- Table 1: averages over the four horizons
def reported(d, i):
    """the results of the baselines on a dataset (i: 0 MSE, 1 MAE), None where a source does not report it"""
    return [REPORTED[key][3][d][i] if d in REPORTED[key][3] else None for _, _, key in BASELINES]


def printed(x):
    return NR if x is None else "{:.3f}".format(x)


def standing(label):
    """with label as the model of the paper, before the baselines: the first places [MSE, MAE] of every model, and for each
    metric the ranks of every model, [(dataset, rank, models with a result)] on the datasets that it reports"""
    n = 1 + len(BASELINES)
    firsts, ranks = [[0, 0] for _ in range(n)], {"mse": [[] for _ in range(n)], "mae": [[] for _ in range(n)]}
    for d in DATASETS:
        for i, metric in enumerate(("mse", "mae")):
            cells = [f3(mean_h(label, d, metric))] + [printed(x) for x in reported(d, i)]
            numbers = [float(c) if c not in (NR, TBD) else None for c in cells]
            there = [c for c in numbers if c is not None]
            for j, c in enumerate(numbers):
                if c is not None:
                    firsts[j][i] += c == min(there)
                    ranks[metric][j].append((d, 1 + sum(x < c for x in there), len(there)))
    return firsts, ranks


def mean_rank(ranks):
    return statistics.fmean(r for _, r, _ in ranks)


def main_table():
    """MSE and MAE one below the other, a column for every model; the closed-form forecaster alone is in no rank or mark"""
    heads = [("\\model{}", "(ours)"), ("Closed", "form")] + [b[0] for b in BASELINES]
    n = len(heads)
    lines = [comment("Table 1: test MSE and MAE averaged over the four horizons (look-back 96)", "v6/main.tsv, closed_form.tsv and reported.py"),
             "\\begin{table}[t]",
             "\\caption{Test errors averaged over the four horizons (lowest in \\textbf{bold}, second lowest \\underline{underlined}).",
             "\\model{}: one configuration, one run. \\emph{Closed form}: its closed-form forecaster alone, not ranked. Baselines:",
             "published results, tuned by their sources (--: not reported). Mean rank: over the datasets that a model reports.",
             "\\supp{F} gives every horizon.}",
             "\\label{tab:main}",
             "\\centering",
             "\\fontsize{7}{8.4}\\selectfont",
             "\\setlength{\\tabcolsep}{1.7pt}",
             "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "c" * n + "@{}}",
             "\\toprule",
             " & " + " & ".join(a for a, _ in heads) + " \\\\[-1pt]",
             " & " + " & ".join(b for _, b in heads) + " \\\\",
             " & & & " + " & ".join("\\cite{" + b[1] + "}" for b in BASELINES) + " \\\\"]
    firsts, ranks = standing(OURS)
    complete = all(mean_h(OURS, d, "mse") is not None for d in DATASETS)
    for i, metric in enumerate(("mse", "mae")):
        lines += ["\\midrule", "\\multicolumn{" + str(n + 1) + "}{@{}l}{\\textit{" + metric.upper() + "}} \\\\"]
        for d in DATASETS:
            cells = mark([f3(mean_h(OURS, d, metric))] + [printed(x) for x in reported(d, i)])
            lines.append(" & ".join([d, cells[0], f3(mean_h(CLOSED_FORM, d, metric))] + cells[1:]) + " \\\\")
        places = [str(x[i]) if complete else TBD for x in firsts]
        means = ["{:.1f}".format(mean_rank(r)) if complete else TBD for r in ranks[metric]]
        lines += ["\\addlinespace[1.5pt]", " & ".join(["Mean rank", means[0], ""] + means[1:]) + " \\\\",
                  " & ".join(["Lowest", places[0], ""] + places[1:]) + " \\\\"]
    write("tables/main_results.tex", lines + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"])


# ---------------------------------------------------------------- the results at every horizon
FULL = [("\\model{}", OURS), ("itself only", "self_only"), ("w/o neighbours", "no_neighbours"), ("closed form alone", CLOSED_FORM)]


def full(name, label, datasets, caption):
    n = len(FULL)
    rows = [comment("test MSE and MAE at every horizon", "v6/main.tsv, v6/ablation.tsv and closed_form.tsv"),
            "\\begin{table}[!htp]", "\\caption{" + caption + "}", "\\label{" + label + "}", "\\centering", "\\small",
            "\\begin{tabular}{ll" + "cc" * n + "}", "\\toprule",
            "\\multicolumn{2}{l}{Variant} & " + " & ".join("\\multicolumn{{2}}{{c}}{{{}}}".format(m) for m, _ in FULL) + " \\\\",
            " ".join("\\cmidrule(lr){{{}-{}}}".format(3 + 2 * i, 4 + 2 * i) for i in range(n)),
            "\\multicolumn{2}{l}{Metric} & " + " & ".join(["MSE & MAE"] * n) + " \\\\"]
    for d in datasets:
        rows.append("\\midrule")
        for j, h in enumerate(HOR[d] + ["Avg."]):
            first = "\\multirow{{5}}{{*}}{{\\rotatebox{{90}}{{{}}}}}".format(d) if j == 0 else ""
            cols = []
            for metric in ("mse", "mae"):
                cells = [f3(mean_h(lab, d, metric) if h == "Avg." else value(lab, d, h, metric)) for _, lab in FULL]
                best = None if TBD in cells else min(float(c) for c in cells)
                cols.append(["\\textbf{" + c + "}" if best is not None and float(c) == best else c for c in cells])
            rows.append("{} & {} & {} \\\\".format(first, h, " & ".join("{} & {}".format(a, b) for a, b in zip(*cols))))
    write("tables/" + name + ".tex", rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])


# ---------------------------------------------------------------- Table 2: ablation
SUPPLEMENT_ONLY = ("diff_neighbours",)                       # a variant that the paper leaves to the supplement


def ablation():
    rows = [comment("Table 2: the mean relative changes of the validation and of the test MSE against the configuration", "the runs v6"),
            "\\begin{table}[t]",
            "\\caption{Ablation: mean relative change of the MSE against \\model{} (\\%; positive: worse) $\\pm$ its standard error over",
            "the datasets (\\supp{G} lists them). $C \\le 8$: ETT and Exchange, where every other variable is a neighbour (n/a: no",
            "choice). \\emph{Itself only}: the mixer reads no other variable.GREY}",
            "\\label{tab:ablation}",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}",
            "\\toprule",
            " & \\multicolumn{2}{c}{All 13 datasets} & \\multicolumn{2}{c}{$C \\le 8$ (5)} & \\multicolumn{2}{c}{$C \\ge 21$ (8)} \\\\",
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(l){6-7}",
            "Variant & " + " & ".join(3 * ["\\multicolumn{1}{c}{val.}", "\\multicolumn{1}{c}{test}"]) + " \\\\"]
    for _, items in GROUPS:
        rows.append("\\midrule")
        for name, lab in items:
            if lab in SUPPLEMENT_ONLY:
                continue
            changes = [relative(lab, OURS, key) for key in ("val_mse", "mse")]
            if lab in CHOICE:
                cells = [NONE] * 4
            else:
                cells = [with_se(summary(c)) for c in changes] + [signed(over(c, FEW)) for c in changes]
            rows.append("{} & {} \\\\".format(name, " & ".join(cells + [with_se(summary(c, MANY)) for c in changes])))
    grey = " Grey: not yet run." if any("\\tbd" in row for row in rows) else ""
    write("tables/ablation.tex", [row.replace("GREY", grey) for row in rows] + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"])


def ablation_full():
    n = len(DATASETS)

    def line(name, lab, cell):
        return "{} & {} \\\\".format(name, " & ".join(NONE if lab in CHOICE and d in FEW else cell(d) for d in DATASETS))

    body = ["\\multicolumn{{{}}}{{l}}{{\\textit{{Test MSE}}}} \\\\".format(n + 1), line("\\model{}", OURS, lambda d: f3(mean_h(OURS, d, "mse")))]
    body += [line(name, lab, lambda d: f3(mean_h(lab, d, "mse"))) for name, lab in VARIANTS]
    body += ["\\midrule", "\\multicolumn{{{}}}{{l}}{{\\textit{{Change of the validation MSE (\\%)}}}} \\\\".format(n + 1)]
    for name, lab in VARIANTS:
        changes = relative(lab, OURS)
        body.append(line(name, lab, lambda d: signed(over(changes, [d]))))
    body += ["\\midrule", "\\multicolumn{{{}}}{{l}}{{\\textit{{Change of the test MAE (\\%)}}}} \\\\".format(n + 1)]
    for name, lab in VARIANTS:
        if lab != NO_SHRINK:                                   # kappa.tsv has no MAE
            changes = relative(lab, OURS, "mae")
            body.append(line(name, lab, lambda d: signed(over(changes, [d]))))
    write("tables/ablation_full.tex", [comment("the ablation by dataset", "the runs v6 and closed_form.tsv")] + small_table(
        ["The ablation of \\cref*{tab:ablation} by dataset: test MSE averaged over the four horizons, and the mean relative",
         "changes of the validation MSE and of the test MAE against \\model{} over the four horizons (\\%; positive: worse; the MAE",
         "without the shrinkage was not recorded)."],
        "tab:ablation-full", "l" + "r" * n, ["Variant & " + " & ".join("\\rotatebox{60}{" + d + "}" for d in DATASETS) + " \\\\"], body,
        "\\footnotesize", "3.2pt"))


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


def leads():
    n = 2 * len(LEAD_LABELS)                                            # the columns of a group of datasets
    head = [" & \\multicolumn{{{0}}}{{c}}{{$C \\ge 21$}} & \\multicolumn{{{0}}}{{c}}{{$C \\le 8$}} \\\\".format(n),
            "\\cmidrule(lr){{2-{}}} \\cmidrule(lr){{{}-{}}}".format(n + 1, n + 2, 2 * n + 1)]
    if len(LEAD_LABELS) > 1:
        head += [" & " + " & ".join(2 * ["\\multicolumn{{2}}{{c}}{{{}}}".format(name) for name, _ in LEAD_LABELS]) + " \\\\",
                 " ".join("\\cmidrule(lr){{{}-{}}}".format(i, i + 1) for i in range(2, 2 * n + 1, 2))]
    head.append("$h$ & " + " & ".join(n * ["\\multicolumn{1}{c}{val.}", "\\multicolumn{1}{c}{test}"]) + " \\\\")
    alone = ", and with a mixer that reads the variable itself only" if len(LEAD_LABELS) > 1 else ""
    body = ["{} & {} \\\\".format(band_name(b), " & ".join(with_se(at_lead(lab, b[0], split, ds)) for ds in (MANY, FEW) for _, lab in LEAD_LABELS
                                                         for split in ("val", "test"))) for b in BANDS]
    write("tables/leads.tex", [comment("the error by lead time", "v6/leads.tsv")] + small_table(
        ["The error by lead time $h$: mean relative change of the validation and of the test MSE against \\model{} (\\%, $\\pm$ its",
         "standard error over the datasets; positive: worse) without the neighbours" + alone + ".",
         "Beyond 96 steps the datasets with $C \\ge 21$ are the four without PEMS."],
        "tab:leads", "l" + "r" * 2 * n, head, body, "\\footnotesize", "4pt"))


# ---------------------------------------------------------------- the cost
COST = {(r["label"], r["dataset"], int(r["n_vars"]), int(r["batch_size"])): r for r in tsv("v6", "efficiency.tsv")}
COST_ROWS = [("\\model{} ($k = 8$)", "default"), ("$+$ attention over all", "global"), ("all variables as neighbours", "dense"),
             ("w/o neighbours", "ci")]
SCALING = {"PEMS07": (100, 200, 400, 883), "Traffic": (100, 200, 400, 862)}
PROTOCOL = (("ETTm1", 7, 96), ("Weather", 21, 96), ("ECL", 321, 336), ("PEMS08", 170, 12))


def cost(run, key, scale, digits):
    if run is None:
        return TBD
    return "{:.{}f}".format(float(run[key]) / scale, digits) if run["status"] == "ok" else "OOM"


def cost_rows(dataset):
    """the rows of the cost by the number of variables of a dataset: ms per training step, then GB at its peak"""
    out = []
    for name, label in COST_ROWS:
        runs = [COST.get((label, dataset, c, 32)) for c in SCALING[dataset]]
        out.append("{} & {} \\\\".format(name, " & ".join([cost(r, "train_ms", 1, 1) for r in runs] + [cost(r, "train_mb", 1024, 2) for r in runs])))
    return out


def cost_head(dataset, name):
    return [" & \\multicolumn{4}{c}{Time per step (ms)} & \\multicolumn{4}{c}{Peak memory (GB)} \\\\", "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
            name + " & " + " & ".join(2 * [str(c) for c in SCALING[dataset]]) + " \\\\"]


def efficiency():
    write("tables/efficiency.tex", [comment("the cost, first part", "v6/efficiency.tsv")] + small_table(
        ["Cost in training by the number of variables $C$: PEMS07 with its first 100, 200 and 400 variables and with all 883, at",
         "$H = 96$ and a batch of 32 on one RTX 4090 (24 GB, FP32; OOM: out of memory). The mean time of a step over 100 steps, and",
         "the peak memory."],
        "tab:efficiency", "lrrrrrrrr", cost_head("PEMS07", "$C$"), cost_rows("PEMS07")))


def efficiency_full():
    rows = [comment("the cost, second part", "v6/efficiency.tsv"),
            "\\begin{table}[!htp]",
            "\\caption{Cost, continued. Top: Traffic with its first 100, 200 and 400 variables and with all 862, as in",
            "\\cref{tab:efficiency}. Bottom: \\model{} at a batch of 16, the protocol of a benchmark framework (10 epochs, seed",
            "2023): parameters, those that are trained, the time of a training step and of the forward pass of a test batch, the peak",
            "memory in training, and the test MSE of that run.}",
            "\\label{tab:efficiency-full}", "\\centering", "\\small",
            "\\begin{tabular}{lrrrrrrrr}", "\\toprule"] + cost_head("Traffic", "Traffic, $C$") + ["\\midrule"] + cost_rows("Traffic") + [
            "\\bottomrule", "\\end{tabular}", "", "\\vspace{0.8em}", "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
            "Batch 16 & $C$ & $H$ & Parameters & Trained & Step (ms) & Test batch (ms) & Memory (GB) & Test MSE \\\\", "\\midrule"]
    for d, c, h in PROTOCOL:
        r = COST.get(("default", d, c, 16))
        cells = [cost(r, "params", 1e6, 2), cost(r, "trainable", 1e6, 2)]
        cells = [x if x == TBD else x + "M" for x in cells] + [cost(r, "train_ms", 1, 1), cost(r, "infer_ms", 1, 1), cost(r, "train_mb", 1024, 2), cost(r, "mse", 1, 3)]
        rows.append("{} & {} & {} & {} \\\\".format(d, c, h, " & ".join(cells)))
    write("tables/efficiency_full.tex", rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"])


# ---------------------------------------------------------------- the curve of kappa
def kappa_change(kappa, key):
    def cell(d, h, k):
        r = KAPPA.get((d, h, k))
        return None if r is None else float(r[key])
    return {(d, h): ratio(cell(d, h, kappa), cell(d, h, 0.0)) for d, h in SETTINGS}


def kappa_table():
    body = []
    for name, key in (("Validation", "val_mse"), ("Test", "test_mse")):
        changes = [kappa_change(k, key) for k in KAPPAS]
        means = [over(c, DATASETS) for c in changes]
        body.append("{} & {} \\\\".format(name, " & ".join(signed(m, 2) for m in means)))
        body.append("\\quad settings with a lower MSE & {} \\\\".format(" & ".join(TBD if m is None else str(lower(c)) for m, c in zip(means, changes))))
    write("tables/kappa.tex", [comment("the curve of kappa", "v6/kappa.tsv")] + small_table(
        ["The shrinkage constant $\\kappa$ of \\cref*{eq:shrink}: mean relative change of the MSE against no shrinkage ($\\kappa =",
         "0$) over the 52 settings (\\%), and the number of settings with a lower MSE. The checkpoints are those of \\model{},",
         "chosen with $\\kappa = 15$, and are only scored again."],
        "tab:kappa", "l" + "r" * len(KAPPAS), ["$\\kappa$ & " + " & ".join("{:g}".format(k) for k in KAPPAS) + " \\\\"], body))


# ---------------------------------------------------------------- the attention of the mixer
NB = {r["dataset"]: r for r in tsv("neighbours.tsv")}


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


def attention():
    names = ("self", "neighbours", "first", "last", "core")
    body = ["{} & {} & {} & {:.1f} \\\\".format(d, NB[d]["k"], " & ".join("{:.1f}".format(100 * ATTENTION[d][n]) if d in ATTENTION else TBD for n in names),
                                              100 / (int(NB[d]["k"]) + 2)) for d in DATASETS]
    write("tables/attention.tex", [comment("the attention of the mixer", "v6/attention.tsv")] + small_table(
        ["Attention of the mixer on the test windows (\\%), the mean over the horizons, windows, variables, heads and blocks: on",
         "the variable itself, on all its $k$ neighbours, on the closest and on the last of them, and on the core token. Equal: the",
         "weight of a token if all $k + 2$ had the same."],
        "tab:attention", "lrrrrrrr", ["Dataset & $k$ & Itself & Neighbours & Closest & Last & Core & Equal \\\\"], body))


# ---------------------------------------------------------------- hyperparameter sensitivity
SENS_DATASETS = ["ETTh1", "ETTm1", "Weather", "ECL", "PEMS08"]
SENS = {(r["dataset"], r["des"]): r for r in tsv("v6", "sensitivity.tsv") if r["seed"] == "2021"}
SWEEPS = [("dn_k", "Neighbours $k$", ("2", "4", "8", "16"), "8"), ("pair_loss", "Pair loss $\\alpha$", ("0", "0.25", "0.5", "1"), "0.5"),
          ("d_model", "Width $d$", ("64", "128", "256", "512"), "256"),
          ("learning_rate", "Learning rate", ("0.0005", "0.001", "0.003", "0.01"), "0.003"),
          ("seq_len", "Look-back $T$", ("48", "96", "192", "336", "720"), "96")]


def sens_run(option, v, d):
    """(the run of a value on a dataset or None, whether it is the configuration): k is at most C - 1 = 6 on ETT, where 8 and
    16 are the configuration, the run of main"""
    default = next(s[3] for s in SWEEPS if s[0] == option)
    if v == default or option == "dn_k" and int(v) >= 6 and d.startswith("ETT"):
        return RUNS.get(OURS, {}).get((d, 96)), True
    return SENS.get((d, "sens_{}_{}".format(option, v))), False


def sens_change(option, v, key):
    """the mean over the five datasets of the change against the configuration (%)"""
    changes = []
    for d in SENS_DATASETS:
        row, base = sens_run(option, v, d)[0], value(OURS, d, 96, key)
        changes.append(None if row is None else ratio(float(row[key]), base))
    return mean(changes)


def sensitivity():
    body = []
    for option, name, values, default in SWEEPS:
        body.append("\\midrule")
        for i, v in enumerate(values):
            cells = []
            for d in SENS_DATASETS:
                row, configuration = sens_run(option, v, d)
                cells.append(f3(None if row is None else float(row["mse"])) + ("$^\\dagger$" if configuration and v != default else ""))
            body.append("{} & {} & {} & {} & {} \\\\".format(name if i == 0 else "", v + ("$^*$" if v == default else ""), " & ".join(cells),
                                                             *(signed(sens_change(option, v, key), 2) for key in ("val_mse", "mse"))))
    write("tables/sensitivity.tex", [comment("hyperparameter sensitivity", "v6/sensitivity.tsv")] + small_table(
        ["One hyperparameter at a time at $H = 96$: test MSE, and the mean relative change of the validation and of the test MSE",
         "against the configuration ($^*$) over the five datasets (\\%). $^\\dagger$: the configuration itself, since $k$ is at most",
         "$C - 1$."],
        "tab:sensitivity", "ll" + "r" * len(SENS_DATASETS) + "rr",
        ["Option & Value & " + " & ".join(SENS_DATASETS) + " & $\\Delta_{\\mathrm{val}}$ & $\\Delta_{\\mathrm{test}}$ \\\\"], body[1:]))


# ---------------------------------------------------------------- robustness
ROBUST = {(r["label"], r["dataset"], int(r["pred_len"]), r["mode"], float(r["level"])): r for r in tsv("v6", "robustness.tsv")}
# the reference that reads no other variable: the one as large as the configuration as soon as it is there
ALONE, ALONE_NAME, ALONE_TEXT = next(x for x in (("self_only", "itself only", "the variant whose mixer reads the variable itself only"),
                                                 ("no_neighbours", "w/o neighbours", "the variant without the neighbours"))
                                     if x[0] == "no_neighbours" or any(key[0] == x[0] for key in ROBUST))
MODES = [("noise", "Noise, $\\sigma$", (0.1, 0.2, 0.3, 0.5)), ("missing", "Missing values, $p$", (0.1, 0.2, 0.3, 0.5)),
         ("outage", "Failed variables, $p$", (0.1, 0.2, 0.3, 0.5)), ("delay", "Delayed clocks, $s$", (1, 2, 4, 8))]
for (_lab, _d, _h, _mode, _level), _r in ROBUST.items():
    check(value(_lab, _d, _h, "mse") and same(_r["clean_mse"], value(_lab, _d, _h, "mse")), "robustness.tsv: {} {} {} is not the run of the tables".format(_lab, _d, _h))


def robust(label, mode, level, d, h, key="mse"):
    r = ROBUST.get((label, d, h, mode, float(level)))
    return None if r is None else float(r[key])


def against_clean(label, mode, level, key="mse", clean="clean_mse"):
    """the mean over the 52 settings of the change of the test MSE against the clean windows (%)"""
    return mean(ratio(robust(label, mode, level, d, h, key), robust(label, mode, level, d, h, clean)) for d, h in SETTINGS)


def advantage(mode="clean", level=0.0, key="mse"):
    """{setting: the change of the test MSE of the configuration against ALONE on the same windows (key mse_kept: over the
    variables that did not fail)}"""
    return {(d, h): ratio(robust(OURS, mode, level, d, h, key), robust(ALONE, mode, level, d, h, key)) for d, h in SETTINGS}


def robustness():
    labels = (OURS, ALONE)
    body = ["None & & 0.0 & 0.0 & {} \\\\".format(signed(over(advantage(), DATASETS)))]
    for mode, name, levels in MODES:
        body.append("\\midrule")
        body += ["{} & {} & {} & {} \\\\".format(name if i == 0 else "", v, " & ".join(signed(against_clean(lab, mode, v)) for lab in labels),
                                               signed(over(advantage(mode, v), DATASETS))) for i, v in enumerate(levels)]
        if mode == "outage":
            body += ["{} & {} & {} & {} \\\\".format("\\quad the other variables" if i == 0 else "", v,
                                                   " & ".join(signed(against_clean(lab, mode, v, "mse_kept", "clean_kept")) for lab in labels),
                                                   signed(over(advantage(mode, v, "mse_kept"), DATASETS))) for i, v in enumerate(levels)]
    write("tables/robustness.tex", [comment("robustness", "v6/robustness.tsv")] + small_table(
        ["Perturbed test windows, without training again: Gaussian noise of standard deviation $\\sigma$ on the standardised",
         "values; values missing with probability $p$, filled with the last value before them; variables missing for the whole",
         "window with probability $p$, filled with their training mean; the clock of every variable late by 0 to $s$ steps, drawn at",
         "random. The targets stay clean. Left: mean relative change of the test MSE against the clean windows over the 52 settings",
         "(\\%), for failed variables also over the variables that did not fail. Right: the test MSE of \\model{} against that of",
         ALONE_TEXT + ", on the same windows (\\%; negative: \\model{} is better)."],
        "tab:robustness", "llrrr", [" & & \\multicolumn{2}{c}{Change against clean windows} & \\model{} against \\\\", "\\cmidrule(lr){3-4}",
                                    "Perturbation & Level & \\model{{}} & {0} & {0} \\\\".format(ALONE_NAME)], body))


# ---------------------------------------------------------------- what is known before training: neighbours, cycle, closed form
def cycle_change(name):
    """{setting: the change of the validation MSE of the closed-form forecaster with the cycle name (week, shrunk) against the
    daily one (%)}"""
    return {s: ratio(float(r[name]), float(r["day"])) for s, r in CLOSED.items()}


def copies(row):
    return "0" if float(row["copies"]) == 0 else "{:.0f}\\%".format(100 * float(row["copies"]))


def datastats():
    week, shrunk = cycle_change("week"), cycle_change("shrunk")
    rows = [comment("Table 3: the datasets, before training", "neighbours.tsv and closed_form.tsv"),
            "\\begin{table}[t]",
            "\\caption{The datasets before training. $C$: variables. $|\\rho|$ of \\cref{eq:corr}: with the closest neighbour, the $k$-th",
            "one and all other variables. Copies: neighbours with the same series as the target or a closer neighbour. $b_i$: median",
            "share of \\cref{eq:cycle}. Cycle: change of the validation MSE of the closed-form forecaster (\\%) with a plain and with",
            "the shrunk week, against a daily cycle.}",
            "\\label{tab:datastats}",
            "\\centering",
            "\\footnotesize",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrr@{}}",
            "\\toprule",
            " & & & \\multicolumn{3}{c}{$|\\rho|$} & & & \\multicolumn{2}{c}{Cycle} \\\\",
            "\\cmidrule(lr){4-6} \\cmidrule(l){9-10}",
            "Dataset & $C$ & $k$ & closest & $k$-th & all & Copies & $b_i$ & week & shrunk \\\\", "\\midrule"]
    for d in DATASETS:
        r = NB[d]
        rows.append("{} & {} & {} & {} & {} & {:.2f} & {} & {} \\\\".format(
            d, r["variables"], r["k"], " & ".join("{:.2f}".format(float(r[c])) for c in ("corr_first", "corr_last", "corr_all")),
            copies(r), float(r["b_median"]), signed(over(week, [d])), signed(over(shrunk, [d]))))
    write("tables/datastats.tex", rows + ["\\bottomrule", "\\end{tabular*}", "\\end{table}"])


def datastats_full():
    week, shrunk = cycle_change("week"), cycle_change("shrunk")
    head = [" & & & \\multicolumn{4}{c}{$|\\rho_{ij}|$ inside the windows} & & & \\multicolumn{4}{c}{Closed-form forecaster alone} \\\\",
            "\\cmidrule(lr){4-7} \\cmidrule(lr){10-13}",
            "Dataset & $C$ & $k$ & closest & $k$-th & mean & others & Copies & $b_i$ & week & shrunk & MSE & MAE \\\\"]
    body = []
    for d in DATASETS:
        r = NB[d]
        body.append("{} & {} & {} & {} & {} & {:.2f} ({:.2f}--{:.2f}) & {} & {} & {} & {} \\\\".format(
            d, r["variables"], r["k"], " & ".join("{:.2f}".format(float(r[c])) for c in ("corr_first", "corr_last", "corr_mean", "corr_all")),
            copies(r), float(r["b_median"]), float(r["b_q1"]), float(r["b_q3"]),
            signed(over(week, [d])), signed(over(shrunk, [d])), f3(mean_h(CLOSED_FORM, d, "mse")), f3(mean_h(CLOSED_FORM, d, "mae"))))
    write("tables/datastats_full.tex", [comment("what is known before training, by dataset", "neighbours.tsv and closed_form.tsv")] + small_table(
        ["What is known before training, by dataset. $|\\rho_{ij}|$ of \\cref*{eq:corr}, the mean over the variables $i$: with the closest",
         "neighbour, the $k$-th, all $k$ neighbours and all other variables. Copies: share of the neighbours that hold the same series",
         "as the variable or as a closer neighbour. $b_i$: median (quartiles) over the variables of the weekly share of",
         "\\cref*{eq:cycle}. Closed-form forecaster alone: the mean relative change of its validation MSE over the four horizons (\\%) with",
         "the plain (week) and with the shrunk weekly cycle against the daily one, and its test errors, averaged over the four horizons."],
        "tab:datastats-full", "lrrrrrrrlrrrr", head, body, "\\footnotesize", "3.6pt"))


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


def lags():
    RUNS["v4"] = earlier_runs("results_gpu_v4.tsv", "v4")
    for _, label in LAG_ROWS:
        RUNS[label] = earlier_runs("results_gpu_v5.tsv", label)
    body = ["{} & {} \\\\".format(name, " & ".join(with_se(summary(relative(label, "v4", key))) for key in ("val_mse", "mse"))) for name, label in LAG_ROWS]
    body.insert(6, "\\midrule")
    write("tables/lags.tex", [comment("the lags of the earlier version", "earlier/results_gpu_v4.tsv and earlier/results_gpu_v5.tsv")] + small_table(
        ["An earlier version of the model, with explicit lags: mean relative change of the validation and of the test MSE against",
         "that version (\\%, $\\pm$ its standard error over the 13 datasets; positive: worse) when one of its parts is changed, over",
         "all 52 settings. Above the line, the uses of the lags; below, two parts that \\model{} keeps without them."],
        "tab:lags", "lrr", ["Change to the earlier version & Validation & Test \\\\"], body))


def lags_by_lead(label):
    """the largest and the smallest change of the validation MSE (%) of a variant of the earlier version by lead time, up to
    step 96, the mean over the datasets with C >= 21"""
    rows = {(r["label"], r["dataset"], int(r["pred_len"]), int(r["first"])): float(r["mse"]) for r in tsv("earlier", "leads.tsv") if r["split"] == "val"}
    means = []
    for first, last in BANDS:
        if last <= 96:
            means.append(statistics.fmean(statistics.fmean(ratio(rows[(label, d, h, first)], rows[("v4", d, h, first)]) for h in HOR[d] if h >= first) for d in MANY))
    return min(means), max(means)


# ---------------------------------------------------------------- the data figure
COLOURS = {"seriesone": "257DE0", "seriestwo": "F47230", "seriesthree": "00936F", "seriesfour": "6A4CE2",   # blue, orange, green, violet
           "ink": "444444", "grid": "E7E7E7", "axis": "C2C2C2"}
STYLE = ["\\pgfplotsset{plotaxes/.style={scale only axis, tick label style={font=\\scriptsize, color=ink}, label style={font=\\scriptsize, color=ink},",
         "  title style={font=\\footnotesize, yshift=-2pt}, axis line style={axis}, tick style={draw=none}, major grid style={draw=grid, line width=0.4pt},",
         "  axis x line*=bottom, axis y line*=left, y axis line style={draw=none}, legend cell align=left,",
         "  legend style={at={(0.5,-0.19)}, anchor=north, font=\\scriptsize, draw=none, fill=none, text=ink, column sep=2pt, inner sep=0pt}},",
         "  plotpanel/.style={plotaxes, y dir=reverse, xmajorgrids, symbolic y coords={" + ",".join(DATASETS) + "},",
         "  ytick={" + ",".join(DATASETS) + "}, enlarge y limits=0.05}}"]


def standalone(what, body):
    """a figure of its own, built by figures/src/build.sh"""
    return ["% {}, written by tables/src/make_tables.py; figures/src/build.sh makes the PDF file of it.".format(what),
            "\\documentclass[border=1pt]{standalone}", "\\input{preamble}"] + ["\\definecolor{{{}}}{{HTML}}{{{}}}".format(k, v) for k, v in COLOURS.items()] \
        + STYLE + ["\\begin{document}", "\\begin{tikzpicture}"] + body + ["\\end{tikzpicture}", "\\end{document}"]


def points(values):
    return " ".join("({:.3f},{})".format(v, d) for d, v in values.items())


def dots(values, colour, mark="*", size=1.7, extra=""):
    return "  \\addplot[only marks, mark={1}, mark size={2}pt, mark options={{fill={0}, draw=white, line width=0.35pt}}{3}] coordinates {{{4}}};".format(
        colour, mark, size, extra, points(values))


MARKS = {"no_neighbours": ("seriesthree", "*", 1.8), "self_only": ("seriesone", "diamond*", 2.1), "core_only": ("seriestwo", "square*", 1.5),
         "random_neighbours": ("seriesfour", "triangle*", 2.0)}                                        # the variants of Figure 3


def by_lead_time(shown):
    """the right panel of Figure 3: the changes by lead time with their standard errors; an empty frame until they are there"""
    curves = [(lab, [at_lead(lab, b[0], "test", MANY) for b in shown]) for _, lab in LEAD_LABELS]
    place = "name=pb, at={(pa.east)}, anchor=west, xshift=1.3cm, width=4.55cm, height=3.4cm"
    if any(None in stats for _, stats in curves):
        return ["\\begin{axis}[plotaxes, " + place + ", xmin=0, xmax=1, ymin=0, ymax=1, xtick=\\empty, ytick=\\empty,",
                "  axis x line=box, axis y line=box, y axis line style={draw=axis, dashed}, axis line style={axis, dashed}]",
                "  \\node[red, font=\\footnotesize, align=center] at (axis cs:0.5,0.5) {[TODO: the errors\\\\by lead time]};", "\\end{axis}"], False
    tops = [m + se for _, stats in curves for m, se in stats]
    lows = [m - se for _, stats in curves for m, se in stats]
    lines = ["\\begin{axis}[plotaxes, " + place + ", xmin=0.6, xmax=" + str(len(shown)) + ".4,",
             "  ymin={:g}, ymax={:g}, xtick={{1,...,{}}}, ymajorgrids,".format(5 * math.floor(min(lows + [0]) / 5), 5 * math.ceil(max(tops) / 5), len(shown)),
             "  xticklabels={" + ",".join(band_name(b) for b in shown) + "}, x tick label style={rotate=60, anchor=north east, inner sep=1pt},",
             "  xlabel={lead time (steps)}, xlabel style={yshift=2pt}, ylabel={test MSE change (\\%)}, ylabel style={yshift=-4pt}]",
             "  \\draw[axis, line width=0.6pt] ({rel axis cs:0,0} |- {axis cs:1,0}) -- ({rel axis cs:1,0} |- {axis cs:1,0});"]
    for lab, stats in curves:
        colour, mark_, size = MARKS[lab]
        lines.append("  \\addplot[draw={0}, line width=0.9pt, mark={1}, mark size={2:.2g}pt,".format(colour, mark_, 0.85 * size))
        lines.append("    mark options={{fill={}, draw=white, line width=0.3pt}},".format(colour))
        lines.append("    error bars/.cd, y dir=both, y explicit, error mark=none, error bar style={{draw={}, line width=0.5pt}}]".format(colour))
        lines.append("    coordinates {" + " ".join("({},{:.2f}) +- (0,{:.2f})".format(i + 1, m, se) for i, (m, se) in enumerate(stats)) + "};")
    return lines + ["\\end{axis}"], True


def results_figure():
    """what the neighbours add to the test errors, by dataset (left) and by lead time (right); written once the runs of the left
    panel are there, those of self_only as soon as they have come. Returns what is missing"""
    parts = [(name, lab, {d: over(relative(lab, OURS, "mse"), [d]) for d in (MANY if lab in CHOICE else DATASETS)}) for name, lab in (
        ("w/o neighbours", "no_neighbours"), ("itself only", "self_only"), ("core token only", "core_only"), ("random neighbours", "random_neighbours"))]
    parts = [p for p in parts if p[1] != "self_only" or None not in p[2].values()]
    values = [v for _, _, part in parts for v in part.values()]
    if None in values:
        return "Figure 3"
    lo, hi = 2 * math.floor(min(values + [0]) / 2), 5 * math.ceil(max(values) / 5)
    lines = ["\\begin{axis}[plotpanel, name=pa, width=4.75cm, height=3.4cm, xmin=" + str(lo) + ", xmax=" + str(hi) + ", xtick={0,5,...," + str(hi) + "},",
             "  legend columns=-1, legend style={at={(-0.3,-0.215)}, anchor=north west, /tikz/every even column/.append style={column sep=6pt}},",
             "  xlabel={test MSE change (\\%)}, xlabel style={yshift=2pt}]",
             "  \\draw[axis, line width=0.6pt] ({axis cs:0,ETTh1} |- {rel axis cs:0,0}) -- ({axis cs:0,ETTh1} |- {rel axis cs:0,1});"]
    lines += [dots(part, *MARKS[lab]) for _, lab, part in parts]
    lines += ["  \\legend{" + ",".join(name for name, _, _ in parts) + "}", "\\end{axis}"]
    panel, there = by_lead_time([b for b in BANDS if b[1] <= 96])
    write("figures/src/results.tex", standalone("Figure 3, from the runs v6", lines + panel))
    return "" if there else "the right panel of Figure 3"


# ---------------------------------------------------------------- the numbers the text quotes
def show(changes, datasets=DATASETS):
    stats = summary(changes, datasets)
    n = sum(len(HOR[d]) for d in datasets)
    return "not run" if stats is None else "{:+.2f}% (se {:.2f}; lower on {} of {})".format(*stats, lower(changes, datasets), n)


def report_standing(label, name):
    firsts, ranks = standing(label)
    models = [name] + [key for _, _, key in BASELINES]
    print("{}: first places (MSE/MAE): {}".format(name, ", ".join("{} {}/{}".format(m, a, b) for m, (a, b) in zip(models, firsts))))
    for i, metric in enumerate(("mse", "mae")):
        print("  rank by {}: {}".format(metric, ", ".join("{} {}/{}".format(d, r, n) for d, r, n in ranks[metric][0])))
        print("  mean rank by {}, over the datasets that a model reports: {}".format(metric, ", ".join(
            "{} {:.2f}{}".format(m, mean_rank(rs), "" if len(rs) == len(DATASETS) else " ({})".format(len(rs))) for m, rs in zip(models, ranks[metric]))))
        common = [d for d in DATASETS if all(any(d == e for e, _, _ in rs) for rs in ranks[metric])]
        shared = [(m, mean_rank([x for x in rs if x[0] in common])) for m, rs in zip(models, ranks[metric])]
        print("  mean rank by {} on the {} datasets that every model reports: {}".format(
            metric, len(common), ", ".join("{} {:.3f}".format(*x) for x in sorted(shared, key=lambda x: x[1]))))
        print("  {} against the lowest published: ".format(metric) + ", ".join("{} {:+.1f}%".format(
            d, 100 * (mean_h(label, d, metric) / min(x for x in reported(d, i) if x is not None) - 1)) for d in DATASETS))
        below = {}
        for j, (_, _, key) in enumerate(BASELINES):
            pairs = [(float(f3(mean_h(label, d, metric))), reported(d, i)[j]) for d in DATASETS if reported(d, i)[j] is not None]
            below[key] = "{} of {}".format(sum(a < b for a, b in pairs), len(pairs))
        print("  lower {} than, of the datasets with a result: {}".format(metric, ", ".join("{} {}".format(k, v) for k, v in below.items())))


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
        RUNS["v4 " + label] = earlier_runs("results_gpu_v4.tsv", label)
    for name, label in LAG_ROWS + [("daily cycle", "v4 day"), ("attention over all variables", "v4 global")]:
        print("{}: validation {}, test {}; C >= 21: {}, {}".format(name, *(show(relative(label, "v4", k)) for k in ("val_mse", "mse")),
                                                                 *(show(relative(label, "v4", k), MANY) for k in ("val_mse", "mse"))))
    for name, label in (("transfer", "abl_h"), ("loss", "abl_q"), ("no neighbours", "abl_o")):
        print("by lead time up to step 96, C >= 21, {} ({}): validation {:+.2f} to {:+.2f}%".format(name, label, *lags_by_lead(label)))
    print("---- the runs v6: {} of 52".format(len(RUNS.get(OURS, {}))))
    if len(RUNS.get(OURS, {})) < len(SETTINGS):
        return
    report_standing(OURS, "the model")
    for name, label in VARIANTS:
        ds = MANY if label in CHOICE else DATASETS
        print("{} against the model: validation {}, test {}; by dataset {}".format(
            name, *(show(relative(label, OURS, k), ds) for k in ("val_mse", "mse")),
            "; ".join("{} {}".format(word, ", ".join("{} {}".format(d, signed(over(relative(label, OURS, k), [d])).replace("$-$", "-")) for d in ds))
                      for word, k in (("validation", "val_mse"), ("test", "mse")))))
    trained = {(d, h): ratio(value(OURS, d, h, "mse"), value(CLOSED_FORM, d, h, "mse")) for d, h in SETTINGS}
    print("the model against its closed form on test: {}; by dataset {}".format(show(trained), ", ".join("{} {:+.1f}".format(d, over(trained, [d])) for d in DATASETS)))
    gone = relative("no_neighbours", OURS, "mse")
    print("w/o neighbours, test, C >= 21, from the shortest to the longest horizon: " + ", ".join(
        "{:+.1f}%".format(statistics.fmean(gone[(d, HOR[d][i])] for d in MANY)) for i in range(4)))
    corrections = relative(OURS, OURS, "val_mse", "closed_form_val_mse")
    print("the model against its closed form: validation {}; above it: {}".format(show(corrections), ", ".join(
        "{} {} {:+.1f}%".format(*s, v) for s, v in corrections.items() if v > 0)))
    for k in KAPPAS:
        print("kappa {:g} against 0: validation {}, test {}".format(k, show(kappa_change(k, "val_mse")), show(kappa_change(k, "test_mse"))))
    print("attention: " + "; ".join("{} itself {self:.0%}, neighbours {neighbours:.0%}, core {core:.0%}".format(d, **a) for d, a in ATTENTION.items()))
    print("training time of the 52 settings: {:.2f} h; mean epochs {:.1f}; parameters {:.2f}M to {:.2f}M".format(
        sum(value(OURS, *s, "train_secs") for s in SETTINGS) / 3600, statistics.fmean(value(OURS, *s, "epochs") for s in SETTINGS),
        *(f(value(OURS, *s, "n_params") for s in SETTINGS) / 1e6 for f in (min, max))))


def main():
    main_table()
    full("full_a", "tab:full-a", DATASETS[:8],
         "Test results of \\model{}, of the control \\emph{itself only}, of the variant without the neighbours and of the closed-form "
         "forecaster alone at every horizon on\nETT, Weather, ECL, Traffic and Exchange (look-back 96; lower is better; the lowest of the "
         "four in \\textbf{bold}). Avg.: the mean\nover the four horizons, as in \\cref*{tab:main}.")
    full("full_b", "tab:full-b", DATASETS[8:],
         "Test results of \\model{}, of the control \\emph{itself only}, of the variant without the neighbours and of the closed-form "
         "forecaster alone at every horizon on\nSolar and PEMS (look-back 96; lower is better; the lowest of the four in \\textbf{bold}). "
         "Avg.: the mean over the four horizons, as in\n\\cref*{tab:main}.")
    for make in (ablation, ablation_full, leads, efficiency, efficiency_full, kappa_table, attention, sensitivity, robustness, datastats, datastats_full, lags):
        make()
    missing = results_figure()
    report()
    print("written" + ("; no runs for {} yet, its place in the paper stays empty".format(missing) if missing else ""))


if __name__ == "__main__":
    main()
