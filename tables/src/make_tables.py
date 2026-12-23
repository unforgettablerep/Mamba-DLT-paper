"""Writes the result tables and the analysis figure of the DLTNet paper from the runs, and prints the numbers the text
quotes.

    python3 tables/src/make_tables.py            (from the root of the repository, or from anywhere)

Reads, in tables/src (copies of the result files of the code repository, unforgettablerep/Mamba-DLT; seed 2021, look-back
96, on one RTX 4090):
- results_gpu_v4.tsv: label v4, the configuration of the paper; day, the daily cycle (--cycle_week 0, ablation c); global,
  the attention over all variables (--dn_global 1, ablation j). The two data rules of Appendix A (--fill_sentinel,
  --clock_phase) joined the configuration after the first runs and change Weather only: a run on Weather counts when it
  had both, so of a setting the last such row counts.
- results_gpu_v5.tsv: the other ablation variants, labels abl_<letter>.
- kappa_v4.tsv: the runs v4 scored again with other weights by lead time (scripts/shrink_check.py); kappa 0 is variant k.
- attention_v4.tsv: the attention of the mixer of the runs v4 (scripts/attention_check.py).
- sensitivity.tsv: one hyperparameter at a time at horizon 96 (scripts/experiments.py sensitivity).
- robustness.tsv: the runs v4, abl_o and abl_p on perturbed test windows (scripts/robustness_check.py).
- efficiency.tsv: the cost (scripts/efficiency.py).
- leads.tsv: the errors of the runs v4, abl_o, abl_p, abl_f, abl_h, abl_r and abl_q by lead time (scripts/lead_check.py).
- reported.py: the baseline results reported by their sources (REPORTED of scripts/compare_latest.py of the code).
- neighbours.tsv: the neighbours, peak lags and weekly shares of every dataset (scripts/neighbour_check.py of the code).
- results_gpu_v3.tsv and results_gpu_v3b.tsv: two GPU runs of an earlier configuration, the third version (code 1004d69,
  no label; code f0fe48b, label v3), seed 2021 both: the variation between two runs that Section 4.2 and the limitations
  quote.

Writes tables/main_results.tex (Table 1), tables/ablation.tex (Table 2), tables/efficiency.tex (Table 3) and, for the
appendix, tables/datastats.tex, tables/attention.tex, tables/kappa.tex, tables/ablation_full.tex, tables/leads.tex,
tables/sensitivity.tex, tables/robustness.tex, tables/efficiency_full.tex, tables/full_a.tex and tables/full_b.tex, and
figures/analysis.tex (Figure 2). The rows of a label are read as scripts/results_table.py of the code reads them: joint training, on the GPU,
the last row of every setting. A baseline result that its source does not report prints a dash. Means over the four
horizons are taken before rounding; results print with three decimals, as the sources print theirs, and the marks of the
best and second-best results compare the printed values. A change between two runs is the mean over the settings of the
relative change of the validation (or test) MSE, the rule by which the configuration was selected; its standard error is
that of the mean over the thirteen dataset means, since the four horizons of a dataset share their data. A change at a
lead time is the mean over the datasets of the mean over the horizons that reach it.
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
OURS, DAY, GLOBAL, NO_SHRINK = "v4", "day", "global", "kappa 0"
# (column name, citation key, key of REPORTED)
BASELINES = [("GTR", "cao2026gtr", "GTR"), ("OLinear", "yue2025olinear", "OLinear"),
             ("TimeFilter", "hu2025timefilter", "TimeFilter"), ("TQNet", "lin2025tqnet", "TQNet"),
             ("TimeMixer++", "wang2025timemixerpp", "TimeMixer++"), ("CycleNet", "lin2024cyclenet", "CycleNet"),
             ("SOFTS", "han2024softs", "SOFTS"), ("iTrans.", "liu2024itransformer", "iTransformer"),
             ("S-Mamba", "wang2025smamba", "S-Mamba"), ("PatchTST", "nie2023patchtst", "PatchTST"),
             ("DLinear", "zeng2023dlinear", "DLinear")]
# (group, [(letter, name in Table 2, label of the runs)])
GROUPS = [
    ("Anchor", [("a", "w/o closed form", "abl_a"), ("b", "trainable anchor", "abl_b"), ("c", "daily cycle", DAY),
                ("d", "w/o cycle", "abl_d")]),
    ("Neighbours", [("e", "w/o mixer", "abl_e"), ("f", "w/o transfer", "abl_f"), ("o", "w/o neighbours", "abl_o"),
                    ("i", "random neighbours", "abl_i"), ("j", "$+$ attention over all", GLOBAL)]),
    ("Lags", [("g", "w/o lag embeddings", "abl_g"), ("h", "transfer at lag 0", "abl_h"), ("q", "$\\Lcal_{\\mathrm{lag}}$ at lag 0", "abl_q"),
              ("r", "transfer at $d_{ij}$ only", "abl_r"), ("m", "w/o $\\Lcal_{\\mathrm{lag}}$", "abl_m"),
              ("p", "w/o lags and $\\Lcal_{\\mathrm{lag}}$", "abl_p")]),
    ("Shrinkage and objective", [("k", "w/o shrinkage", NO_SHRINK), ("l", "MSE instead of $\\Lcal_F$", "abl_l"),
                                 ("n", "w/o supervision of $\\hat{Y}^0$", "abl_n")]),
]
VARIANTS = [v for _, items in GROUPS for v in items]
NR = "--"


def tsv(name):
    with open(os.path.join(HERE, name), newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def with_rules(row):
    """False for a run on Weather without both data rules of the configuration, which does not count"""
    args = json.loads(row["args"])
    return row["dataset"] != "Weather" or (args.get("fill_sentinel", 0) == 1 and args.get("clock_phase", 0) == 1)


def load(label, name, rules=True):
    """{(dataset, horizon): row} of a label: seed 2021, joint training, on the GPU, the last row of every setting; rules:
    only runs that count (with_rules)"""
    out = {}
    for row in tsv(name):
        if row["des"] == label and row["seed"] == "2021" and row["dn_train"] == "joint" and row["device"] == "cuda" \
                and (not rules or with_rules(row)):
            out[(row["dataset"], int(row["pred_len"]))] = row
    missing = [s for s in SETTINGS if s not in out]
    if missing:
        raise SystemExit("{}: no run of {} of the 52 settings, e.g. {}".format(label, len(missing), missing[:3]))
    return out


RUNS = {label: load(label, "results_gpu_v4.tsv") for label in (OURS, DAY, GLOBAL)}
RUNS.update({label: load(label, "results_gpu_v5.tsv") for _, _, label in VARIANTS if label.startswith("abl_")})
KAPPA = {(r["dataset"], int(r["pred_len"]), float(r["kappa"])): r for r in tsv("kappa_v4.tsv")}
KAPPAS = sorted({k for _, _, k in KAPPA})
for (_d, _h) in SETTINGS:                                      # the checkpoints scored again are those of the runs v4
    for _key, _name in (("val_mse", "val_mse"), ("test_mse", "mse")):
        if abs(float(KAPPA[(_d, _h, 15.0)][_key]) / float(RUNS[OURS][(_d, _h)][_name]) - 1) > 1e-4:
            raise SystemExit("kappa_v4.tsv: {} {} is not the run v4".format(_d, _h))
RUNS[NO_SHRINK] = {(d, h): {"val_mse": KAPPA[(d, h, 0.0)]["val_mse"], "mse": KAPPA[(d, h, 0.0)]["test_mse"]} for d, h in SETTINGS}


def value(label, d, h, key):
    return float(RUNS[label][(d, h)][key])


def mean_h(label, d, key):
    """the mean over the four horizons of a dataset"""
    return statistics.fmean(value(label, d, h, key) for h in HOR[d])


def relative(new, base, key="val_mse", base_key=None):
    """{setting: the relative change of key of new against base_key (default key) of base, %}"""
    return {(d, h): 100 * (value(new, d, h, key) / value(base, d, h, base_key or key) - 1) for d, h in SETTINGS}


def by_dataset(changes):
    """{dataset: the mean over its horizons}"""
    return {d: statistics.fmean(changes[(d, h)] for h in HOR[d]) for d in DATASETS}


def mean_se(changes):
    """(the mean over the settings, its standard error over the dataset means, the settings below 0)"""
    per = list(by_dataset(changes).values())
    return statistics.fmean(changes.values()), statistics.stdev(per) / math.sqrt(len(per)), sum(v < 0 for v in changes.values())


def f3(x):
    return "{:.3f}".format(x)


def signed(x, digits=1):
    """a signed change; 0 without a sign where it rounds to zero"""
    if round(x, digits) == 0:
        return "{:.{}f}".format(0, digits)
    return "{:+.{}f}".format(x, digits).replace("-", "$-$")


def with_se(x, se):
    return signed(x) + "\\,{\\scriptsize$\\pm$" + "{:.1f}".format(se) + "}"


def mark(cells):
    """bold the lowest printed values, underline the second lowest; None: no value"""
    numbers = sorted({float(c) for c in cells if c is not None})
    best, second = numbers[0], (numbers[1] if len(numbers) > 1 else None)
    out = []
    for c in cells:
        if c is None:
            out.append(NR)
        elif float(c) == best:
            out.append("\\textbf{" + c + "}")
        elif second is not None and float(c) == second:
            out.append("\\underline{" + c + "}")
        else:
            out.append(c)
    return out


def write(path, lines):
    with open(os.path.join(ROOT, path), "w") as f:
        f.write("\n".join(lines) + "\n")


def comment(what):
    return "% {}, written by tables/src/make_tables.py".format(what)


# ---------------------------------------------------------------- Table 1: averages over the four horizons
def standing(label):
    """the first places (MSE, MAE) of every model with label as DLTNet, and its rank per dataset and metric:
    ([[mse, mae] per model], [(dataset, metric, rank, models with a result)])"""
    firsts, ranks = [[0, 0] for _ in range(1 + len(BASELINES))], []
    for d in DATASETS:
        for i, metric in enumerate(("mse", "mae")):
            cells = [f3(mean_h(label, d, metric))]
            for _, _, key in BASELINES:
                rep = REPORTED[key][3].get(d)
                cells.append(f3(rep[i]) if rep is not None else None)
            best = min(float(c) for c in cells if c is not None)
            for j, c in enumerate(cells):
                if c is not None and float(c) == best:
                    firsts[j][i] += 1
            ranks.append((d, metric, 1 + sum(1 for c in cells[1:] if c is not None and float(c) < float(cells[0])), sum(c is not None for c in cells)))
    return firsts, ranks


def main_table():
    names = ["\\model{}"] + [b[0] for b in BASELINES]
    cites = ["(Ours)"] + ["\\citeyearpar{{{}}}".format(b[1]) for b in BASELINES]
    n = len(names)
    lines = [comment("Table 1") + ": test MSE and MAE averaged over the four horizons (look-back 96).",
             "\\begin{table*}[t]",
             "\\caption{Long-term forecasting results, averaged over the four horizons (96, 192, 336 and 720 steps; PEMS: 12, 24,",
             "48 and 96), with a look-back of $T = 96$. Lower is better; the best result is in \\textbf{bold} and the second",
             "\\underline{underlined}; --: not reported by the source. \\model{} uses one configuration on all datasets (one run,",
             "seed 2021); the baseline results are those reported in the sources of \\cref{app:baselines}, with the settings and",
             "tuning budgets of those sources. Results per horizon are in \\cref{tab:full-a,tab:full-b}.}",
             "\\label{tab:main}",
             "\\centering",
             "\\setlength{\\tabcolsep}{2.2pt}",
             "\\resizebox{\\textwidth}{!}{%",
             "\\begin{tabular}{l" + "cc" * n + "}",
             "\\toprule",
             "Model & " + " & ".join("\\multicolumn{{2}}{{c}}{{{}}}".format(m) for m in names) + " \\\\",
             " & " + " & ".join("\\multicolumn{{2}}{{c}}{{{}}}".format(c) for c in cites) + " \\\\",
             " ".join("\\cmidrule(lr){{{}-{}}}".format(2 + 2 * i, 3 + 2 * i) for i in range(n)),
             "Metric & " + " & ".join(["MSE & MAE"] * n) + " \\\\",
             "\\midrule"]
    for d in DATASETS:
        cols = []
        for i, metric in enumerate(("mse", "mae")):
            reported = [REPORTED[key][3].get(d) for _, _, key in BASELINES]
            cols.append(mark([f3(mean_h(OURS, d, metric))] + [f3(r[i]) if r is not None else None for r in reported]))
        lines.append(d + " & " + " & ".join("{} & {}".format(a, b) for a, b in zip(*cols)) + " \\\\")
    firsts, _ = standing(OURS)
    lines += ["\\midrule",
              "$1^{\\text{st}}$ count & " + " & ".join("{} & {}".format(a, b) for a, b in firsts) + " \\\\",
              "\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    write("tables/main_results.tex", lines)


# ---------------------------------------------------------------- the results at every horizon
FULL = [("\\model{}", OURS), ("(f) w/o transfer", "abl_f"), ("(o) w/o neighbours", "abl_o")]


def full(name, label, datasets, caption):
    n = len(FULL)
    rows = [comment(name) + ": test MSE and MAE at every horizon.",
            "\\begin{table}[!ht]",
            "\\caption{" + caption + "}",
            "\\label{" + label + "}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{ll" + "cc" * n + "}",
            "\\toprule",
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
                cols.append(["\\textbf{" + c + "}" if float(c) == min(float(x) for x in cells) else c for c in cells])
            rows.append("{} & {} & {} \\\\".format(first, h, " & ".join("{} & {}".format(a, b) for a, b in zip(*cols))))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/" + name + ".tex", rows)


# ---------------------------------------------------------------- Table 2: ablation
FEW = [d for d in DATASETS if d.startswith("ETT") or d == "Exchange"]            # 7 or 8 variables: every other one is a neighbour
MANY = [d for d in DATASETS if d not in FEW]                                     # 21 to 883 variables


def group_mean(changes, datasets):
    return statistics.fmean(changes[(d, h)] for d in datasets for h in HOR[d])


def ablation():
    rows = [comment("Table 2") + ": the mean relative changes of the validation and of the test MSE",
            "% against DLTNet over the 52 settings, with their standard error over the datasets, and over the datasets with few and",
            "% with many variables; the options of every variant are in tab:ablation-options of the appendix.",
            "\\begin{table}[t]",
            "\\caption{Ablation. Mean relative change of the validation and of the test MSE against \\model{} (\\%; positive: the",
            "variant is worse) over all 52 settings, $\\pm$ its standard error over the 13 datasets, and over the datasets with $C",
            "\\le 8$ variables (ETT, Exchange) and $C \\ge 21$ (the other eight). \\Cref{tab:ablation-full} gives every dataset.}",
            "\\label{tab:ablation}",
            "\\centering",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            " & \\multicolumn{2}{c}{All} & \\multicolumn{2}{c}{$C \\le 8$} & \\multicolumn{2}{c}{$C \\ge 21$} \\\\",
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
            "Variant & " + " & ".join(3 * ["\\multicolumn{1}{c}{val.}", "\\multicolumn{1}{c}{test}"]) + " \\\\"]
    for _, items in GROUPS:
        rows.append("\\midrule")
        for tag, name, lab in items:
            changes = [relative(lab, OURS, key) for key in ("val_mse", "mse")]
            cells = [with_se(*mean_se(c)[:2]) for c in changes] + [signed(group_mean(c, ds)) for ds in (FEW, MANY) for c in changes]
            rows.append("({}) {} & {} \\\\".format(tag, name, " & ".join(cells)))
    rows += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("tables/ablation.tex", rows)


def ablation_full():
    n = len(DATASETS)
    head = " & ".join("\\rotatebox{60}{" + d + "}" for d in DATASETS)
    rows = [comment("the ablation by dataset") + ".",
            "\\begin{table}[!ht]",
            "\\caption{The ablation of \\cref{tab:ablation} by dataset: test MSE averaged over the four horizons, and the mean",
            "relative change of the validation MSE against \\model{} over the four horizons (\\%; positive: worse).}",
            "\\label{tab:ablation-full}",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3.2pt}",
            "\\begin{tabular}{l" + "r" * n + "}",
            "\\toprule",
            "Variant & " + head + " \\\\",
            "\\midrule",
            "\\multicolumn{{{}}}{{l}}{{\\textit{{Test MSE}}}} \\\\".format(n + 1),
            "\\model{} & " + " & ".join(f3(mean_h(OURS, d, "mse")) for d in DATASETS) + " \\\\"]
    for tag, name, lab in VARIANTS:
        rows.append("({}) {} & {} \\\\".format(tag, name, " & ".join(f3(mean_h(lab, d, "mse")) for d in DATASETS)))
    rows += ["\\midrule", "\\multicolumn{{{}}}{{l}}{{\\textit{{Change of the validation MSE (\\%)}}}} \\\\".format(n + 1)]
    for tag, name, lab in VARIANTS:
        per = by_dataset(relative(lab, OURS))
        rows.append("({}) {} & {} \\\\".format(tag, name, " & ".join(signed(per[d]) for d in DATASETS)))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/ablation_full.tex", rows)


# ---------------------------------------------------------------- the error by lead time
LEADS = {(r["label"], r["dataset"], int(r["pred_len"]), r["split"], int(r["first"])): r for r in tsv("leads.tsv")}
LEAD_LABELS = (OURS, "abl_o", "abl_p", "abl_f", "abl_h", "abl_r", "abl_q")
BANDS = sorted({(int(r["first"]), max(int(x["last"]) for x in LEADS.values() if x["first"] == r["first"])) for r in LEADS.values()})
for _lab in LEAD_LABELS:                                       # the runs scored by lead time are those of the tables
    for (_d, _h) in SETTINGS:
        if abs(float(LEADS[(_lab, _d, _h, "test", 1)]["test_mse"]) / value(_lab, _d, _h, "mse") - 1) > 1e-6:
            raise SystemExit("leads.tsv: {} {} {} is not the run of the tables".format(_lab, _d, _h))


def band_name(band):
    return str(band[0]) if band[0] == band[1] else "{}--{}".format(*band)


def at_lead(label, first, split="val", key="mse", datasets=DATASETS, base=OURS):
    """{dataset: the change of the error of label against base (%) in the band of the lead time that starts at first, the mean
    over the horizons that reach it}; key mse_led: over the variables with an observed leader only"""
    out = {}
    for d in datasets:
        pairs = [(LEADS.get((label, d, h, split, first)), LEADS.get((base, d, h, split, first))) for h in HOR[d]]
        changes = [100 * (float(a[key]) / float(b[key]) - 1) for a, b in pairs if a and a[key] and b[key]]
        if changes:
            out[d] = statistics.fmean(changes)
    return out


def spread(per):
    """(the mean over the datasets, its standard error)"""
    return statistics.fmean(per.values()), statistics.stdev(per.values()) / math.sqrt(len(per))


def led_share(first):
    """the share of the errors of a band that belong to a variable with an observed leader (%), the mean over the datasets"""
    per = {d: [float(LEADS[(OURS, d, h, "val", first)]["led"]) for h in HOR[d] if (OURS, d, h, "val", first) in LEADS] for d in DATASETS}
    return 100 * statistics.fmean(statistics.fmean(v) for v in per.values() if v)


# (column, label, base): the last isolates the lag of the transfer, one tap per pair at its peak lag or at lag 0
LEAD_COLUMNS = (("(o)", "abl_o", OURS), ("(h)", "abl_h", OURS), ("(q)", "abl_q", OURS), ("(r) vs.\\ (h)", "abl_r", "abl_h"))


def leads():
    names = " & ".join("\\multicolumn{1}{c}{" + t + "}" for t, _, _ in LEAD_COLUMNS)
    rows = [comment("the error by lead time") + " from leads.tsv.",
            "\\begin{table}[!ht]",
            "\\caption{The error by lead time $h$: mean relative change of the MSE (\\%, $\\pm$ its standard error over the datasets)",
            "against \\model{} without the neighbours (o), with the transfer at lag 0 (h) and with the loss at lag 0 (q), and of one",
            "tap per pair at its peak lag (r) against one at lag 0 (h); positive: worse. Left: all variables of the eight datasets with",
            "$C \\ge 21$ (\\cref{fig:analysis}c; beyond 96 steps the four without PEMS). Right: the led variables, those with a",
            "neighbour whose peak lag is at least $h$, so that its move has been observed, on the datasets that have them, and their",
            "share of the errors at $h$, the mean over the datasets.}",
            "\\label{tab:leads}",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular}{l" + "r" * 9 + "}",
            "\\toprule",
            " & \\multicolumn{4}{c}{All variables, $C \\ge 21$} & \\multicolumn{5}{c}{Led variables} \\\\",
            "\\cmidrule(lr){2-5} \\cmidrule(lr){6-10}",
            "$h$ & " + names + " & Share & " + names + " \\\\"]
    for split, what in (("val", "Validation MSE"), ("test", "Test MSE")):
        rows += ["\\midrule", "\\multicolumn{{10}}{{l}}{{\\textit{{{}}}}} \\\\".format(what)]
        for band in BANDS:
            share = led_share(band[0])
            cells = [with_se(*spread(at_lead(lab, band[0], split, "mse", MANY, base))) for _, lab, base in LEAD_COLUMNS]
            led = [with_se(*spread(at_lead(lab, band[0], split, "mse_led", base=base))) if share > 0 else NR for _, lab, base in LEAD_COLUMNS]
            rows.append("{} & {} & {} & {} \\\\".format(band_name(band), " & ".join(cells), "{:.0f}\\%".format(share), " & ".join(led)))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/leads.tex", rows)


# ---------------------------------------------------------------- Table 3 and its appendix: the cost
COST = {(r["label"], r["dataset"], int(r["n_vars"]), int(r["batch_size"])): r for r in tsv("efficiency.tsv")}
COST_ROWS = [("\\model{} ($k = 8$)", "dltnet"), ("(j) $+$ attention over all", "global"), ("all variables as neighbours", "dense"),
             ("(o) w/o neighbours", "ci")]
SCALING = {"PEMS07": (100, 200, 400, 883), "Traffic": (100, 200, 400, 862)}


def cost_rows(dataset):
    """the rows of the cost by the number of variables of a dataset: ms per training step, then GB at its peak"""
    out = []
    for name, label in COST_ROWS:
        runs = [COST[(label, dataset, c, 32)] for c in SCALING[dataset]]
        times = ["{:.1f}".format(float(r["train_ms"])) if r["status"] == "ok" else "OOM" for r in runs]
        memory = ["{:.2f}".format(float(r["train_mb"]) / 1024) if r["status"] == "ok" else "OOM" for r in runs]
        out.append("{} & {} \\\\".format(name, " & ".join(times + memory)))
    return out


def efficiency():
    rows = [comment("Table 3") + " from efficiency.tsv.",
            "\\begin{table}[t]",
            "\\caption{Cost in training by the number of variables $C$: PEMS07 with its first 100, 200 and 400 variables and with",
            "all 883, at $H = 96$ and a batch of 32 on one RTX 4090 (24 GB, FP32; OOM: out of memory). The mean time of a step over",
            "100 steps, and the peak memory. \\Cref{tab:efficiency-full} gives Traffic and other settings.}",
            "\\label{tab:efficiency}",
            "\\centering",
            "\\setlength{\\tabcolsep}{2.8pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            " & \\multicolumn{4}{c}{Time per step (ms)} & \\multicolumn{4}{c}{Peak memory (GB)} \\\\",
            "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
            "$C$ & " + " & ".join(2 * [str(c) for c in SCALING["PEMS07"]]) + " \\\\",
            "\\midrule"] + cost_rows("PEMS07") + ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("tables/efficiency.tex", rows)


def efficiency_full():
    rows = [comment("the cost, second part") + " from efficiency.tsv.",
            "\\begin{table}[!ht]",
            "\\caption{Cost, continued. Top: Traffic with its first 100, 200 and 400 variables and with all 862, as in",
            "\\cref{tab:efficiency}. Bottom: \\model{} at a batch of 16, the protocol of a benchmark framework (10 epochs, seed",
            "2023): parameters, those that are trained, the time of a training step and of the forward pass of a test batch, the peak",
            "memory in training, and the test MSE of that run.}",
            "\\label{tab:efficiency-full}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            " & \\multicolumn{4}{c}{Time per step (ms)} & \\multicolumn{4}{c}{Peak memory (GB)} \\\\",
            "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
            "Traffic, $C$ & " + " & ".join(2 * [str(c) for c in SCALING["Traffic"]]) + " \\\\",
            "\\midrule"] + cost_rows("Traffic") + [
            "\\bottomrule", "\\end{tabular}", "", "\\vspace{0.8em}",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            "Batch 16 & $C$ & $H$ & Parameters & Trained & Step (ms) & Test batch (ms) & Memory (GB) & Test MSE \\\\",
            "\\midrule"]
    for (label, d, c, batch), r in COST.items():
        if batch == 16:
            rows.append("{} & {} & {} & {:.2f}M & {:.2f}M & {:.1f} & {:.1f} & {:.2f} & {} \\\\".format(
                d, c, r["pred_len"], float(r["params"]) / 1e6, float(r["trainable"]) / 1e6, float(r["train_ms"]), float(r["infer_ms"]),
                float(r["train_mb"]) / 1024, f3(float(r["mse"]))))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/efficiency_full.tex", rows)


# ---------------------------------------------------------------- the curve of kappa
def kappa_change(kappa, key):
    return {(d, h): 100 * (float(KAPPA[(d, h, kappa)][key]) / float(KAPPA[(d, h, 0.0)][key]) - 1) for d, h in SETTINGS}


def kappa_table():
    shown = [k for k in KAPPAS if k > 0]
    rows = [comment("the curve of kappa") + " from kappa_v4.tsv.",
            "\\begin{table}[!ht]",
            "\\caption{The shrinkage constant $\\kappa$ of \\cref{eq:shrink}: mean relative change of the MSE against no shrinkage",
            "($\\kappa = 0$) over the 52 settings (\\%), and the number of settings with a lower MSE. The checkpoints are those of",
            "\\model{}, chosen with $\\kappa = 15$, and are only scored again.}",
            "\\label{tab:kappa}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{l" + "r" * len(shown) + "}",
            "\\toprule",
            "$\\kappa$ & " + " & ".join("{:g}".format(k) for k in shown) + " \\\\",
            "\\midrule"]
    for name, key in (("Validation", "val_mse"), ("Test", "test_mse")):
        stats = [mean_se(kappa_change(k, key)) for k in shown]
        rows.append("{} & {} \\\\".format(name, " & ".join(signed(m, 2) for m, _, _ in stats)))
        rows.append("\\quad settings with a lower MSE & {} \\\\".format(" & ".join(str(n) for _, _, n in stats)))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/kappa.tex", rows)


# ---------------------------------------------------------------- the attention of the mixer
BUCKETS = ("lag0", "lag1", "lag2_3", "lag4_7", "lag8_15", "lag16_31", "lag32_48")


def attention_means():
    """{dataset: the mean over the horizons of the attention on the variable itself, on the neighbours that peak at lag 0 and
    at a positive lag and on the core, the share of the pairs with a positive peak lag, and the weight of one lagged
    neighbour relative to one at lag 0 (None below 1% of lagged pairs)}"""
    rows, out = tsv("attention_v4.tsv"), {}
    for d in DATASETS:
        mine = [r for r in rows if r["dataset"] == d]
        if sorted(int(r["pred_len"]) for r in mine) != HOR[d]:
            raise SystemExit("attention_v4.tsv: the horizons of {} are incomplete".format(d))
        m = {k: statistics.fmean(float(r[k]) for r in mine) for k in ("self", "core") + BUCKETS + tuple("share_" + b for b in BUCKETS)}
        lagged, share = sum(m[b] for b in BUCKETS[1:]), sum(m["share_" + b] for b in BUCKETS[1:])
        out[d] = {"self": m["self"], "lag0": m["lag0"], "lagged": lagged, "core": m["core"], "share": share,
                  "ratio": (lagged / share) / (m["lag0"] / m["share_lag0"]) if share > 0.01 else None}
    return out


ATTENTION = attention_means()


def attention():
    rows = [comment("the attention of the mixer") + " from attention_v4.tsv.",
            "\\begin{table}[!ht]",
            "\\caption{Attention of the mixer on the test windows (\\%), the mean over the horizons, windows, variables, heads and",
            "blocks: on the variable itself, on its neighbours whose peak lag is 0 and above 0, and on the core token. Ratio: the",
            "weight of one lagged neighbour relative to that of one at lag 0. Equal weights would give 10\\% to each of the ten tokens",
            "(12.5\\% on ETT, 11.1\\% on Exchange).}",
            "\\label{tab:attention}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            "Dataset & Itself & Neighbours, lag 0 & Neighbours, lag $> 0$ & Core & Pairs with lag $> 0$ & Ratio \\\\",
            "\\midrule"]
    for d in DATASETS:
        a = ATTENTION[d]
        rows.append("{} & {:.1f} & {:.1f} & {:.1f} & {:.1f} & {:.0f}\\% & {} \\\\".format(
            d, 100 * a["self"], 100 * a["lag0"], 100 * a["lagged"], 100 * a["core"], 100 * a["share"], NR if a["ratio"] is None else "{:.2f}".format(a["ratio"])))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/attention.tex", rows)


# ---------------------------------------------------------------- hyperparameter sensitivity
SENS_DATASETS = ["ETTh1", "ETTm1", "Weather", "ECL", "PEMS08"]
SENS = {(r["dataset"], r["des"]): r for r in tsv("sensitivity.tsv")}
SWEEPS = [("dlt_k", "Neighbours $k$", ("2", "4", "8", "16"), "8"), ("dlt_L", "Largest lag $L$", ("12", "24", "48", "72"), "48"),
          ("d_model", "Width $d$", ("64", "128", "256", "512"), "256"),
          ("learning_rate", "Learning rate", ("0.0005", "0.001", "0.003", "0.01"), "0.003"),
          ("seq_len", "Look-back $T$", ("48", "96", "192", "336", "720"), "96")]


def sens_run(option, v, d):
    """the run of a value on a dataset; k is at most C - 1 = 6 on ETT, where 8 and 16 are the configuration"""
    row = SENS.get((d, "sens_{}_{}".format(option, v)))
    if row is None and option == "dlt_k" and int(v) >= 6 and d.startswith("ETT"):
        row = SENS[(d, "sens_default")]
    return row


def sens_change(option, v, default, key):
    """the mean over the five datasets of the change against the configuration (%), 0 for the configuration"""
    if v == default:
        return 0.0
    return 100 * statistics.fmean(float(sens_run(option, v, d)[key]) / float(SENS[(d, "sens_default")][key]) - 1 for d in SENS_DATASETS)


def sensitivity():
    rows = [comment("hyperparameter sensitivity") + " from sensitivity.tsv.",
            "\\begin{table}[!ht]",
            "\\caption{One hyperparameter at a time at $H = 96$: test MSE, and the mean relative change of the validation and of the",
            "test MSE against the configuration ($^*$) over the five datasets (\\%). $^\\dagger$: the configuration itself, since $k$ is",
            "at most $C - 1$. $T = 48$ runs with $L = 47$.}",
            "\\label{tab:sensitivity}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{ll" + "r" * len(SENS_DATASETS) + "rr}",
            "\\toprule",
            "Option & Value & " + " & ".join(SENS_DATASETS) + " & $\\Delta_{\\mathrm{val}}$ & $\\Delta_{\\mathrm{test}}$ \\\\"]
    for option, name, values, default in SWEEPS:
        rows.append("\\midrule")
        for i, v in enumerate(values):
            cells = []
            for d in SENS_DATASETS:
                row = SENS[(d, "sens_default")] if v == default else sens_run(option, v, d)
                same = v != default and row is SENS[(d, "sens_default")]
                cells.append(f3(float(row["mse"])) + ("$^\\dagger$" if same else ""))
            rows.append("{} & {} & {} & {} & {} \\\\".format(name if i == 0 else "", v + ("$^*$" if v == default else ""), " & ".join(cells),
                                                             *(signed(sens_change(option, v, default, key), 2) for key in ("val_mse", "mse"))))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/sensitivity.tex", rows)


# ---------------------------------------------------------------- robustness
ROBUST = {(r["label"], r["dataset"], int(r["pred_len"]), r["mode"], float(r["level"])): r for r in tsv("robustness.tsv")}
MODES = [("noise", "Noise, $\\sigma$", (0.1, 0.2, 0.3, 0.5)), ("missing", "Missing values, $p$", (0.1, 0.2, 0.3, 0.5)),
         ("outage", "Failed variables, $p$", (0.1, 0.2, 0.3, 0.5)), ("delay", "Delayed clocks, $s$", (1, 2, 4, 8))]


def against_clean(label, mode, level, key="mse", clean="clean_mse"):
    """the mean over the 52 settings of the change of the test MSE against the clean windows (%)"""
    runs = [ROBUST[(label, d, h, mode, float(level))] for d, h in SETTINGS]
    return 100 * statistics.fmean(float(r[key]) / float(r[clean]) - 1 for r in runs)


def against(label, base, mode="clean", level=0.0):
    """the change of the test MSE of label against base on the same perturbed windows (%): {setting: change}"""
    return {(d, h): 100 * (float(ROBUST[(label, d, h, mode, float(level))]["mse"]) / float(ROBUST[(base, d, h, mode, float(level))]["mse"]) - 1)
            for d, h in SETTINGS}


def robustness():
    labels = ((OURS, "\\model{}"), ("abl_o", "(o)"), ("abl_p", "(p)"))
    rows = [comment("robustness") + " from robustness.tsv.",
            "\\begin{table}[!ht]",
            "\\caption{Perturbed test windows, without training again: Gaussian noise of standard deviation $\\sigma$ on the",
            "standardised values; values missing with probability $p$, filled with the last value before them; variables missing for",
            "the whole window with probability $p$, filled with their training mean; the clock of every variable late by 0 to $s$",
            "steps, drawn at random. The targets stay clean. Left: mean relative change of the test MSE against the clean windows over",
            "the 52 settings (\\%), for failed variables also over the variables that did not fail. Right: the test MSE of \\model{}",
            "against that of (o), without the neighbours, and of (p), without the lags and $\\Lcal_{\\mathrm{lag}}$, on the same windows",
            "(\\%; negative: \\model{} is better).}",
            "\\label{tab:robustness}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{llrrrrr}",
            "\\toprule",
            " & & \\multicolumn{3}{c}{Change against clean windows} & \\multicolumn{2}{c}{\\model{} against} \\\\",
            "\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}",
            "Perturbation & Level & " + " & ".join(n for _, n in labels) + " & (o) & (p) \\\\",
            "\\midrule",
            "None & & 0.0 & 0.0 & 0.0 & " + " & ".join(signed(statistics.fmean(against(OURS, b).values())) for b in ("abl_o", "abl_p")) + " \\\\"]
    for mode, name, levels in MODES:
        rows.append("\\midrule")
        for i, v in enumerate(levels):
            cells = [signed(against_clean(lab, mode, v)) for lab, _ in labels]
            pair = [signed(statistics.fmean(against(OURS, b, mode, v).values())) for b in ("abl_o", "abl_p")]
            rows.append("{} & {} & {} \\\\".format(name if i == 0 else "", v, " & ".join(cells + pair)))
        if mode == "outage":
            for i, v in enumerate(levels):
                cells = [signed(against_clean(lab, mode, v, "mse_kept", "clean_kept")) for lab, _ in labels]
                rows.append("{} & {} & {} & & \\\\".format("\\quad the other variables" if i == 0 else "", v, " & ".join(cells)))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/robustness.tex", rows)


# ---------------------------------------------------------------- neighbours, cycles and corrections per dataset
NB = {r["dataset"]: r for r in tsv("neighbours.tsv")}
CYCLE_ANCHOR = by_dataset(relative(OURS, DAY, "anchor_val_mse"))               # the shrunk week against the day: the anchor alone
CYCLE_MODEL = by_dataset(relative(OURS, DAY))                                  # the same, the trained model
CORRECTIONS = by_dataset(relative(OURS, OURS, "val_mse", "anchor_val_mse"))    # the trained model against its anchor
NEIGHBOURS = by_dataset(relative("abl_o", OURS))                               # without the neighbours
LAGS = by_dataset(relative("abl_p", OURS))                                     # without the lags and the lag-aligned loss


def datastats():
    rows = [comment("neighbours, cycles and corrections by dataset") + " from neighbours.tsv (scripts/neighbour_check.py of",
            "% the code) and the validation MSE of the runs.",
            "\\begin{table}[!ht]",
            "\\caption{Neighbours, cycle and corrections per dataset. Lag $> 0$: share of the selected pairs whose peak lag is",
            "above 0; Lag: the mean peak lag of all selected pairs, in minutes; $|\\rho|$: mean absolute cross-correlation of the",
            "differences of the selected pairs at their peak lag; $b_i$: median (quartiles) over the variables of the weekly",
            "share of \\cref{eq:cycle}. The last five columns are mean relative changes of the validation MSE over the four",
            "horizons (\\%): the shrunk weekly cycle against the daily cycle, for the anchor alone and for the trained model; the",
            "trained model against its anchor; and the variants without the neighbours (o) and without the lags and",
            "$\\Lcal_{\\mathrm{lag}}$ (p) against \\model{} (\\cref{fig:analysis}b).}",
            "\\label{tab:datastats}",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4.5pt}",
            "\\begin{tabular}{lrrrrrlrrrrr}",
            "\\toprule",
            " & & & \\multicolumn{3}{c}{Neighbours} & & \\multicolumn{2}{c}{Week vs.\\ day} & Model vs. & \\multicolumn{2}{c}{Without} \\\\",
            "\\cmidrule(lr){4-6} \\cmidrule(lr){8-9} \\cmidrule(lr){11-12}",
            "Dataset & $C$ & Step (min) & Lag $> 0$ & Lag (min) & $|\\rho|$ & $b_i$ & Anchor & Model & anchor & neighb. & lags \\\\",
            "\\midrule"]
    for d in DATASETS:
        r = NB[d]
        rows.append("{} & {} & {} & {:.0f}\\% & {:.0f} & {:.2f} & {:.2f} ({:.2f}--{:.2f}) & {} \\\\".format(
            d, r["variables"], r["minutes"], 100 * float(r["nonzero"]), float(r["lag_minutes"]), float(r["ccf"]), float(r["b_median"]),
            float(r["b_q1"]), float(r["b_q3"]), " & ".join(signed(x[d]) for x in (CYCLE_ANCHOR, CYCLE_MODEL, CORRECTIONS, NEIGHBOURS, LAGS))))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/datastats.tex", rows)


# ---------------------------------------------------------------- Figure 2
LAG_CLASSES = [("0", ("lag0",), "lagzero"), ("1", ("lag1",), "lagone"), ("2--7", ("lag2_3", "lag4_7"), "lagshort"),
               ("8--48", ("lag8_15", "lag16_31", "lag32_48"), "laglong")]
COLOURS = {"lagzero": "D9D9D9", "lagone": "84B9F3", "lagshort": "257DE0", "laglong": "0F4A96",   # grey, blue 250/450/650
           "seriesone": "257DE0", "seriestwo": "F47230", "seriesthree": "00B894", "seriesfour": "6A4CE2",
           "ink": "666666", "grid": "E7E7E7", "axis": "C2C2C2"}


def coords(values):
    return " ".join("({:.2f},{})".format(v, d) for d, v in values.items())


def by_dataset_panel(letter, left, title, pair, names, colours, step):
    """a panel of grouped bars: two changes of the validation MSE per dataset, the first above the second (the last plot of a
    reversed axis lies on top, so the plots and the legend run backwards)"""
    values = [v for part in pair for v in part.values()]
    lo, hi = step * math.floor(min(values) / step), step * math.ceil(max(values) / step)
    lines = ["    \\begin{axis}[dltpanel, name=p" + letter + ", at={(" + left + ".east)}, anchor=west, xshift=0.6cm, yticklabels={}, xbar,",
             "      bar width=2.2pt, xmin={}, xmax={}, xlabel={{validation MSE change (\\%)}}, ymajorgrids, reverse legend,".format(lo, hi),
             "      title={(" + letter + ") " + title + "}, legend image code/.code={\\draw[#1] (0cm,-0.07cm) rectangle (0.22cm,0.07cm);}]",
             "      \\draw[axis, line width=0.6pt] ({axis cs:0,ETTh1} |- {rel axis cs:0,0}) -- ({axis cs:0,ETTh1} |- {rel axis cs:0,1});"]
    lines += ["      \\addplot[fill=" + c + ", draw=" + c + ", line width=0.1pt] coordinates {" + coords(part) + "};"
              for part, c in reversed(list(zip(pair, colours)))]
    return lines + ["      \\legend{" + ", ".join(reversed(names)) + "}", "    \\end{axis}"]


# (label, name, colour, mark) of the variants that Figure 2c follows over the lead time
LEAD_LINES = (("abl_o", "(o) w/o neighbours", "seriesthree", "*"), ("abl_h", "(h) transfer at lag 0", "seriestwo", "square*"),
              ("abl_q", "(q) $\\Lcal_{\\mathrm{lag}}$ at lag 0", "seriesone", "triangle*"))


def by_lead_panel(letter, left, title):
    """a panel of lines: the change of the validation MSE by lead time on the datasets with many variables, with its standard error"""
    shown = [b for b in BANDS if b[1] <= 96]
    lines = ["    \\begin{axis}[dltaxes, name=p" + letter + ", at={(" + left + ".east)}, anchor=west, xshift=1.05cm, width=0.36\\textwidth,",
             "      xmin=0.6, xmax={}.4, ymin=-3, ymax=15, ytick={{0,5,10,15}}, xtick={{1,...,{}}}, ymajorgrids,".format(len(shown), len(shown)),
             "      xticklabels={" + ",".join(band_name(b) for b in shown) + "}, x tick label style={rotate=45, anchor=north east, inner sep=1pt},",
             "      xlabel={lead time $h$ (steps)}, ylabel={validation MSE change (\\%)}, ylabel shift=-4pt, title={(" + letter + ") " + title + "},",
             "      legend columns=1, legend style={at={(0.01,1.0)}, anchor=north west, font=\\scriptsize, draw=none, fill=none, text=ink, row sep=-1.5pt}]",
             "      \\draw[axis, line width=0.6pt] ({rel axis cs:0,0} |- {axis cs:1,0}) -- ({rel axis cs:1,0} |- {axis cs:1,0});"]
    for label, _, colour, mark in LEAD_LINES:
        stats = [spread(at_lead(label, b[0], "val", "mse", MANY)) for b in shown]
        lines.append("      \\addplot[draw={0}, line width=0.9pt, mark={1}, mark size=1.5pt, mark options={{fill={0}, draw=white, line width=0.3pt}},".format(colour, mark))
        lines.append("        error bars/.cd, y dir=both, y explicit, error mark=none, error bar style={{draw={}, line width=0.5pt}}]".format(colour))
        lines.append("        coordinates {" + " ".join("({},{:.2f}) +- (0,{:.2f})".format(i + 1, m, se) for i, (m, se) in enumerate(stats)) + "};")
    return lines + ["      \\legend{" + ", ".join(n for _, n, _, _ in LEAD_LINES) + "}", "    \\end{axis}"]


def figure():
    ys = ",".join(DATASETS)
    lines = ["% Figure 2, written by tables/src/make_tables.py from neighbours.tsv, results_gpu_v4.tsv, results_gpu_v5.tsv and leads.tsv;",
             "% the values of (b) are also in Table tab:datastats and those of (c) in Table tab:leads of the appendix.",
             "\\begin{figure*}[t]",
             "  \\centering"]
    lines += ["  \\definecolor{{{}}}{{HTML}}{{{}}}".format(k, v) for k, v in COLOURS.items()]
    lines += ["  \\pgfplotsset{dltaxes/.style={height=5.2cm,",
              "    tick label style={font=\\scriptsize, color=ink}, label style={font=\\scriptsize, color=ink},",
              "    title style={font=\\footnotesize}, axis line style={axis}, tick style={draw=none}, major grid style={draw=grid, line width=0.4pt},",
              "    axis x line*=bottom, axis y line*=left, y axis line style={draw=none}, legend cell align=left}}",
              "  \\pgfplotsset{dltpanel/.style={dltaxes, width=0.33\\textwidth, y dir=reverse, xmajorgrids,",
              "    symbolic y coords={" + ys + "}, ytick=data, enlarge y limits=0.05,",
              "    legend columns=2, legend style={at={(0.5,-0.2)}, anchor=north, font=\\scriptsize, draw=none, fill=none, text=ink, column sep=3pt}}}",
              "  \\begin{tikzpicture}",
              "    \\begin{axis}[dltpanel, name=pa, xbar stacked, bar width=5pt, xmin=0, xmax=100,",
              "      xlabel={selected pairs (\\%)}, title={(a) Peak lag (steps)}]"]
    for name, keys, colour in LAG_CLASSES:
        values = {d: 100 * sum(float(NB[d][k]) for k in keys) for d in DATASETS}
        lines.append("      \\addplot[fill={}, draw=white, line width=0.5pt] coordinates {{{}}};".format(colour, coords(values)))
    lines += ["      \\legend{" + ",".join("lag " + n for n, _, _ in LAG_CLASSES) + "}", "    \\end{axis}"]
    lines += by_dataset_panel("b", "pa", "Without neighbours or lags", (NEIGHBOURS, LAGS),
                              ("(o) w/o neighbours", "(p) w/o lags{,} $\\Lcal_{\\mathrm{lag}}$"), ("seriesthree", "seriesfour"), 5)
    lines += by_lead_panel("c", "pb", "By lead time, $C \\ge 21$")
    lines += ["  \\end{tikzpicture}",
              "  \\caption{What the neighbours and their lags do. (a) Peak lag, in steps, of the selected neighbour pairs (\\cref{eq:ccf});",
              "  one step is 5 minutes on PEMS, 10 on Weather and Solar, 15 on ETTm, an hour on ETTh, ECL and Traffic and a day on",
              "  Exchange. (b) Mean change of the validation MSE over the four horizons when \\model{} loses its neighbours, variant (o) of",
              "  \\cref{tab:ablation}, or their lags together with the loss that uses them, variant (p); the rows are those of (a), the",
              "  values in \\cref{tab:datastats}. (c) The change by lead time on the eight datasets with at least 21 variables, the mean over",
              "  them $\\pm$ its standard error, without the neighbours (o) and with the lags of the transfer (h) or of the loss (q) set to",
              "  zero (\\cref{tab:leads}). Positive: the part helps.}",
              "  \\label{fig:analysis}",
              "\\end{figure*}"]
    write("figures/analysis.tex", lines)


# ---------------------------------------------------------------- the numbers the text quotes
def show(name, stats, unit="%"):
    m, se, lower = stats
    return "{} {:+.2f}{} (se {:.2f}; lower on {} of 52)".format(name, m, unit, se, lower)


def report():
    for label, name in ((OURS, "DLTNet"), ("abl_f", "(f), without the transfer")):
        firsts, ranks = standing(label)
        print("Table 1 with {}: first places (MSE, MAE): {}".format(name, ", ".join("{} {}/{}".format(m, a, b) for m, (a, b) in zip(
            ["DLTNet"] + [x[0] for x in BASELINES], firsts))))
        for metric in ("mse", "mae"):
            rs = [(d, r, n) for d, m, r, n in ranks if m == metric]
            print("  rank by {} (of the models with a result): {}; mean {:.2f}".format(
                metric, ", ".join("{} {}/{}".format(d, r, n) for d, r, n in rs), statistics.fmean(r for _, r, _ in rs)))
        best = {d: min(REPORTED[key][3][d][0] for _, _, key in BASELINES if REPORTED[key][3].get(d) is not None) for d in DATASETS}
        print("  MSE against the best baseline: " + ", ".join("{} {:+.1f}%".format(d, 100 * (mean_h(label, d, "mse") / best[d] - 1)) for d in DATASETS))
    for tag, name, label in VARIANTS:
        parts = []
        for key, what in (("val_mse", "validation"), ("mse", "test")):
            changes = relative(label, OURS, key)
            parts.append("{}, few variables {:+.2f}, many {:+.2f} (lower on {} of 32): {}".format(
                show(what, mean_se(changes)), group_mean(changes, FEW), group_mean(changes, MANY), sum(changes[(d, h)] < 0 for d in MANY for h in HOR[d]),
                ", ".join("{} {:+.1f}".format(d, v) for d, v in by_dataset(changes).items())))
        print("({}) {} against DLTNet: {}".format(tag, name, "; ".join(parts)))
    same = [s for s in SETTINGS if s[0] in FEW]                                      # random neighbours are the same neighbours
    for key in ("val_mse", "mse"):
        changes = relative("abl_i", OURS, key)
        rerun, rest = [changes[s] for s in same], [changes[s] for s in SETTINGS if s not in same]
        print("(i) {}: a rerun on ETT and Exchange, mean {:+.2f}%, |change| median {:.2f}%, sd {:.2f}; the other 8 datasets {:+.2f}% (lower on {} of 32)".format(
            key, statistics.fmean(rerun), statistics.median(map(abs, rerun)), statistics.stdev(rerun), statistics.fmean(rest), sum(v < 0 for v in rest)))
    print("trained model against its anchor: " + show("validation", mean_se(relative(OURS, OURS, "val_mse", "anchor_val_mse")))
          + "; by dataset " + ", ".join("{} {:+.1f}".format(d, v) for d, v in CORRECTIONS.items()))
    print("the settings above their anchor: " + ", ".join("{} {} {:+.1f}%".format(*s, v) for s, v in relative(OURS, OURS, "val_mse", "anchor_val_mse").items() if v > 0))
    for k in KAPPAS[1:]:
        print("kappa {:g} against 0: {}; {}".format(k, show("validation", mean_se(kappa_change(k, "val_mse"))), show("test", mean_se(kappa_change(k, "test_mse")))))
    print("attention: " + "; ".join("{} itself {:.1f}, neighbours {:.1f} + {:.1f}, core {:.1f}, ratio {}".format(
        d, *(100 * a[k] for k in ("self", "lag0", "lagged", "core")), "-" if a["ratio"] is None else "{:.2f}".format(a["ratio"])) for d, a in ATTENTION.items()))
    for mode, _, levels in MODES:
        print("robustness, {}: ".format(mode) + "; ".join("{} clean -> v4 {:+.1f}, o {:+.1f}, p {:+.1f}, v4 against o {:+.1f} (lower on {})".format(
            v, *(against_clean(lab, mode, v) for lab in (OURS, "abl_o", "abl_p")), statistics.fmean(against(OURS, "abl_o", mode, v).values()),
            sum(x < 0 for x in against(OURS, "abl_o", mode, v).values())) for v in levels))
    print("robustness, clean: v4 against o {:+.2f}%, against p {:+.2f}%".format(*(statistics.fmean(against(OURS, b).values()) for b in ("abl_o", "abl_p"))))
    first = load("", "results_gpu_v3.tsv", rules=False)                             # both on Weather as the file is
    second = load("v3", "results_gpu_v3b.tsv", rules=False)
    var = {s: abs(float(second[s]["mse"]) / float(first[s]["mse"]) - 1) * 100 for s in SETTINGS}
    top = max(var, key=var.get)
    print("two runs of the third version, |test MSE change| per setting: median {:.2f}%, mean {:.2f}%, largest {:.2f}% ({} {})".format(
        statistics.median(var.values()), statistics.fmean(var.values()), var[top], *top))
    print("training time of the 52 settings: {:.2f} h; mean epochs {:.1f}; parameters at the first horizon: {}".format(
        sum(value(OURS, d, h, "train_secs") for d, h in SETTINGS) / 3600, statistics.fmean(value(OURS, d, h, "epochs") for d, h in SETTINGS),
        ", ".join("{} {:.2f}M".format(d, value(OURS, d, HOR[d][-1] if d.startswith("PEMS") else 96, "n_params") / 1e6) for d in ("Traffic", "PEMS07"))))


def main():
    main_table()
    full("full_a", "tab:full-a", DATASETS[:8],
         "Test results of \\model{} and of the variants (f) and (o) of \\cref{tab:ablation} at every horizon on ETT, "
         "Weather, ECL, Traffic and Exchange (look-back 96; lower is better; the lowest of the three in \\textbf{bold}). "
         "Avg.: the mean over the four horizons, as in \\cref{tab:main}.")
    full("full_b", "tab:full-b", DATASETS[8:],
         "Test results of \\model{} and of the variants (f) and (o) at every horizon on Solar and PEMS (look-back 96; "
         "lower is better; the lowest of the three in \\textbf{bold}). Avg.: the mean over the four horizons, as in "
         "\\cref{tab:main}.")
    for make in (ablation, ablation_full, leads, efficiency, efficiency_full, kappa_table, attention, sensitivity, robustness, datastats, figure):
        make()
    report()
    print("written")


if __name__ == "__main__":
    main()
