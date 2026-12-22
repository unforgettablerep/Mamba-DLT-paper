"""Writes the result tables and the analysis figure of the DLTNet paper from the runs, and prints the numbers the text
quotes.

    python3 tables/src/make_tables.py            (from the root of the repository, or from anywhere)

Reads, in tables/src:
- results_gpu_v4.tsv: the GPU runs, a copy of results_gpu_v4.tsv of the code repository (unforgettablerep/Mamba-DLT;
  the runs of code eaa137f, seed 2021, look-back 96). Label v4: the configuration of the paper; day: the daily cycle
  (--cycle_week 0, ablation c); global: the attention over all variables (--dn_global 1, ablation j). The two data rules
  of Appendix A (--fill_sentinel, --clock_phase) joined the configuration after these runs and change Weather only: a run
  on Weather counts when it had both. The last rows of v4 on Weather are such runs (code 004ea82, label clock there); a
  variant without them has no result on Weather, and its means are over the other settings.
- reported.py: the baseline results reported by their sources (REPORTED of scripts/compare_latest.py of the code).
- neighbours.tsv: the neighbours, peak lags and weekly shares of every dataset (scripts/neighbour_check.py of the code).
- results_gpu_v3.tsv and results_gpu_v3b.tsv: copies of the files of the code repository with two GPU runs of an earlier
  configuration, the third version (code 1004d69, no label; code f0fe48b, label v3), seed 2021 both: the variation
  between two runs that Section 4.2 and the limitations quote.

Writes tables/main_results.tex (Table 1), tables/ablation.tex (Table 2), tables/efficiency.tex (Table 3),
tables/full_a.tex and tables/full_b.tex (every horizon), tables/datastats.tex (neighbours, cycles and corrections per
dataset) and figures/analysis.tex (Figure 2). The rows of a label are read as scripts/results_table.py of the code reads
them: seed 2021, joint training, on the GPU, the last row of every setting. A cell without a run prints a grey dash
(the macro tbd of main.tex), a baseline result that its source does not report a plain dash. Means over the four
horizons are taken before rounding; results print with three decimals, as the sources print theirs, and the marks of
the best and second-best results compare the printed values. A change between two runs is the mean over the settings
that both have of the relative change of the validation (or test) MSE, the rule by which the configuration was selected.
"""
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from reported import REPORTED  # noqa: E402

RESULTS = os.path.join(HERE, "results_gpu_v4.tsv")
NEIGHBOURS = os.path.join(HERE, "neighbours.tsv")
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL", "Traffic", "Exchange", "Solar", "PEMS03", "PEMS04",
            "PEMS07", "PEMS08"]
HOR = {d: ([12, 24, 48, 96] if d.startswith("PEMS") else [96, 192, 336, 720]) for d in DATASETS}
SETTINGS = [(d, h) for d in DATASETS for h in HOR[d]]
OURS, DAY, GLOBAL = "v4", "day", "global"
# (column name, citation key, key of REPORTED)
BASELINES = [("GTR", "cao2026gtr", "GTR"), ("OLinear", "yue2025olinear", "OLinear"),
             ("TimeFilter", "hu2025timefilter", "TimeFilter"), ("TQNet", "lin2025tqnet", "TQNet"),
             ("TimeMixer++", "wang2025timemixerpp", "TimeMixer++"), ("CycleNet", "lin2024cyclenet", "CycleNet"),
             ("SOFTS", "han2024softs", "SOFTS"), ("iTrans.", "liu2024itransformer", "iTransformer"),
             ("S-Mamba", "wang2025smamba", "S-Mamba"), ("PatchTST", "nie2023patchtst", "PatchTST"),
             ("DLinear", "zeng2023dlinear", "DLinear")]
TBD, NR = "\\tbd", "--"


def with_rules(row):
    """False for a run on Weather without both data rules of the configuration, which does not count"""
    args = json.loads(row["args"])
    return row["dataset"] != "Weather" or (args.get("fill_sentinel", 0) == 1 and args.get("clock_phase", 0) == 1)


def load(label, path=RESULTS, rules=True, partial=False):
    """{(dataset, horizon): row} of a label: seed 2021, joint training, on the GPU, the last row of every setting; rules:
    only runs that count (with_rules); partial: settings may be missing"""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["des"] == label and row["seed"] == "2021" and row["dn_train"] == "joint" and row["device"] == "cuda" \
                    and (not rules or with_rules(row)):
                out[(row["dataset"], int(row["pred_len"]))] = row
    missing = [s for s in SETTINGS if s not in out]
    if missing and not partial:
        raise SystemExit("{}: no run of {} of the 52 settings, e.g. {}".format(label, len(missing), missing[:3]))
    return out


RUNS = {label: load(label, partial=label != OURS) for label in (OURS, DAY, GLOBAL)}


def value(label, d, h, key):
    """a result, None without a run"""
    row = RUNS[label].get((d, h))
    return None if row is None else float(row[key])


def mean_h(label, d, key):
    """the mean over the four horizons of a dataset, None unless every horizon has run"""
    values = [value(label, d, h, key) for h in HOR[d]]
    return None if None in values else statistics.fmean(values)


def common(new, base, settings=SETTINGS):
    """the settings that both labels have"""
    return [s for s in settings if s in RUNS[new] and s in RUNS[base]]


def change(new, base, key="val_mse", base_key=None, settings=SETTINGS):
    """the mean over the settings of both of the relative change of key of new against base_key (default key) of base (%),
    None without such a setting"""
    both = common(new, base, settings)
    return 100 * statistics.fmean(value(new, d, h, key) / value(base, d, h, base_key or key) - 1 for d, h in both) if both else None


def per_dataset(new, base, key="val_mse", base_key=None):
    return {d: change(new, base, key, base_key, [(d, h) for h in HOR[d]]) for d in DATASETS}


def f3(x):
    return TBD if x is None else "{:.3f}".format(x)


def signed(x, digits=1):
    """a signed change; 0 without a sign where it rounds to zero, a grey dash without a run"""
    if x is None:
        return TBD
    if round(x, digits) == 0:
        return "{:.{}f}".format(0, digits)
    return "{:+.{}f}".format(x, digits).replace("-", "$-$")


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


# ---------------------------------------------------------------- Table 1: averages over the four horizons
def main_table():
    names = ["\\model{}"] + [b[0] for b in BASELINES]
    cites = ["(Ours)"] + ["\\citeyearpar{{{}}}".format(b[1]) for b in BASELINES]
    n = len(names)
    lines = ["% Table 1, written by tables/src/make_tables.py: test MSE and MAE averaged over the four horizons (look-back 96).",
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
    firsts = [[0, 0] for _ in range(n)]
    ranks = []
    for d in DATASETS:
        cols = []
        for i, metric in enumerate(("mse", "mae")):
            cells = [f3(mean_h(OURS, d, metric))]
            for _, _, key in BASELINES:
                rep = REPORTED[key][3].get(d)
                cells.append(f3(rep[i]) if rep is not None else None)
            best = min(float(c) for c in cells if c is not None)
            for j, c in enumerate(cells):
                if c is not None and float(c) == best:
                    firsts[j][i] += 1
            rank = 1 + sum(1 for c in cells[1:] if c is not None and float(c) < float(cells[0]))
            ranks.append((d, metric, rank, sum(c is not None for c in cells)))
            cols.append(mark(cells))
        lines.append(d + " & " + " & ".join("{} & {}".format(a, b) for a, b in zip(*cols)) + " \\\\")
    lines += ["\\midrule",
              "$1^{\\text{st}}$ count & " + " & ".join("{} & {}".format(a, b) for a, b in firsts) + " \\\\",
              "\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    write("tables/main_results.tex", lines)
    return firsts, ranks


# ---------------------------------------------------------------- Tables 8 and 9: every horizon
FULL = [("\\model{}", OURS), ("(c) daily cycle", DAY), ("(j) $+$ attention over all variables", GLOBAL)]


def full(name, label, datasets, caption):
    n = len(FULL)
    rows = ["% {}, written by tables/src/make_tables.py: test MSE and MAE at every horizon.".format(name),
            "\\begin{table}[ht]",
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
                numbers = [float(c) for c in cells if c != TBD]
                bold = TBD not in cells                                    # the lowest of the three, when all three have run
                cols.append(["\\textbf{" + c + "}" if bold and float(c) == min(numbers) else c for c in cells])
            rows.append("{} & {} & {} \\\\".format(first, h, " & ".join("{} & {}".format(a, b) for a, b in zip(*cols))))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/" + name + ".tex", rows)


# ---------------------------------------------------------------- Table 2: ablation
ABL = ["ETTh1", "ETTm1", "Weather", "ECL", "Traffic", "Solar", "PEMS04", "PEMS08"]
GROUPS = [
    ("", [("\\model{}", "", OURS)]),
    ("Anchor", [("w/o closed-form anchor", "a", None), ("trainable anchor", "b", None),
                ("daily cycle ($b_i = 0$)", "c", DAY), ("w/o cycle", "d", None)]),
    ("Neighbours and lags", [("channel-independent (w/o mixer)", "e", None), ("w/o transfer", "f", None),
                             ("w/o lag embeddings", "g", None), ("transfer at lag 0", "h", None),
                             ("random neighbours", "i", None), ("$+$ attention over all variables", "j", GLOBAL)]),
    ("Shrinkage", [("w/o lead-time shrinkage ($\\kappa = 0$)", "k", None)]),
    ("Objective", [("MSE instead of $\\Lcal_F$", "l", None), ("w/o $\\Lcal_{\\mathrm{lag}}$", "m", None),
                   ("w/o supervision of $\\hat{Y}^0$", "n", None)]),
]


def ablation():
    short = {lab: len(common(lab, OURS)) for _, items in GROUPS for _, _, lab in items if lab and len(common(lab, OURS)) < len(SETTINGS)}
    note = ["the option of every variant; a grey dash marks a result still to be run."]
    if short:
        note = ["the option of every variant; a grey dash marks a result still to be run, $^\\dagger$ a mean over the {} settings".format(
            " or ".join(str(n) for n in sorted(set(short.values())))), "that have run."]
    rows = ["% Table 2, written by tables/src/make_tables.py: test MSE averaged over the four horizons; the last column the mean",
            "% relative change of the validation MSE against DLTNet over the settings that both have. A grey dash: not run yet;",
            "% the options of every variant are in tab:ablation-options of the appendix.",
            "\\begin{table}[t]",
            "\\caption{Ablation. Test MSE averaged over the four horizons; $\\Delta_{\\mathrm{val}}$: mean relative change of the",
            "validation MSE against \\model{} over the 52 settings (\\%; positive: worse). \\Cref{tab:ablation-options} gives"] + note[:-1] + [
            note[-1] + "}",
            "\\label{tab:ablation}",
            "\\centering",
            "\\setlength{\\tabcolsep}{2.4pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{l" + "c" * len(ABL) + "c}",
            "\\toprule",
            "Variant & " + " & ".join(ABL) + " & $\\Delta_{\\mathrm{val}}$ \\\\",
            "\\midrule"]
    for g, items in GROUPS:
        if g:
            rows.append("\\multicolumn{{{}}}{{l}}{{\\textit{{{}}}}} \\\\".format(len(ABL) + 2, g))
        for name, tag, lab in items:
            label = "({}) {}".format(tag, name) if tag else name
            if lab is None:
                cells, delta = [TBD] * len(ABL), TBD
            else:
                cells = [f3(mean_h(lab, d, "mse")) for d in ABL]
                delta = "0.00" if lab == OURS else signed(change(lab, OURS), 2) + ("$^\\dagger$" if lab in short else "")
            rows.append("{} & {} & {} \\\\".format(label, " & ".join(cells), delta))
        rows.append("\\midrule" if g != "Objective" else "\\bottomrule")
    rows += ["\\end{tabular}}", "\\end{table}"]
    write("tables/ablation.tex", rows)


# ---------------------------------------------------------------- Table 3: efficiency
EFF = ["\\model{}", "iTransformer", "SOFTS", "TQNet", "S-Mamba", "TimeFilter"]


def efficiency():
    def params(d):
        return "{:.2f}M".format(value(OURS, d, 96, "n_params") / 1e6)

    rows = ["% Table 3, written by tables/src/make_tables.py. The parameters of DLTNet are those of the runs; the time per",
            "% epoch and the memory are still to be measured on one GPU for every model (a grey dash).",
            "\\begin{table}[t]",
            "\\caption{Cost on Traffic ($C = 862$) and PEMS07 ($C = 883$) at $H = 96$, batch 32, on one RTX 4090: parameters,",
            "training time per epoch and peak memory in training.}",
            "\\label{tab:efficiency}",
            "\\centering",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            " & \\multicolumn{3}{c}{Traffic} & \\multicolumn{3}{c}{PEMS07} \\\\",
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
            "Model & Params & s/epoch & Memory & Params & s/epoch & Memory \\\\",
            "\\midrule"]
    for m in EFF:
        if m == "\\model{}":
            cells = [params("Traffic"), TBD, TBD, params("PEMS07"), TBD, TBD]
        else:
            cells = [TBD] * 6
        rows.append("{} & {} \\\\".format(m, " & ".join(cells)))
    rows += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("tables/efficiency.tex", rows)


# ---------------------------------------------------------------- neighbours, cycles and corrections per dataset
def read_neighbours():
    with open(NEIGHBOURS, newline="") as f:
        rows = {r["dataset"]: r for r in csv.DictReader(f, delimiter="\t")}
    missing = [d for d in DATASETS if d not in rows]
    if missing:
        raise SystemExit("neighbours.tsv has no row of {}".format(missing))
    return rows


NB = read_neighbours()
CYCLE_ANCHOR = per_dataset(OURS, DAY, "anchor_val_mse")      # the shrunk week against the day: the anchor alone
CYCLE_MODEL = per_dataset(OURS, DAY)                         # the same, the trained model
CORRECTIONS = per_dataset(OURS, OURS, "val_mse", "anchor_val_mse")   # the trained model against its anchor


def datastats():
    rows = ["% Table 4 (appendix), written by tables/src/make_tables.py from neighbours.tsv (scripts/neighbour_check.py of",
            "% the code) and the validation MSE of the runs.",
            "\\begin{table}[ht]",
            "\\caption{Neighbours, cycle and corrections per dataset. Lag $> 0$: share of the selected pairs whose peak lag is",
            "above 0; Lag: the mean peak lag of all selected pairs, in minutes; $|\\rho|$: mean absolute cross-correlation of the",
            "differences of the selected pairs at their peak lag; $b_i$: median (quartiles) over the variables of the weekly",
            "share of \\cref{eq:cycle}. The last three columns are mean relative changes of the validation MSE over the four",
            "horizons (\\%): the shrunk weekly cycle against the daily cycle, for the anchor alone and for the trained model",
            "(\\cref{fig:analysis}b), and the trained model against its anchor (\\cref{fig:analysis}c)."
            + (" A grey dash: the daily cycle still to be run.}" if None in CYCLE_MODEL.values() else "}"),
            "\\label{tab:datastats}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lrrrrrlrrr}",
            "\\toprule",
            " & & & \\multicolumn{3}{c}{Neighbours} & & \\multicolumn{2}{c}{Week vs.\\ day} & Model vs. \\\\",
            "\\cmidrule(lr){4-6} \\cmidrule(lr){8-9}",
            "Dataset & $C$ & Step (min) & Lag $> 0$ & Lag (min) & $|\\rho|$ & $b_i$ & Anchor & Model & anchor \\\\",
            "\\midrule"]
    for d in DATASETS:
        r = NB[d]
        rows.append("{} & {} & {} & {:.0f}\\% & {:.0f} & {:.2f} & {:.2f} ({:.2f}--{:.2f}) & {} & {} & {} \\\\".format(
            d, r["variables"], r["minutes"], 100 * float(r["nonzero"]), float(r["lag_minutes"]), float(r["ccf"]),
            float(r["b_median"]), float(r["b_q1"]), float(r["b_q3"]), signed(CYCLE_ANCHOR[d]), signed(CYCLE_MODEL[d]),
            signed(CORRECTIONS[d])))
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tables/datastats.tex", rows)


# ---------------------------------------------------------------- Figure 2
LAG_CLASSES = [("0", ("lag0",), "lagzero"), ("1", ("lag1",), "lagone"), ("2--7", ("lag2_3", "lag4_7"), "lagshort"),
               ("8--48", ("lag8_15", "lag16_31", "lag32_48"), "laglong")]
COLOURS = {"lagzero": "D9D9D9", "lagone": "84B9F3", "lagshort": "257DE0", "laglong": "0F4A96",   # grey, blue 250/450/650
           "seriesone": "257DE0", "seriestwo": "F47230", "ink": "666666", "grid": "E7E7E7", "axis": "C2C2C2"}


def coords(values):
    return " ".join("({:.2f},{})".format(v, d) for d, v in values.items() if v is not None)


def figure():
    ys = ",".join(DATASETS)
    zero = "extra x ticks={0}, extra x tick style={grid=major, major grid style={axis, line width=0.6pt}, tick label style={opacity=0}}"
    lines = ["% Figure 2, written by tables/src/make_tables.py from tables/src/neighbours.tsv and tables/src/results_gpu_v4.tsv;",
             "% the values of (b) and (c) are also in Table tab:datastats of the appendix.",
             "\\begin{figure*}[t]",
             "  \\centering"]
    lines += ["  \\definecolor{{{}}}{{HTML}}{{{}}}".format(k, v) for k, v in COLOURS.items()]
    lines += ["  \\pgfplotsset{dltpanel/.style={width=0.33\\textwidth, height=5.2cm, y dir=reverse,",
              "    symbolic y coords={" + ys + "}, ytick=data, enlarge y limits=0.05,",
              "    tick label style={font=\\scriptsize, color=ink}, label style={font=\\scriptsize, color=ink},",
              "    title style={font=\\footnotesize}, axis line style={axis}, tick style={draw=none},",
              "    xmajorgrids, major grid style={grid, line width=0.4pt}, axis x line*=bottom, axis y line*=left, y axis line style={draw=none},",
              "    legend style={font=\\scriptsize, draw=none, fill=none, text=ink, column sep=3pt}, legend cell align=left}}",
              "  \\begin{tikzpicture}",
              "    \\begin{axis}[dltpanel, name=pa, xbar stacked, bar width=5pt, xmin=0, xmax=100,",
              "      xlabel={selected pairs (\\%)}, title={(a) Peak lag (steps)},",
              "      legend columns=2, legend style={at={(0.5,-0.2)}, anchor=north}]"]
    for name, keys, colour in LAG_CLASSES:
        values = {d: 100 * sum(float(NB[d][k]) for k in keys) for d in DATASETS}
        lines.append("      \\addplot[fill={}, draw=white, line width=0.5pt] coordinates {{{}}};".format(colour, coords(values)))
    lines.append("      \\legend{" + ",".join("lag " + n for n, _, _ in LAG_CLASSES) + "}")
    lines.append("    \\end{axis}")
    cycle = [v for v in list(CYCLE_ANCHOR.values()) + list(CYCLE_MODEL.values()) if v is not None]
    lo, hi = min(cycle), max(cycle)
    absent = [d for d in DATASETS if CYCLE_MODEL[d] is None]
    lines += ["    \\begin{axis}[dltpanel, name=pb, at={(pa.east)}, anchor=west, xshift=0.4cm, yticklabels={}, xbar, bar width=2.2pt,",
              "      xmin={:.0f}, xmax={:.0f}, xlabel={{validation MSE change (\\%)}},".format(5 * (lo // 5), 5 * (hi // 5 + 1)),
              "      title={(b) Weekly vs.\\ daily cycle}, " + zero + ",",
              "      legend columns=1, legend style={at={(0.5,-0.2)}, anchor=north}]",
              "      \\addplot[fill=seriesone, draw=none] coordinates {" + coords(CYCLE_ANCHOR) + "};",
              "      \\addplot[fill=seriestwo, draw=none] coordinates {" + coords(CYCLE_MODEL) + "};",
              "      \\legend{anchor alone, trained model}",
              "    \\end{axis}"]
    lo, hi = min(CORRECTIONS.values()), max(CORRECTIONS.values())
    lines += ["    \\begin{axis}[dltpanel, name=pc, at={(pb.east)}, anchor=west, xshift=0.4cm, yticklabels={}, xbar, bar width=5pt,",
              "      xmin={:.0f}, xmax={:.0f}, xlabel={{validation MSE change (\\%)}},".format(5 * (lo // 5), max(5, 5 * (hi // 5 + 1))),
              "      title={(c) Trained model vs.\\ anchor}, " + zero + "]",
              "      \\addplot[fill=seriesone, draw=none] coordinates {" + coords(CORRECTIONS) + "};",
              "    \\end{axis}",
              "  \\end{tikzpicture}",
              "  \\caption{What the neighbours, the cycle and the corrections do on every dataset. (a) Peak lag, in steps, of the",
              "  selected neighbour pairs (\\cref{eq:ccf}); one step is 5 minutes on PEMS, 10 on Weather and Solar, 15 on ETTm,",
              "  an hour on ETTh, ECL and Traffic and a day on Exchange. (b) Mean change of the validation MSE over the four",
              "  horizons when the shrunk weekly cycle of \\cref{eq:cycle} replaces the daily cycle, for the anchor alone and for",
              "  the trained model (negative: the week is better{}). (c) Mean change of the validation MSE of the trained model".format(
                  "; {} is still to be run".format(", ".join(absent)) if absent else ""),
              "  against its anchor, the forecast before training. The rows of (b) and (c) are those of (a); the values are in",
              "  \\cref{tab:datastats}.}",
              "  \\label{fig:analysis}",
              "\\end{figure*}"]
    write("figures/analysis.tex", lines)


def main():
    firsts, ranks = main_table()
    full("full_a", "tab:full-a", DATASETS[:8],
         "Test results of \\model{} and of the variants (c) and (j) of \\cref{tab:ablation} at every horizon on ETT, "
         "Weather, ECL, Traffic and Exchange (look-back 96; lower is better; the lowest of the three in \\textbf{bold}; a "
         "grey dash marks a result still to be run). Avg.: the mean over the four horizons, as in \\cref{tab:main}.")
    full("full_b", "tab:full-b", DATASETS[8:],
         "Test results of \\model{} and of the variants (c) and (j) at every horizon on Solar and PEMS (look-back 96; "
         "lower is better; the lowest of the three in \\textbf{bold}). Avg.: the mean over the four horizons, as in "
         "\\cref{tab:main}.")
    ablation()
    efficiency()
    datastats()
    figure()
    # the numbers the text quotes
    print("Table 1, first places (MSE, MAE): " + ", ".join("{} {}/{}".format(m, a, b) for m, (a, b) in
                                                           zip(["DLTNet"] + [x[0] for x in BASELINES], firsts)))
    for metric in ("mse", "mae"):
        rs = [(d, r, n) for d, m, r, n in ranks if m == metric]
        print("rank of DLTNet by {} (of the models with a result): {}; mean {:.2f}".format(
            metric, ", ".join("{} {}/{}".format(d, r, n) for d, r, n in rs), statistics.fmean(r for _, r, _ in rs)))
    for lab, name in ((DAY, "daily cycle (c)"), (GLOBAL, "attention over all variables (j)")):
        both = common(lab, OURS)
        print("{} against DLTNet: validation {:+.2f}% (lower on {} of {}), test {:+.2f}%; by dataset, validation: {}; test: {}".format(
            name, change(lab, OURS), sum(value(lab, d, h, "val_mse") < value(OURS, d, h, "val_mse") for d, h in both), len(both),
            change(lab, OURS, "mse"), *(", ".join("{} {:+.1f}".format(d, v) for d, v in per_dataset(lab, OURS, key).items() if v is not None)
                                        for key in ("val_mse", "mse"))))
    best = {d: min(REPORTED[key][3][d][0] for _, _, key in BASELINES if REPORTED[key][3].get(d) is not None) for d in DATASETS}
    print("MSE against the best baseline: " + ", ".join("{} {:+.1f}%".format(d, 100 * (mean_h(OURS, d, "mse") / best[d] - 1)) for d in DATASETS))
    print("trained model against its anchor (validation): {:+.2f}% over the 52 settings, lower on {}".format(
        change(OURS, OURS, "val_mse", "anchor_val_mse"),
        sum(value(OURS, d, h, "val_mse") < value(OURS, d, h, "anchor_val_mse") for d, h in SETTINGS)))
    first = load("", os.path.join(HERE, "results_gpu_v3.tsv"), rules=False)          # both on Weather as the file is
    second = load("v3", os.path.join(HERE, "results_gpu_v3b.tsv"), rules=False)
    var = {s: abs(float(second[s]["mse"]) / float(first[s]["mse"]) - 1) * 100 for s in SETTINGS}
    top = max(var, key=var.get)
    print("two runs of the third version, |test MSE change| per setting: median {:.2f}%, mean {:.2f}%, largest {:.2f}% "
          "({} {})".format(statistics.median(var.values()), statistics.fmean(var.values()), var[top], *top))
    print("training time of the 52 settings: {:.2f} h; mean epochs {:.1f}".format(
        sum(value(OURS, d, h, "train_secs") for d, h in SETTINGS) / 3600, statistics.fmean(value(OURS, d, h, "epochs") for d, h in SETTINGS)))
    print("written")


if __name__ == "__main__":
    main()
