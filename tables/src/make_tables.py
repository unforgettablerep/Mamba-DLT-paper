"""Writes the result tables of the DLTNet draft with every result cell blank (\\tbd).

    python3 tables/src/make_tables.py tables          (from the root of the repository)

Writes tables/main_results.tex (Table 1, averages over the four horizons), tables/full_a.tex and tables/full_b.tex
(every horizon, appendix), tables/ablation.tex (Table 2) and tables/efficiency.tex (Table 3). Reads nothing: the rows
and columns are fixed below. Once the runs have finished, the cells are to be filled from the result files of the code
repository (scripts/results_table.py, scripts/compare_latest.py), not by hand.
"""
import os
import sys

out = sys.argv[1]
MODELS = [("\\model{}", "Ours"), ("GTR", "cao2026gtr"), ("OLinear", "yue2025olinear"), ("TimeFilter", "hu2025timefilter"),
          ("TQNet", "lin2025tqnet"), ("TimeMixer++", "wang2025timemixerpp"), ("CycleNet", "lin2024cyclenet"),
          ("SOFTS", "han2024softs"), ("iTrans.", "liu2024itransformer"), ("S-Mamba", "wang2025smamba"),
          ("PatchTST", "nie2023patchtst"), ("DLinear", "zeng2023dlinear")]
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL", "Traffic", "Exchange", "Solar", "PEMS03", "PEMS04",
            "PEMS07", "PEMS08"]
HOR = {d: ([12, 24, 48, 96] if d.startswith("PEMS") else [96, 192, 336, 720]) for d in DATASETS}


def header(models):
    names = " & ".join("\\multicolumn{{2}}{{c}}{{{}}}".format(m) for m, _ in models)
    cites = " & ".join("\\multicolumn{{2}}{{c}}{{{}}}".format("(Ours)" if c == "Ours" else "\\citeyearpar{{{}}}".format(c))
                       for _, c in models)
    rules = " ".join("\\cmidrule(lr){{{}-{}}}".format(2 + 2 * i, 3 + 2 * i) for i in range(len(models)))
    metrics = " & ".join(["MSE & MAE"] * len(models))
    return names, cites, rules, metrics


def blank(n):
    return " & ".join(["\\tbd"] * (2 * n))


# ---------------------------------------------------------------- Table 1: averages over the four horizons
names, cites, rules, metrics = header(MODELS)
lines = ["% Table 1: test MSE and MAE averaged over the four horizons (look-back 96). Blank until the runs finish.",
         "\\begin{table*}[t]",
         "\\caption{Long-term forecasting results, averaged over the four horizons (96, 192, 336 and 720 steps; PEMS: 12, 24,",
         "48 and 96), with a look-back of $T = 96$. Lower is better; the best result is in \\textbf{bold} and the second",
         "\\underline{underlined}. \\model{} uses one configuration on all datasets; the baseline results are those reported",
         "in the sources of \\cref{app:baselines}. Results per horizon are in \\cref{tab:full-a,tab:full-b}.}",
         "\\label{tab:main}",
         "\\centering",
         "\\setlength{\\tabcolsep}{2.2pt}",
         "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{l" + "cc" * len(MODELS) + "}",
         "\\toprule",
         "Model & " + names + " \\\\",
         " & " + cites + " \\\\",
         rules,
         "Metric & " + metrics + " \\\\",
         "\\midrule"]
for d in DATASETS:
    lines.append("{} & {} \\\\".format(d, blank(len(MODELS))))
lines += ["\\midrule",
          "$1^{\\text{st}}$ count & " + " & ".join(["\\tbd"] * (2 * len(MODELS))) + " \\\\",
          "\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
open(os.path.join(out, "main_results.tex"), "w").write("\n".join(lines))

# ---------------------------------------------------------------- Tables A/B: every horizon (appendix)
def full(name, label, datasets, caption):
    names, cites, rules, metrics = header(MODELS)
    rows = ["% {}: test MSE and MAE at every horizon. Blank until the runs finish.".format(name),
            "\\begin{table*}[ht]",
            "\\caption{" + caption + "}",
            "\\label{" + label + "}",
            "\\centering",
            "\\setlength{\\tabcolsep}{2pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{ll" + "cc" * len(MODELS) + "}",
            "\\toprule",
            "\\multicolumn{2}{l}{Model} & " + names + " \\\\",
            "\\multicolumn{2}{l}{} & " + cites + " \\\\",
            rules,
            "\\multicolumn{2}{l}{Metric} & " + metrics + " \\\\"]
    # the column rules of the models, after the dataset and horizon columns
    rows[11] = " ".join("\\cmidrule(lr){{{}-{}}}".format(3 + 2 * i, 4 + 2 * i) for i in range(len(MODELS)))
    for d in datasets:
        rows.append("\\midrule")
        for j, h in enumerate(HOR[d] + ["Avg."]):
            first = "\\multirow{{5}}{{*}}{{\\rotatebox{{90}}{{{}}}}}".format(d) if j == 0 else ""
            rows.append("{} & {} & {} \\\\".format(first, h, blank(len(MODELS))))
    rows += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
    open(os.path.join(out, name + ".tex"), "w").write("\n".join(rows))


full("full_a", "tab:full-a", DATASETS[:8],
     "Results at every horizon on ETT, Weather, ECL, Traffic and Exchange (look-back 96; lower is better). Avg.: the mean over the four horizons, as in \\cref{tab:main}.")
full("full_b", "tab:full-b", DATASETS[8:],
     "Results at every horizon on Solar and PEMS (look-back 96; lower is better). Avg.: the mean over the four horizons, as in \\cref{tab:main}.")

# ---------------------------------------------------------------- Table 2: ablation
ABL = ["ETTh1", "ETTm1", "Weather", "ECL", "Traffic", "Solar", "PEMS04", "PEMS08"]
groups = [
    ("", [("\\model{}", "")]),
    ("Anchor", [("w/o closed-form anchor", "a"), ("trainable anchor", "b"), ("daily cycle ($b_i = 0$)", "c"), ("w/o cycle", "d")]),
    ("Neighbours and lags", [("channel-independent (w/o mixer)", "e"), ("w/o transfer", "f"), ("w/o lag embeddings", "g"),
                             ("transfer at lag 0", "h"), ("random neighbours", "i"), ("$+$ attention over all variables", "j")]),
    ("Shrinkage", [("w/o lead-time shrinkage ($\\kappa = 0$)", "k")]),
    ("Objective", [("MSE instead of $\\Lcal_F$", "l"), ("w/o $\\Lcal_{\\mathrm{lag}}$", "m"), ("w/o supervision of $\\hat{Y}^0$", "n")]),
]
rows = ["% Table 2: ablation, test MSE averaged over the four horizons; the last column: the mean relative change of the",
        "% validation MSE over the 52 settings (or over the settings run). Blank until the runs finish; the options of every",
        "% variant are in Table 7 of the appendix (tab:ablation-options).",
        "\\begin{table}[t]",
        "\\caption{Ablation. Test MSE averaged over the four horizons; $\\Delta_{\\mathrm{val}}$: mean relative change of the",
        "validation MSE against \\model{} over the settings run (\\%). \\Cref{tab:ablation-options} gives the option of every",
        "variant.}",
        "\\label{tab:ablation}",
        "\\centering",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{l" + "c" * len(ABL) + "c}",
        "\\toprule",
        "Variant & " + " & ".join(ABL) + " & $\\Delta_{\\mathrm{val}}$ \\\\",
        "\\midrule"]
for g, items in groups:
    if g:
        rows.append("\\multicolumn{{{}}}{{l}}{{\\textit{{{}}}}} \\\\".format(len(ABL) + 2, g))
    for name, tag in items:
        label = "({}) {}".format(tag, name) if tag else name
        rows.append("{} & {} & {} \\\\".format(label, " & ".join(["\\tbd"] * len(ABL)), "0.0" if not tag else "\\tbd"))
    rows.append("\\midrule" if g != "Objective" else "\\bottomrule")
rows += ["\\end{tabular}}", "\\end{table}", ""]
open(os.path.join(out, "ablation.tex"), "w").write("\n".join(rows))

# ---------------------------------------------------------------- Table 3: efficiency
EFF = ["\\model{}", "iTransformer", "SOFTS", "TQNet", "S-Mamba", "TimeFilter"]
rows = ["% Table 3: cost on the largest datasets. Blank until measured on the GPU of the runs.",
        "\\begin{table}[t]",
        "\\caption{Cost on Traffic ($C = 862$) and PEMS07 ($C = 883$) at $H = 96$, batch 32, on one \\todo{GPU}: parameters,",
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
    rows.append("{} & {} \\\\".format(m, " & ".join(["\\tbd"] * 6)))
rows += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
open(os.path.join(out, "efficiency.tex"), "w").write("\n".join(rows))
print("written")
