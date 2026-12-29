"""Draws Figure 3, forecasts 96 steps ahead on three datasets, as figures/forecasts.pdf (needs Matplotlib).

    python3 figures/src/plot_forecasts.py [--previews]         --previews: also an SVG and a PNG file

tables/src/curves.tsv holds a test window of one variable per dataset, 96 observed and 96 forecast steps, on the standardised
scale of the errors: the pair of a window and a variable with the median MSE (pick 0.5), as scripts/forecast_curves.py of the
code repository writes it (README.md, The curves of Figure 3). This script draws every step without smoothing, one panel per
dataset in the order of the file. The figure is as wide as the text, 122 mm, and enters the paper unscaled.
"""
import argparse
import csv
from pathlib import Path
import statistics

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1]
CURVES, PICK = FIGURES.parent / "tables" / "src" / "curves.tsv", "0.5"
STEPS = 96                                                                  # of the look-back and of the horizon
OBSERVED, CLOCO = "#383D43", "#1565BD"
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.8, "axes.labelsize": 7.8, "axes.titlesize": 7.8, "xtick.labelsize": 7.3, "ytick.labelsize": 7.3, "legend.fontsize": 7.8,
    "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8A9098",
    "axes.linewidth": 0.52, "axes.axisbelow": True, "legend.frameon": False, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round", "path.simplify": False,
}


def panels():
    """[(dataset, the lead times from -95 to 96, the observed values, the forecast of the 96 steps after 0)]"""
    with CURVES.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["pick"] == PICK]
    found = []
    for name in dict.fromkeys(r["dataset"] for r in rows):
        own = [r for r in rows if r["dataset"] == name]
        leads = [int(r["lead"]) for r in own]
        if leads != list(range(1 - STEPS, STEPS + 1)) or {r["pred_len"] for r in own} != {str(STEPS)}:
            raise SystemExit("curves.tsv: {} is not one window of {} and {} steps".format(name, STEPS, STEPS))
        found.append((name, leads, [float(r["true"]) for r in own], [float(r["v6"]) for r in own if int(r["lead"]) > 0]))
    if len(found) != 3:
        raise SystemExit("curves.tsv: {} datasets instead of three".format(len(found)))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FIGURES)
    parser.add_argument("--previews", action="store_true")
    args = parser.parse_args()
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(121.85 / 25.4, 54.0 / 25.4), dpi=300)
        fig.subplots_adjust(left=0.080, right=0.990, bottom=0.163, top=0.825, wspace=0.205)
        for ax, (name, leads, true, forecast) in zip(axes, panels()):
            values = true + forecast
            low, high = min(values), max(values)
            space = 0.06 * (high - low)
            ax.set_title(name, fontweight="bold", pad=3.6)
            ax.set(xlim=(-STEPS - 1, STEPS + 1), ylim=(low - space, high + space), xticks=(-96, -48, 0, 48, 96))
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
            ax.tick_params(direction="out", length=1.85, width=0.48, pad=1.6, colors="#373A3D", color="#7B838B")
            ax.grid(axis="y", color="#DDE1E5", linewidth=0.42)
            ax.axvline(0.5, color="#8A9098", linewidth=0.6, linestyle=(0, (2.2, 1.6)), zorder=1)
            handles = [
                ax.plot(leads, true, color=OBSERVED, linewidth=0.85, zorder=3)[0],
                ax.plot(range(1, STEPS + 1), forecast, color=CLOCO, linewidth=1.2, zorder=4)[0],
            ]
            print("{}: MSE {:.4f}".format(name, statistics.fmean((a - b) ** 2 for a, b in zip(forecast, true[STEPS:]))))
        fig.text(0.012, 0.490, "Standardised value", ha="center", va="center", rotation=90, rotation_mode="anchor", fontsize=7.8)
        fig.text(0.535, 0.034, "Steps from the end of the look-back", ha="center", va="center", fontsize=7.8)
        fig.legend(handles, ["Observed", "CloCo"], loc="upper center", ncol=2, bbox_to_anchor=(0.535, 0.989),
                   borderaxespad=0, borderpad=0.05, columnspacing=1.8, handlelength=2.3, handletextpad=0.52)
        fig.savefig(args.out / "forecasts.pdf", metadata={"Creator": "Matplotlib", "CreationDate": None})
        if args.previews:
            fig.savefig(args.out / "forecasts.svg", metadata={"Date": None})
            fig.savefig(args.out / "forecasts.png", dpi=600)
    print("figures/forecasts.pdf")


if __name__ == "__main__":
    main()
