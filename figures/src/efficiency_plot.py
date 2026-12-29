"""Draws Figure 6, test MSE against the time of a training step, as figures/CloCo-efficiency-log.pdf (needs Matplotlib).

    python3 figures/src/efficiency_plot.py [--previews]        --previews: also an SVG and a PNG file

A bubble is one run of 10 epochs with batches of 16 and seed 2023: CloCo from tables/src/v6/efficiency.tsv, the baselines
from tables/src/baselines_cost.tsv, with the unrounded values of these files (tables/cost.tex has them as a table). The
white dot is the exact place of the run; the area of the bubble is the GPU memory in training, on one scale in all three
panels. The times have a logarithmic axis. The figure is as wide as the text, 122 mm, and enters the paper unscaled: no
lettering is smaller than 6 pt, the minimum of Springer's guidelines.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1]
DATA = FIGURES.parent / "tables" / "src"
STEM = "CloCo-efficiency-log"
WIDTH_MM, HEIGHT_MM = 121.9, 58.0
COLOURS = {"CloCo": "#E64B35", "iTransformer": "#8491B4", "S-Mamba": "#3C5488", "PatchTST": "#00A087", "TimeMixer": "#E18727"}
# how much darker than its bubble the name of a model is, so that it reads on white
DARKER = {"CloCo": 0.86, "iTransformer": 0.66, "S-Mamba": 0.94, "PatchTST": 0.73, "TimeMixer": 0.74}
INK, GREY, FRAME = "#202631", "#374151", "#535960"
NAME, MEMORY, LABEL, TITLE, TICK = 6.5, 6.1, 6.9, 7.4, 6.1                     # font sizes (pt)
AREA = 272.0                                                                  # the area of a bubble (pt^2) per GiB
# (dataset, horizon): the limits of the times and their ticks, the limits of the MSE and its ticks
PANELS = {
    ("ETTm1", 96): ((3.0, 21.5), (4, 6, 10, 15, 20), (0.299, 0.354), (0.30, 0.31, 0.32, 0.33, 0.34, 0.35)),
    ("Weather", 96): ((3.0, 28.5), (4, 6, 10, 15, 25), (0.154, 0.185), (0.155, 0.160, 0.165, 0.170, 0.175, 0.180, 0.185)),
    ("ECL", 336): ((2.7, 160), (5, 10, 20, 40, 80), (0.146, 0.219), (0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.21)),
}
# the side of its bubble on which a label goes: (dx, dy, horizontal alignment); a number after the side moves it to the right (pt)
SIDES = {"above": (0, 1, "center"), "below": (0, -1, "center"), "right": (1, 0, "left"), "left": (-1, 0, "right")}
PLACES = {
    "ETTm1": {"CloCo": "above", "iTransformer": "above 3", "S-Mamba": "right", "PatchTST": "below", "TimeMixer": "above"},
    "Weather": {"CloCo": "below", "iTransformer": "above 3", "S-Mamba": "left", "PatchTST": "below", "TimeMixer": "above -2"},
    "ECL": {"CloCo": "right", "iTransformer": "above -4.5", "S-Mamba": "below -4", "PatchTST": "above", "TimeMixer": "below 6"},
}


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def runs(dataset, horizon):
    """{model: (time of a training step in ms, test MSE, memory in GiB)} of the five runs with the protocol of the figure"""
    ours = [dict(r, model="CloCo", seed=str(json.loads(r["args"])["seed"])) for r in rows("v6/efficiency.tsv")
            if r["label"] in ("default", "dltnet") and r["status"] == "ok"]
    found = {}
    for r in ours + rows("baselines_cost.tsv"):
        protocol = [r[k] for k in ("dataset", "pred_len", "seq_len", "epochs", "seed", "batch_size")]
        if protocol == [dataset, str(horizon), "96", "10", "2023", "16"]:
            if r["model"] in found:
                raise SystemExit("{} {}: two runs of {}".format(dataset, horizon, r["model"]))
            found[r["model"]] = (float(r["train_ms"]), float(r["mse"]), float(r["train_mb"]) / 1024)
    if set(found) != set(COLOURS):
        raise SystemExit("{} {}: runs of {}, not of {}".format(dataset, horizon, sorted(found), sorted(COLOURS)))
    return found


def darker(colour, factor):
    return mcolors.to_hex([factor * x for x in mcolors.to_rgb(colour)])


def panel(ax, dataset, horizon):
    (left, right), xticks, (low, high), yticks = PANELS[(dataset, horizon)]
    ax.set_xscale("log")
    ax.set(xlim=(left, right), ylim=(low, high), xticks=xticks, yticks=yticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: "{:g}".format(x)))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.tick_params(labelsize=TICK, width=0.5, length=2.0, pad=1.8, colors=FRAME, labelcolor=INK)
    ax.set_title("{} ($H$ = {})".format(dataset, horizon), fontsize=TITLE, fontweight="bold", color=INK, pad=4)
    for spine in ax.spines.values():
        spine.set(color=FRAME, linewidth=0.5)
    found = runs(dataset, horizon)
    for name, (ms, mse, memory) in sorted(found.items(), key=lambda x: -x[1][2]):  # the largest at the back
        colour, area = COLOURS[name], AREA * memory
        ax.scatter(ms, mse, s=area, facecolor=mcolors.to_rgba(colour, 0.9 if name == "CloCo" else 0.53), edgecolor=darker(colour, 0.9),
                   linewidths=0.5, zorder=20 if name == "CloCo" else 10)
        ax.scatter(ms, mse, s=min(4.6, 0.16 * area), facecolor="white", edgecolor=darker(colour, 0.7), linewidths=0.35, zorder=30)
    for name, (ms, mse, memory) in found.items():
        side, shift = (PLACES[dataset][name] + " 0").split()[:2]
        dx, dy, align = SIDES[side]
        reach = math.sqrt(AREA * memory) / 2 + 2.4                            # from the centre to the label, in points
        # the two lines of a label: the name over the memory, both on one side of the bubble
        upper = {1: reach + MEMORY + 0.4 + NAME / 2, -1: -reach - NAME / 2, 0: 0.2 + NAME / 2}[dy]
        for text, size, weight, colour, y in ((name, NAME, "bold", darker(COLOURS[name], DARKER[name]), upper),
                                              ("{:.3f} GiB".format(memory), MEMORY, "normal", GREY, upper - 0.4 - (NAME + MEMORY) / 2)):
            ax.annotate(text, (ms, mse), xytext=(dx * reach + float(shift), y), textcoords="offset points", ha=align, va="center", fontsize=size,
                        fontweight=weight, color=colour, zorder=40, gid="{} {}".format(dataset, name))


def overlaps(fig):
    """the labels that touch another label, a bubble of another run or the frame of their panel"""
    fig.canvas.draw()
    renderer, bad = fig.canvas.get_renderer(), []
    for ax in fig.axes:
        texts = [t for t in ax.texts if t.get_gid()]
        boxes = [(t, t.get_window_extent(renderer)) for t in texts]
        circles = [(ax.transData.transform(c.get_offsets()[0]), math.sqrt(c.get_sizes()[0]) / 2 * fig.dpi / 72) for c in ax.collections[::2]]
        frame = ax.get_window_extent(renderer)
        for i, (t, b) in enumerate(boxes):
            if b.x0 < frame.x0 or b.x1 > frame.x1 or b.y0 < frame.y0 or b.y1 > frame.y1:
                bad.append("{} leaves the panel".format(t.get_gid()))
            bad += ["{} and {}".format(t.get_gid(), u.get_gid()) for u, c in boxes[:i]
                    if t.get_gid() != u.get_gid() and min(b.x1, c.x1) > max(b.x0, c.x0) and min(b.y1, c.y1) > max(b.y0, c.y0)]
            for (x, y), r in circles:
                if math.hypot(max(b.x0 - x, 0, x - b.x1), max(b.y0 - y, 0, y - b.y1)) < r:
                    bad.append("{} on a bubble".format(t.get_gid()))
    return bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FIGURES)
    parser.add_argument("--previews", action="store_true")
    args = parser.parse_args()
    fonts = {f.name for f in mpl.font_manager.fontManager.ttflist}
    sans = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in fonts)
    mpl.rcParams.update({"font.family": sans, "mathtext.fontset": "custom", "mathtext.it": sans + ":italic:bold", "mathtext.cal": sans, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), dpi=300)
    fig.subplots_adjust(left=0.086, right=0.994, top=0.922, bottom=0.142, wspace=0.300)
    for ax, (dataset, horizon) in zip(axes, PANELS):
        panel(ax, dataset, horizon)
    axes[0].set_ylabel("Test MSE", fontsize=LABEL, color=INK, labelpad=2)
    fig.text(0.54, 0.030, "Training time per step (ms, log scale)", ha="center", va="center", fontsize=LABEL, color=INK)
    bad = overlaps(fig)
    if bad:
        raise SystemExit("labels overlap: " + "; ".join(sorted(set(bad))))
    fig.savefig(args.out / (STEM + ".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None})
    if args.previews:
        fig.savefig(args.out / (STEM + ".svg"), metadata={"Date": None})
        fig.savefig(args.out / (STEM + ".png"), dpi=600)
    print("figures/{}.pdf".format(STEM))


if __name__ == "__main__":
    main()
