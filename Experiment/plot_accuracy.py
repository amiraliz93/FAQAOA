#!/usr/bin/env python3
"""
plot_accuracy.py - thesis figures from the accuracy_tables.csv written by summarise_accuracy.py.

Figures (each saved as PDF for LaTeX and PNG for viewing)
  fig_accuracy_vs_n      delta_2 against n at p = 1 (random instance)
  fig_accuracy_vs_p      delta_2 against depth p, one panel per (problem, n) with >= 3 depths
  fig_accuracy_ratio     C++ error / FPGA error per instance, raw and renormalised, by problem class
  fig_fpga_error_budget  FPGA error components against p (datapath, residual, input floor)
  fig_energy_error       relative energy error by problem class

Encoding, the same in every figure:
  colour = simulator      C++ FP64 blue (circles), FPGA exact words orange (squares)
  style  = processing     raw: solid line, filled marker
                          renormalised (state rescaled to the initial norm): dashed line, open ring
  Where raw and renormalised coincide, the filled marker sits inside the ring.
  Grey: reference lines and the input floor.
The dashed grey line p x (CORDIC loss per layer) is drawn only while the measured norm loss is
larger than 1e-16 per layer, i.e. until the CORDIC constant is corrected.

The renormalised ratio compares like with like: renormalised C++ against renormalised FPGA
(column cpp_delta_2_ren). If that column is missing, raw C++ is used and a note is printed.

Usage
    python plot_accuracy.py results\\accuracy_tables.csv
    python plot_accuracy.py results\\accuracy_tables.csv --out results\\figures --formats pdf png
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------ style
CPP, FPGA = "#257de0", "#f47230"                       # validated categorical slots 1-2
GREY, TEXT, GRID = "#8c8c8c", "#333333", "#e6e6e6"
# key: (label, colour, marker, renormalised?)
SERIES = {
    "cpp": ("C++ FP64", CPP, "o", False),
    "cpp_ren": ("C++ FP64, renormalised", CPP, "o", True),
    "fpga": ("FPGA, exact words", FPGA, "s", False),
    "ren": ("FPGA, renormalised", FPGA, "s", True),
}
CLASSES = ["random", "Max-Cut 3-regular", "Max-Cut K_n"]
CLASS_LABEL = {"random": "Random", "Max-Cut 3-regular": "Max-Cut\n3-regular", "Max-Cut K_n": "Max-Cut $K_n$"}
CRITERION = 1e-12

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": "#999999", "axes.linewidth": 0.6, "axes.labelcolor": TEXT,
    "xtick.color": "#666666", "ytick.color": "#666666", "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42,
})


def style(key):
    """Line and marker keywords for one series."""
    label, colour, marker, ren = SERIES[key]
    if ren:   # open ring, drawn under the raw series
        return dict(color=colour, ls=(0, (4, 2)), marker=marker, markersize=8.5, markerfacecolor="white",
                    markeredgecolor=colour, markeredgewidth=1.2, label=label, zorder=2)
    return dict(color=colour, ls="-", marker=marker, markersize=5.5, markerfacecolor=colour,
                markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)


def scatter_style(key):
    label, colour, marker, ren = SERIES[key]
    if ren:
        return dict(s=48, marker=marker, facecolor="white", edgecolor=colour, linewidth=1.2, label=label, zorder=2)
    return dict(s=26, marker=marker, color=colour, edgecolor="white", linewidth=0.6, label=label, zorder=3)


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def read(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"problem": r["problem"], "n": int(r["n"]), "p": int(r["p"]),
                         "cpp": num(r.get("cpp_delta_2")), "cpp_ren": num(r.get("cpp_delta_2_ren")),
                         "fpga": num(r.get("fpga_exact_delta_2")), "ren": num(r.get("fpga_exact_delta_2_ren")),
                         "E_cpp": num(r.get("cpp_rel_E_err")), "E_cpp_ren": num(r.get("cpp_rel_E_err_ren")),
                         "E_fpga": num(r.get("fpga_exact_rel_E_err")), "E_ren": num(r.get("fpga_exact_rel_E_err_ren")),
                         "floor": num(r.get("fpga_exact_input_floor")), "dp": num(r.get("fpga_exact_datapath_err")),
                         "loss": num(r.get("fpga_exact_norm_loss_per_layer")),
                         "resid": num(r.get("fpga_exact_residual_ren"))})
    return rows


def cordic_loss(rows):
    """Median measured norm loss per layer, if it is still large enough to draw."""
    losses = [abs(r["loss"]) for r in rows if r["loss"] is not None]
    m = float(np.median(losses)) if losses else 0.0
    return m if m > 1e-16 else None


def sci(x):
    m, e = f"{x:.2e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def save(fig, out, name, formats):
    for fmt in formats:
        fig.savefig(out / f"{name}.{fmt}")
    plt.close(fig)
    print(f"  {name}: " + ", ".join(f"{name}.{f}" for f in formats))


def plot_series(ax, xs, rs, keys):
    for key in keys:
        pts = [(x, r[key]) for x, r in zip(xs, rs) if r[key] is not None]
        if pts:
            ax.plot(*zip(*pts), **style(key))


def present(rows, key):
    return any(r[key] is not None for r in rows)


# ------------------------------------------------------------------ figure 1
def fig_vs_n(rows, out, formats):
    rs = sorted((r for r in rows if r["problem"] == "random" and r["p"] == 1), key=lambda r: r["n"])
    if len(rs) < 2:
        return
    keys = [k for k in ("cpp_ren", "cpp", "ren", "fpga") if present(rs, k)]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    n = [r["n"] for r in rs]
    plot_series(ax, n, rs, keys)
    ax.set_yscale("log")
    ax.set_xticks(n)
    ax.set_xlabel("Number of qubits $n$")
    ax.set_ylabel(r"State error $\delta_2$")
    ax.set_xlim(min(n) - 0.5, max(n) + 3.6)
    last = rs[-1]
    cpp_lbl = "C++ FP64" + (" (raw, renorm.)" if "cpp_ren" in keys else "")
    for key, text in (("cpp", cpp_lbl), ("fpga", "FPGA, exact words"), ("ren", "FPGA, renormalised")):
        if last[key] is not None:
            ax.annotate(text, (last["n"], last[key]), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
    loss = cordic_loss(rows)
    if loss:
        ax.annotate(rf"= CORDIC length error ${sci(loss)}$ in every run", (min(n), loss), xytext=(0, -8),
                    textcoords="offset points", va="top", fontsize=7.5, color="#666666")
    order = [k for k in ("cpp", "cpp_ren", "fpga", "ren") if k in keys]
    handles, labels = ax.get_legend_handles_labels()
    lookup = dict(zip(labels, handles))
    ax.legend([lookup[SERIES[k][0]] for k in order], [SERIES[k][0] for k in order], loc="lower left",
              ncols=2, bbox_to_anchor=(0, 1.0), handlelength=3.0, handletextpad=0.5, columnspacing=1.5)
    save(fig, out, "fig_accuracy_vs_n", formats)


# ------------------------------------------------------------------ figure 2
def fig_vs_p(rows, out, formats):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["problem"], r["n"])].append(r)
    panels = sorted(((k, sorted(v, key=lambda r: r["p"])) for k, v in groups.items()
                     if len({r["p"] for r in v}) >= 3),
                    key=lambda kv: (CLASSES.index(kv[0][0]) if kv[0][0] in CLASSES else 9, kv[0][1]))
    if not panels:
        return
    keys = [k for k in ("cpp_ren", "cpp", "ren", "fpga") if present(rows, k)]
    ncols = 3
    nrows = -(-(len(panels) + 1) // ncols)                    # one spare cell for the legend
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2, 2.3 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    loss = cordic_loss(rows)
    allp = sorted({r["p"] for _, rs in panels for r in rs})
    for ax, ((problem, n), rs) in zip(axes, panels):
        plot_series(ax, [r["p"] for r in rs], rs, keys)
        if loss:
            pp = np.array([min(allp), max(allp)], dtype=float)
            ax.plot(pp, loss * pp, ls="-.", lw=0.9, color=GREY, zorder=1,
                    label=rf"$p\times{sci(loss)}$ (CORDIC 1/K)")
        ax.axhline(CRITERION, ls=":", lw=0.8, color=GREY, zorder=1, label=r"criterion $10^{-12}$")
        name = CLASS_LABEL.get(problem, problem).replace("\n", " ")
        ax.set_title(f"{name}, $n={n}$", loc="left", color=TEXT)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(allp)
        ax.set_xticklabels([str(x) for x in allp])
        ax.minorticks_off()
        ax.tick_params(labelbottom=True)       # sharex hides labels above the legend cell
    for ax in axes[len(panels):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    lookup = dict(zip(labels, handles))
    order = [SERIES[k][0] for k in ("cpp", "cpp_ren", "fpga", "ren") if k in keys]
    order += [l for l in labels if l not in order]
    axes[len(panels)].legend([lookup[l] for l in order], order, loc="center", fontsize=8, handlelength=3.0)
    fig.supxlabel("Circuit depth $p$", fontsize=9, color=TEXT)
    fig.supylabel(r"State error $\delta_2$", fontsize=9, color=TEXT)
    fig.tight_layout()
    save(fig, out, "fig_accuracy_vs_p", formats)


# ------------------------------------------------------------------ strip plots
def strip(ax, classes, series, rows, offsets, rng):
    """series: list of (value_function, style_key or (label, style dict))."""
    for ci, cls in enumerate(classes):
        rs = [r for r in rows if r["problem"] == cls]
        for (value, st), off in zip(series, offsets):
            ys = [y for y in (value(r) for r in rs) if y is not None and y > 0]
            xs = ci + off + rng.uniform(-0.05, 0.05, len(ys))
            kw = dict(st)
            if ci:
                kw.pop("label", None)
            ax.scatter(xs, ys, **kw)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([CLASS_LABEL.get(c, c) + f"\n({sum(1 for r in rows if r['problem'] == c)} instances)"
                        for c in classes])
    ax.set_xlim(-0.6, len(classes) - 0.4)
    ax.set_yscale("log")
    ax.grid(axis="x", visible=False)


def fig_ratio(rows, out, formats):
    classes = [c for c in CLASSES if any(r["problem"] == c for r in rows)]
    if not classes:
        return
    like_for_like = present(rows, "cpp_ren")
    if not like_for_like:
        print("  note: no cpp_delta_2_ren column; renormalised ratio uses raw C++")
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    raw = dict(scatter_style("fpga"), label="raw: C++ / FPGA")
    ren = dict(scatter_style("ren"), label=("renormalised: C++ / FPGA, both renormalised" if like_for_like
                                            else "FPGA renormalised: C++ / FPGA"))
    series = [(lambda r: r["cpp"] / r["fpga"] if r["cpp"] and r["fpga"] else None, raw),
              (lambda r: ((r["cpp_ren"] if like_for_like else r["cpp"]) / r["ren"])
               if (r["cpp_ren"] if like_for_like else r["cpp"]) and r["ren"] else None, ren)]
    strip(ax, classes, series, rows, (-0.16, 0.16), np.random.default_rng(3))
    ax.axhline(1.0, color=GREY, lw=0.9, zorder=1)
    ax.annotate("FPGA more accurate", (len(classes) - 0.45, 1.0), xytext=(0, 5), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color="#666666")
    ax.annotate("C++ more accurate", (len(classes) - 0.45, 1.0), xytext=(0, -5), textcoords="offset points",
                ha="right", va="top", fontsize=7.5, color="#666666")
    ax.set_ylabel(r"$\delta_2$(C++) / $\delta_2$(FPGA)")
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0))
    save(fig, out, "fig_accuracy_ratio", formats)


def fig_energy(rows, out, formats):
    classes = [c for c in CLASSES if any(r["problem"] == c for r in rows)]
    if not classes or not present(rows, "E_cpp"):
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    pairs = [("E_cpp", "cpp"), ("E_cpp_ren", "cpp_ren"), ("E_fpga", "fpga"), ("E_ren", "ren")]
    pairs = [(v, k) for v, k in pairs if present(rows, v)]
    offsets = np.linspace(-0.27, 0.27, len(pairs))
    series = [((lambda r, v=v: r[v]), scatter_style(k)) for v, k in pairs]
    strip(ax, classes, series, rows, offsets, np.random.default_rng(4))
    ax.axhline(CRITERION, ls=":", lw=0.8, color=GREY, zorder=1)
    ax.annotate(r"criterion $10^{-12}$", (-0.55, CRITERION), xytext=(0, 3), textcoords="offset points",
                fontsize=7.5, color="#666666")
    ax.set_ylabel(r"Relative energy error $|\Delta\langle H\rangle| / |\langle H\rangle|$")
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0))
    save(fig, out, "fig_energy_error", formats)


# ------------------------------------------------------------------ figure 4
def fig_budget(rows, out, formats):
    rs = [r for r in rows if r["dp"] is not None]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    rng = np.random.default_rng(5)
    parts = [("dp", dict(scatter_style("fpga"), label="Datapath error (FPGA vs ideal datapath)")),
             ("resid", dict(scatter_style("ren"), label="Residual after renormalising")),
             ("floor", dict(s=24, marker="o", color="#666666", edgecolor="white", linewidth=0.6,
                            label="Input floor (exact words)", zorder=3))]
    for key, kw in parts:
        pts = [(r["p"] * 2 ** rng.uniform(-0.12, 0.12), r[key]) for r in rs if r[key]]
        if pts:
            ax.scatter(*zip(*pts), **kw)
    loss = cordic_loss(rows)
    allp = sorted({r["p"] for r in rs})
    if loss:
        pp = np.array([min(allp) * 0.8, max(allp) * 1.25])
        ax.plot(pp, loss * pp, ls="-.", lw=0.9, color=GREY, zorder=1,
                label=rf"$p\times{sci(loss)}$ (CORDIC 1/K)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(allp)
    ax.set_xticklabels([str(x) for x in allp])
    ax.minorticks_off()
    ax.set_xlabel("Circuit depth $p$ (all instances, $n = 2$–16)")
    ax.set_ylabel("FPGA error component")
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0), handletextpad=0.4, columnspacing=1.2)
    save(fig, out, "fig_fpga_error_budget", formats)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="accuracy_tables.csv from summarise_accuracy.py")
    ap.add_argument("--out", default="figures", help="output folder (default: figures)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], help="file formats (default: pdf png)")
    args = ap.parse_args()
    rows = read(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} instances from {args.csv}; figures in {out}/")
    if not present(rows, "cpp_ren"):
        print("  note: no cpp_delta_2_ren column, so no C++ renormalised series "
              "(use the CSV written by summarise_accuracy.py)")
    fig_vs_n(rows, out, args.formats)
    fig_vs_p(rows, out, args.formats)
    fig_ratio(rows, out, args.formats)
    fig_budget(rows, out, args.formats)
    fig_energy(rows, out, args.formats)


if __name__ == "__main__":
    main()