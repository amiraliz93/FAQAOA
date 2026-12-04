#!/usr/bin/env python3
"""
summarise_accuracy.py - comparison tables from the CSV files written by compare_accuracy.py.

Runs of the same problem instance (same eps, sv0, gammas and betas) are paired, so each
row compares, on one problem:
    C++ FP64 | FPGA with FP64 words (old driver) | FPGA with exact words (--exact-words) | Aer
If an instance was run several times, each entry is the largest value over those runs
(the worst case); 'runs' gives the number of exact-word FPGA runs behind the row.
FPGA entries use the raw board words (fpga_raw) when saved, otherwise the FP64 copy.

Tables
  1  End-to-end state error delta_2 against the mpmath reference
  2  FPGA error budget: input floor, datapath error, norm loss per layer, residual
  3  Relative energy error
followed by a short summary and the accuracy-criterion check (delta_2 <= 1e-12 and
relative energy error <= 1e-12). Columns with no data are left out.

Outputs: the tables printed as Markdown, and OUT.md, OUT.csv and OUT.tex (LaTeX, booktabs).

Usage (Windows: quote patterns)
    python summarise_accuracy.py results\\accuracy_mpmath.csv
    python summarise_accuracy.py results\\accuracy_mpmath.csv --out results\\accuracy_tables
    python summarise_accuracy.py "results\\accuracy_*.csv" --problem random
"""
import argparse
import csv
import glob
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

CRITERION = 1e-12
PROBLEM_ORDER = {"random": 0, "Max-Cut 3-regular": 1, "Max-Cut K_n": 2}


# ------------------------------------------------------------------ reading
def problem_info(npz_path):
    """For CSV files written before compare_accuracy.py had the problem/instance columns."""
    with np.load(npz_path, allow_pickle=False) as z:
        n = len(z["eps"]).bit_length() - 1
        edges = z["edges"] if "edges" in z.files else np.zeros((0, 2))
        if edges.size:
            degrees = set(np.bincount(edges.ravel().astype(int), minlength=n).tolist())
            label = ("Max-Cut K_n" if degrees == {n - 1} else "Max-Cut 3-regular" if degrees == {3}
                     else f"Max-Cut {len(edges)} edges")
        else:
            label = "random"
        h = hashlib.sha1()
        for k in ("eps", "sv0", "gammas", "betas"):
            h.update(np.ascontiguousarray(z[k]).tobytes())
    return label, h.hexdigest()[:10]


def number(text):
    try:
        x = float(text)
    except (TypeError, ValueError):
        return None
    return None if x != x else x          # NaN -> None


def read_rows(patterns):
    files = []
    for item in patterns:
        matches = sorted(glob.glob(item)) if any(ch in item for ch in "*?[") else [item]
        if not matches:
            raise SystemExit(f"no file matches {item}")
        files += matches
    rows, cache = [], {}
    for f in files:
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                if not row.get("problem") or not row.get("instance"):
                    path = row["data"]
                    if path not in cache:
                        if not Path(path).exists():
                            raise SystemExit(f"{f}: row for {path} has no problem/instance columns and the file "
                                             "cannot be found; run this script from the folder where "
                                             "compare_accuracy.py was run, or re-run compare_accuracy.py")
                        cache[path] = problem_info(path)
                    row["problem"], row["instance"] = cache[path]
                rows.append(row)
    return rows


# ------------------------------------------------------------------ grouping
def worst(values):
    """Largest magnitude, keeping the sign (norm loss is negative)."""
    values = [v for v in values if v is not None]
    return max(values, key=abs) if values else None


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["problem"], int(r["n"]), int(r["p"]), r["instance"])].append(r)

    out = []
    for (problem, n, p, inst), rs in groups.items():
        def pick(kind):
            """Rows for one simulator class: 'cpp', 'aer', 'fpga_fp64', 'fpga_exact'."""
            if kind in ("cpp", "aer"):
                return [r for r in rs if r["simulator"] == kind]
            mode = "mpmath" if kind == "fpga_exact" else "fp64"
            fp = [r for r in rs if r["simulator"].startswith("fpga") and r.get("input_words", "") == mode]
            raw = [r for r in fp if r["simulator"] == "fpga_raw"]
            return raw or [r for r in fp if r["simulator"] == "fpga"]

        def val(kind, metric):
            return worst([number(r.get(metric)) for r in pick(kind)])

        e = {"problem": problem, "n": n, "p": p, "instance": inst,
             "runs": len({r["data"] for r in pick("fpga_exact")})}
        for kind in ("cpp", "aer", "fpga_fp64", "fpga_exact"):
            for metric in ("delta_2", "delta_2_ren", "rel_E_err", "rel_E_err_ren"):
                e[f"{kind}_{metric}"] = val(kind, metric)
        for kind in ("fpga_fp64", "fpga_exact"):
            for metric in ("input_floor", "datapath_err", "norm_loss_per_layer", "residual_ren"):
                e[f"{kind}_{metric}"] = val(kind, metric)
        c, f = e["cpp_delta_2"], e["fpga_exact_delta_2"]
        e["gain_exact_vs_cpp"] = c / f if c and f else None
        e["gain_exact_vs_fp64"] = (e["fpga_fp64_delta_2"] / f
                                   if e["fpga_fp64_delta_2"] and f else None)
        out.append(e)
    out.sort(key=lambda e: (PROBLEM_ORDER.get(e["problem"], 9), e["problem"], e["n"], e["p"], e["instance"]))
    return out


# ------------------------------------------------------------------ tables
TABLES = [
    ("Table 1. End-to-end state error delta_2 against the mpmath reference", "tab:accuracy-delta2", [
        ("C++ FP64", "cpp_delta_2", "e"),
        ("FPGA, FP64 words", "fpga_fp64_delta_2", "e"),
        ("FPGA, exact words", "fpga_exact_delta_2", "e"),
        ("C++ / FPGA (exact)", "gain_exact_vs_cpp", "x"),
        ("FPGA exact, renorm.", "fpga_exact_delta_2_ren", "e"),
        ("Aer", "aer_delta_2", "e"),
        ("runs", "runs", "i")]),
    ("Table 2. FPGA error budget (against an ideal datapath on the same words)", "tab:accuracy-budget", [
        ("Input floor, FP64 words", "fpga_fp64_input_floor", "e"),
        ("Input floor, exact words", "fpga_exact_input_floor", "e"),
        ("Datapath error", "fpga_exact_datapath_err", "e"),
        ("Norm loss per layer", "fpga_exact_norm_loss_per_layer", "e"),
        ("Residual after renorm.", "fpga_exact_residual_ren", "e")]),
    ("Table 3. Relative energy error against the mpmath reference", "tab:accuracy-energy", [
        ("C++ FP64", "cpp_rel_E_err", "e"),
        ("FPGA, FP64 words", "fpga_fp64_rel_E_err", "e"),
        ("FPGA, exact words", "fpga_exact_rel_E_err", "e"),
        ("FPGA exact, renorm.", "fpga_exact_rel_E_err_ren", "e"),
        ("Aer", "aer_rel_E_err", "e")]),
]


def fmt(x, kind, tex=False):
    if x is None:
        return "--" if tex else "–"
    if kind == "i":
        return str(int(x))
    if kind == "x":
        return f"{x:.3g}$\\times$" if tex else f"{x:.3g}×"
    s = f"{x:.2e}"
    if not tex:
        return s
    mant, exp = s.split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def key_columns(entries):
    """Show the instance ID only where one (problem, n, p) has several instances."""
    count = defaultdict(set)
    for e in entries:
        count[(e["problem"], e["n"], e["p"])].add(e["instance"])
    return any(len(v) > 1 for v in count.values())


def build_tables(entries):
    show_inst = key_columns(entries)
    tables = []
    for title, label, cols in TABLES:
        cols = [c for c in cols if c[2] == "i" or any(e[c[1]] is not None for e in entries)]
        if not [c for c in cols if c[2] != "i"]:
            continue
        rows = [e for e in entries if any(e[c[1]] is not None for c in cols if c[2] != "i")]
        tables.append((title, label, cols, rows, show_inst))
    return tables


def markdown(tables):
    lines = []
    for title, _, cols, rows, show_inst in tables:
        head = ["Problem", "n", "p"] + (["instance"] if show_inst else []) + [c[0] for c in cols]
        lines += [f"\n{title}\n", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for e in rows:
            cells = [e["problem"], str(e["n"]), str(e["p"])] + ([e["instance"][:6]] if show_inst else [])
            lines.append("| " + " | ".join(cells + [fmt(e[c[1]], c[2]) for c in cols]) + " |")
    return "\n".join(lines)


def stack(label):
    """Two-line LaTeX column header: split at the comma, or at the middle space."""
    if ", " in label:
        a, b = label.split(", ", 1)
    elif " " in label and len(label) > 10:
        words = label.split(" ")
        k = len(words) // 2
        a, b = " ".join(words[:k]), " ".join(words[k:])
    else:
        return label
    return f"\\shortstack{{{a}\\\\{b}}}"


def latex(tables):
    out = ["% Generated by summarise_accuracy.py; needs \\usepackage{booktabs} and \\usepackage{graphicx}.",
           "% Edit the captions, and delete columns you do not need."]
    for title, label, cols, rows, show_inst in tables:
        head = ["Problem", "$n$", "$p$"] + (["Instance"] if show_inst else []) + [stack(c[0]) for c in cols]
        align = "l" + "r" * (len(head) - 1)
        caption = title.split(". ", 1)[1].replace("delta_2", r"$\delta_2$")
        out += ["\\begin{table}[htbp]", "  \\centering", "  \\small",
                f"  \\caption{{{caption}}}",
                f"  \\label{{{label}}}",
                "  \\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%",
                f"  \\begin{{tabular}}{{{align}}}", "    \\toprule",
                "    " + " & ".join(head) + " \\\\", "    \\midrule"]
        for e in rows:
            prob = e["problem"].replace("K_n", "$K_n$")
            cells = [prob, str(e["n"]), str(e["p"])] + ([f"\\texttt{{{e['instance'][:6]}}}"] if show_inst else [])
            out.append("    " + " & ".join(cells + [fmt(e[c[1]], c[2], tex=True) for c in cols]) + " \\\\")
        out += ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}", ""]
    return "\n".join(out)


def summary_lines(entries):
    lines = ["\nSummary"]
    pairs = [e for e in entries if e["gain_exact_vs_cpp"] is not None]
    if pairs:
        better = sum(1 for e in pairs if e["gain_exact_vs_cpp"] > 1)
        g = [e["gain_exact_vs_cpp"] for e in pairs]
        lines.append(f"- FPGA (exact words) has a smaller delta_2 than C++ on {better} of {len(pairs)} instances; "
                     f"C++ / FPGA ratio {min(g):.3g} to {max(g):.3g}.")
        ren = [e["cpp_delta_2"] / e["fpga_exact_delta_2_ren"] for e in pairs if e["fpga_exact_delta_2_ren"]]
        if ren:
            lines.append(f"- After renormalising the FPGA state: ratio {min(ren):.3g} to {max(ren):.3g}.")
    paired = [e["gain_exact_vs_fp64"] for e in entries if e["gain_exact_vs_fp64"] is not None]
    if paired:
        lines.append(f"- Exact words against FP64 words on the same instance ({len(paired)} pairs): "
                     f"delta_2 smaller by {min(paired):.3g} to {max(paired):.3g} times.")
    loss = [e["fpga_exact_norm_loss_per_layer"] for e in entries if e["fpga_exact_norm_loss_per_layer"] is not None]
    if loss:
        lines.append(f"- FPGA norm loss per layer (exact words): {min(loss):.3g} to {max(loss):.3g}.")
    lines.append(f"- Accuracy criterion (delta_2 and relative energy error <= {CRITERION:g}):")
    for name, kind in (("C++ FP64", "cpp"), ("FPGA, FP64 words", "fpga_fp64"),
                       ("FPGA, exact words", "fpga_exact"), ("Aer", "aer")):
        d = [e[f"{kind}_delta_2"] for e in entries if e[f"{kind}_delta_2"] is not None]
        en = [e[f"{kind}_rel_E_err"] for e in entries if e[f"{kind}_rel_E_err"] is not None]
        if d:
            ok = max(d) <= CRITERION and (not en or max(en) <= CRITERION)
            lines.append(f"    {name:18s} largest delta_2 {max(d):.3g}, largest rel. energy error "
                         f"{max(en):.3g}  ->  {'met' if ok else 'NOT met'}  ({len(d)} instances)")
    return "\n".join(lines)


def write_csv(path, entries):
    fields = list(entries[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for e in entries:
            w.writerow({k: ("" if v is None else v) for k, v in e.items()})


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="CSV files from compare_accuracy.py (quoted patterns allowed)")
    ap.add_argument("--out", default="accuracy_tables", help="output name without extension (default accuracy_tables)")
    ap.add_argument("--problem", help="only this problem class, e.g. random or 'Max-Cut K_n'")
    args = ap.parse_args()

    entries = summarise(read_rows(args.csv))
    if args.problem:
        entries = [e for e in entries if e["problem"] == args.problem]
    if not entries:
        raise SystemExit("no rows to summarise")
    tables = build_tables(entries)
    md = markdown(tables) + "\n" + summary_lines(entries) + "\n"
    print(md)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    out.with_suffix(".tex").write_text(latex(tables), encoding="utf-8")
    write_csv(out.with_suffix(".csv"), entries)
    print(f"Written: {out.with_suffix('.md')}, {out.with_suffix('.csv')}, {out.with_suffix('.tex')}")


if __name__ == "__main__":
    main()