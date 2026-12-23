"""
check_expectation.py - compare the board's <H> (--get-state False) with C++, Aer and the read-back state

    python check_expectation.py                # reads ..\\results\\simple next to this script
    python check_expectation.py path\\to\\simple

One line per FPGA expectation-mode configuration (repeats grouped). All errors are |dE| / max|eps|.
    vs C++     board <H> against the FP64 C++ reference (always)
    vs Aer     board <H> against Aer on the same graph and angles (--ref-aer, Max-Cut only)
    C++/Aer    the two references against each other (should be ~1e-15; if not, suspect the references)
    vs state   board <H> against <H> from the read-back state of a --get-state True run that sent the
               board exactly the same words (isolates the on-chip expectation module)
    2*d2       bound from the state run: |dE|/max|eps| <= 2*delta_2 + delta_2^2 (delta_2 = FPGA vs C++)
    CORDIC     expected error from the CORDIC 1/K gain alone: 4.13e-15 * p * |E| / max|eps|
    flag       OK if vs C++ (and vs Aer) < 1e-12 and, when a state run exists, vs C++ <= the 2*d2 bound
    rep        "same" if every repeat returned the same <H>
Writes expectation_check.csv next to runs.csv.
"""
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "results" / "simple"
LIMIT = 1e-12            # flag errors above this
GAIN_LOSS = 2.066e-15    # CORDIC 1/K gain loss per layer (amplitude); <H> loses about twice that


def num(r, k):
    return float(r[k]) if r.get(k, "") not in ("", None) else None


def fmt(x):
    return f"{x:9.1e}" if x is not None else f"{'-':>9}"


rows = list(csv.DictReader(open(OUT / "runs.csv", encoding="utf-8")))
fpga = [r for r in rows if (r["sim"] or "fpga") == "fpga"]


def words_id(r):
    """Fingerprint of everything sent to the board (H, gamma, cos, sin words and the start state)."""
    try:
        d = np.load(OUT / r["folder"] / "data.npz")
    except (OSError, KeyError):
        return None
    sent = sorted(k for k in d.files if k.startswith("sent_"))
    if not sent:
        return None
    h = hashlib.md5()
    for k in sent + ["sv0"]:
        h.update(k.encode()), h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


exp_runs, state_E = defaultdict(list), {}
for r in fpga:
    wid = words_id(r)
    if r["io"].endswith("+exp"):
        exp_runs[(r["mode"], r["graph"], r["NQ"], r["Np"], r["io"], wid)].append(r)
    elif wid is not None and num(r, "expectation") is not None:
        state_E[wid] = (num(r, "expectation"), num(r, "delta_2"))   # <H> and delta_2 of the state run

table = []
print(f"\n{'mode':7}{'graph':9}{'n':>3}{'p':>4}{'reps':>5}{'E board':>18}{'vs C++':>10}{'vs Aer':>10}"
      f"{'C++/Aer':>10}{'vs state':>10}{'2*d2':>10}{'CORDIC':>10}  rep  flag")
for k, rs in sorted(exp_runs.items(), key=lambda kv: (kv[0][0], int(kv[0][2]), int(kv[0][3]))):
    r0 = rs[0]
    eps = np.load(OUT / r0["folder"] / "data.npz")["eps"]
    scale = float(np.max(np.abs(eps)))
    p = int(r0["Np"])
    Es = [num(r, "expectation") for r in rs]
    E, E_cpp, E_aer = Es[-1], num(r0, "expectation_cpp"), num(r0, "expectation_aer")
    E_st, d2 = state_E.get(k[-1], (None, None))
    bound = 2 * d2 + d2 ** 2 if d2 is not None else None
    err = lambda a, b: abs(a - b) / scale if a is not None and b is not None else None
    line = {"mode": r0["mode"], "graph": r0["graph"], "n": int(r0["NQ"]), "p": p, "repeats": len(rs),
            "E_board": E, "E_cpp": E_cpp, "E_aer": E_aer, "E_state": E_st,
            "err_vs_cpp": err(E, E_cpp), "err_vs_aer": err(E, E_aer), "err_cpp_vs_aer": err(E_cpp, E_aer),
            "err_vs_state": err(E, E_st), "bound_2delta2": bound, "cordic_model": 2 * GAIN_LOSS * p * abs(E) / scale,
            "repeats_same": len(set(Es)) == 1, "folder": r0["folder"]}
    worst = max(v for v in (line["err_vs_cpp"], line["err_vs_aer"]) if v is not None)
    line["flag"] = "OK" if worst < LIMIT and (bound is None or line["err_vs_cpp"] <= bound) else "CHECK"
    table.append(line)
    print(f"{line['mode']:7}{line['graph']:9}{line['n']:>3}{p:>4}{len(rs):>5}{E:>18.12f}"
          f"{fmt(line['err_vs_cpp'])} {fmt(line['err_vs_aer'])} {fmt(line['err_cpp_vs_aer'])} "
          f"{fmt(line['err_vs_state'])} {fmt(bound)} {fmt(line['cordic_model'])}  {'same' if line['repeats_same'] else 'DIFF':4} "
          f"{line['flag']}")

if not table:
    sys.exit(f"no FPGA rows with io ending '+exp' in {OUT / 'runs.csv'}")
with open(OUT / "expectation_check.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
print(f"\n{len(table)} configurations; errors are |dE|/max|eps|; flag CHECK if vs C++ or vs Aer >= {LIMIT:.0e} or vs C++ > 2*d2")
print(f"written: {OUT / 'expectation_check.csv'}")