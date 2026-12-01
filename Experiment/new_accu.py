#!/usr/bin/env python3
"""
compare_accuracy.py - accuracy of QAOA state vectors against an mpmath reference.

What it reports for each data.npz
---------------------------------
1. End-to-end accuracy of every simulator state against the exact reference.
2. The FPGA input words: how far each word is from its exact value, in half steps
   of its format (1.00 or less = correctly rounded).
3. The FPGA error budget, against an "ideal datapath": the same words processed with
   exact arithmetic (exact phase reduction, exact cos/sin, no rounding):
     input floor      ideal datapath vs exact reference (the best these words allow)
     datapath_err     FPGA vs ideal datapath (all error made on the board)
     norm_loss/layer  (||FPGA|| / ||ideal|| - 1) / p (the CORDIC 1/K loss)
     residual_ren     FPGA rescaled to the ideal norm vs ideal datapath
   The words are the saved sent_* words (runs made with the patched driver). For older
   runs they are rebuilt as the FP64 driver built them, and the output says so.

Reference
---------
For each layer k = 1..p, applied to the stored initial state sv0:
    cost layer : a_x <- a_x * exp(+i * gamma_k * eps_x)   (the sign of the FPGA and qaoa_sim.cpp)
    mixer layer: exp(-i * beta_k * X) on every qubit
with the original (unscaled) eps, gammas and betas. Every binary64 input converts to
mpmath exactly, so the only error is mpmath rounding; the script checks it by
recomputing the reference with 64 more bits.

Simulator states
----------------
* 'state_<name>' arrays in data.npz (complex128): e.g. fpga (FP64 copy), cpp, aer;
* 'words_<name>' arrays (int64 Q3.61, real then imaginary), read exactly and labelled
  '<name>_raw': words_fpga is the FPGA output as read from the board;
* Q3.61 hex files given with --hex NAME=FILE (only with a single data file).

End-to-end metrics
------------------
delta_2        ||psi - psi_ref||_2
delta_inf      max_x |psi_x - psi_ref,x|
norm_drift     ||psi|| - ||psi_0||
delta_2_ren    delta_2 after rescaling psi to ||psi_0|| (removes a uniform norm loss)
rel_E_err      |<H>_psi - <H>_ref| / |<H>_ref|,  <H> = sum_x |a_x|^2 eps_x
rel_E_err_ren  the same with <H>_psi divided by ||psi||^2 / ||psi_0||^2

Usage (Windows: quote patterns so that Python expands them)
-----
    python compare_accuracy.py results/simple/20261129-210004_random_n4_p1/data.npz
    python compare_accuracy.py "results/simple/20261129-*/data.npz" --csv accuracy.csv
    python compare_accuracy.py data.npz --hex fpga_hex=resultFPGA-NQ4-NP1-r0.txt
Options: --prec BITS (default 128), --skip-check (no +64-bit check),
         --no-datapath (end-to-end only; about a third faster).
Comparison tables: python summarise_accuracy.py accuracy.csv (pairs runs of the same instance).
"""
import argparse
import csv
import glob
import hashlib
from pathlib import Path

import numpy as np
from mpmath import mp

FRAC = {"H": 59, "gamma": 58, "cos": 61, "sin": 61}   # Q5.59, Q6.58, Q3.61, Q3.61
STATE_FRAC = 61                                       # Q3.61 state words
COLUMNS = ["data", "problem", "instance", "n", "p", "prec_bits", "input_words", "words_source", "ref_check", "fp64_floor",
           "simulator", "delta_2", "delta_inf", "norm_drift", "delta_2_ren", "rel_E_err",
           "rel_E_err_ren", "input_floor", "datapath_err", "norm_loss_per_layer", "residual_ren"]


# ------------------------------------------------------------------ input
def complex_to_mp(values):
    """complex128 values -> mpc, exactly (binary64 -> mpf has no rounding)."""
    return [mp.mpc(float(v.real), float(v.imag)) for v in values]


def words_to_mp(words, n_states):
    """Signed Q3.61 integers (real words, then imaginary words) -> mpc, exactly."""
    if len(words) != 2 * n_states:
        raise ValueError(f"expected {2 * n_states} words, got {len(words)}")
    w = [int(x) for x in words]
    return [mp.mpc(mp.ldexp(re, -STATE_FRAC), mp.ldexp(im, -STATE_FRAC))
            for re, im in zip(w[:n_states], w[n_states:])]


def read_hex(path, n_states):
    """Two's-complement 64-bit hex words, one per line."""
    words = [int(line, 16) for line in Path(path).read_text().split()]
    words = [w - (1 << 64) if w >= (1 << 63) else w for w in words]
    return words_to_mp(words, n_states)


def fp64_driver_words(eps, gammas, betas):
    """The words the FP64 driver sent before the exact_words option (Fpga_sim._scale_H_gamma
    followed by np.rint(value * 2^f))."""
    S = np.max(np.abs(eps))
    Hs = eps / np.sqrt(2.0 * S) if S else eps.copy()
    gs = gammas * np.sqrt(S) / (np.pi * np.sqrt(2.0)) if S else gammas.copy()
    vals = {"H": Hs, "gamma": gs, "cos": np.cos(betas), "sin": np.sin(betas)}
    return {k: [int(x) for x in np.rint(np.asarray(v, dtype=np.float64) * (1 << FRAC[k]))]
            for k, v in vals.items()}


def problem_info(z):
    """Problem label (random, Max-Cut 3-regular, Max-Cut K_n, ...) and an instance ID: the
    first 10 hex digits of a hash of eps, sv0, gammas and betas, so that runs of the same
    problem (for example with FP64 and with exact words) can be paired."""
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

def load(path, hex_files):
    with np.load(path, allow_pickle=False) as z:
        problem, instance = problem_info(z)
        eps = np.asarray(z["eps"], dtype=np.float64)
        sv0 = np.asarray(z["sv0"], dtype=np.complex128)
        gammas = np.asarray(z["gammas"], dtype=np.float64)
        betas = np.asarray(z["betas"], dtype=np.float64)
        N = len(eps)
        if N == 0 or N & (N - 1) or len(sv0) != N or len(gammas) != len(betas):
            raise ValueError("inconsistent eps / sv0 / gammas / betas")
        states = {}
        for key in z.files:
            if key.startswith("state_"):
                states[key[6:]] = complex_to_mp(z[key])
            elif key.startswith("words_"):
                states[key[6:] + "_raw"] = words_to_mp(z[key], N)
        sent = {k: [int(x) for x in z["sent_" + k]] for k in FRAC if "sent_" + k in z.files}
        input_words = str(z["input_words"]) if "input_words" in z.files else ""
    for item in hex_files:
        name, _, file = item.partition("=")
        if not file:
            raise ValueError(f"--hex expects NAME=FILE, got {item!r}")
        states[name] = read_hex(file, N)
    if not states:
        raise ValueError("no simulator states found")
    for name, s in states.items():
        if len(s) != N:
            raise ValueError(f"{name}: {len(s)} amplitudes, expected {N}")

    has_fpga = any(name.startswith("fpga") for name in states)
    if len(sent) == len(FRAC):
        words, source = sent, "saved (sent_*)"
    elif has_fpga:
        words, source = fp64_driver_words(eps, gammas, betas), "rebuilt as the FP64 driver built them"
        input_words = input_words or "fp64"
    else:
        words, source = None, ""
    return eps, sv0, gammas, betas, states, words, source, input_words, problem, instance


# ------------------------------------------------------------------ evolution
def evolve(state, costs, layers):
    """Apply QAOA layers to state (list of mpc). costs: one value per basis state.
    layers: list of (angle, c, s): cost phase exp(i*angle(cost)), then exp(-i beta X)
    on every qubit with c = cos(beta), s = sin(beta)."""
    N = len(state)
    for angle, c, s in layers:
        phase = {}                                   # Max-Cut repeats cost values
        for x, h in enumerate(costs):
            if h not in phase:
                phase[h] = mp.expj(angle(h))
            state[x] *= phase[h]
        minus_is = mp.mpc(0, -s)
        bit = 1
        while bit < N:
            for i in range(N):
                if not i & bit:
                    j = i | bit
                    a, b = state[i], state[j]
                    state[i] = c * a + minus_is * b
                    state[j] = minus_is * a + c * b
            bit <<= 1
    return state


def qaoa_reference(sv0, eps, gammas, betas):
    """Exact-input QAOA evolution at the current mp.prec."""
    layers = []
    for g, b in zip(gammas, betas):
        g, b = mp.mpf(float(g)), mp.mpf(float(b))
        layers.append((lambda e, g=g: g * e, mp.cos(b), mp.sin(b)))
    return evolve(complex_to_mp(sv0), [mp.mpf(float(e)) for e in eps], layers)


def datapath_phase(product):
    """FPGA phase from the integer product of a Q6.58 gamma word and a Q5.59 H word
    (scale 2^117): reduced exactly to [-pi, pi) by keeping the low 117 bits."""
    w = (product + (1 << 116)) % (1 << 117) - (1 << 116)
    return mp.pi * mp.ldexp(w, -116)


def ideal_datapath(sv0, words):
    """The FPGA's words processed with exact arithmetic."""
    init = [mp.mpc(mp.ldexp(int(np.rint(v.real * 2.0 ** STATE_FRAC)), -STATE_FRAC),
                   mp.ldexp(int(np.rint(v.imag * 2.0 ** STATE_FRAC)), -STATE_FRAC)) for v in sv0]
    layers = [(lambda h, g=g: datapath_phase(g * h), mp.ldexp(c, -FRAC["cos"]), mp.ldexp(s, -FRAC["sin"]))
              for g, c, s in zip(words["gamma"], words["cos"], words["sin"])]
    return evolve(init, words["H"], layers)


def word_check(words, eps, gammas, betas):
    """Largest error of each word type, in half steps of its format, and whether every
    word equals the exact value correctly rounded."""
    e = [mp.mpf(float(x)) for x in eps]
    S = max(abs(x) for x in e)
    exact = {"H": [x / mp.sqrt(2 * S) for x in e] if S else e,
             "gamma": [mp.mpf(float(g)) * mp.sqrt(S) / (mp.pi * mp.sqrt(2)) if S else mp.mpf(float(g))
                       for g in gammas],
             "cos": [mp.cos(mp.mpf(float(b))) for b in betas],
             "sin": [mp.sin(mp.mpf(float(b))) for b in betas]}
    out = {}
    for k, xs in exact.items():
        f = FRAC[k]
        half_steps = max(abs(mp.ldexp(w, -f) - x) for w, x in zip(words[k], xs)) / mp.ldexp(1, -f - 1)
        rounded = all(w == int(mp.nint(mp.ldexp(x, f))) for w, x in zip(words[k], xs))
        out[k] = (half_steps, rounded)
    return out


# ------------------------------------------------------------------ metrics
def norm(v):
    return mp.sqrt(mp.fsum(a.real ** 2 + a.imag ** 2 for a in v))


def energy(v, eps):
    return mp.fsum((a.real ** 2 + a.imag ** 2) * mp.mpf(float(e)) for a, e in zip(v, eps))


def distance(u, v):
    d = [abs(a - b) for a, b in zip(u, v)]
    return mp.sqrt(mp.fsum(x * x for x in d)), max(d)


def end_to_end(state, ref, eps, norm0, E_ref):
    d2, dinf = distance(state, ref)
    n = norm(state)
    ren = [a * (norm0 / n) for a in state] if n else state
    E = energy(state, eps)
    return {"delta_2": d2, "delta_inf": dinf, "norm_drift": n - norm0,
            "delta_2_ren": distance(ren, ref)[0],
            "rel_E_err": abs(E - E_ref) / abs(E_ref) if E_ref else mp.nan,
            "rel_E_err_ren": abs(E * norm0 ** 2 / n ** 2 - E_ref) / abs(E_ref) if E_ref and n else mp.nan}


def budget(state, ideal, p):
    n_s, n_i = norm(state), norm(ideal)
    ren = [a * (n_i / n_s) for a in state]
    return {"datapath_err": distance(state, ideal)[0], "norm_loss_per_layer": (n_s / n_i - 1) / p,
            "residual_ren": distance(ren, ideal)[0]}


def fmt(x):
    return mp.nstr(x, 3, min_fixed=0, max_fixed=0)


# ------------------------------------------------------------------ one file
def analyse(path, args):
    eps, sv0, gammas, betas, states, words, source, input_words, problem, instance = load(path, args.hex)
    n, p = len(eps).bit_length() - 1, len(gammas)

    ref = qaoa_reference(sv0, eps, gammas, betas)
    norm0 = norm(complex_to_mp(sv0))
    E_ref = energy(ref, eps)
    check = None
    if not args.skip_check:
        with mp.workprec(mp.prec + 64):
            check = distance(ref, qaoa_reference(sv0, eps, gammas, betas))[0]
    floor64 = distance(complex_to_mp(np.array([complex(float(a.real), float(a.imag)) for a in ref])), ref)[0]

    print(f"\n{path}:  {problem} (instance {instance}), n = {n}, p = {p}, input words = {input_words or '-'}, reference at {mp.prec} bits")
    print(f"  reference check (+64 bits)  {fmt(check) if check is not None else 'skipped'}")
    print(f"  reference norm drift        {fmt(norm(ref) - norm0)}")
    print(f"  initial norm - 1            {fmt(norm0 - 1)}")
    print(f"  FP64 storage floor delta_2  {fmt(floor64)}")
    print(f"  reference energy <H>        {mp.nstr(E_ref, 17)}")

    base = {"data": str(path), "problem": problem, "instance": instance, "n": n, "p": p, "prec_bits": mp.prec, "input_words": input_words,
            "words_source": source, "ref_check": fmt(check) if check is not None else "",
            "fp64_floor": fmt(floor64)}
    cols = ["delta_2", "delta_inf", "norm_drift", "delta_2_ren", "rel_E_err", "rel_E_err_ren"]
    print("\n  End-to-end accuracy against the mpmath reference")
    print(f"    {'simulator':12s}" + "".join(f"{c:>14s}" for c in cols))
    rows = {}
    for name, state in states.items():
        m = end_to_end(state, ref, eps, norm0, E_ref)
        print(f"    {name:12s}" + "".join(f"{fmt(m[c]):>14s}" for c in cols))
        rows[name] = {**base, "simulator": name, **{c: mp.nstr(m[c], 17) for c in cols}}

    fpga_names = [name for name in states if name.startswith("fpga")]
    if words is not None and fpga_names and not args.no_datapath:
        wc = word_check(words, eps, gammas, betas)
        print(f"\n  FPGA input words ({source}): largest error in half steps of each format")
        print("    " + "   ".join(f"{k} {float(h):.3g}" for k, (h, _) in wc.items())
              + f"     all correctly rounded: {'yes' if all(r for _, r in wc.values()) else 'no'}")
        ideal = ideal_datapath(sv0, words)
        floor_in = distance(ideal, ref)[0]
        print(f"\n  FPGA error budget, against an ideal datapath on the same words")
        print(f"    input floor (ideal datapath vs reference)  {fmt(floor_in)}")
        bcols = ["datapath_err", "norm_loss_per_layer", "residual_ren"]
        print(f"    {'simulator':12s}" + "".join(f"{c:>21s}" for c in bcols))
        for name in fpga_names:
            b = budget(states[name], ideal, p)
            print(f"    {name:12s}" + "".join(f"{fmt(b[c]):>21s}" for c in bcols))
            rows[name].update(input_floor=mp.nstr(floor_in, 17), **{c: mp.nstr(b[c], 17) for c in bcols})
    return list(rows.values())


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="data.npz files or quoted patterns, e.g. \"results/simple/2026*/data.npz\"")
    ap.add_argument("--hex", action="append", default=[], metavar="NAME=FILE",
                    help="extra Q3.61 hex result file (repeatable; single data file only)")
    ap.add_argument("--prec", type=int, default=128, help="mpmath precision in bits (default 128)")
    ap.add_argument("--skip-check", action="store_true", help="skip the reference recomputed at prec+64 bits")
    ap.add_argument("--no-datapath", action="store_true", help="end-to-end accuracy only")
    ap.add_argument("--csv", type=Path, help="append one row per simulator to this CSV file")
    args = ap.parse_args()
    if args.prec < 120:
        ap.error("--prec must be at least 120 (the FPGA phase product has 117 bits)")

    files = []
    for item in args.data:
        matches = sorted(glob.glob(item)) if any(ch in item for ch in "*?[") else [item]
        if not matches:
            ap.error(f"no file matches {item}")
        files += [Path(m) for m in matches]
    if args.hex and len(files) > 1:
        ap.error("--hex needs a single data file")

    if args.csv and args.csv.exists() and args.csv.stat().st_size:
        with args.csv.open(newline="") as f:
            if next(csv.reader(f)) != COLUMNS:
                ap.error(f"{args.csv} has different columns; choose a new CSV file")

    mp.prec = args.prec
    for path in files:
        rows = analyse(path, args)
        if args.csv:
            new = not args.csv.exists() or args.csv.stat().st_size == 0
            with args.csv.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
                if new:
                    w.writeheader()
                w.writerows(rows)
    if args.csv:
        print(f"\nResults appended to {args.csv}")


if __name__ == "__main__":
    main()