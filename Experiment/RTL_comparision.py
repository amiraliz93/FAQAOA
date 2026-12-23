"""
compare_rtl.py - compare RTL simulation output (result_sim*.txt) with the Python/C++ reference

Flow
    1. python Experiment/qaoa_experiment.py --port "" ...   -> all_test_cmd.sv + results/simple/<run>/data.npz
    2. run top1cmd_tb in Questa                              -> result_sim0.txt, result_sim1.txt
    3. python compare_rtl.py results/simple/<run> path/to/result_sim0.txt [more result files]
           [--board results/simple/<board run>]   # optional: a board run of the same problem

Each result file is read as signed 64-bit words, one per line:
    2 words           -> expectation mode: <H>/c in Q5.59, then the cycle counter
    2*2^n + 1 words   -> state mode: 2^n real, 2^n imaginary (Q3.61), then the cycle counter
Errors are |dE| / max|eps| (energy) and delta_2 (state), all against the FP64 C++ state in data.npz.
Writes one line per result file to rtl_check.csv in the run folder.
"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

Q_STATE, Q_EXP = 61, 59


def read_words(path):
    words, timeouts = [], 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("0x"):
            w = int(line, 16)
            words.append(w - (1 << 64) if w >= 1 << 63 else w)
        elif "time out" in line:
            timeouts += 1
    return np.array(words, dtype=np.int64), timeouts


ap = argparse.ArgumentParser()
ap.add_argument("run", help="run folder with data.npz (from the --port \"\" run that wrote all_test_cmd.sv)")
ap.add_argument("results", nargs="+", help="result_sim*.txt files from the RTL simulation")
ap.add_argument("--board", help="optional run folder of a board run of the same problem (bit-exact check)")
args = ap.parse_args()

d = np.load(Path(args.run) / "data.npz")
eps, ref = d["eps"], d["state_cpp"]
N, scale = len(eps), float(np.max(np.abs(eps)))
h = d["sent_H"].astype(float) / 2 ** Q_EXP                   # H words actually sent (Q5.59)
c = float(eps @ h / (h @ h))                                  # <H> = c * sum h |psi|^2
E_cpp = float(eps @ np.abs(ref) ** 2)
p = len(d["gammas"])
print(f"run {Path(args.run).name}: n = {int(np.log2(N))}, p = {p}, E_cpp = {E_cpp:.12f}, scale c = {c:.6f}")

board = None
if args.board:
    b = np.load(Path(args.board) / "data.npz")
    board = b["words_fpga"] if "words_fpga" in b.files and b["words_fpga"].any() else None
    if board is None:
        print(f"  --board: no non-zero board words in {args.board}")

lines, state_rtl, state_words = [], None, None
for f in args.results:                                        # state files first, so exp files can use them
    w, _ = read_words(f)
    if len(w) == 2 * N + 1:
        state_words = w[:-1]
        state_rtl = state_words[:N] / 2 ** Q_STATE + 1j * state_words[N:] / 2 ** Q_STATE

for f in args.results:
    w, timeouts = read_words(f)
    line = {"file": Path(f).name, "mode": "", "counter": int(w[-1]) if len(w) else "", "timeouts": timeouts}
    if len(w) == 2 * N + 1:
        psi = w[:N] / 2 ** Q_STATE + 1j * w[N:-1] / 2 ** Q_STATE
        E = float(eps @ np.abs(psi) ** 2)
        line.update(mode="state", E_rtl=E, err_vs_cpp=abs(E - E_cpp) / scale,
                    delta_2=float(np.linalg.norm(psi - ref)), delta_inf=float(np.max(np.abs(psi - ref))),
                    norm_loss=1 - float(np.sum(np.abs(psi) ** 2)))
        if board is not None and len(board) == 2 * N:
            line["board_word_mismatches"] = int(np.count_nonzero(w[:-1] != board))
        print(f"  {line['file']}: state  delta_2 = {line['delta_2']:.2e}, |dE|/max|eps| = "
              f"{line['err_vs_cpp']:.2e}, 1 - norm^2 = {line['norm_loss']:.2e}, counter = {line['counter']:,}"
              + (f", words != board: {line['board_word_mismatches']}" if "board_word_mismatches" in line else ""))
    elif len(w) == 2:
        E = w[0] / 2 ** Q_EXP * c
        line.update(mode="expectation", E_rtl=E, err_vs_cpp=abs(E - E_cpp) / scale, exp_word=f"0x{int(w[0]) & (2**64 - 1):016x}")
        msg = f"  {line['file']}: <H>    E_rtl = {E:.12f}, |dE|/max|eps| = {line['err_vs_cpp']:.2e}, counter = {line['counter']:,}"
        if state_rtl is not None:
            # the word the expectation module should give for the RTL's own final state
            # exact integer sum: word = sum H_w * (re_w^2 + im_w^2) / 2^122 (Q5.59 x Q3.61^2 -> Q5.59)
            acc = sum(int(hw) * (int(r) ** 2 + int(i) ** 2)
                      for hw, r, i in zip(d["sent_H"], state_words[:N], state_words[N:]))
            line["err_vs_rtl_state"] = abs(E - float(eps @ np.abs(state_rtl) ** 2)) / scale
            line["lsb_off"] = float(Fraction(int(w[0])) - Fraction(acc, 1 << (2 * Q_STATE)))
            msg += f"; vs RTL state {line['err_vs_rtl_state']:.2e} ({line['lsb_off']:+.1f} LSB)"
            if w[0] in (state_words[0], state_words[N]):
                msg += "\n    WARNING: expectation word equals the first state amplitude: the module output is not <H>"
        print(msg)
    else:
        line["mode"] = f"unknown ({len(w)} words)"
        print(f"  {line['file']}: {len(w)} words, expected 2 or {2 * N + 1} for n = {int(np.log2(N))}")
    if timeouts:
        print(f"    {timeouts} 'waiting time out' lines in the file")
    lines.append(line)

cols = ["file", "mode", "E_rtl", "err_vs_cpp", "err_vs_rtl_state", "lsb_off", "delta_2", "delta_inf",
        "norm_loss", "board_word_mismatches", "exp_word", "counter", "timeouts"]
out = Path(args.run) / "rtl_check.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    wr.writeheader()
    wr.writerows(lines)
print(f"written: {out}")