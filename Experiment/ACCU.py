import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from mpmath import mp

def real(x):
    # Convert the stored binary64 value exactly, not its decimal display.

    return mp.mpf(float(x))

def complex_state(values):# NumPy complex state vector into a list of arbitrary-precision complex numbers
    return [mp.mpc(real(x.real), real(x.imag)) for x in values]

def fixed_word(x, bits):
    # Reproduce the host's binary64 scaling and nearest-even rounding.
    return int(round(float(x) * (1 << bits)))

def fixed(x, bits):
    # converts the fixed-point integer word back into its represented real value using arbitrary precision
    return mp.mpf(fixed_word(x, bits)) / (1 << bits)


def simulate(initial, costs, gammas, mixer, phase):
    """Apply exp(+i*phase) followed by exp(-i*beta*X) on each qubit."""
    state = initial.copy()
    for gamma, (c, s) in zip(gammas, mixer):
        # A Max-Cut diagonal repeats many cost values: reuse phase factors.
        @lru_cache(maxsize=None)
        def rotation(cost):
            angle = phase(gamma, cost)
            return mp.exp(mp.j * angle)

        state = [a * rotation(h) for a, h in zip(state, costs)]
        rotation.cache_clear()
        minus_is = -mp.j * s
        step = 1
        while step < len(state):
            for start in range(0, len(state), 2 * step):
                for i in range(start, start + step):
                    j = i + step
                    a, b = state[i], state[j]
                    state[i] = c * a + minus_is * b
                    state[j] = minus_is * a + c * b
            step *= 2
    return state


def compare(state, reference):
    errors = [abs(a - b) for a, b in zip(state, reference)]
    return {
        'delta_2': mp.nstr(mp.sqrt(mp.fsum(e * e for e in errors)), 18),
        'delta_inf': mp.nstr(max(errors), 18),
    }


def read_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='data.npz from qaoa_experiment.py')
    parser.add_argument('output', type=Path, help='CSV file to append to')
    parser.add_argument('--prec', type=int, default=128, help='significand bits')
    parser.add_argument('--reference', choices=['all', 'end_to_end'], default='all',
                        help='Use end_to_end only to skip datapath comparisons')
    args = parser.parse_args()
    if args.prec < 64:
        parser.error('--prec must be at least 64 bits')
    return args


def load_data(path):
    """Read the original problem and the available simulator outputs."""
    with np.load(path, allow_pickle=False) as z:
        eps = np.asarray(z['eps'], dtype=np.float64)
        sv0 = np.asarray(z['sv0'], dtype=np.complex128)
        g = np.asarray(z['gammas'], dtype=np.float64)
        b = np.asarray(z['betas'], dtype=np.float64)
        states = {}
        for name in ('fpga', 'cpp', 'aer'):
            key = 'state_' + name
            if key in z:
                states[name] = complex_state(z[key])
        edges = z['edges'] if 'edges' in z else None

    N = len(eps)
    if N == 0 or N & (N - 1) or len(sv0) != N or len(g) != len(b):
        raise ValueError('Invalid state-vector size or angle arrays')
    if not states or any(len(state) != N for state in states.values()):
        raise ValueError('Missing or incorrectly sized output states')

    problem = 'maxcut' if (edges is not None and edges.size) or 'aer' in states else 'random'
    return eps, sv0, g, b, states, problem


def problem_reference(sv0, eps, g, b):
    """High-precision evolution using original, unscaled inputs."""
    mixer = [(mp.cos(real(x)), mp.sin(real(x))) for x in b]
    return simulate(complex_state(sv0), list(map(real, eps)),
                    list(map(real, g)), mixer,
                    lambda gamma, cost: gamma * cost)


def host_inputs(eps, g, b):
    """Reproduce the driver's FP64 preparation, deliberately not in mpmath."""
    S = np.max(np.abs(eps))
    Hs = eps / np.sqrt(2.0 * S) if S else eps.copy()
    gs = g * np.sqrt(S) / (np.pi * np.sqrt(2.0)) if S else g.copy()
    return Hs, gs, np.cos(b), np.sin(b)


def cpp_datapath_reference(sv0, Hs, gs, cb, sb):
    """High-precision evolution using the C++ simulator's FP64 inputs."""
    mixer = [(real(c), real(s)) for c, s in zip(cb, sb)]
    return simulate(complex_state(sv0), list(map(real, Hs)),
                    list(map(real, gs)), mixer,
                    lambda gamma, cost: 2 * mp.pi * gamma * cost)


def fixed_phase(gamma, cost):
    """Exact integer phase product and reduction to [-pi, pi)."""
    word = (gamma * cost + (1 << 116)) % (1 << 117) - (1 << 116)
    return mp.pi * mp.mpf(word) / (1 << 116)


def fpga_datapath_reference(sv0, Hs, gs, cb, sb):
    """High-precision evolution using the FPGA's quantised input words."""
    initial = [mp.mpc(fixed(x.real, 61), fixed(x.imag, 61)) for x in sv0]
    H_words = [fixed_word(x, 59) for x in Hs]
    g_words = [fixed_word(x, 58) for x in gs]
    mixer = [(fixed(c, 61), fixed(s, 61)) for c, s in zip(cb, sb)]
    return simulate(initial, H_words, g_words, mixer, fixed_phase)


def record_result(rows, info, name, kind, state, ref):
    """Calculate the errors, print them, and append one result row."""
    row = dict(problem=info['problem'], n=info['n'], p=info['p'],
               simulator=name, reference=kind, precision_bits=mp.prec,
               **compare(state, ref))
    rows.append(row)
    print(f"{name:18s} {kind:11s} delta_2={row['delta_2']}  delta_inf={row['delta_inf']}", flush=True)


def compare_end_to_end(rows, info, states, sv0, eps, g, b):
    ref = problem_reference(sv0, eps, g, b)
    
    for name, state in states.items():
        record_result(rows, info, name, 'end_to_end', state, ref)
        
    print("Reference norm error:", mp.nstr(norm_error(ref), 18))
    for name, state in states.items():
          print(name, "norm error:",
          mp.nstr(norm_error(state), 18))

    if 'fpga' in states:
        state = states['fpga']
        norm = mp.sqrt(mp.fsum(abs(a)**2 for a in state))
        if norm:
            normalised = [a / norm for a in state]
            record_result(rows, info, 'fpga_renormalised', 'end_to_end', normalised, ref)
        else:
            print('Warning: FPGA state norm is zero; renormalised comparison skipped.')


def compare_datapaths(rows, info, states, sv0, eps, g, b):
    Hs, gs, cb, sb = host_inputs(eps, g, b)
    if 'cpp' in states:
        ref = cpp_datapath_reference(sv0, Hs, gs, cb, sb)
        record_result(rows, info, 'cpp', 'datapath', states['cpp'], ref)
        del ref
    if 'fpga' in states:
        ref = fpga_datapath_reference(sv0, Hs, gs, cb, sb)
        record_result(rows, info, 'fpga', 'datapath', states['fpga'], ref)


def save_results(output, rows):
    """Append results without overwriting previous experiments."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    exists = output.exists() and output.stat().st_size > 0
    if exists:
        with output.open(newline='') as f:
            if next(csv.reader(f)) != fields:
                raise ValueError('CSV header differs; choose a new output filename')
    with output.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} comparisons to {output}')

def norm_error(state):
    norm = mp.sqrt(mp.fsum(abs(a)**2 for a in state))
    return norm - 1

def main():
    # 1. Read settings and load the saved experiment.
    args = read_arguments()
    mp.prec = args.prec
    eps, sv0, g, b, states, problem = load_data(args.data)
    info = dict(problem=problem, n=len(eps).bit_length() - 1, p=len(g))
    rows = []
    print(f"Recomputing n={info['n']}, p={info['p']} at {mp.prec}-bit precision", flush=True)

    # 2. Compare all simulators against the original QAOA problem.
    compare_end_to_end(rows, info, states, sv0, eps, g, b)

    # 3. Optionally compare C++ and FPGA using their actual input formats.
    if args.reference == 'all':
        compare_datapaths(rows, info, states, sv0, eps, g, b)

    # 4. Save the numerical errors.
    save_results(args.output, rows)


if __name__ == '__main__':
    main()