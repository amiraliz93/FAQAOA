"""
qaoa_experiment.py - backend of stats_experiment.py: one QAOA experiment on the FPGA or on
Qiskit Aer, checked against the FP64 C++ reference. Normally started by stats_experiment.py;
it can also be run alone, from any folder:

  python Experiment/qaoa_experiment.py --mode random --NQ 16 --Np 1 --port COM5
  python Experiment/qaoa_experiment.py --mode graph --graph regular --degree 3 --NQ 8 --Np 4 --port COM5
  python Experiment/qaoa_experiment.py --mode graph --NQ 8 --Np 2 --port COM5 --optimise --budget 100 --seed 1
  python Experiment/qaoa_experiment.py --mode graph --NQ 8 --Np 4 --sim aer --repeats 5

Nothing is simulated here; every part comes from the project:
  evaluation     get_qaoa_objective (main/QAOA_objective.py), simulator="fpga" (FPGASimulator;
                 --fast-io sets the driver's fast_io option) or simulator="qiskit" (Aer, CPU)
  C++ reference  build_cpp and cpp_reference in main/Base/Simulators/FPGA/Fpga_sim.py
  cycle model    FpgaDriver.predicted_cycles
  --mode random  random cost diagonal, angles and start state (the problem of the first
                 hardware tests, same seed and numbers)
  --mode graph   Max-Cut on a graph (get_maxcut_terms), starting from |+>

Results go to results/simple/ (show_results.py prints them as tables):
  runs.csv          one row per evaluation (column sim = fpga or aer)
  optimise.csv      one row per optimiser evaluation (with --optimise)
  optimise_summary.csv  one row per optimiser run
  statistics.txt    "FPGA time" blocks (old format) and the "qiskit:" blocks of QAOA_objective.py
  <run folder>/     resultFPGA-*.txt and result-*.txt (hex), data.npz, driver.log
                    (the driver's messages; --verbose shows them on screen instead)

Angles are in the FPGA convention: each layer multiplies amplitude i by exp(+i*gamma*eps_i),
then applies exp(-i*beta*X) to every qubit. Aer's circuit applies exp(-i*(gamma_Q/2)*H), so it
receives gamma_Q = -2*gamma; beta is the same.
"""
import argparse
import csv
import datetime
import functools
import hashlib
import math
import os
import pickle
import random
import sys
import time
from contextlib import chdir, nullcontext, redirect_stdout
from pathlib import Path
import subprocess
import struct
import networkx as nx
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                     # so "main" imports from any working folder

from main.QAOA_objective import get_qaoa_objective
from main.Base.maxcut import get_maxcut_terms
from main.Base.precomputation import precompute_vectorized_cpu_parallel
from main.Base.Simulators.FPGA.Fpga_sim import FPGASimulator, FPGA_DIR

OUT = ROOT / "results" / "simple"
LOG = None          # driver.log of this run, opened in main()

# Columns of the results files (show_results.py and plot.py read them by name).
RUN_COLS = ("time,note,code_id,mode,graph,degree,graph_seed,NQ,Np,io,repeat,counter,T_run_s,t_load_s,"
            "t_exec_s,t_read_s,t_eval_s,t_io_s,model_cycles,delta_2,delta_inf,mae,expectation,"
            "expectation_cpp,abs_diff,err_norm,expectation_aer,t_aer_s,approx_ratio,p_best_cut,gammas,betas,folder,sim,device,aer_version").split(",")
OPT_COLS = ("time,note,code_id,mode,graph,degree,graph_seed,NQ,Np,io,seed,eval,counter,T_run_s,t_load_s,"
            "t_exec_s,t_read_s,t_eval_s,t_io_s,t_cpp_s,expectation,expectation_cpp,abs_diff,expectation_aer,abs_diff_aer,t_aer_s,approx_ratio,"
            "gammas,betas,sim,device,aer_version").split(",")
SUMMARY_COLS = ("time,note,code_id,mode,graph,degree,graph_seed,NQ,Np,io,seed,budget,nfev,message,"
                "best_expectation,best_approx_ratio,best_eval,wall_s,sum_t_eval_s,sum_T_run_s,sum_t_cpp_s,sum_t_aer_s,"
                "t_optimiser_s,max_abs_diff_fpga_cpp,max_abs_diff_fpga_aer,folder,sim,device,aer_version").split(",")

def quiet():
    """The driver's and the objective's console messages go to driver.log (unless --verbose)."""
    return redirect_stdout(LOG) if LOG else nullcontext()


# ---------------------------------------------------------------- 1. problem----------------------
def make_graph(args):
    if args.graph == "regular":
        G = nx.random_regular_graph(args.degree, args.NQ, seed=args.graph_seed)
    elif args.graph == "complete":
        G = nx.complete_graph(args.NQ)
    elif args.graph == "erdos":
        G = nx.gnp_random_graph(args.NQ, args.edge_prob, seed=args.graph_seed)
    else:  # "file": a pickled networkx graph, e.g. graph_14_unweighted.pkl
        with open(args.graph_file, "rb") as f:
            G = pickle.load(f)
    return nx.convert_node_labels_to_integers(G, ordering="sorted")   # node j = qubit j


def random_problem(NQ, Np, seed=0x22a2037):
    """Random cost diagonal in [-190, 190], angles in [-pi, pi] and a normalised random start
    state: the problem of the first hardware tests (same seed, same numbers)."""
    rnd = random.Random(seed)
    eps = np.array([rnd.uniform(-190, 190) for _ in range(1 << NQ)])
    #eps = np.array([rnd.uniform(0, math.pi) for _ in range(1 << NQ)])
    #eps *= 1.0 / np.sum(eps)*(1 << NQ)
    #eps = np.array([180 for _ in range(1 << NQ)])
    #eps[0] = -180
    
    #eps = np.array([0.5 for _ in range(1 << NQ)])
    gammas = np.array([rnd.uniform(-math.pi, math.pi) for _ in range(Np)])
    #gammas = np.array([1 for _ in range(Np)])
    betas = np.array([rnd.uniform(-math.pi, math.pi) for _ in range(Np)])
    #betas = np.array([1 for _ in range(Np)])
    sv0 = np.array([complex(rnd.uniform(-1, 1), rnd.uniform(-1, 1)) for _ in range(1 << NQ)])
    return eps, gammas, betas, sv0 / np.linalg.norm(sv0)

def make_problem(args):
    """Returns cost diagonal eps, start state sv0, angles gammas and betas, graph (None for random)."""
        
    if args.mode == "random":
        svu = np.full(1 << args.NQ, 1 / np.sqrt(1 << args.NQ), dtype=complex) #use for 
        eps, gammas, betas, sv0 = random_problem(args.NQ, args.Np)
        if args.uniform_init:
            return eps, svu, gammas, betas, None
        else:
            return eps, sv0, gammas, betas, None
    G = make_graph(args)
    n = G.number_of_nodes()
    svu = np.full(1 << n, 1 / np.sqrt(1 << n), dtype=complex) #use for 
        
    eps = np.asarray(precompute_vectorized_cpu_parallel(get_maxcut_terms(G), 0.0, n), dtype=float)
    # one (gamma, beta) pair per layer: the first layers are the same for every Np
    u = np.random.default_rng(args.angle_seed).uniform(size=(args.Np, 2))
    return eps, svu, np.pi * u[:, 0], (np.pi / 2) * u[:, 1], G

def parse_bool(value: str) -> bool:
    value = value.lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("expected True or False")

# ------------------------------------------- FP64 C++ reference (qaoa_sim.cpp)-------------
def build_cpp():
    """Compile qaoa_sim.cpp if the executable is missing or older than the source; returns its path."""
    exe = os.path.join(FPGA_DIR, "qaoa_sim.exe" if os.name == "nt" else "qaoa_sim")
    src = os.path.join(FPGA_DIR, "qaoa_sim.cpp")
    if (not os.path.exists(exe)) or (os.path.getmtime(exe) < os.path.getmtime(src)):
        cmd = ["g++", "-O3", "-march=native", "-std=c++20", src, "-o", exe]
        print("  Compiling C++ simulator:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return exe
def cpp_reference(sv0, H_scaled, gamma_scaled, cosb, sinb, workdir=".", quiet=False):
    """FP64 C++ reference on the scaled inputs the driver sends (see FPGASimulator._scale_H_gamma).
    Python precomputes only the mixer cos/sin; the phase angle gamma*H*2*pi and its cos/sin
    are computed inside C++. Files are written in workdir. Returns (state, wall time in s).
    1- applied same host side rescaling 
    2- prepares initial coefficients in FP64.
    3- Executes the C++ simulator.
    4- Returns the final complex128 state vector and execution time
    """
    NS, Np = len(H_scaled), len(gamma_scaled)
    NQ = NS.bit_length() - 1
    exe = build_cpp()
    with open(os.path.join(workdir, "qaoa_sim_input.bin"), "wb") as f:
        f.write(struct.pack("<IIII", 0x51414F41, int(NQ), int(Np), int(NS)))
        for a in (sv0.real, sv0.imag, H_scaled, gamma_scaled, cosb, sinb):
            np.asarray(a, dtype="<f8").tofile(f)
    t0 = time.perf_counter()
    subprocess.run([exe, "qaoa_sim_input.bin", "qaoa_sim_output.bin", f"result-NQ{NQ}-NP{Np}.txt"],
                   cwd=workdir, check=True, capture_output=quiet)
    dt = time.perf_counter() - t0
    raw = np.fromfile(os.path.join(workdir, "qaoa_sim_output.bin"), dtype="<f8")
    if raw.size != 2 * NS:
        raise RuntimeError(f"C++ simulator output size mismatch: got {raw.size}, expected {2*NS}")
    return raw[:NS] + 1j * raw[NS:], dt


# ---------------------------------------------------------------- 2. evaluation---------------------
def make_evaluator(args, G, eps, sv0):
    """Builds the objective with get_qaoa_objective and returns (objective, evaluate), where
    evaluate(gammas, betas) -> (value, state, times). value is what the optimiser minimises
    (-<cut> for Max-Cut, <cost> for the random problem); state is None with --get-state False
    (the board returns only the expectation value)."""
    if args.sim == "aer":
        obj = get_qaoa_objective(G=G, simulator="qiskit", parameterization="gamma beta")
        # The circuit leaves out the constant term c of the Max-Cut Hamiltonian, so its state
        # differs from the FPGA's by the global phase exp(i*c*sum(gamma)), put back below.
        c = sum(w for w, qubits in get_maxcut_terms(G) if len(qubits) == 0)

        def evaluate(gammas, betas):
            t0 = time.perf_counter()
            with quiet():
                value = obj(-2 * np.asarray(gammas), np.asarray(betas))
            t_eval = time.perf_counter() - t0
            state = obj.last_result * np.exp(1j * c * np.sum(gammas))
            return float(value), state, {"T_run_s": obj.last_run_s, "t_eval_s": t_eval,
                                         "t_io_s": t_eval - obj.last_run_s}
        return obj, evaluate

    config = {"port": args.port, "baudrate": 115200, "max_qubits": 20,
              "fast_io": args.fast_io, "keep_cost": args.optimise, "exact_words": args.exact_words, "get_state": args.get_state, "uniform_init":args.uniform_init}    # cost diagonal sent once
    with quiet():
        obj = get_qaoa_objective(N=len(eps).bit_length() - 1, G=G, simulator="fpga",
                                 precomputed_diagonal_hamiltonian=None if G is not None else eps,
                                 initial_state=sv0, parameterization="gamma beta", fpga_config=config)
        sim = obj.sim
        sim.connected = sim.fpga.connect()          # connect once, outside the timed evaluations
    if not sim.connected:
        raise SystemExit(f"could not connect to the FPGA on {args.port} (see driver.log)")

    def evaluate(gammas, betas):
        sim.fpga.counter = None
        t0 = time.perf_counter()
        with quiet():
            value = obj(np.asarray(gammas), np.asarray(betas))
        t_eval = time.perf_counter() - t0
        if sim.fpga.counter is None:
            raise RuntimeError("no result read back from the FPGA (see driver.log in the run folder)")
        T_run = sim.get_duration_time()                 # counter / 320 MHz
        state = sim.get_statevector(obj.last_result) if args.get_state else None
        return float(value), state, {
            "counter": sim.fpga.counter, "T_run_s": T_run, "t_load_s": sim.timings["load_data"],
            "t_exec_s": sim.timings["execute"], "t_read_s": sim.timings["read_result"],
            "t_eval_s": t_eval, "t_io_s": t_eval - T_run, "model_cycles": sim.fpga.predicted_cycles()}
    evaluate.sim = sim # # single_runs saves the words sent and read back
    return obj, evaluate



def cpp(eps, sv0, gammas, betas, folder, scaled):
    """C++ reference on exactly the values the driver sends (the driver's own scaling).
        1- applied same host side rescaling 
        2- prepares initial coefficients in FP64.
        3- Executes the C++ simulator.
        4- Returns the final complex128 state vector and execution time
    """
    if scaled:
        H, g, _ = FPGASimulator._scale_H_gamma(eps, gammas)
    else: 
        H, g = eps, np.asarray(gammas) / (2 * np.pi)
    return cpp_reference(sv0, H, g, np.cos(betas), np.sin(betas), workdir=folder, quiet=True)

def aer_reference(G, folder):
    """Returns E_aer(gammas, betas) -> (<cut>, t_aer): Qiskit Aer on the same graph and angles
    (FPGA convention, so gamma_Q = -2*gamma). t_aer = Aer end-to-end time of one evaluation, timed
    like the FPGA's t_eval_s (build circuit, bind, transpile, run, state back, <H>). Setting up the
    objective here is not timed, as for the FPGA."""
    obj = get_qaoa_objective(G=G, simulator="qiskit", parameterization="gamma beta")

    def E_aer(gammas, betas):
        t0 = time.perf_counter()
        with chdir(folder), quiet():    # keeps Aer's statistics.txt block out of results/simple
            E = -float(obj(-2 * np.asarray(gammas), np.asarray(betas)))
        return E, time.perf_counter() - t0
    return E_aer


def aer_expectation(G, gammas, betas, folder):
    """(<cut>, t_aer) for single_runs: one untimed warm-up call, then one timed call."""
    E_aer = aer_reference(G, folder)
    E_aer(gammas, betas)                # warm-up (the first call is slower)
    return E_aer(gammas, betas)

# ---------------------------------------------------------------- 3. results-----------------------
def compare(state, ref, eps, maxcut, E):
    """E = the simulator's <H> (board scalar with --get-state False, else from its state)."""
    E_cpp = float(np.dot(eps, np.abs(ref) ** 2))
    out = {"expectation": E, "expectation_cpp": E_cpp, "abs_diff": abs(E - E_cpp),
           "err_norm": abs(E - E_cpp) / np.max(np.abs(eps)),        # |dE|/max|eps|
           "approx_ratio": E / eps.max() if maxcut else ""}
    if state is not None:
        d, prob = state - ref, np.abs(state) ** 2
        out.update(delta_2=np.linalg.norm(d), delta_inf=np.max(np.abs(d)),
                   mae=0.5 * (np.mean(np.abs(d.real)) + np.mean(np.abs(d.imag))),
                   p_best_cut=prob[eps == eps.max()].sum() if maxcut else "")
    return out


def append_csv(path, row, columns):
    """Append one row; only the given columns are written, missing ones are left empty."""
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            if next(csv.reader(f), None) != columns:
                raise SystemExit(f"{path.name} has other columns than this script writes; move it aside")
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, restval="", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def write_hex(path, state):
    """Q3.61 hex words, real parts then imaginary parts (the format of the C++ result-*.txt)."""
    with open(path, "w") as f:
        for v in np.concatenate([state.real, state.imag]):
            f.write(f"0x{(int(round(v * (1 << 61))) & 0xFFFFFFFFFFFFFFFF):016x}\n")


@functools.cache
def code_id():
    """Short fingerprint of the code that produced a row."""
    h = hashlib.sha256()
    for f in (Path(FPGA_DIR) / "Fpga_sim.py", Path(FPGA_DIR) / "qaoa_sim.cpp",
              ROOT / "main" / "QAOA_objective.py", ROOT / "main" / "Base" / "create_QAOA_circuit.py", Path(__file__)):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def row_start(args, n, p):
    graph, aer = args.mode == "graph", args.sim == "aer"
    if aer:
        import qiskit_aer
    io = ("fast" + ("+cost-once" if args.optimise else "")) if args.fast_io else "driver"
    io += "" if args.get_state else "+exp"             # board returned only <H>, not the state
    return {"time": datetime.datetime.now().isoformat(timespec="seconds"), "note": args.note,
            "code_id": code_id(), "mode": args.mode, "graph": args.graph if graph else "",
            "degree": args.degree if graph and args.graph == "regular" else "",
            "graph_seed": args.graph_seed if graph and args.graph in ("regular", "erdos") else "",
            "NQ": n, "Np": p,
            "io": "" if aer else io,
            "sim": args.sim, "device": "CPU" if aer else "",
            "aer_version": qiskit_aer.__version__ if aer else ""}


def show_run(row, r, repeats, maxcut):
    """One readable block per evaluation (all values are also in runs.csv)."""
    print(f"  repeat {r + 1}/{repeats}")
    if row["sim"] == "aer":
        print(f"    time      Aer {1e3 * row['T_run_s']:.4f} ms (run + result); "
              f"{row['t_eval_s']:.3f} s in total with binding and transpile")
    else:
        ok = "matches the model" if row["counter"] == row["model_cycles"] else f"MODEL SAYS {row['model_cycles']:,}"
        print(f"    counter   {row['counter']:,} cycles ({ok}) = {1e3 * row['T_run_s']:.4f} ms on the FPGA")
        print(f"    time      {row['t_eval_s']:.2f} s in total: load {row['t_load_s']:.2f} s, "
              f"run {row['t_exec_s']:.2f} s, read back {row['t_read_s']:.2f} s")
    if "delta_2" in row:
        print(f"    accuracy  delta_2 = {row['delta_2']:.2e}, delta_inf = {row['delta_inf']:.2e} "
              f"({row['sim'].upper()} vs C++)")
    else:                                               # --get-state False: one number to compare
        print(f"    accuracy  <H> = {row['expectation']:.6f} vs C++ {row['expectation_cpp']:.6f}, "
              f"|diff| = {abs(row['expectation'] - row['expectation_cpp']):.2e} (FPGA expectation only)")
    if maxcut:
        print(f"    Max-Cut   <cut> = {row['expectation']:.4f}, approximation ratio = {row['approx_ratio']:.4f}")


# ---------------------------------------------------------------- 4. the two kinds of run
def single_runs(args, evaluate, eps, sv0, gammas, betas, G, folder):
    n, p, maxcut, aer = len(eps).bit_length() - 1, len(gammas), G is not None, args.sim == "aer"
    ref, _ = cpp(eps, sv0, gammas, betas, folder, scaled=(args.sim == "fpga"))
    # NEW: Aer <cut> on the same graph and angles, once per job (it does not change between repeats)
    E_aer, t_aer = (aer_expectation(G, gammas, betas, folder) 
                    if getattr(args, "ref_aer", False) and maxcut and not aer else ("", ""))
    
    if aer:
        with chdir(folder):                 # one untimed warm-up call (the first call is slower);
            evaluate(gammas, betas)         # its statistics.txt block goes to the run folder
    for r in range(args.repeats):
        value, state, tm = evaluate(gammas, betas)
        E = -value if maxcut else value                 # Max-Cut objective is -<cut>
        row = row_start(args, n, p)
        row.update(repeat=r, expectation_aer=E_aer, t_aer_s=t_aer,     # CHANGED: expectation_aer added
                   **tm, **compare(state, ref, eps, maxcut, E), gammas=[float(g) for g in gammas],
                   betas=[float(b) for b in betas], folder=folder.name)
        append_csv(OUT / "runs.csv", row, RUN_COLS)
        if not aer and state is not None:               # hex dump and MAE need the state
            write_hex(folder / f"resultFPGA-NQ{n}-NP{p}-r{r}.txt", state)
            with open(OUT / "statistics.txt", "a") as f:      # old format, for the old plot scripts
                f.write("---------------------------------------\nsummary of the computation \n"
                        "---------------------------------------\n"
                        f"FPGA time: {row['T_run_s']}\nNQ: {n}\nNP: {p}\nNS: {1 << n}\nMAE: {row['mae']:.4e}\n")
        show_run(row, r, args.repeats, maxcut)
    words = {}
    sim = getattr(evaluate, "sim", None)
    if sim is not None:
        sent = getattr(sim.fpga, "sent_words", None) or {}
        words = {f"sent_{k}": np.array(v, dtype=np.int64) for k, v in sent.items()}
        if not args.get_state:
            words["exp_word_fpga"] = np.int64(sim.fpga._last_word)   # raw Q5.59 word of <H>/sqrt(2S)
        if getattr(sim.fpga, "last_words", None) is not None:
            words["words_fpga"] = np.asarray(sim.fpga.last_words, dtype=np.int64)
        words["input_words"] = np.array("mpmath" if args.exact_words else "fp64")
        # NEW: raw Q5.59 word of <H>/sqrt(2S) read from the board (last repeat), for bit-level checks
        if not args.get_state and getattr(sim.fpga, "_last_word", None) is not None:
            words["exp_word_fpga"] = np.int64(sim.fpga._last_word)
    result = {"state_aer" if aer else "state_fpga": state} if state is not None else {"expectation_fpga": E}
    np.savez(folder / "data.npz", eps=eps, sv0=sv0, gammas=gammas, betas=betas, **result, state_cpp=ref,
             edges=np.array(list(G.edges())) if maxcut else np.zeros((0, 2)), **words)
    

def optimise(args, evaluate, eps, sv0, G, folder):
    """COBYLA (as in q2test.py) with the FPGA or Aer doing every evaluation; each point is also
    computed on the C++ reference to show both give the same energy. With --ref-aer (FPGA Max-Cut),
    each point is also run on Aer, as a reference only: COBYLA still sees the FPGA value alone."""
    n, p, maxcut = len(eps).bit_length() - 1, args.Np, G is not None
    rng = np.random.default_rng(args.seed)
    x0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
    E_aer = aer_reference(G, folder) if args.ref_aer and maxcut and args.sim == "fpga" else None
    if E_aer:
        E_aer(x0[:p], x0[p:])           # untimed warm-up, so t_aer_s of evaluation 0 is not a cold call
    log = []
    t_start = time.perf_counter()

    def objective(x):
        value, _, tm = evaluate(x[:p], x[p:])
        E = -value if maxcut else value                 # Max-Cut objective is -<cut>
        ref, t_cpp = cpp(eps, sv0, x[:p], x[p:], folder, scaled=(args.sim == "fpga"))
        E_cpp = float(np.dot(eps, np.abs(ref) ** 2))
        aer = {}
        if E_aer:                                       # same point on Aer (outside the timed evaluate)
            e, t_aer = E_aer(x[:p], x[p:])
            aer = {"expectation_aer": e, "abs_diff_aer": abs(E - e), "t_aer_s": t_aer}
        row = row_start(args, n, p)
        row.update(seed=args.seed, eval=len(log), **tm, t_cpp_s=t_cpp, expectation=E,
                   expectation_cpp=E_cpp, abs_diff=abs(E - E_cpp), **aer,
                   approx_ratio=E / eps.max() if maxcut else "",
                   gammas=[float(g) for g in x[:p]], betas=[float(b) for b in x[p:]])
        append_csv(OUT / "optimise.csv", row, OPT_COLS)
        log.append(row)
        if len(log) == 1 or len(log) % 10 == 0:                     # progress every 10 evaluations
            aer_txt = f", Aer {aer['expectation_aer']:.6f}" if aer else ""
            print(f"  eval {len(log):3d}: <cost> = {E:.6f} (C++ {E_cpp:.6f}{aer_txt}), {row['t_eval_s']:.2f} s")
        return value

    res = minimize(objective, x0, method="COBYLA", options={"maxiter": args.budget})
    wall = time.perf_counter() - t_start
    best = (max if maxcut else min)(log, key=lambda r: r["expectation"])
    sum_eval, sum_cpp = sum(r["t_eval_s"] for r in log), sum(r["t_cpp_s"] for r in log)
    sum_aer = sum(r.get("t_aer_s", 0.0) for r in log)
    summary = row_start(args, n, p)
    summary.update(seed=args.seed, budget=args.budget, nfev=len(log), message=str(res.message),
                   best_expectation=best["expectation"], best_approx_ratio=best["approx_ratio"],
                   best_eval=best["eval"], wall_s=wall, sum_t_eval_s=sum_eval,
                   sum_T_run_s=sum(r["T_run_s"] for r in log), sum_t_cpp_s=sum_cpp,
                   sum_t_aer_s=sum_aer if E_aer else "",
                   t_optimiser_s=wall - sum_eval - sum_cpp - sum_aer,  # time spent in COBYLA itself
                   max_abs_diff_fpga_cpp=max(r["abs_diff"] for r in log),
                   max_abs_diff_fpga_aer=max(r["abs_diff_aer"] for r in log) if E_aer else "",
                   folder=folder.name)
    append_csv(OUT / "optimise_summary.csv", summary, SUMMARY_COLS)
    ratio = f", approximation ratio {best['approx_ratio']:.4f}" if maxcut else ""
    print(f"  done: {len(log)} evaluations in {wall / 60:.1f} min; best <cost> = {best['expectation']:.6f}"
          f" at evaluation {best['eval'] + 1}{ratio}")
    print(f"        {args.sim.upper()} and C++ agree to {summary['max_abs_diff_fpga_cpp']:.1e} at every point; "
          f"time in COBYLA itself {summary['t_optimiser_s']:.2f} s")
    if E_aer:
        print(f"        FPGA and Aer agree to {summary['max_abs_diff_fpga_aer']:.1e} at every point; "
              f"Aer reference took {sum_aer:.2f} s in total")




# ---------------------------------------------------------------- 5. main
def main():
    global LOG
    ap = argparse.ArgumentParser(description="QAOA on the FPGA or Aer, checked against qaoa_sim.cpp")
    ap.add_argument("--mode", choices=["random", "graph"], default="graph")
    ap.add_argument("--NQ", type=int, default=8, help="qubits (ignored for --graph file)")
    ap.add_argument("--Np", type=int, default=1, help="QAOA layers")
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--note", default="", help="conditions to record, e.g. latency timer, board, bitstream")
    ap.add_argument("--graph", choices=["regular", "complete", "erdos", "file"], default="regular")
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--edge-prob", type=float, default=0.5)
    ap.add_argument("--graph-seed", type=int, default=1)
    ap.add_argument("--graph-file", default=None)
    ap.add_argument("--angle-seed", type=int, default=7)
    ap.add_argument("--optimise", action="store_true")
    ap.add_argument("--budget", type=int, default=100, help="optimiser evaluations")
    ap.add_argument("--seed", type=int, default=1, help="optimiser starting point")
    ap.add_argument("--verbose", action="store_true", help="show the driver's messages on screen")
    ap.add_argument("--fast-io", action="store_true", help="the driver's fast_io option")
    ap.add_argument("--ref-aer", action="store_true", help="FPGA Max-Cut: also compute <H> on Aer")
    ap.add_argument("--uniform_init", type=parse_bool, default=True, metavar="Bool", help="Initializing statevector with uniform dist. (True) or Specified dist. (False)")
    ap.add_argument("--get-state", type= parse_bool, default=True, metavar="Bool", help="read the statevector (True) or FPGA expectation (False)")
    ap.add_argument("--exact-words", action="store_true", help="form the H, gamma, cos and sin words in mpmath instead of FP64")
    ap.add_argument("--sim", choices=["fpga", "aer"], default="fpga", help="aer: Qiskit Aer (CPU), no board")
    args = ap.parse_args()

    eps, sv0, gammas, betas, G = make_problem(args)
    n, p, maxcut, aer = len(eps).bit_length() - 1, args.Np, G is not None, args.sim == "aer"
    if aer and not maxcut:
        raise SystemExit("--sim aer needs --mode graph: QAOA_objective.py builds the Aer circuit from Max-Cut terms")
    if np.max(np.abs(eps)) >= 512:
        raise SystemExit("max|eps| >= 512 does not fit the driver's Q5.59 scaling")
    if n > 18 and not aer:
        raise SystemExit("the current bitstream holds at most 18 qubits")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = OUT / f"{stamp}_{args.mode}_n{n}_p{p}{'_opt' if args.optimise else ''}{'_aer' if aer else ''}"
    folder.mkdir(parents=True)
    os.chdir(OUT)                       # QAOA_objective.py (Aer) writes statistics.txt in the working folder
    build_cpp()                         # compile the C++ reference now, not inside a timed loop
    if not args.verbose:
        LOG = open(folder / "driver.log", "w", encoding="utf-8")
    what = f"Max-Cut, {args.graph} graph" if maxcut else "random problem"
    where = "Aer CPU" if aer else "FPGA" + (", fast I/O" if args.fast_io else "")
    print(f"\n=== {what}, n={n}, p={p}, {where}{', COBYLA' if args.optimise else ''}"
          f"  ->  results/simple/{folder.name}")
    obj = None
    try:
        obj, evaluate = make_evaluator(args, G, eps, sv0)
        if args.optimise:
            optimise(args, evaluate, eps, sv0, G, folder) # change maxcut to G for aer
        else:
            single_runs(args, evaluate, eps, sv0, gammas, betas, G, folder)
    finally:
        if obj is not None and not aer:
            with quiet():
                obj.sim.fpga.disconnect()
        if LOG:
            LOG.close()


if __name__ == "__main__":
    main()