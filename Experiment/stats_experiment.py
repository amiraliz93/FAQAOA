import subprocess
import sys
import time
from pathlib import Path

"""
SETTINGS (8, at the top of this file)
-------------------------------------
  NOTE          any text; stored in every result row (latency timer, board, bitstream, date).
  SIM           "fpga"  run on the board, checked against the C++ reference
                "aer"   Qiskit Aer on the CPU; keeps only the Max-Cut jobs
    
  FAST_IO       True / False. FPGA only: the driver's fast_io option. False uses the original byte-by-byte transfer.
  RUN_TIMING    True / False. Random problem (--mode random) for the runtime measurements.
  RUN_MAXCUT    True / False. Max-Cut single runs for the FPGA vs C++ accuracy.
  RUN_OPTIMISE  True / False. COBYLA with the simulator in the loop.
                Several RUN_* can be True; their jobs run one after another.
  GRAPH         the graph options shared by the Max-Cut and optimiser jobs (see below).

JOB OPTIONS (the lists inside the RUN_* blocks; one list = one qaoa_experiment.py run)
-------------------------------------------------------------------------------------
  --mode        "random"  random costs in [-190, 190], angles in [-pi, pi], random start state
                "graph"   Max-Cut on a graph, start state |+>          (default "graph")
  --NQ          qubits, integer. FPGA: 2 to 18 (18 = the current bitstream; measured so far 2-17).
                Aer: any size the PC memory holds (measured 4-16). Ignored for --graph file.
  --Np          QAOA layers p, integer >= 1 (default 1). Measured: 1, 2, 3, 8, 16, 32.
                [verify: the largest p the bitstream's parameter bank holds]
  --repeats     integer >= 1 (default 1): the same circuit evaluated again, for the time spread.
                Single runs only (not with --optimise).

  Graph (only with --mode graph):
  --graph       "regular" (default), "complete", "erdos" or "file"
  --degree      regular only, integer (default 3). Needs 0 <= degree < NQ and NQ*degree even,
                e.g. degree 3 needs an even NQ.
  --graph-seed  regular and erdos, integer (default 1): which random graph.
  --edge-prob   erdos only, 0 to 1 (default 0.5): probability of each edge.
  --graph-file  file only: path to a pickled networkx graph; NQ is taken from the graph.
  --angle-seed  integer (default 7): the fixed angles of single runs; the first layers are
                the same for every Np.

  Optimiser (add "--optimise" to the list):
  --optimise    flag, no value: COBYLA tunes the angles instead of a single run.
  --budget      integer (default 100): maximum COBYLA evaluations. Values below 2*Np + 2
                are raised to 2*Np + 2 by SciPy (with a warning).
  --seed        integer (default 1): COBYLA's starting point.

  Set by this script, do not put them in a job: --port, --note, --fast-io, --sim.
  For a debug run add "--verbose" to a job: the driver's messages go to the screen
  instead of driver.log.

CHECKS THAT STOP A JOB (it is listed as FAILED at the end; the other jobs still run)
  NQ > 18 on the FPGA; max|cost| >= 512 (does not fit the driver's Q5.59 scaling);
  SIM = "aer" with --mode random; the board does not answer on PORT; a results CSV whose
  columns differ from the ones this code writes.

Example jobs:
  ["--mode", "random", "--NQ", 16, "--Np", 32, "--repeats", 5]
  ["--mode", "graph", "--graph", "complete", "--NQ", 10, "--Np", 8]
  ["--mode", "graph", *GRAPH, "--NQ", 10, "--Np", 2, "--optimise", "--budget", 100, "--seed", 3]
"""


HERE = Path(__file__).resolve().parent
QAOA_EXPERIMENT = HERE / "qaoa_experiment.py"
SHOW_RESULTS = HERE / "show_results.py"


# ---------------------------------------------------------------- settings
PORT = ""
NOTE = ("FTDI latency timer 1 ms; board <TR5-5SGXEABN3F4513YY>; bitstream GOLDEN_TOP; "  f"run on {time.strftime('%Y-%m-%d %H:%M:%S')}")
SIM = "fpga"            # "fpga", or "aer" (Qiskit Aer on the CPU; Max-Cut jobs only, no board needed)
FAST_IO = True          # FPGA only: the driver's fast_io option (same commands, sent in blocks)
EXACT_WORDS = True      # FPGA only: the driver's exact_words option (no Q3.61 scaling, raw words)#
GET_STATE    = False    # FPGA only: True = read the statevector, False = get expectation value from Board
uniform_init =  True 

RUN_TIMING = True      # random-problem jobs are skipped with Aer anyway (for FPGA only)
RUN_MAXCUT = False       # Max-Cut graphs: FPGA vs C++ accuracy
RUN_ACCURACY = False    # Accuracy tests: FPGA vs C++ accuracy
RUN_OPTIMISE = False    # COBYLA with the FPGA in the loop
REF_AER = True          # FPGA Max-Cut jobs: also get <H> from Aer on the same graph and angles
# Max-Cut graph used by RUN_MAXCUT and RUN_OPTIMISE ("regular", "complete", "erdos" or "file")
GRAPH = ["--graph", "regular", "--degree", "3", "--graph-seed", "1"]

# ---------------------------------------------------------------- jobs
jobs = []
if RUN_TIMING:                                    # only for the FPGA
    # about 2.5 h with the 1 ms latency timer
    for NQ, NP in [(6,3)]:
            jobs.append(["--mode", "random", "--NQ", NQ, "--Np", NP])
    # earlier timing jobs:
    # for NQ in [10, 14]: for NP in [2, 8, 16, 32]: ["--mode", "random", "--NQ", NQ, "--Np", NP, "--repeats", 5]
    # ["--mode", "random", "--NQ", 16, "--Np", 1, "--repeats", 4]     (5 runs at n = 16 in total)
    # ["--mode", "random", "--NQ", 16, "--Np", 32]                    (the 111.6 ms point again)

if RUN_MAXCUT:                                    # about 1.5 h
    for NQ in [17, 18]:
        for NP in [1]:
            jobs.append(["--mode", "graph", *GRAPH, "--NQ", NQ, "--Np", NP])

if RUN_OPTIMISE:
    TARGET = 50
    DONE = {8: 10, 10: 4, 12: 4}
    for NQ in [8, 10, 12]: #[8, 10, 12]:
        for NP in [1, 2, 3]: # [1, 2, 3]:
            for seed in range(DONE[NQ] + 1, TARGET + 1):
                jobs.append(["--mode", "graph", *GRAPH, "--NQ", NQ, "--Np", NP,
                             "--optimise", "--budget", 100, "--seed", seed])

if RUN_ACCURACY:
    for NQ in range(2, 16):
        jobs.append(["--mode", "random", "--NQ", NQ, "--Np", 1])
    for NP in (8, 16):
        jobs.append(["--mode", "random", "--NQ", 16, "--Np", NP])
    for NQ in (8, 12, 14, 16):
        jobs.append(["--mode", "random", "--NQ", NQ, "--Np", 32] + (["--repeats", 2] if NQ == 16 else []))
    for NQ in (4, 10, 12, 16):
        for NP in (1, 8, 16, 32):
            jobs.append(["--mode", "graph", *GRAPH, "--NQ", NQ, "--Np", NP]
                        + (["--repeats", 2] if (NQ, NP) == (16, 32) else []))

if SIM == "aer":        # Aer needs a graph; single runs get 5 repeats for the spread of the time
    jobs = [j + ["--sim", "aer"] + ([] if "--optimise" in j else ["--repeats", 5])
            for j in jobs if j[:2] == ["--mode", "graph"]]
elif SIM != "fpga":
    raise SystemExit(f'SIM must be "fpga" or "aer", not "{SIM}"')

# ---------------------------------------------------------------- run
t0 = time.time()
failed = []
for k, job in enumerate(jobs, 1):
    print(f"\n##### run {k} of {len(jobs)}   (elapsed {(time.time() - t0) / 60:.0f} min)")
    cmd = [sys.executable, str(QAOA_EXPERIMENT), "--port", PORT, "--note", NOTE, *map(str, job)]
    if uniform_init:
        cmd.extend(["--uniform_init", str(uniform_init)])
    if SIM == "fpga":
        cmd.extend(["--get-state", str(GET_STATE)])
        if FAST_IO:
            cmd.append("--fast-io")
        if EXACT_WORDS:
            cmd.append("--exact-words")
        if REF_AER and job[:2] == ["--mode", "graph"]:
                cmd.append("--ref-aer")
    if subprocess.run(cmd).returncode != 0:
        failed.append(" ".join(map(str, job)))

print(f"\n##### finished {len(jobs)} runs in {(time.time() - t0) / 60:.0f} min")
for f in failed:
    print("FAILED:", f)
subprocess.run([sys.executable, str(SHOW_RESULTS), "--today"])      # summary tables