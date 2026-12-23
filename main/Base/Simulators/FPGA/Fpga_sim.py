import typing
import numpy as np
import random
import serial # UART communication to FPGA
import time
import datetime
import os
import mpmath as mp
import sys
#from main.Base.Simulators.FPGA.NTU_FPGA2.res.all_test import LP_MIXER_OUT, NS, Lm # convert Python numbers into bytes
from ...qaoa_simulator_base import Sim_Base, CostsType, ParamType, TermsType
from ...precomputation.numpy_vectorized import precompute_vectorized_cpu_parallel
from ....parameter_utils import generate_mixer_sincos_fpga_mpmath, generate_mixer_sincos_fpga_numpy

# the format of the data into the FPGa must match as: signed int64 little-endian Q3.61 fixed-point
FPGA_DIR = os.path.dirname(os.path.abspath(__file__))     # also holds qaoa_sim.cpp


class FpgaDriver:
    """
    Purpose: Low-level UART serial interface to NTU FPGA hardware

    UART Protocol Implementation: Communicates with FPGA state machine
      via serial commands (opcode-based)

    Based on **NEW_smachine.sv and qaoa_system.sv** protocol
    AIM: low-level interface  that communicate with FPGA' binary protocol via UART serial port

    Data Flow: 
    PC <--> UART <--> FPGA State Machine <--> BRAM <--> QAOA System
        Writes data → internal registers (rT, rA, rB) → BRAM banks
        Reads BRAM → internal register (rU) → Python PC

    BRAM Organization:
        6 banks for state real/imag, costs, parameters
    Timing: Uses delays between operations (no handshaking - fire-and-forget protocol)

    Key Methods:
        connect() - Establish UART connection
        load_data() - Transfer problem (costs, initial state, γ/β params) to FPGA memory
        execute() - Send RUN command to start QAOA computation
        read_result() - Retrieve final statevector from FPGA
    """

    FIX_P = 64    # total bits
    FIX_N = 61    # fractional bits  -> Q3.61, range [-4, 4)
    FRAC_Q361=61
    FRAC_G = 58 # for gamma Q6.58, range [-64, 64)
    FRAC_H=59 # for H Q5.59, range [-32, 32)


    # Operation codes from NEW_smachine.sv
    OP_NONE = 0  # 1 bytes
    OP_NONE8 = 0  # 8 byets
    OP_SEND1T = 1      # Send 1 byte from PC --> rT
    OP_SEND8T = 2      # Send 64-bit address as integer from PC --> rT
    OP_MOV_T2A = 3     # Move address from temp register (rT) to address
    OP_MOV_T2B = 4     # Move rT to rB
    OP_MOV_A2U = 5     # Move rA to rU (for output)
    OP_MOV_A2B = 6     # Move rA to rB
    OP_MOV_Info2U = 7
    OP_MOV_S2U = 8  
    OP_MOV_T2P = 9
    OP_FETCH1U = 60    # Fetch 1 byte from rU --> PC
    OP_FETCH8U = 61 
    OP_ADD_B2A = 80   # rA = rA +rB (64bit fixed, 2cycles)
    OP_MUL_B2A = 81   # rA = rA * rB (24bit fixed, 8 cycles)
    OP_ADDFP_B2A = 82 # rA = rA + rB (64bit float, 27 cycles)
    OP_MULFP_B2A = 83 # rA = rA * rB (64bit float, 24 cycles)
    OP_INC_A = 84      # Increment rA by 1 --> rA = rA +1
    OP_WRITE_T2RAM = 111  # Write rT to BRAM at address rA ---  rT to BRAM[rA]
    OP_READ_RAM2U = 112   # Read BRAM at address rA to rU -- BRAM[rA] → rU 
    OP_SEND_CMD = 118     # see qa_INIT, qa_WAIT, qa_RUN in qaoa_system.sv
    OP_WRITE_T2_AG = 119
    OP_Start_Operation = 120

    # add gen_register selector
    AG_SET_t_L2Addr = 0; AG_SET_t_L2PipeGC=1; AG_SET_tb_B2GenCost=2
    AG_SET_t_L2Pipe=3; AG_SET_nPLayer=4;    AG_SET_L1Qbit=5
    AG_SET_AddrMask=6; AG_SET_t_B2GenCost=7; AG_SET_tb_B2Mixer=8
    AG_SET_t_L2Compute=9; AG_SET_Operations = 10; AG_SET_t_L2PipeExp  = 11
    AG_Start_Operation = 12

    HOST_WAIT = 254 

    # QAOA system commands (from qaoa_system.sv)
    qa_WAIT = 1      # Wait state
    qa_PREPARE = 2
    qa_COMPUTE = 8    # Run QAOA layer
    qa_INITIALIZE = 16   # Initialize QAOA system


    #BRAM_CONFIG     = 0x4000000000000000  # Config registers (NQ, NS, Np)
    BRAM_COUNTER    = 0x0200_0000_0000_0000       # BRAM[2]: Diagonal cost values _hc_diag (2^n values)
    BRAM_COST_FUNC  = 0x0400_0000_0000_0000       # BRAM[2]: Diagonal cost values _hc_diag (2^n values)
    BRAM_PARAMS = 0x0800_0000_0000_0000      # Parameters cos(β), sin(β), γ per layer
                  
    BRAM_STATE_REAL = 0x1000_0000_0000_0000      # BRAM[0]: Initial state real components 
    BRAM_STATE_IMAG = 0x2000_0000_0000_0000      # BRAM[1]: Initial state imaginary components (2^n values)
    BRAM_UINIT_REAL = 0x4000_0000_0000_0000      # BRAM[1]: Initial state imaginary components (2^n values)
    BRAM_UINIT_IMAG = 0x4100_0000_0000_0000      # BRAM[1]: Initial state imaginary components (2^n values)
    BRAM_EXP_REG    = 0x4200_0000_0000_0000      # BRAM[1]: Initial state imaginary components (2^n values)
    #BRAM_CONFIG_STEP = 0x0100000000000000      # Address step for config registers
    BoardFrequency = 320_000_000 # 320 MHz

    counter = 0
    ctime = 0.0

# helper function
    def __init__(self, fpga_config: dict , timeout=1):
        
        port = fpga_config.get("port")
        baudrate = fpga_config.get("baudrate", 115200) 
        timeout = fpga_config.get("timeout", 1) 
        RTL_file_path = fpga_config.get("RTL_file_path", os.path.join(FPGA_DIR, "NTU_FPGA", "all_test_cmd.sv")) 
        uniform_init =  fpga_config.get("uniform_init", True) 
        compute_main = True #fpga_config.get("compute_main", True) 
        #get_state = False # fpga_config.get("get_state", True) 
        get_state = fpga_config.get("get_state", True)     # was False

        self.uniform_init = uniform_init
        self.compute_main = compute_main
        self.get_state = get_state
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None
        self.connected = False
        self.version = None
        self.RTL_file_path = RTL_file_path
        self.RTL_buff = [] 
        self.t_params = {}
        self.fast_io = bool(fpga_config.get("fast_io", False)) and port != "" # optional fast I/O mode
        self.keep_cost = bool(fpga_config.get("keep_cost", False))
        self._batch = None

    def connect(self):
        """Connect to FPGA via UART and verify version"""
        print(f"Connecting to FPGA on {self.port}...")

        # Check wheter, it is RTL simulation mode or not. 
        # If it is RTL  simulation mode, read_data will return dummy output. 
        if self.port == "": # try to work as RTL mode
            self.RTL_buff = []
            print("this module trying to work as RTL file output mode because self.port is set as \"\".\n")
            try:
                # just testing wheter the givin file path is avaiable as an output
                f = open(self.RTL_file_path, "w")
                f.write("// beginning RTL mode simulation\\")
                f.write(f"// Date: {datetime.datetime.now()}\\")
                f.close()
                self.connected = True
            except Exception as e:
                print(f"Cannot open the file at the path FpgaDriver.RTL_file_path = {self.RTL_file_path}\n")
                print(e)
                return False
        else:
            try:
                self.ser = serial.Serial(
                    port= self.port, 
                    baudrate= self.baudrate, 
                    bytesize=serial.EIGHTBITS,  
                    parity=serial.PARITY_NONE, 
                    stopbits=serial.STOPBITS_ONE, 
                    timeout=self.timeout
                )
                
                # Clear buffers
                self.ser.reset_input_buffer()
                self.ser.reset_output_buffer()
                time.sleep(0.05)
                
            except serial.SerialException as e:
                print(f" serial error: {e}")
                self.connected = False
                return False
            except Exception as e:
                print(f"✗ Connection error: {e}")
                self.connected = False
                return False

        # Check version
        self._send_opcode(self.OP_MOV_Info2U)
        self._send_opcode(self.OP_FETCH8U)

        if self.port != "":
            print(f"checking {self.port}...")
            version_bytes = self.ser.read(8)
            if len(version_bytes) == 8:
                self.version = version_bytes.decode('ascii', errors='ignore').strip('\x00')
            
                if "NTUSMv" in self.version or "Hello" in self.version:
                    self.connected = True
                    print(f"✓ FPGA connected: {self.version}")
                else:
                    print(f"✗ FPGA version check failed: {self.version}")
                    self.ser.close()
                    return False
            else:
                print(f"✗ FPGA version read failed, got {len(version_bytes)} bytes")
                self.ser.close()
                return False
        return True

    # Higher level data formation
    def _write_bytes(self, data: bytes):
        """Write raw bytes to UART with the shared connection check."""
        # if not self.connected:
        #     print("working")
        #     raise RuntimeError("Not connected to FPGA or RTL's output file")
        if self._batch is not None:  # fast I/O: collect instead of sending
            self._batch_bytes(data)
            return
        if self.port == "":
            # Record in buffer to output all the sequence later.
            self.RTL_buff.append(data)
        else:
            # if not self.connected:
            #     print("working")
            #     raise RuntimeError("Not connected to FPGA")
            self.ser.write(data)
            time.sleep(2e-4)

    def _send_opcode(self, opcode):
        """Send single opcode byte"""
        self._write_bytes(bytes([opcode]))
        
        # in order to send pre-formatted bytes 
                       
    def _convert_byte(self, scaled, bytes, signed=True):
        return scaled.to_bytes(bytes, "little", signed=signed)
    
    def _float_to_fixed(self, v , f_bit):
        v = np.rint(np.asarray(v, dtype=np.float64) * (1 << f_bit)).astype(object)
        min_val = -(1 << (self.FIX_P -1))
        max_val =  (1 <<(self.FIX_P - 1))
        if np.any(v < min_val) or np.any(v > max_val):
            raise ValueError("fixed-point overflow")
        return [int(x) for x in v]
    
    def _float_to_fixed_q559(self, v: float) -> int: # Q5.59 - Hamiltonian-  18 qubits random graphs 
        scaled = int(round(float(v) * (1 << self.FRAC_H)))
        lo, hi = -(1 << (self.FIX_P - 1)), (1 << (self.FIX_P - 1)) - 1
        if scaled < lo or scaled > hi:
            raise ValueError(
                f"Q5.59 overflow: H_scaled={v:.6f} scaled={scaled}. "
                f"Check scale_H_gamma: max|H_scaled| must be < 16.")
        return scaled
    
    def _float_to_fixed_q658(self, v: float) -> int: # Q6.58 new_gamma

        scaled = int(round(float(v) * (1 << self.FRAC_G)))
        lo, hi = -(1 << (self.FIX_P - 1)), (1 << (self.FIX_P - 1)) - 1
        if scaled < lo or scaled > hi:
            raise ValueError(
                f"Q6.58 overflow: gamma_scaled={v:.6f} scaled={scaled}. "
                f"Check scale_H_gamma: max|gamma_scaled| must be < 32.")
        return scaled
    
    def _float_to_fixed_q361(self, v: float) -> int: # Q3.61 state 

        scaled = int(round(float(v) * (1 << self.FRAC_Q361)))
        lo, hi = -(1 << (self.FIX_P - 1)), (1 << (self.FIX_P - 1)) - 1
        if scaled < lo or scaled > hi:
            raise ValueError(f"Q3.61 overflow: value={v:.6f} scaled={scaled}")
        return scaled

    def _send_byte(self, value):
        """Send single byte (64 bit integer in little-endian format)"""
        self._write_bytes(bytes([value]))

    def _send_int64(self, value):
        """Send 64-bit integer in little-endian format"""
        data = int(value).to_bytes(8, byteorder='little', signed=False)
        self._write_bytes(data)

    def _send_fixed(self, v, name="value", sign=True):
        """Convert float -> Q3.61 -> 8 bytes two's-complement LE, send over UART."""
        self._write_bytes(self._convert_byte(v, 8, signed=sign))

    def _write_all_test_cmd(self, data_array, filename="all_test_cmd.sv"):
        # build idop for single-byte opcode comments
        opcode_names = [
            "OP_NONE","OP_NONE8","OP_SEND1T","OP_SEND8T","OP_MOV_T2A","OP_MOV_T2B",
            "OP_MOV_A2U","OP_MOV_A2B","OP_MOV_Info2U","OP_MOV_S2U","OP_MOV_T2P",
            "OP_FETCH1U","OP_FETCH8U","OP_ADD_B2A","OP_MUL_B2A","OP_ADDFP_B2A",
            "OP_MULFP_B2A","OP_INC_A","OP_WRITE_T2RAM","OP_READ_RAM2U",
            "OP_SEND_CMD","OP_WRITE_T2_AG","HOST_WAIT",
            "AG_SET_t_L2Addr","AG_SET_t_L2PipeGC","AG_SET_tb_B2GenCost","AG_SET_t_L2Pipe",
            "AG_SET_nPLayer","AG_SET_L1Qbit","AG_SET_AddrMask","AG_SET_t_B2GenCost", "AG_SET_Operations", "AG_SET_t_L2PipeExp", "AG_Start_Operation",
            "AG_SET_tb_B2Mixer","AG_SET_t_L2Compute","qa_WAIT","qa_PREPARE","qa_COMPUTE","qa_INITIALIZE", "OP_Start_Operation"
        ]
        idop = {}
        for name in opcode_names:
            v = getattr(self, name, None)
            if isinstance(v, int):
                k = bytes([v]).hex()
                if k not in idop:
                    idop[k] = []
                idop[k].append(name)
        print(opcode_names)
        print(idop)
        ND = sum(len(b) for b in data_array)
        with open(filename, "w") as f:
            f.write(f"integer t_L2Addr   = {self.t_params.get('t_L2Addr',0)};\n")
            f.write(f"integer t_L2PipeGC = {self.t_params.get('t_L2PipeGC',0)};\n")
            f.write(f"integer tb_B2GenCost= {self.t_params.get('tb_B2GenCost',0)};\n")
            f.write(f"integer t_L2Pipe  = {self.t_params.get('t_L2Pipe',0)};\n")
            f.write(f"integer nPLayer   = {self.t_params.get('nPLayer',0)};\n")
            f.write(f"integer L1Qbit    = {self.t_params.get('L1Qbit',0)};\n")
            f.write(f"integer AddrMask  = {self.t_params.get('AddrMask',0)};\n")
            f.write(f"integer t_B2GenCost  = {self.t_params.get('t_B2GenCost',0)};\n")
            f.write(f"integer tb_B2Mixer  = {self.t_params.get('tb_B2Mixer',0)};\n")
            f.write(f"integer t_L2Compute  = {self.t_params.get('t_L2Compute',0)};\n")
            f.write(f"integer t_L2PipeExp  = {self.t_params.get('t_L2PipeExp',0)};\n")
            f.write(f"integer seed = {self.t_params.get('seed',0)};\n")
            f.write(f"// Version {random.random()}, {datetime.datetime.now()}\n")
            f.write(f"localparam ND={ND};\n")
            f.write(f"logic [7: 0] data_array [0:ND-1] = {{\n")
            for i, b in enumerate(data_array):
                # ensure b is bytes
                if isinstance(b, int):
                    bb = bytes([b])
                else:
                    bb = b
                for j in range(len(bb)):
                    f.write(f"8'h{bb[j]:02x}")
                    if j != len(bb)-1:
                        f.write(", ")
                if i != len(data_array) - 1:
                    f.write(",")
                skey = bb.hex()
                if skey in idop:
                    f.write(f" // {idop[skey]}")
                f.write("\n")
            f.write("};\n")
            
    def _compute_timing(self, NQ, Np):
        #Total cycle for cos_gen layer is 192 (each mul (10) - frac(1) - cordic (170) - some registe (11) - total 192 cycles)

        fOperation = 0b001 # n_en_Initialization, n_en_Computation, n_en_Expectation
        LP_BRAM_A, LP_BRAM_D, LP_GEN_COST = 2, 1, 0
        LP_MIXER_IN, LP_MIXER_OUT = 0, 0
        L_BRAM_R = LP_BRAM_A + LP_BRAM_D + 2
        L_BRAM_W = LP_BRAM_A + LP_BRAM_D + 2
        N3 = 1+10+2+1+1+1 # 16
        gcN0, gcN1 = 10, 170                       # test_mul / CORDIC latencies — VERIFY vs HDL
        # I update this based on new method need to check again 
        gcPipe = 1 + gcN0 + gcN0 + 1 + gcN1 + 1   # should be 193, 193 in, mul1, fx, mul2, slicer, cordic_in, cordic, out
        #gcPipe = 1 + gcN0 + gcN0 + 1 + gcN1 + 1   # = 1+10 + 10 + 1 + 170+1 = 193, because 2 mul units are connected directly
        
        NS    = 1 << NQ
        Lc    = 1 + gcPipe + 1 + L_BRAM_R + LP_GEN_COST + LP_GEN_COST 
        Lm    = 1 + N3 + 1 + L_BRAM_R + L_BRAM_W + 1 + LP_MIXER_IN + LP_MIXER_OUT  # 31
        LInit = 24
        LPipeExp = NS + 10 + 10 + 4 + 4 + 4 + L_BRAM_R + L_BRAM_W

        
        LPipe = NS
        tl    = Lm + NS // 2 + NS % 2
        if tl >= NS:
            LPipe = tl

        DVTc = Lc // LPipe + 1
        tGenCost = DVTc*LPipe - Lc
        if tGenCost < LInit:
                tGenCost += LPipe
                print(f"tGenCost = {tGenCost} greater than LInit = {LInit}.")

        tbGenCost = LPipe*(NQ+1) - Lc
        t_Mixer = LPipe
        if tbGenCost < LInit:
            t_Mixer = LPipe + LInit - tbGenCost; tbGenCost = LInit
        t_Compute = t_Mixer + LPipe*NQ + Lm # accounting for flushing latency.
        def mask64(a):
            if a <= 0:  return 0
            if a >= 64: return (1 << 64) - 1
            return (1 << a) - 1

        self.t_params = dict(
            t_L2Addr    = NS       - 2,
            t_L2PipeGC  = Lc       - 2,
            tb_B2GenCost= tbGenCost - 2,
            t_L2Pipe    = LPipe    - 2,
            nPLayer     = Np,
            L1Qbit      = NQ       - 1,
            AddrMask    = mask64(NQ - 1),
            t_B2GenCost = tGenCost - 2,
            tb_B2Mixer  = t_Mixer  - 2,
            t_L2Compute = t_Compute,
            t_L2PipeExp = LPipeExp - 2, 
            afOperation = fOperation,
            # informational
            _LPipe=LPipe, _Lc=Lc, _Lm=Lm, _NS=NS,
        )
        return self.t_params
    
    def _program_addr_gen(self, NQ, Np):
        print("  Phase 2: addr_gen timing config...")
        t = self.t_params
        ag_map = [
            (self.AG_SET_t_L2Addr,     t['t_L2Addr']),
            (self.AG_SET_t_L2Pipe,     t['t_L2Pipe']),
            (self.AG_SET_t_L2PipeGC,   t['t_L2PipeGC']),
            (self.AG_SET_tb_B2GenCost, t['tb_B2GenCost']),
            (self.AG_SET_t_B2GenCost,  t['t_B2GenCost']),
            (self.AG_SET_nPLayer,      t['nPLayer']),
            (self.AG_SET_L1Qbit,       t['L1Qbit']),
            (self.AG_SET_AddrMask,     t['AddrMask']),
            (self.AG_SET_tb_B2Mixer,   t['tb_B2Mixer']),
            (self.AG_SET_t_L2Compute,  t['t_L2Compute']),
            (self.AG_SET_t_L2PipeExp,  t['t_L2PipeExp'])
        ]
        for ag_addr, ag_val in ag_map:
            self._send_opcode(self.OP_SEND1T)
            self._send_byte(ag_addr)                          # integer ✓
            self._send_opcode(self.OP_MOV_T2A)
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(ag_val & ((1 << 64) - 1))
            self._send_opcode(self.OP_WRITE_T2_AG)
    def _fetch_ui64(self):
        if not self.connected: # Shibata removed ser condition
            raise RuntimeError("Not connected to any backend")
        if self.port == "":
            # generate a dummy output
            v = self._float_to_fixed_q361(0.0)
            d = self._convert_byte(v, 8, signed=False)
        else:
            d = self.ser.read(8)
        if len(d) != 8:
            raise RuntimeError(f"Expected 8 bytes from FPGA, got {len(d)}")
        v = int.from_bytes(d, "little", signed=False)
        return v

    def _fetch_fx64(self):
        if not self.connected: # Shibata removed ser condition
            raise RuntimeError("Not connected to any backend")
        if self.port == "":
            # generate a dummy output
            v = self._float_to_fixed_q361(0.0)
            d = self._convert_byte(v, 8, signed=True)
        else:
            d = self.ser.read(8)
        if len(d) != 8:
            raise RuntimeError(f"Expected 8 bytes from FPGA, got {len(d)}")
        v = int.from_bytes(d, "little", signed=True)
        self._last_word = v #raw Q3.61 word, kept by read_result in last_words
        return v / float(1 << self.FIX_N) # the two's-complement adjustment for signed Q3.61


    def _fetch_fx59(self):
        if not self.connected: # Shibata removed ser condition
            raise RuntimeError("Not connected to any backend")
        if self.port == "":
            # generate a dummy output
            v = self._float_to_fixed_q559(0.0)
            d = self._convert_byte(v, 8, signed=True)
        else:
            d = self.ser.read(8)
        if len(d) != 8:
            raise RuntimeError(f"Expected 8 bytes from FPGA, got {len(d)}")
        v = int.from_bytes(d, "little", signed=True)
        self._last_word = v #raw Q3.61 word, kept by read_result in last_words
        return v / float(1 <<  59) # the two's-complement adjustment for signed Q3.61
    def _fetch_8Bytes(self):
        if not self.connected: # Shibata removed ser condition
            raise RuntimeError("Not connected to any backend")
        if self.port == "":
            # generate a dummy output
            d = bytes([0,0,0,0,0,0,0,0])
        else:
            d = self.ser.read(8)

        if len(d) != 8:
            raise RuntimeError(f"Expected 8 bytes from FPGA, got {len(d)}")
        return d

    def _wait_for_fpga(self, timeout=1000):
        if not self.connected:
            raise RuntimeError("Serial connection not established")
        else:
            if self.port == "":
                self._send_opcode(self.HOST_WAIT) # dummy command only for RTL simulation
                return True
            else:
                for _ in range(timeout):
                    self._send_opcode(self.OP_MOV_S2U)
                    self._send_opcode(self.OP_FETCH1U)
                    
                    dr = self.ser.read(1)
                    if dr == bytes([self.qa_WAIT]): return True
                    time.sleep(0.01)
        return False

# ------------------------------ new fast_io load dta -------
    def load_data(self, diag_hamiltonian, sv0_real, sv0_imag, gammas, cosb, sinb, words=None):
        """Load the problem to the FPGA. With fast_io the same command stream is built, then
        sent in one write with redundant bytes removed (see _batch_bytes)."""
        args = (diag_hamiltonian, sv0_real, sv0_imag, gammas, cosb, sinb, words)
        if not self.fast_io:
            return self._send_load_commands(*args)
        same_cost = self.keep_cost and np.array_equal(diag_hamiltonian, getattr(self, "_last_cost", None))
        self._batch, self._rT, self._after, self._value = bytearray(), None, None, None
        self._skip_cost, self._skip_rest = same_cost, False
        try:
            ok = self._send_load_commands(*args)
            self._flush_value()
        finally:
            data, self._batch = bytes(self._batch), None
        self.ser.write(data)
        self.ser.flush()
        if ok:
            self._last_cost = np.array(diag_hamiltonian, copy=True)
        return ok

    def _batch_bytes(self, data):
        """Fast I/O: add one write to the batch, leaving out bytes that change nothing on the board
        (control_interface.sv: WRITE_T2RAM writes rT to BRAM[rA] and INC_A changes only rA):
          - "SEND8T value" when register rT already holds that value, so a constant start state
            such as |+> costs 2 bytes per amplitude (WRITE_T2RAM, INC_A) instead of 11;
          - with keep_cost, the cost diagonal when it equals the one loaded before."""
        if self._skip_rest:                            # cost diagonal already on the board
            return
        if self._after == self.OP_SEND8T:              # data = the 8-byte value for rT: hold it until
            self._after, self._value = None, data      # the next command shows how it is used
            return
        if self._value is not None:
            # A bank address is followed by MOV_T2A, a data word by WRITE_T2RAM, so a data word
            # equal to the cost-bank address (|+> at n = 6 is 2^58 in Q3.61) is not mistaken for it.
            if (self._skip_cost and data[0] == self.OP_MOV_T2A
                    and self._value == self.BRAM_COST_FUNC.to_bytes(8, "little")):
                self._skip_rest = True                 # the cost bank is the last part of load_data
                return
            self._flush_value()
        if self._after == self.OP_SEND1T:              # data = the 1-byte value after SEND1T
            self._after = None
        elif data[0] == self.OP_SEND8T:
            self._after = self.OP_SEND8T               # hold the opcode until the value is known
            return
        elif data[0] == self.OP_SEND1T:
            self._after, self._rT = self.OP_SEND1T, None
        elif data[0] not in (self.OP_WRITE_T2RAM, self.OP_INC_A, self.OP_MOV_T2A):
            self._rT = None                            # any other command: assume rT may change
        self._batch += data

    def _flush_value(self):
        """Fast I/O: add a held SEND8T value, unless register rT already holds it."""
        value, self._value = self._value, None
        if value is not None and value != self._rT:
            self._batch += bytes([self.OP_SEND8T]) + value
            self._rT = value

    def predicted_cycles(self):
        """Cycle counter predicted from the schedule of the last load_data (self.t_params):
        start-up wait + p layers + pipeline drain (L_m) + 14 fixed cycles."""
        t = self.t_params
        n, p = t["L1Qbit"] + 1, t["nPLayer"]
        return (t["t_B2GenCost"] + 2 + t["_Lc"]) + p * (t["tb_B2Mixer"] + 2 + n * t["_LPipe"]) + t["_Lm"] + 14

#---------------------------------

    def _send_load_commands(self, diag_hamiltonian, sv0_real, sv0_imag, gammas, cosb, sinb, words=None):
        """
        Load data to FPGA
        Args:
            diag_hamiltonian: Cost diagonal array (length 2^n_qubits)
            initial_state: Initial quantum state (complex128, length 2^n_qubits)
            gammas: Gamma parameters for each layer
            betas: Beta parameters for each layer
        """
        # addr_gen register addresses (from w.py)

        if not self.connected:
            raise RuntimeError("Not connected to FPGA")        
        print("Loading data to FPGA...")
        n_states = len(diag_hamiltonian)
        p = len(gammas)
        n_qubits = int(np.log2(n_states)) # numbert of qubits

        if len(sv0_real) != n_states:
            raise ValueError("sv0_real length does not match diag_hamiltonian")
        if len(sv0_imag) != n_states:
            raise ValueError("sv0_real length does not match diag_hamiltonian")
        if len(cosb) != p or len(sinb) != p:
            raise ValueError("cosb/sinb length must match number of gamma layers")
        try:
            # 1. Initialize QAOA system
            # --- Phase 1: Reset cycle 
            print("  Phase 1: Reset cycle...")
            #self._send_opcode(self.OP_SEND1T); self._send_byte(self.qa_WAIT)
            #self._send_opcode(self.OP_SEND_CMD)

            # 2) Program addr_gen timing registers
            self._compute_timing(n_qubits, p)
            self._program_addr_gen(n_qubits, p)

        # 3) Params: p+1 triples, redundant first cos/sin, trailing gamma=-1
            print("  Phase 3: Load parameters...")
            cosb_w = [float(cosb[0])] + [float(c) for c in cosb]
            sinb_w = [float(sinb[0])] + [float(s) for s in sinb]
            gam_w  = [float(g) for g in gammas] + [-1.0]
            # convert into fixed point
            fix_gamma_w = self._float_to_fixed(gam_w, f_bit=58) # Q6.58
            fix_cosb_w = self._float_to_fixed(cosb_w, f_bit=61) # Q3.61
            fix_sinb_w = self._float_to_fixed(sinb_w, f_bit=61) # Q3.61
            fix_sv0_r =  self._float_to_fixed(sv0_real, f_bit=61) # Q3.61
            fix_sv0_i = self._float_to_fixed(sv0_imag, f_bit=61) # Q3.61
            fix_H = self._float_to_fixed(diag_hamiltonian, f_bit=59) # Q5.59

            if words is not None:
                # exact_words: H, gamma, cos, ans sin words rounded once from the exact values
                H_w, g_w, c_w, s_w = ([int(x) for x in w] for w in words)
                if len(H_w) != n_states or not (len(g_w) == len(c_w) == len(s_w) == p):
                    raise ValueError ("exact words: worng lenghts")
                fix_gamma_w = g_w + [fix_gamma_w[-1]]
                fix_cosb_w = [c_w[0]] + c_w
                fix_sinb_w = [s_w[0]] + s_w
                fix_H = H_w
                lo, hi = -(1 << (self.FIX_P - 1)), (1 << (self.FIX_P - 1)) - 1
                if any(not lo <= x <= hi for x in fix_gamma_w + fix_cosb_w + fix_sinb_w + fix_H):
                    raise ValueError("exact words: fixed-point overflow")
                 # the words actually sent, one per layer (no padding), for the datapath reference
            self.sent_words = {"H": fix_H, "gamma": fix_gamma_w[:p],
                               "cos": fix_cosb_w[1:], "sin": fix_sinb_w[1:]}   


            self._send_opcode(self.OP_SEND8T); self._send_int64(self.BRAM_PARAMS) # send address for parameter block
            self._send_opcode(self.OP_MOV_T2A)
            for p_L in range (p +1): # send actual parameters
                print(f"\nwriting {p_L} th layer, {gam_w[p_L]}, {cosb_w[p_L]}, {sinb_w[p_L]}\n")
                for value in (fix_cosb_w[p_L], fix_sinb_w[p_L], fix_gamma_w[p_L]):
                    self._send_opcode(self.OP_SEND8T); self._send_fixed(value)
                    self._send_opcode(self.OP_WRITE_T2RAM); self._send_opcode(self.OP_INC_A)

          # 4) State real / 5) State imag / 6) Cost values
            print("  Phase 4: Load state and cost data...")
            self._send_opcode(self.OP_SEND8T); self._send_int64(self.BRAM_COST_FUNC)
            self._send_opcode(self.OP_MOV_T2A)
            for i in range(n_states):
                self._send_opcode(self.OP_SEND8T); self._send_fixed(int(fix_H[i]))
                self._send_opcode(self.OP_WRITE_T2RAM); self._send_opcode(self.OP_INC_A)

            if self.uniform_init:
                print("initializing with uniform distribution")
                for address, value in ((self.BRAM_UINIT_REAL, fix_sv0_r), 
                                    (self.BRAM_UINIT_IMAG, fix_sv0_i)):
                    self._send_opcode(self.OP_SEND8T); self._send_int64(address)
                    self._send_opcode(self.OP_MOV_T2A)
                    self._send_opcode(self.OP_SEND8T); self._send_fixed(int(value[0])) # only use the 1st value.
                    self._send_opcode(self.OP_WRITE_T2RAM); 
            else:
                print("initializing with specified distribution")
                for address, value in ((self.BRAM_STATE_REAL, fix_sv0_r), 
                                    (self.BRAM_STATE_IMAG, fix_sv0_i)):
                    self._send_opcode(self.OP_SEND8T); self._send_int64(address)
                    self._send_opcode(self.OP_MOV_T2A)
                    for i in range(n_states):
                        self._send_opcode(self.OP_SEND8T); self._send_fixed(int(value[i])) 
                        self._send_opcode(self.OP_WRITE_T2RAM); self._send_opcode(self.OP_INC_A)

            print("✓ Data loaded to FPGA")

            return True
        
        except Exception as e:
            import traceback
            traceback.print_exc()          # show full stack trace
            print(f"✗ Error loading data: {e}")
            return False
        
    def execute(self, p):
        if not self.connected:
            raise RuntimeError("Not connected to FPGA")
        try:
            sOperation = (int(self.uniform_init) << 0) | (int(self.compute_main) << 1) | (int(not self.get_state) << 2) # operation flag
            
            self._send_opcode(self.OP_SEND1T)
            self._send_byte(self.AG_SET_Operations)          
            self._send_opcode(self.OP_MOV_T2A)
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(sOperation & ((1 << 64) - 1))
            self._send_opcode(self.OP_WRITE_T2_AG)
            self._send_opcode(self.OP_Start_Operation)
            print("waiting the computation...")
            done = self._wait_for_fpga(timeout=int(1e12))
            if not done:
                print("✗ FPGA did not signal completion")
                return False

            #self._send_opcode(self.OP_SEND1T); self._send_byte(self.qa_WAIT)
            #self._send_opcode(self.OP_SEND_CMD)
            return True
        except Exception as e:
            print(f"✗ Execution error: {e}")
            return False

    def read_result(self, n_states):
        """
        Read result statevector from FPGA
        
        Args:
            n_states: Number of states (2^n_qubits)
            
        Returns:
            Complex numpy array with final statevector
        """
        if not self.connected:
            print("Warning: Not connected, returning uniform state")
            return np.ones(n_states, dtype=np.complex128) / np.sqrt(n_states)
        if self.fast_io:
            return self._read_result_fast(n_states)
            print(f"Reading in Fast I/O mode...")
        print(f"Reading {n_states} state amplitudes from FPGA...")
        try:
            result = np.zeros(n_states, dtype=np.complex128)
            words = np.zeros(2 * n_states, dtype=np.int64)   # raw Q3.61: real words, then imaginary
            
            # Read real parts sequentially (set address once, then INC)
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(self.BRAM_STATE_REAL)
            self._send_opcode(self.OP_MOV_T2A)
            for i in range(n_states):
                self._send_opcode(self.OP_READ_RAM2U)
                self._send_opcode(self.OP_FETCH8U)
                result[i] = self._fetch_fx64()  # real part only for now
                words[i] = self._last_word
                self._send_opcode(self.OP_INC_A)
            
            # Read imaginary parts sequentially
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(self.BRAM_STATE_IMAG)
            self._send_opcode(self.OP_MOV_T2A)
            for i in range(n_states):
                self._send_opcode(self.OP_READ_RAM2U)
                self._send_opcode(self.OP_FETCH8U)
                imag_part = self._fetch_fx64()
                words[n_states + i] = self._last_word
                result[i] = complex(result[i].real, imag_part)
                self._send_opcode(self.OP_INC_A)
            print(f"✓ Read {n_states} amplitudes")

            # read the counter 
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(self.BRAM_COUNTER)
            self._send_opcode(self.OP_MOV_T2A)
            self._send_opcode(self.OP_READ_RAM2U)
            self._send_opcode(self.OP_FETCH8U)
            self.counter = self._fetch_ui64()
            self.ctime = self.counter/self.BoardFrequency
            self.last_words = words
            

            return result
            
        except Exception as e:
            print(f"✗ Error reading result: {e}")
            return np.ones(n_states, dtype=np.complex128) / np.sqrt(n_states)


    def _read_result_expectation(self):
            """Fast I/O read-back: the requests for READ_WINDOW amplitudes are sent together and the
            replies read at once, instead of one round trip per amplitude. Raises on a short read."""

            result = np.float64(0)
            # cycle counter, as in read_result
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(self.BRAM_EXP_REG)
            self._send_opcode(self.OP_MOV_T2A)
            self._send_opcode(self.OP_READ_RAM2U)
            self._send_opcode(self.OP_FETCH8U)
            result = self._fetch_fx59()
            # Q5.59 fixed -format 
            
            # read the counter
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(self.BRAM_COUNTER)
            self._send_opcode(self.OP_MOV_T2A)
            self._send_opcode(self.OP_READ_RAM2U)
            self._send_opcode(self.OP_FETCH8U)
            self.counter = self._fetch_ui64()
            self.ctime = self.counter/self.BoardFrequency

            
            return result
           
    READ_WINDOW = 16   # amplitudes per request: 48 request bytes and 128 reply bytes fit the 256-byte UART buffer, leaving room for the 8-byte address and 8-byte counter read
    def _read_result_fast(self, n_states):
        """Fast I/O read-back: the requests for READ_WINDOW amplitudes are sent together and the
        replies read at once, instead of one round trip per amplitude. Raises on a short read."""
        result = np.zeros(n_states, dtype=np.complex128)
        words = np.zeros(2 * n_states, dtype=np.int64)       # raw Q3.61: real words, then imaginary
        for half, (bank, scale) in enumerate(((self.BRAM_STATE_REAL, 1), (self.BRAM_STATE_IMAG, 1j))):
            self._send_opcode(self.OP_SEND8T)
            self._send_int64(bank)
            self._send_opcode(self.OP_MOV_T2A)
            for start in range(0, n_states, self.READ_WINDOW):
                k = min(self.READ_WINDOW, n_states - start)
                self.ser.write(bytes([self.OP_READ_RAM2U, self.OP_FETCH8U, self.OP_INC_A]) * k)
                d = self.ser.read(8 * k)
                if len(d) != 8 * k:
                    raise RuntimeError(f"expected {8 * k} bytes from the FPGA, got {len(d)}")
                w = np.frombuffer(d, dtype="<i8")
                words[half * n_states + start: half * n_states + start + k] = w
                result[start:start + k] += scale * (w / float(1 << self.FIX_N))
        self.last_words = words
        # cycle counter, as in read_result
        self._send_opcode(self.OP_SEND8T)
        self._send_int64(self.BRAM_COUNTER)
        self._send_opcode(self.OP_MOV_T2A)
        self._send_opcode(self.OP_READ_RAM2U)
        self._send_opcode(self.OP_FETCH8U)
        self.counter = self._fetch_ui64()
        self.ctime = self.counter / self.BoardFrequency
        return result
    
    def disconnect(self):
        """Disconnect from FPGA"""
        if self.connected:
            print("Disconnecting from FPGA...")
            if self.port == "":
                self._write_all_test_cmd(self.RTL_buff, filename=self.RTL_file_path)
            else:
                try:
                    # Send WAIT command before closing
                    #self._send_opcode(self.OP_SEND1T)
                    #self._send_byte(self.qa_WAIT)
                    #self._send_opcode(self.OP_SEND_CMD)
                    time.sleep(0.01)
                    self.ser.close()
                    print("✓ Disconnected")
                except:
                    pass
        self.connected = False
        # flush the file for all_test_cmd.sv



class FPGASimulator(Sim_Base):
    """
    FPGA-based QAOA Simulator for NTU Hardware
    AIM: 
        High-level QAOA simulator interface to Sim_Base abstract interface, making FPGA hardware appear like other backednd
    ---------------------------------------------
    How is work:
        Initialization: Validates qubit count (≤13 for 8192 states), creates FpgaDriver instance
        Problem Setup: Converts problem terms/costs into diagonal Hamiltonian array
        Simulation: Orchestrates hardware via driver:
            - Connects to FPGA
            - Loads cost diagonal, initial state, γ/β parameters
            - Executes QAOA layers
            - Reads final statevector
    ---------------------------------------------
    API Compatibility:
        Provides standard methods (get_expectation, get_overlap, get_probabilities)
          
    Note:
        Designed for NTU FPGA with specific UART protocol and BRAM layout
    ---------------------------------------------
    Key Methods:
        simulate_qaoa(gammas, betas) - Main entry point, returns final statevector
        get_expectation() - Computes ⟨ψ|H_C|ψ⟩ from result
        _diag_from_terms() - Converts problem terms to cost diagonal

    """
    
    _hc_diag: np.ndarray

    def __init__(
        self,
        n_qubits: int,
        costs: CostsType | None = None,
        terms: TermsType | None = None,
        fpga_config: dict | None = None) -> None:
        """
        Initialize FPGA-based QAOA simulator
        
        Parameters
        ----------
        n_qubits : int
            Number of qubits (max 13 for NTU FPGA, supporting 2^13=8192 states)
        costs : CostsType | None
            Precomputed cost values
        terms : TermsType | None
            Hamiltonian terms
        fpga_config : dict, optional
            Configuration: {'port': 'COM3', 'baudrate': 115200, 'max_qubits': 13}
        """
        # Initialize base class
        super().__init__(n_qubits=n_qubits, costs=costs, terms=terms)
        
        # FPGA configuration
        if fpga_config is None:
            raise ValueError("fpga_config is not provided. Must be a dictionar with port, baudrate, max_qubits")
        self.fpga_config = fpga_config
        
        # Validate qubit count
        if n_qubits > self.fpga_config['max_qubits']:
            raise ValueError(f"Number of qubits ({n_qubits}) exceeds FPGA maximum {self.fpga_config['max_qubits']} "   )
        
        # Initialize driver - create instance of FPGA Driver
        self.fpga = FpgaDriver(fpga_config=self.fpga_config)
        self.connected = False

        self.get_state = fpga_config.get("get_state", True)
        if not isinstance(self.get_state, bool):
            raise TypeError("get_state must be a bool")



    def _diag_from_terms(self, terms: TermsType) -> np.ndarray:
        """
        np.ndarray
            Diagonal elements of the cost Hamiltonian
            """
        a = precompute_vectorized_cpu_parallel(terms, 0.0, self.n_qubits)
        return a
    def _diag_from_costs(self, costs: CostsType) -> np.ndarray:
        """
        Process provided cost array for FPGA computation.
        Parameters
        ----------
        costs : CostsType
            Array of cost values for each computational basis state       
        Returns
        -------
        np.ndarray
            Processed cost array suitable for FPGA
        """
        return np.array(costs)
    def get_cost_diagonal(self) -> np.ndarray:

        return np.array(self._hc_diag)

    @staticmethod
    def _scale_H_gamma(H, gammas):
        H = np.asarray(H, dtype=np.float64) # H in range [-S, S]
        gammas = np.asarray(gammas, dtype=np.float64)

        S = np.max(np.abs(H))
        if S == 0:
            return H.copy(), gammas.copy(), 1.0
        H_scaled = H / np.sqrt(2.0 * S) # scale to fit in Q5.59 range [-10, 10] max to 20 Qubits 
        gamma_scaled = gammas * np.sqrt(S) / (np.pi * np.sqrt(2.0)) # scale to fit in Q6.58 range [-32, 32] (cover max 20 values with margin) max to 20 Qubits

        return H_scaled, gamma_scaled, S

    @staticmethod
    def _exact_H_words(H, prec=128):
        """Q5.59 words of H / sqrt(2S), rounded once from the exact value. Returns (words, S)."""
        H = np.asarray(H, dtype=np.float64)
        S = float(np.max(np.abs(H)))
        with mp.workprec(prec):
            k = mp.ldexp(1, FpgaDriver.FRAC_H)
            if S:
                k /= mp.sqrt(2 * mp.mpf(S))
                words = [int(mp.nint(mp.mpf(float(h)) * k)) for h in H]

        return words, S

    @staticmethod
    def _exact_param_words(gammas, betas, S, prec=128):
        """Q6.58 words of gamma*sqrt(S)/(pi*sqrt 2) and Q3.61 words of cos(beta), sin(beta),
        each rounded once from the exact value."""
        with mp.workprec(prec):
            k = mp.ldexp(1, FpgaDriver.FRAC_G)    
            if S:
                k *= mp.sqrt(mp.mpf(S)) / (mp.pi * mp.sqrt(2))
            g_w = [int(mp.nint(mp.mpf(float(g)) * k)) for g in gammas]
            b = [mp.mpf(float(x)) for x in betas]
            c_w = [int(mp.nint(mp.ldexp(mp.cos(x), FpgaDriver.FRAC_Q361))) for x in b]
            s_w = [int(mp.nint(mp.ldexp(mp.sin(x), FpgaDriver.FRAC_Q361))) for x in b]
        return g_w, c_w, s_w
    
    
    
    def simulate_qaoa(self, gammas: ParamType, betas: ParamType,              
        sv0: np.ndarray | None = None,
        **kwargs) -> np.ndarray:

#       # chekc len of gamma and beta
        if len(gammas) != len(betas):
            raise ValueError(f"Parameter mismatch: {len(gammas)} gammas vs {len(betas)} betas")
        
        # Initialize state - 
        # Important Note: new gamma must be in format fixed signed Q6.58 and new_H must be Q5.59 . scaled by 2⁵⁸ and 2⁵⁹ respectively to send in FPGA. 
        p = len(gammas)
        if sv0 is None:
            sv0 = np.ones(self.n_states, dtype=np.complex128) / np.sqrt(self.n_states)
        assert sv0 is not None, "sv0 must not be None after initialization"
        sv0_re = []
        sv0_im = []
        for i in range(self.n_states):
            sv0_re.append(sv0[i].real)
            sv0_im.append(sv0[i].imag)

        cosb_0, sinb_0 = generate_mixer_sincos_fpga_mpmath(betas, p)
        assert len(cosb_0) == p and len(sinb_0) == p, "cosb and sinb must have length p"

        # normalise _hc_diag to fit sign Q5.59 and  new_gamma is in Q6.58]
        H_scaled , gamma_scaled, S = self._scale_H_gamma(self._hc_diag, gammas) # H_send in [-1,1]

        # exact_words option: build the words in mpmath (H words cached, they depend only on the costs)
        words = None
        if self.fpga_config.get("exact_words", False):
            catched = getattr(self, "_H_words_cache", None)
            if catched is None or not np.array_equal(catched[0], self._hc_diag):
                H_w, S_w = self._exact_H_words(self._hc_diag)
                self._H_words_cache = (np.array(self._hc_diag, copy=True), H_w, S_w)
            _, H_w, S_w = self._H_words_cache
            words = (H_w, *self._exact_param_words(gammas, betas, S_w))

     # sv0 , gamma, bet, and hc_diag are avalilable here in list of array format
        try:
            # Connect to FPGA
            if not self.connected:
                self.connected = self.fpga.connect()
                if not self.connected:
                    raise RuntimeError("Failed to connect to FPGA")
            # Load data
            print("gamma_scaled", gamma_scaled)
            # host-side time of each step, in seconds (the board's own time is get_duration_time)
            self.timings = {}
            t0 = time.perf_counter()
            success = self.fpga.load_data(H_scaled, sv0_re, sv0_im, gamma_scaled, cosb_0, sinb_0, words=words)
            self.timings["load_data"] = time.perf_counter() - t0
            if not success:
                raise RuntimeError("Failed to load data to FPGA")  
            # Execute
            t0 = time.perf_counter()
            success = self.fpga.execute(p)
            self.timings["execute"] = time.perf_counter() - t0
            if not success:
                raise RuntimeError("FPGA execution failed")
            
            # Read result
            t0 = time.perf_counter()
            #if get_state: # normal case: expected state vectore from Board

            if self.get_state:
                result = self.fpga.read_result(self.n_states) 
            
            else:
                result = self.fpga._read_result_expectation() * np.sqrt(2.0 * S)  # board sums H/sqrt(2S)

            self.timings["read_result"] = time.perf_counter() - t0
            return result 
        except Exception as e:
            raise RuntimeError(f"FPGA simulation error: {str(e)}")
        
        finally:
            # Keep connection open for multiple calls
            pass


    def get_duration_time(self):
        return self.fpga.ctime
        
    def get_timings(self):
        return self.timings

    def get_expectation(self, result, costs: typing.Any = None, optimization_type="min", **kwargs) -> float:
        """
        Calculate expectation value of the cost Hamiltonian from the final state.
        
        Parameters
        ----------
        result : np.ndarray
            Final state vector from QAOA simulation
        costs : typing.Any, optional
            Cost values (defaults to internal diagonal)
        optimization_type : str, optional
            Type of optimization problem ("min" or "max"), by default "min"
            
        Returns
        -------
        float
            Expectation value (negated for maximization problems)
        """
        if costs is None:
            costs = self._hc_diag

        probs = np.abs(result) ** 2
        expectation = np.sum(costs * probs)
        return -expectation if optimization_type == "max" else expectation

    def get_overlap(
        self, result, costs: CostsType | None = None, 
        indices: np.ndarray | typing.Sequence[int] | None = None,
        optimization_type="min", **kwargs
    ) -> float:
        """Calculate overlap with optimal states"""
        if indices is None:
            if costs is None:
                costs = self._hc_diag
            optimal_value = np.max(costs) if optimization_type == "max" else np.min(costs)
            optimal_indices = np.where(np.isclose(costs, optimal_value))[0]
        else:
            optimal_indices = indices
        
        overlap = 0.0
        for idx in optimal_indices:
            overlap += np.abs(result[idx]) ** 2
        return overlap

    def get_statevector(self, result: typing.Any, **kwargs) -> np.ndarray:
        """
        Return the statevector as a numpy array.
        
        Parameters
        ----------
        result : typing.Any
            Result from simulate_qaoa
            
        Returns
        -------
        np.ndarray
            State vector
        """
        return np.array(result)

    def get_probabilities(self, result: typing.Any, **kwargs) -> np.ndarray:
        """Return probabilities"""
        return np.abs(result) ** 2

    def __del__(self):
        """Cleanup: disconnect on deletion"""
        if self.connected:
            self.fpga.disconnect()
    


