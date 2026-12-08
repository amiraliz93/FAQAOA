//---------------------------  MAIN STATE MACHINE STATES -----------------------
//---------------------------------------------------------------------------
// 8 state so need max 3 bit width  - formula = ceil(log2(max value +1))
// 3 Width - d(base) - 0 (value)
localparam s_IDLE       = 10'h01;
localparam s_Fetch      = 10'h02;
localparam s_Operation  = 10'h04;
localparam s_WAIT_COMP  = 10'h08;
localparam s_WRITE_REG  = 10'h10;
localparam s_WRITE_BRAM = 10'h20;
localparam s_READ_BRAM  = 10'h40;
localparam s_TXData     = 10'h80;
localparam s_FetchWait  = 10'h100;
localparam s_WRITE_AG   = 10'h200;


//---------------------- Operation Code (Data Transfer) --------------------
//---------------------------------------------------------------------------
// 255 value - max width 8
localparam OP_NONE       = 8'h0;   // No operation
localparam OP_SEND1T     = 8'h1;   // Request 1 byte from PC → rT
localparam OP_SEND8T     = 8'h2;   // Request 8 bytes from PC → rT
localparam OP_MOV_T2A    = 8'h3;   // Move rT → rA
localparam OP_MOV_T2B    = 8'h4;   // Move rT → rB
localparam OP_MOV_A2U    = 8'h5;   // Move rA → rU (address register)
localparam OP_MOV_A2B    = 8'h6;   // Move rA → rB
localparam OP_MOV_Info2U = 8'h7;   // send firmware version info
localparam OP_MOV_S2U    = 8'h8;   // status value to rU.
//------------------- Data Retrieval Operations (60-70)
localparam OP_FETCH1U    = 8'd60;  // Send 1 byte from rU to PC
localparam OP_FETCH8U    = 8'd61;  // Send 8 bytes from rU to PC


//---------------  Arithmetic Operations (Fixed-Point) (80-85)
localparam OP_ADD_B2A    = 8'd80;  // rA = rA + rB (64-bit fixed, 2 cycles)
localparam OP_INC_A     = 8'd84;    // rA = rA + 1 (64-bit fixed, 1 cycles)

//-------------------- Memory Operations 
localparam OP_WRITE_T2RAM = 8'd111;  // Write rT to BRAM[rA]
localparam OP_READ_RAM2U  = 8'd112;  // Read BRAM[rA] → rU
localparam OP_WRITE_T2_AG = 8'd119;  // rT -> ag_Param_out, rA -> ag_addr_Param
localparam OP_Start_Operation = 8'd120;
localparam OP_Stop_Operation = 8'd121;

//---------------------  SUB-STATE DEFINITIONS (Fetch, Store) --------------
//---------------------------------------------------------------------------
//--------------------- Fetch parameters
localparam FETCH_IDLE    = 3'd0;  // Idle: not fetching
localparam FETCH_DATA    = 3'd1;  // Fetching data bytes into rT
localparam FETCH_WAIT    = 3'd2;  // Waiting for FIFO data valid
localparam FETCH_GETOP   = 3'd4;  // Getting operation code
localparam FETCH_w_BRAM  = 3'd6;  // (Reserved for BRAM streaming - not implemented)

//--------------------- Store parameters
localparam STORE_IDLE    = 3'd0;  // Idle: not transmitting
localparam STORE_LEN     = 3'd1;  // Transmitting bytes from rU
localparam STORE_BRAM    = 3'd2;  // (Reserved for BRAM streaming - not implemented)
localparam STORE_WAIT    = 3'd4;  // Waiting for TX FIFO space


//--------------------------- Write Operation parameters (Codes) --------------------
//---------------------------------------------------------------------------
localparam WRITE_NONE        = 5'd0;   // No write operation
localparam WRITE_T2A         = 5'd1;   // rA = rT
localparam WRITE_T2B         = 5'd2;   // rB = rT
localparam WRITE_A2B         = 5'd3;   // rB = rA
localparam WRITE_A2U         = 5'd4;   // rU = rA
localparam WRITE_B2A         = 5'd5;   // rA = rB
localparam WRITE_mulFP64_rA  = 5'd6;   // rA = res_mulFP64 (FP multiply result)
localparam WRITE_addFP64_rA  = 5'd7;   // rA = res_addFP64 (FP add result)
localparam WRITE_add_rA      = 5'd9;   // rA = res_addAB (fixed add result)
localparam WRITE_rA1         = 5'd10;  // rA = rA + 1
localparam WRITE_rB1         = 5'd11;  // rB = rB + 1
localparam WRITE_BRAM_U      = 5'd12;  // rU = r_data (BRAM read result)
localparam WRITE_Info2U      = 5'd13;  // rU = firmware version string 
localparam WRITE_S2U         = 5'd14;
//======================================================================================

localparam AG_SET_t_L2Addr   = 0;
localparam AG_SET_t_L2PipeGC = 1;
localparam AG_SET_tb_B2GenCost= 2;
localparam AG_SET_t_L2Pipe  = 3;
localparam AG_SET_nPLayer   = 4;
localparam AG_SET_L1Qbit    = 5;
localparam AG_SET_AddrMask  = 6;
localparam AG_SET_t_B2GenCost  = 7;
localparam AG_SET_tb_B2Mixer  = 8;
localparam AG_SET_t_L2Compute  = 9;
localparam AG_SET_Operations  = 10;
localparam AG_SET_t_L2PipeExp  = 11;
localparam AG_SET_STATE  = 12;

localparam qa_WAIT  = 8'h1;   // Waiting for command from ntu_smachine
localparam qa_PREPARE   = 8'h2;   // Running QAOA layer initialization
localparam qa_COMPUTE  = 8'h8;   // Executing mixer operation
localparam qa_INITIALIZE  = 8'h10;   // Executing mixer operation
