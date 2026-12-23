

// this isexpectaton value SV file 
// get some input: pr:[63:] (real part from updated state) pi[63:0] (imaginary part from updated state) H[63:0](eps: diogonal cost)
// computation is Expecattion value: E = ((pr*pr)+ (pi*pi))H
 // mul1: pr*pr, mul2: pi*pi, prob: mul1 + mul2, expect: add1*H

`timescale 1ns /1ns 

module mExpectation #(
    parameter P = 64, // integer bits of a (e.g. 4 for Q4.60)
    parameter L_MUL = 9, // latency of multiplier
    parameter L_SLICE = 1, // latency of slicer
    parameter L_ADD = 1, // latency of adder

        // Optional pipeline registers
    parameter REG_SQUARE = 0,
    parameter REG_ADD = 0,
    parameter REG_WEIGHT = 0

)(
    input CLK, 
    input signed [P-1:0] pr,
    input signed [P-1:0] pi,
    input signed [P-1:0] H,
    input [1:0] mode,

    output reg signed [P-1:0] q
);

localparam int Frac_amp = P-3; 

// pipline latency 
localparam L_WEIGHT =  REG_WEIGHT + L_MUL + L_SLICE; // latency of weighted probability 
localparam L_PROB = REG_SQUARE + REG_ADD + L_MUL + L_SLICE + L_ADD; // latency of probability computation probably
localparam L_TOTAL = L_PROB + L_WEIGHT; 

// H delay pipline
reg signed [P-1:0] H_pip [0:L_PROB-1];

// valid delay piplie
reg mode_pip [0:L_TOTAL-1];

//stage3: weigted probability  H*prob
reg signed [2*P-1:0] weighted_prob;

// Optional  registers
    // adder Extra register
reg signed [P-1:0] add_reg1;
reg signed [P-1:0] add_reg2;

    // multiplier Extra reg
(* preserve, dont_merge *)
reg signed [P-1:0] pr_reg;
(* preserve, dont_merge *)
reg signed [P-1:0] pi_reg;

    // Weighted Extra multiplier input registers
reg signed [P-1:0] prob_reg;
reg signed [P-1:0] H_reg;

// Arithmetic input wires
wire signed [P-1:0] mul1_in;
wire signed [P-1:0] mul2_in;
wire signed [P-1:0] add_in1;
wire signed [P-1:0] add_in2;
wire signed [P-1:0] mul3_in1;
wire signed [P-1:0] mul3_in2;

// output
//wire signed [2*P-1:0] sum_sq;
wire signed [2*P-1:0] prod1;
wire signed [2*P-1:0] prod2;
wire signed [2*P-1:0] prod3;
wire signed [P-1:0] pr_sq;
wire signed [P-1:0] pi_sq;
wire signed [P-1:0] slicer_out1;
wire signed [P-1:0] slicer_out2;
wire signed [P-1:0] slicer_out3;
wire signed [P-1:0] add_out; // probability output


// this do pr * pr
Mul_64_FixedP mul1(    
      .CLK(CLK),
      .a(mul1_in), // H input of multiplier
      .b(mul1_in),
      .q(prod1)
);
mul_slice #(.P(P), .IA(3), .IB(3), .IOUT(3))
slicer1(
    .CLK(CLK),
    .a(prod1),
    .q(slicer_out1)
);

// this do pi * pi
Mul_64_FixedP mul2(    
      .CLK(CLK),
      .a(mul2_in), // H input of multiplier
      .b(mul2_in),
      .q(prod2)
);
mul_slice #(.P(P), .IA(3), .IB(3), .IOUT(3))
slicer2(
    .CLK(CLK),
    .a(prod2),
    .q(slicer_out2)
);

// this do (pr*pr + pi*pi)
adder_64_fixedP add1(
    .CLK(CLK),
    .a(add_in1),
    .b(add_in2),
    .q(add_out)
);

// this do (prob * H) or (pr*pr + pi*pi) * H 
Mul_64_FixedP mul3(    
      .CLK(CLK),
      .a(mul3_in1), // H input of multiplier
      .b(mul3_in2), // H_pip[L_PROB-1]
      .q(prod3)
);
// H has different Q-format: Q5.59
mul_slice #(.P(P), .IA(3), .IB(5), .IOUT(5))
slicer3(
    .CLK(CLK),
    .a(prod3),
    .q(slicer_out3)
);

// Optional pipeline registers
generate

    if (REG_SQUARE == 1) begin : square_reg

        always @(posedge CLK) begin
           
            pr_reg <= pr;
            pi_reg <= pi;
        end

        assign mul1_in = pr_reg;
        assign mul2_in = pi_reg;

    end else begin : square_direct

        assign mul1_in = pr;
        assign mul2_in = pi;

    end

    if (REG_ADD ==1) begin: add_reg

        always @(posedge CLK) begin 
            add_reg1 <= slicer_out1;
            add_reg2 <= slicer_out2;
        end
        assign add_in1 = add_reg1;
        assign add_in2 = add_reg2;

    end else begin
        assign add_in1 = slicer_out1;
        assign add_in2 = slicer_out2;
    end

    if (REG_WEIGHT == 1) begin : weight_reg
        
        always @(posedge CLK) begin
            prob_reg <= add_out;
            H_reg <= H_pip[L_PROB-1];
        end

        assign mul3_in1 = prob_reg;
        assign mul3_in2 = H_reg;

    end else begin
        assign mul3_in1 = add_out;
        assign mul3_in2 = H_pip[L_PROB-1];
    end

endgenerate

always @(posedge CLK) begin
    // h pipline
    H_pip[0] <= H;
    for (int i=0; i < L_PROB - 1; i = i+1) begin
        H_pip[i+1] <= H_pip[i];
    end

    if (mode == 2'b00) begin
        // reset expectation value 
        q <= '0;
        
        // clear all valid register
        for (int i =0; i< L_TOTAL; i++) begin
            mode_pip[i] <= 1'b0;
        end
    
    end else begin
        // accept new value 
         mode_pip[0] <= (mode == 2'b01);

        // Shift valid information
        for (int i = 0; i < L_TOTAL-1; i = i + 1) begin
            mode_pip[i+1] <= mode_pip[i];
        end
     // Accumulate valid weighted probabilities
     if (mode_pip[L_TOTAL-1]) begin
         q <= q + slicer_out3;
        end
    end
end 
endmodule

