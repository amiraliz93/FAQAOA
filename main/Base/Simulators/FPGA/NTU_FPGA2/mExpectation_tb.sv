`timescale 1ps/1ps

module mExpectation_tb #(
    parameter P = 64,
    parameter L_MUL = 9,
    parameter L_SLICE = 1,
    parameter L_ADD = 1,
    parameter REG_SQUARE = 0,
    parameter REG_ADD = 0,
    parameter REG_WEIGHT = 0
)();

    localparam L_PROB = REG_SQUARE + REG_ADD + L_MUL + L_SLICE + L_ADD;
    localparam L_WEIGHT = REG_WEIGHT + L_MUL + L_SLICE;
    localparam L_TOTAL = L_PROB + L_WEIGHT;

    // clock signal
    parameter integer CLOCKWIDTH = 3; // period in ns (timescale 1ns/1ns)
    localparam integer CLOCKWIDTH_HALF = (CLOCKWIDTH + 1) / 2; // safe half (round up)


    reg CLK2;
    reg signed [P-1:0] pr, pi, H;
    reg [1:0] mode;
    wire signed [P-1:0] q;
    reg signed [P-1:0] expected_q;

    mExpectation #(
        .P(P), .L_MUL(L_MUL), .L_SLICE(L_SLICE), .L_ADD(L_ADD),
        .REG_SQUARE(REG_SQUARE), .REG_ADD(REG_ADD), .REG_WEIGHT(REG_WEIGHT)
    ) u_expectation (
        .CLK(CLK2), .pr(pr), .pi(pi), .H(H), .mode(mode), .q(q)
    );

    `include "mExpectation_samples.svh"

    always #50000 CLK2 = ~CLK2;
    integer cycle_counter;
    // free-running cycle counter
    always @(posedge CLK2) begin
    cycle_counter <= cycle_counter + 1;
    end

    initial begin 
        // reset
        CLK2 <= 0;
        pr <= 0;
        pi <= 0;
        H <= 0;
        mode = 2'b00;
        expected_q = 0;
        // Reset q and clear the valid pipeline
        @(posedge CLK2);
        cycle_counter <= 0;
        repeat (10) @(posedge CLK2);
        #1;


        //samples  1
        @(negedge CLK2);
        pr = PR_4;
        pi = PI_4;
        H  = H_4;
        mode = 2'b01;

        @(negedge CLK2);  // DUT accepts it

        pr = 0;
        pi = 0;
        H = 0;
        mode = 2'b00;
        expected_q <= 0;     

    // Wait for computation
        repeat (L_TOTAL) @(posedge CLK2);
        #1;

        expected_q = expected_q + Q_4;

        @(negedge CLK2);
    // next samples
        pr = PR_6;
        pi = PI_6;
        H  = H_6;
        mode = 2'b01;

        // Wait for the pipeline to finish
        @(negedge CLK2);  // DUT accepts it

        pr = 0;
        pi = 0;
        H = 0;
        mode = 2'b00;
        expected_q <= 0;
        // Wait for the pipeline to finish
        @(negedge CLK2);

        repeat (21) @(posedge CLK2);
        #1; 
        expected_q = expected_q + Q_6;
        

         // Test reset
        @(negedge CLK2);

        mode = 2'b00;
        expected_q = 0;

        @(posedge CLK2);
        #1;
        $display("Simulation completed");
        $display("Total cycles: %0d", cycle_counter);
        $display("Expected result: %0d", expected_q);

        repeat (30) @(posedge CLK2);
        $stop;

    end

endmodule
