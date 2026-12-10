// tb/generated/tb_bnn_top.v
// AUTO-GENERATED Self-Checking Testbench for bnn_top
// Runs 30 test vectors from .mem files and compares against Python predictions.
`timescale 1ns / 1ps

module tb_bnn_top;

    localparam IN_BITS     = 16;
    localparam CLASS_WIDTH = 2;
    localparam NUM_SAMPLES = 30;

    reg                    clk;
    reg                    rst_n;
    reg                    start;
    reg  [IN_BITS-1:0]     x_in;
    wire [CLASS_WIDTH-1:0] pred_class;
    wire                   done;

    reg [IN_BITS-1:0]     test_inputs   [0:NUM_SAMPLES-1];
    reg [CLASS_WIDTH-1:0] test_expected [0:NUM_SAMPLES-1];

    // Instantiate DUT
    bnn_top #(
        .IN_BITS     (IN_BITS),
        .CLASS_WIDTH (CLASS_WIDTH)
    ) dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (start),
        .x_in       (x_in),
        .pred_class (pred_class),
        .done       (done)
    );

    // 100 MHz clock (10 ns period)
    always #5 clk = ~clk;

    integer idx;
    integer mismatches;

    initial begin
        $dumpfile("sim/bnn_iris_top.vcd");
        $dumpvars(0, tb_bnn_top);

        $readmemb("tb/generated/test_inputs.mem", test_inputs);
        $readmemb("tb/generated/test_expected.mem", test_expected);

        clk        = 1'b0;
        rst_n      = 1'b0;
        start      = 1'b0;
        x_in       = {IN_BITS{1'b0}};
        mismatches = 0;

        // Release reset
        #20;
        rst_n = 1'b1;
        #10;

        $display("================================================================");
        $display("Running Self-Checking Verilog Verification on %0d Iris Samples", NUM_SAMPLES);
        $display("================================================================");

        for (idx = 0; idx < NUM_SAMPLES; idx = idx + 1) begin
            @(negedge clk);
            x_in  = test_inputs[idx];
            start = 1'b1;

            @(negedge clk);
            start = 1'b0;

            // Wait for done pulse
            wait (done == 1'b1);
            #1; // Small delta after posedge clk

            if (pred_class !== test_expected[idx]) begin
                $display("Sample %2d | x=%b | RTL=%0d | Python=%0d | MISMATCH!",
                         idx, test_inputs[idx], pred_class, test_expected[idx]);
                mismatches = mismatches + 1;
            end else begin
                $display("Sample %2d | x=%b | RTL=%0d | Python=%0d | MATCH",
                         idx, test_inputs[idx], pred_class, test_expected[idx]);
            end

            @(posedge clk);
        end

        $display("================================================================");
        if (mismatches == 0) begin
            $display("PASS: %0d / %0d samples matched Python reference model (100.00%%)!",
                     NUM_SAMPLES, NUM_SAMPLES);
        end else begin
            $display("FAIL: %0d mismatches out of %0d samples.", mismatches, NUM_SAMPLES);
        end
        $display("================================================================");
        $finish;
    end

endmodule
