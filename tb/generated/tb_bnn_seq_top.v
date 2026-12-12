// tb/generated/tb_bnn_seq_top.v
// AUTO-GENERATED Testbench for Time-Multiplexed bnn_seq_top
`timescale 1ns / 1ps

module tb_bnn_seq_top;

    localparam IN_BITS     = 64;
    localparam CLASS_WIDTH = 4;
    localparam NUM_SAMPLES = 50;

    reg                    clk;
    reg                    rst_n;
    reg                    start;
    reg  [IN_BITS-1:0]     x_in;
    wire [CLASS_WIDTH-1:0] pred_class;
    wire                   done;

    reg [IN_BITS-1:0]     test_inputs   [0:NUM_SAMPLES-1];
    reg [CLASS_WIDTH-1:0] test_expected [0:NUM_SAMPLES-1];

    bnn_seq_top dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (start),
        .x_in       (x_in),
        .pred_class (pred_class),
        .done       (done)
    );

    always #5 clk = ~clk;

    integer idx;
    integer mismatches;
    integer cycle_count;

    initial begin
        $dumpfile("sim/bnn_seq_top.vcd");
        $dumpvars(0, tb_bnn_seq_top);

        $readmemb("tb/generated/seq_test_inputs.mem", test_inputs);
        $readmemb("tb/generated/seq_test_expected.mem", test_expected);

        clk        = 1'b0;
        rst_n      = 1'b0;
        start      = 1'b0;
        x_in       = {IN_BITS{1'b0}};
        mismatches = 0;

        #20;
        rst_n = 1'b1;
        #10;

        $display("================================================================");
        $display("Verifying Time-Multiplexed BNN Engine on %0d Test Samples", NUM_SAMPLES);
        $display("================================================================");

        for (idx = 0; idx < NUM_SAMPLES; idx = idx + 1) begin
            @(negedge clk);
            x_in        = test_inputs[idx];
            start       = 1'b1;
            cycle_count = 0;

            @(negedge clk);
            start = 1'b0;

            while (done !== 1'b1) begin
                @(posedge clk);
                cycle_count = cycle_count + 1;
            end
            #1;

            if (pred_class !== test_expected[idx]) begin
                $display("Sample %2d | Cycles=%2d | RTL=%0d | Python=%0d | MISMATCH!",
                         idx, cycle_count, pred_class, test_expected[idx]);
                mismatches = mismatches + 1;
            end else begin
                $display("Sample %2d | Cycles=%2d | RTL=%0d | Python=%0d | MATCH",
                         idx, cycle_count, pred_class, test_expected[idx]);
            end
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
