// tb/tb_bnn_neuron.v
`timescale 1ns / 1ps

module tb_bnn_neuron;

    // Testbench signals
    reg  [3:0] x;
    reg  [3:0] w;
    reg  [2:0] threshold;
    wire [2:0] popcount;
    wire       y;

    // Instantiate the Device Under Test (DUT)
    bnn_neuron #(.WIDTH(4)) dut (
        .x(x),
        .w(w),
        .threshold(threshold),
        .popcount(popcount),
        .y(y)
    );

    initial begin
        // Setup VCD waveform dump for GTKWave
        $dumpfile("sim/bnn_neuron.vcd");
        $dumpvars(0, tb_bnn_neuron);

        $display("---------------------------------------------------------");
        $display("Time |   x   |   w   | Thresh | Popcount | Output (y)");
        $display("---------------------------------------------------------");

        // Fix weights = 4'b1011 and threshold = 3 (matches hand-worked example)
        w = 4'b1011;
        threshold = 3'd3;

        // Test 1: x = 4'b1001 -> XNOR = 1101 -> Popcount = 3 -> y = 1
        x = 4'b1001; #10;
        $display("%4t | %b  | %b  |   %0d    |    %0d     |     %b", $time, x, w, threshold, popcount, y);

        // Test 2: x = 4'b1010 -> XNOR = 1110 -> Popcount = 3 -> y = 1
        x = 4'b1010; #10;
        $display("%4t | %b  | %b  |   %0d    |    %0d     |     %b", $time, x, w, threshold, popcount, y);

        // Test 3: x = 4'b0010 -> XNOR = 0110 -> Popcount = 2 -> y = 0
        x = 4'b0010; #10;
        $display("%4t | %b  | %b  |   %0d    |    %0d     |     %b", $time, x, w, threshold, popcount, y);

        // Test 4: All bits match (x == w) -> Popcount = 4 -> y = 1
        x = 4'b1011; #10;
        $display("%4t | %b  | %b  |   %0d    |    %0d     |     %b", $time, x, w, threshold, popcount, y);

        // Test 5: Zero bits match (x == ~w) -> Popcount = 0 -> y = 0
        x = 4'b0100; #10;
        $display("%4t | %b  | %b  |   %0d    |    %0d     |     %b", $time, x, w, threshold, popcount, y);

        $display("---------------------------------------------------------");
        $finish;
    end

endmodule