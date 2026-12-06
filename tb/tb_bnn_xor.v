// tb/tb_bnn_xor.v
`timescale 1ns / 1ps

module tb_bnn_xor;

    reg  [1:0] x;
    wire       y;
    reg        expected;
    integer    errors;

    // Instantiate the 2-layer XOR network
    bnn_xor dut (
        .x(x),
        .y(y)
    );

    initial begin
        $dumpfile("sim/bnn_xor.vcd");
        $dumpvars(0, tb_bnn_xor);

        errors = 0;
        $display("--------------------------------------------------");
        $display("Input (x1 x0) | Hidden (h1 h0) | Output (y) | Status");
        $display("--------------------------------------------------");

        // Test all 4 combinations: 00, 01, 10, 11
        for (integer i = 0; i < 4; i = i + 1) begin
            x = i[1:0];
            expected = x[1] ^ x[0];
            #10;

            if (y !== expected) begin
                $display("     %b       |       %b       |     %b      | FAIL (exp %b)",
                         x, dut.h, y, expected);
                errors = errors + 1;
            end else begin
                $display("     %b       |       %b       |     %b      | PASS",
                         x, dut.h, y);
            end
        end

        $display("--------------------------------------------------");
        if (errors == 0)
            $display("ALL 4 XOR TEST CASES PASSED!");
        else
            $display("FAILED with %0d errors.", errors);
        $finish;
    end

endmodule