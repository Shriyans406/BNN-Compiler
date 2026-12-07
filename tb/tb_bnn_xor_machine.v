// tb/tb_bnn_xor_machine.v
// Machine-readable testbench for automated Python vs. Verilog verification.
`timescale 1ns / 1ps

module tb_bnn_xor_machine;

    reg  [1:0] x;
    wire       y;

    // Instantiate the 2-layer XOR network
    bnn_xor dut (
        .x(x),
        .y(y)
    );

    integer i;
    initial begin
        for (i = 0; i < 4; i = i + 1) begin
            x = i[1:0];
            #10;
            // Print structured line for Python parser: x[1:0], dut.h[1:0], y
            $display("RESULT x=%b h=%b y=%b", x, dut.h, y);
        end
        $finish;
    end

endmodule