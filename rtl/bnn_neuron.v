// rtl/bnn_neuron.v
// Parameterized Binarized Neural Network (BNN) neuron supporting any input WIDTH.
// Performs bitwise XNOR, counts matching bits (popcount), and compares against threshold.

module bnn_neuron #(
    parameter WIDTH = 4,
    parameter THRESH_WIDTH = $clog2(WIDTH + 1)
)(
    input  wire [WIDTH-1:0]        x,          // 1-bit input vector (+1 -> 1, -1 -> 0)
    input  wire [WIDTH-1:0]        w,          // 1-bit weight vector (+1 -> 1, -1 -> 0)
    input  wire [THRESH_WIDTH-1:0] threshold,  // Integer threshold (0 to WIDTH)
    output reg  [THRESH_WIDTH-1:0] popcount,   // Popcount output
    output wire                    y           // 1-bit activated neuron output
);

    // Step 1: Bitwise XNOR (1 where input bit matches weight bit)
    wire [WIDTH-1:0] xnor_out;
    assign xnor_out = ~(x ^ w);

    // Step 2: Parameterized Popcount (synthesizes into a combinational adder tree)
    integer i;
    always @(*) begin
        popcount = {THRESH_WIDTH{1'b0}};
        for (i = 0; i < WIDTH; i = i + 1) begin
            popcount = popcount + xnor_out[i];
        end
    end

    // Step 3: Threshold comparison
    assign y = (popcount >= threshold) ? 1'b1 : 1'b0;

endmodule