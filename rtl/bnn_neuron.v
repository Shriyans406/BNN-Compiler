// rtl/bnn_neuron.v
// A single 4-input Binarized Neural Network (BNN) neuron.
// Performs bitwise XNOR, counts matching bits (popcount), and thresholds.

module bnn_neuron #(
    parameter WIDTH = 4  // Number of 1-bit inputs
)(
    input  wire [WIDTH-1:0] x,          // 1-bit input vector (+1 -> 1, -1 -> 0)
    input  wire [WIDTH-1:0] w,          // 1-bit weight vector (+1 -> 1, -1 -> 0)
    input  wire [2:0]       threshold,  // Integer threshold (0 to 4 needs 3 bits)
    output wire [2:0]       popcount,   // Exposed for debugging/inspection
    output wire             y           // 1-bit neuron output activation
);

    // Step 1: Bitwise XNOR (1 where input bit matches weight bit)
    wire [WIDTH-1:0] xnor_out;
    assign xnor_out = ~(x ^ w);

    // Step 2: Popcount (sum all bits in xnor_out)
    // In FPGA synthesis, adding 4 single bits maps directly to small LUT adders.
    assign popcount = xnor_out[0] + xnor_out[1] + xnor_out[2] + xnor_out[3];

    // Step 3: Threshold comparison
    assign y = (popcount >= threshold) ? 1'b1 : 1'b0;

endmodule