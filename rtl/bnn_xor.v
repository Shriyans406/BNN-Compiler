// rtl/bnn_xor.v
// 2-Layer Binarized Neural Network solving 2-input XOR.
// Architecture: 2 inputs -> 2 hidden neurons -> 1 output neuron.

module bnn_xor (
    input  wire [1:0] x,  // 2-bit input: x[1] is MSB, x[0] is LSB
    output wire       y   // 1-bit XOR output
);

    // Internal wires carrying the 2 hidden neuron outputs: h = {h1, h0}
    wire [1:0] h;

    // -------------------------------------------------------------------------
    // LAYER 1: Hidden Layer (2 neurons, each taking 2-bit input x)
    // -------------------------------------------------------------------------

    // Hidden Neuron 0: fires (1) ONLY when x == 2'b01
    bnn_neuron #(
        .WIDTH(2)
    ) hidden_n0 (
        .x         (x),
        .w         (2'b01),   // Matches x1=0, x0=1
        .threshold (2'd2),    // Requires both bits (2 of 2) to match
        .popcount  (),        // Unconnected (we don't need raw count here)
        .y         (h[0])     // Drives bit 0 of hidden vector
    );

    // Hidden Neuron 1: fires (1) ONLY when x == 2'b10
    bnn_neuron #(
        .WIDTH(2)
    ) hidden_n1 (
        .x         (x),
        .w         (2'b10),   // Matches x1=1, x0=0
        .threshold (2'd2),    // Requires both bits (2 of 2) to match
        .popcount  (),
        .y         (h[1])     // Drives bit 1 of hidden vector
    );

    // -------------------------------------------------------------------------
    // LAYER 2: Output Layer (1 neuron taking the 2-bit hidden vector h)
    // -------------------------------------------------------------------------

    // Output Neuron: acts as OR gate on {h[1], h[0]}
    bnn_neuron #(
        .WIDTH(2)
    ) output_n0 (
        .x         (h),       // Input is the hidden layer's output vector!
        .w         (2'b11),   // Checks if hidden bits are 1
        .threshold (2'd1),    // Fires if at least 1 hidden neuron fired
        .popcount  (),
        .y         (y)        // Final XOR prediction
    );

endmodule