// rtl/generated/bnn_top.v
// AUTO-GENERATED Top-Level Synchronous Wrapper for BNN Inference
// Registers input vector and output class prediction cleanly on clk.

module bnn_top #(
    parameter IN_BITS     = 16,
    parameter CLASS_WIDTH = 2
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   start,
    input  wire [IN_BITS-1:0]     x_in,
    output reg  [CLASS_WIDTH-1:0] pred_class,
    output reg                    done
);

    reg  [IN_BITS-1:0]     x_reg;
    wire [CLASS_WIDTH-1:0] net_pred;
    reg                    valid_d1;

    // Instantiate core BNN network
    bnn_network u_bnn_network (
        .x_in       (x_reg),
        .pred_class (net_pred)
    );

    // 2-cycle registered pipeline:
    // Cycle 0 (start=1): latch input vector into x_reg
    // Cycle 1: combinational BNN settles, latch pred_class and assert done
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_reg      <= {IN_BITS{1'b0}};
            pred_class <= {CLASS_WIDTH{1'b0}};
            valid_d1   <= 1'b0;
            done       <= 1'b0;
        end else begin
            valid_d1 <= start;
            if (start) begin
                x_reg <= x_in;
            end

            done <= valid_d1;
            if (valid_d1) begin
                pred_class <= net_pred;
            end
        end
    end

endmodule
