# scripts/generate_seq.py
# Phase 6: Resource-Aware Time-Multiplexed Python-to-Verilog BNN Compiler
# Uses a single shared XNOR + Popcount + Threshold unit reused across clock cycles
# so large networks fit comfortably under 1,000 LUTs on the Renesas SLG47910.

import json
import math
from pathlib import Path


def bits_to_verilog_bin_str(bits, pad_to_width: int) -> str:
    """
    Pads a 1D bit list [b0, b1, ...] with trailing 0s up to pad_to_width,
    then formats MSB-first for Verilog $readmemb so bits[k] maps to wire[k].
    """
    padded = list(bits) + [0] * (pad_to_width - len(bits))
    return "".join(str(int(b)) for b in reversed(padded))




def generate_seq_top_verilog(model_data: dict, rtl_gen_dir: Path):
    in_bits = model_data["architecture"]["in_bits"]
    hidden_units = model_data["architecture"]["hidden_units"]
    num_classes = model_data["architecture"]["num_classes"]

    max_width = max(in_bits, hidden_units)
    total_neurons = hidden_units + num_classes
    pop_width = math.ceil(math.log2(max_width + 2))
    idx_width = max(1, math.ceil(math.log2(total_neurons + 1)))
    class_width = max(1, math.ceil(math.log2(num_classes)))

    verilog_code = f"""// rtl/generated/bnn_seq_top.v
// AUTO-GENERATED Resource-Aware Time-Multiplexed BNN Engine
// Architecture: {in_bits} -> {hidden_units} -> {num_classes} (MAX_WIDTH = {max_width})
// Reuses ONE single {max_width}-bit XNOR+Popcount neuron across {total_neurons} cycles.

module bnn_seq_top #(
    parameter IN_BITS       = {in_bits},
    parameter HIDDEN_UNITS  = {hidden_units},
    parameter NUM_CLASSES   = {num_classes},
    parameter MAX_WIDTH     = {max_width},
    parameter TOTAL_NEURONS = {total_neurons},
    parameter POP_WIDTH     = {pop_width},
    parameter IDX_WIDTH     = {idx_width},
    parameter CLASS_WIDTH   = {class_width},
    parameter W_FILE        = "rtl/generated/seq_weights.mem",
    parameter T_FILE        = "rtl/generated/seq_thresholds.mem"
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   start,
    input  wire [IN_BITS-1:0]     x_in,
    output reg  [CLASS_WIDTH-1:0] pred_class,
    output reg                    done
);

    // Unified Weight & Threshold ROMs
    reg [MAX_WIDTH-1:0] weight_rom [0:TOTAL_NEURONS-1];
    reg [POP_WIDTH-1:0] thresh_rom [0:TOTAL_NEURONS-1];

    initial begin
        $readmemb(W_FILE, weight_rom);
        $readmemb(T_FILE, thresh_rom);
    end

    // FSM States
    localparam S_IDLE   = 2'd0;
    localparam S_LAYER1 = 2'd1;
    localparam S_LAYER2 = 2'd2;
    localparam S_DONE   = 2'd3;

    reg [1:0]              state;
    reg [IN_BITS-1:0]      x_buf;
    reg [HIDDEN_UNITS-1:0] hidden_buf;
    reg [IDX_WIDTH-1:0]    neuron_idx;
    reg [IDX_WIDTH-1:0]    local_idx;

    // Running Argmax trackers for Layer 2
    reg [POP_WIDTH-1:0]    max_pop;
    reg [CLASS_WIDTH-1:0]  best_class;

    // Multiplexed input bus to the single shared neuron (zero-padded to MAX_WIDTH)
    reg [MAX_WIDTH-1:0] shared_x;
    always @(*) begin
        shared_x = {{MAX_WIDTH{{1'b0}}}};
        if (state == S_LAYER1) begin
            shared_x[IN_BITS-1:0] = x_buf;
        end else if (state == S_LAYER2) begin
            shared_x[HIDDEN_UNITS-1:0] = hidden_buf;
        end
    end

    // Single Shared Physical Neuron Core
    wire [POP_WIDTH-1:0] shared_popcount;
    wire                 shared_act;

    bnn_neuron #(
        .WIDTH        (MAX_WIDTH),
        .THRESH_WIDTH (POP_WIDTH)
    ) u_shared_neuron (
        .x         (shared_x),
        .w         (weight_rom[neuron_idx]),
        .threshold (thresh_rom[neuron_idx]),
        .popcount  (shared_popcount),
        .y         (shared_act)
    );

    // True Layer 2 popcount after subtracting zero-padding offset stored in thresh_rom
    wire [POP_WIDTH-1:0] true_l2_pop;
    assign true_l2_pop = shared_popcount - thresh_rom[neuron_idx];

    // Sequential Control FSM
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            x_buf      <= {{IN_BITS{{1'b0}}}};
            hidden_buf <= {{HIDDEN_UNITS{{1'b0}}}};
            neuron_idx <= {{IDX_WIDTH{{1'b0}}}};
            local_idx  <= {{IDX_WIDTH{{1'b0}}}};
            max_pop    <= {{POP_WIDTH{{1'b0}}}};
            best_class <= {{CLASS_WIDTH{{1'b0}}}};
            pred_class <= {{CLASS_WIDTH{{1'b0}}}};
            done       <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        x_buf      <= x_in;
                        hidden_buf <= {{HIDDEN_UNITS{{1'b0}}}};
                        neuron_idx <= {{IDX_WIDTH{{1'b0}}}};
                        local_idx  <= {{IDX_WIDTH{{1'b0}}}};
                        state      <= S_LAYER1;
                    end
                end

                S_LAYER1: begin
                    // Store current hidden neuron activation bit
                    hidden_buf[local_idx] <= shared_act;
                    neuron_idx <= neuron_idx + 1'b1;

                    if (local_idx == HIDDEN_UNITS - 1) begin
                        local_idx <= {{IDX_WIDTH{{1'b0}}}};
                        max_pop   <= {{POP_WIDTH{{1'b0}}}};
                        best_class <= {{CLASS_WIDTH{{1'b0}}}};
                        state     <= S_LAYER2;
                    end else begin
                        local_idx <= local_idx + 1'b1;
                    end
                end

                S_LAYER2: begin
                    // First output class initializes max_pop; subsequent classes compare strictly '>'
                    if (local_idx == 0) begin
                        max_pop    <= true_l2_pop;
                        best_class <= {{CLASS_WIDTH{{1'b0}}}};
                    end else if (true_l2_pop > max_pop) begin
                        max_pop    <= true_l2_pop;
                        best_class <= local_idx[CLASS_WIDTH-1:0];
                    end

                    if (local_idx == NUM_CLASSES - 1) begin
                        state <= S_DONE;
                    end else begin
                        neuron_idx <= neuron_idx + 1'b1;
                        local_idx  <= local_idx + 1'b1;
                    end
                end

                S_DONE: begin
                    pred_class <= best_class;
                    done       <= 1'b1;
                    state      <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
"""
    with open(rtl_gen_dir / "bnn_seq_top.v", "w", encoding="utf-8") as f:
        f.write(verilog_code)



def main():
    repo_root = Path(__file__).resolve().parent.parent
    model_path = repo_root / "data" / "iris_bnn_model.json"
    model_data = compile_model_to_seq_verilog(model_path, repo_root)
    arch = model_data["architecture"]
    total_cycles = arch["hidden_units"] + arch["num_classes"] + 2
    print(f"Generated Time-Multiplexed BNN RTL for {arch['in_bits']} -> {arch['hidden_units']} -> {arch['num_classes']}:")
    print(f"  - Shared Neuron Width: {max(arch['in_bits'], arch['hidden_units'])} bits (1 physical neuron reused)")
    print(f"  - Inference Latency:   {total_cycles} clock cycles per sample")


if __name__ == "__main__":
    main()