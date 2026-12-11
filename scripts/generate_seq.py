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


def generate_seq_mem_files(model_data: dict, rtl_gen_dir: Path, tb_gen_dir: Path):
    in_bits = model_data["architecture"]["in_bits"]
    hidden_units = model_data["architecture"]["hidden_units"]
    num_classes = model_data["architecture"]["num_classes"]
    max_width = max(in_bits, hidden_units)

    w1 = model_data["layer1"]["weights"]       # (hidden_units, in_bits)
    t1 = model_data["layer1"]["thresholds"]    # (hidden_units,)
    w2 = model_data["layer2"]["weights"]       # (num_classes, hidden_units)

    pop_width = math.ceil(math.log2(max_width + 2))
    pad_l1 = max_width - in_bits
    pad_l2 = max_width - hidden_units

    # Unified ROM: first HIDDEN_UNITS rows = Layer 1, next NUM_CLASSES rows = Layer 2
    with open(rtl_gen_dir / "seq_weights.mem", "w", encoding="utf-8") as fw, \
         open(rtl_gen_dir / "seq_thresholds.mem", "w", encoding="utf-8") as ft:

        for row, thresh in zip(w1, t1):
            fw.write(bits_to_verilog_bin_str(row, max_width) + "\n")
            # Unused padded upper bits have x=0 and w=0 -> XNOR=1, adding pad_l1 to popcount
            adj_thresh = int(thresh) + pad_l1
            ft.write(format(adj_thresh, f"0{pop_width}b") + "\n")

        for row in w2:
            fw.write(bits_to_verilog_bin_str(row, max_width) + "\n")
            # Store pad_l2 as threshold offset so hardware subtracts padding cleanly
            ft.write(format(pad_l2, f"0{pop_width}b") + "\n")

    # Testbench vectors
    test_inputs = model_data["test_samples"]["inputs_hw"]
    expected_preds = model_data["test_samples"]["expected_preds"]
    class_width = max(1, math.ceil(math.log2(num_classes)))

    with open(tb_gen_dir / "seq_test_inputs.mem", "w", encoding="utf-8") as f:
        for x_row in test_inputs:
            f.write(bits_to_verilog_bin_str(x_row, in_bits) + "\n")

    with open(tb_gen_dir / "seq_test_expected.mem", "w", encoding="utf-8") as f:
        for pred in expected_preds:
            f.write(format(int(pred), f"0{class_width}b") + "\n")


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


def generate_seq_testbench(model_data: dict, tb_gen_dir: Path):
    in_bits = model_data["architecture"]["in_bits"]
    num_classes = model_data["architecture"]["num_classes"]
    num_samples = len(model_data["test_samples"]["inputs_hw"])
    class_width = max(1, math.ceil(math.log2(num_classes)))

    tb_code = f"""// tb/generated/tb_bnn_seq_top.v
// AUTO-GENERATED Testbench for Time-Multiplexed bnn_seq_top
`timescale 1ns / 1ps

module tb_bnn_seq_top;

    localparam IN_BITS     = {in_bits};
    localparam CLASS_WIDTH = {class_width};
    localparam NUM_SAMPLES = {num_samples};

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
        x_in       = {{IN_BITS{{1'b0}}}};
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
"""
    with open(tb_gen_dir / "tb_bnn_seq_top.v", "w", encoding="utf-8") as f:
        f.write(tb_code)


def compile_model_to_seq_verilog(model_path: Path, repo_root: Path):
    with open(model_path, "r", encoding="utf-8") as f:
        model_data = json.load(f)

    rtl_gen_dir = repo_root / "rtl" / "generated"
    tb_gen_dir = repo_root / "tb" / "generated"
    rtl_gen_dir.mkdir(parents=True, exist_ok=True)
    tb_gen_dir.mkdir(parents=True, exist_ok=True)

    generate_seq_mem_files(model_data, rtl_gen_dir, tb_gen_dir)
    generate_seq_top_verilog(model_data, rtl_gen_dir)
    generate_seq_testbench(model_data, tb_gen_dir)
    return model_data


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