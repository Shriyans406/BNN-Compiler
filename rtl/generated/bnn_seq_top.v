// rtl/generated/bnn_seq_top.v
// AUTO-GENERATED Resource-Aware Time-Multiplexed BNN Engine
// Architecture: 64 -> 16 -> 10 (MAX_WIDTH = 64)
// Reuses ONE single 64-bit XNOR+Popcount neuron across 26 cycles.

module bnn_seq_top #(
    parameter IN_BITS       = 64,
    parameter HIDDEN_UNITS  = 16,
    parameter NUM_CLASSES   = 10,
    parameter MAX_WIDTH     = 64,
    parameter TOTAL_NEURONS = 26,
    parameter POP_WIDTH     = 7,
    parameter IDX_WIDTH     = 5,
    parameter CLASS_WIDTH   = 4,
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
        shared_x = {MAX_WIDTH{1'b0}};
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
            x_buf      <= {IN_BITS{1'b0}};
            hidden_buf <= {HIDDEN_UNITS{1'b0}};
            neuron_idx <= {IDX_WIDTH{1'b0}};
            local_idx  <= {IDX_WIDTH{1'b0}};
            max_pop    <= {POP_WIDTH{1'b0}};
            best_class <= {CLASS_WIDTH{1'b0}};
            pred_class <= {CLASS_WIDTH{1'b0}};
            done       <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        x_buf      <= x_in;
                        hidden_buf <= {HIDDEN_UNITS{1'b0}};
                        neuron_idx <= {IDX_WIDTH{1'b0}};
                        local_idx  <= {IDX_WIDTH{1'b0}};
                        state      <= S_LAYER1;
                    end
                end

                S_LAYER1: begin
                    // Store current hidden neuron activation bit
                    hidden_buf[local_idx] <= shared_act;
                    neuron_idx <= neuron_idx + 1'b1;

                    if (local_idx == HIDDEN_UNITS - 1) begin
                        local_idx <= {IDX_WIDTH{1'b0}};
                        max_pop   <= {POP_WIDTH{1'b0}};
                        best_class <= {CLASS_WIDTH{1'b0}};
                        state     <= S_LAYER2;
                    end else begin
                        local_idx <= local_idx + 1'b1;
                    end
                end

                S_LAYER2: begin
                    // First output class initializes max_pop; subsequent classes compare strictly '>'
                    if (local_idx == 0) begin
                        max_pop    <= true_l2_pop;
                        best_class <= {CLASS_WIDTH{1'b0}};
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
