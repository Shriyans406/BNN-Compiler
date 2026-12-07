# scripts/verify_xor.py
# Phase 3: NumPy Reference Model for 2-Layer XOR BNN + Automated Verilog Cross-Check

import subprocess
import sys
from pathlib import Path
import numpy as np


def bnn_layer_numpy(x_bits: np.ndarray, weights: np.ndarray, thresholds: np.ndarray):
    """
    Bit-exact NumPy implementation of a BNN layer.
    
    Args:
        x_bits:     1D uint8 array of shape (input_width,) with values in {0, 1}
        weights:    2D uint8 array of shape (num_neurons, input_width) with values in {0, 1}
        thresholds: 1D int array of shape (num_neurons,)
    Returns:
        activations: 1D uint8 array of shape (num_neurons,) with values in {0, 1}
        popcounts:   1D int array of shape (num_neurons,)
    """
    # XNOR: 1 where input bit equals weight bit, 0 otherwise
    xnor_result = (weights == x_bits[None, :]).astype(np.int32)
    
    # Popcount: sum matching bits across each neuron's inputs
    popcounts = np.sum(xnor_result, axis=1)
    
    # Threshold comparison: 1 if popcount >= threshold else 0
    activations = (popcounts >= thresholds).astype(np.uint8)
    return activations, popcounts


def run_numpy_xor(x1: int, x0: int):
    """
    Forward pass of the exact 2-layer XOR network from rtl/bnn_xor.v.
    Bit ordering matches Verilog [1:0]: index 0 is MSB (bit 1), index 1 is LSB (bit 0).
    """
    x_vec = np.array([x1, x0], dtype=np.uint8)

    # Layer 1 (Hidden):
    # hidden_n0: w = 2'b01 -> [0, 1], threshold = 2
    # hidden_n1: w = 2'b10 -> [1, 0], threshold = 2
    w_hidden = np.array([
        [0, 1],  # hidden_n0
        [1, 0],  # hidden_n1
    ], dtype=np.uint8)
    t_hidden = np.array([2, 2], dtype=np.int32)

    h_act, _ = bnn_layer_numpy(x_vec, w_hidden, t_hidden)

    # Reorder hidden vector to [h1, h0] to match Verilog's h[1:0] bus
    h_bus = np.array([h_act[1], h_act[0]], dtype=np.uint8)

    # Layer 2 (Output):
    # output_n0: w = 2'b11 -> [1, 1], threshold = 1
    w_out = np.array([
        [1, 1],  # output_n0
    ], dtype=np.uint8)
    t_out = np.array([1], dtype=np.int32)

    y_act, _ = bnn_layer_numpy(h_bus, w_out, t_out)

    h_str = f"{h_act[1]}{h_act[0]}"
    y_val = int(y_act[0])
    return h_str, y_val


def run_verilog_sim(repo_root: Path):
    """
    Compiles and runs the Verilog XOR testbench via iverilog + vvp.
    Returns a dict mapping input bitstring (e.g., '01') -> (h_str, y_int).
    """
    sim_vvp = repo_root / "sim" / "bnn_xor_machine.vvp"
    rtl_neuron = repo_root / "rtl" / "bnn_neuron.v"
    rtl_xor = repo_root / "rtl" / "bnn_xor.v"
    tb_file = repo_root / "tb" / "tb_bnn_xor_machine.v"

    # 1. Compile Verilog
    compile_cmd = [
        "iverilog",
        "-o", str(sim_vvp),
        str(rtl_neuron),
        str(rtl_xor),
        str(tb_file),
    ]
    comp_res = subprocess.run(compile_cmd, capture_output=True, text=True)
    if comp_res.returncode != 0:
        print("ERROR: iverilog compilation failed!")
        print(comp_res.stderr)
        sys.exit(1)

    # 2. Run Simulation
    run_res = subprocess.run(["vvp", str(sim_vvp)], capture_output=True, text=True)
    if run_res.returncode != 0:
        print("ERROR: vvp simulation failed!")
        print(run_res.stderr)
        sys.exit(1)

    # 3. Parse lines formatted as: RESULT x=01 h=01 y=1
    verilog_results = {}
    for line in run_res.stdout.splitlines():
        line = line.strip()
        if line.startswith("RESULT "):
            parts = line.split()
            x_str = parts[1].split("=")[1]
            h_str = parts[2].split("=")[1]
            y_val = int(parts[3].split("=")[1])
            verilog_results[x_str] = (h_str, y_val)

    return verilog_results


def main():
    repo_root = Path(__file__).resolve().parent.parent
    print("Running Verilog simulation via iverilog + vvp...")
    verilog_results = run_verilog_sim(repo_root)

    print("\nComparing NumPy Reference Model vs. Verilog RTL:")
    print("-" * 64)
    print(f"{'Input':^7} | {'NumPy h':^9} | {'Verilog h':^11} | {'NumPy y':^9} | {'Verilog y':^11} | {'Match':^7}")
    print("-" * 64)

    mismatches = 0
    for i in range(4):
        x1 = (i >> 1) & 1
        x0 = i & 1
        x_str = f"{x1}{x0}"

        py_h, py_y = run_numpy_xor(x1, x0)
        if x_str not in verilog_results:
            print(f"ERROR: Missing Verilog output for input {x_str}")
            sys.exit(1)

        v_h, v_y = verilog_results[x_str]
        is_match = (py_h == v_h) and (py_y == v_y)
        if not is_match:
            mismatches += 1

        status = "OK" if is_match else "DIFF"
        print(f"  {x_str}    |    {py_h}     |     {v_h}      |     {py_y}     |      {v_y}      |  {status}")

    print("-" * 64)
    if mismatches == 0:
        print("SUCCESS: 100% bit-exact match between NumPy and Verilog!")
    else:
        print(f"FAILURE: Found {mismatches} mismatch(es).")
        sys.exit(1)


if __name__ == "__main__":
    main()