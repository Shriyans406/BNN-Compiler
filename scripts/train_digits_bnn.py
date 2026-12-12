# scripts/train_digits_bnn.py
# Phase 7: Train a Binarized Neural Network (64 -> 16 -> 10) on 8x8 handwritten digits
# (sklearn load_digits), export folded hardware parameters, estimate SLG47910 LUT/BRAM
# utilization, and automatically compile to time-multiplexed Verilog RTL.

import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from generate_seq import compile_model_to_seq_verilog


SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class BinarySignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor):
        ctx.save_for_backward(input_tensor)
        return torch.where(
            input_tensor >= 0,
            torch.ones_like(input_tensor),
            -torch.ones_like(input_tensor),
        )

    @staticmethod
    def backward(ctx, grad_output):
        (input_tensor,) = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input_tensor.abs() > 1.0] = 0.0
        return grad_input


def binarize_ste(x: torch.Tensor) -> torch.Tensor:
    return BinarySignSTE.apply(x)


class BinaryLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.uniform_(self.weight, -1.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_bin = binarize_ste(self.weight)
        return nn.functional.linear(x, w_bin)


class DigitsBNN(nn.Module):
    def __init__(self, in_bits: int = 64, hidden_units: int = 16, num_classes: int = 10):
        super().__init__()
        self.fc1 = BinaryLinear(in_bits, hidden_units)
        self.bn1 = nn.BatchNorm1d(hidden_units, eps=1e-5)
        self.fc2 = BinaryLinear(hidden_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.bn1(h)
        h = binarize_ste(h)
        return self.fc2(h)


def export_to_hardware_params(model: DigitsBNN):
    model.eval()
    with torch.no_grad():
        w1_bipolar = torch.where(model.fc1.weight >= 0, 1.0, -1.0).cpu().numpy()
        N1 = w1_bipolar.shape[1]

        gamma = model.bn1.weight.cpu().numpy()
        beta = model.bn1.bias.cpu().numpy()
        mean = model.bn1.running_mean.cpu().numpy()
        std = np.sqrt(model.bn1.running_var.cpu().numpy() + model.bn1.eps)

        w1_hw = (w1_bipolar > 0).astype(np.uint8)
        t1_hw = np.zeros(w1_bipolar.shape[0], dtype=np.int32)

        for idx in range(w1_bipolar.shape[0]):
            dot_thresh = mean[idx] - (beta[idx] * std[idx] / gamma[idx])
            if gamma[idx] >= 0:
                t_val = math.ceil((N1 + dot_thresh) / 2.0 - 1e-9)
                t1_hw[idx] = int(np.clip(t_val, 0, N1 + 1))
            else:
                w1_hw[idx] = 1 - w1_hw[idx]
                t_val = math.ceil((N1 - dot_thresh) / 2.0 - 1e-9)
                t1_hw[idx] = int(np.clip(t_val, 0, N1 + 1))

        w2_bipolar = torch.where(model.fc2.weight >= 0, 1.0, -1.0).cpu().numpy()
        w2_hw = (w2_bipolar > 0).astype(np.uint8)

    return w1_hw, t1_hw, w2_hw


def hardware_integer_inference(X_hw: np.ndarray, w1_hw: np.ndarray, t1_hw: np.ndarray, w2_hw: np.ndarray):
    preds = []
    for x in X_hw:
        xnor1 = (w1_hw == x[None, :]).astype(np.int32)
        pop1 = np.sum(xnor1, axis=1)
        h_act = (pop1 >= t1_hw).astype(np.uint8)

        xnor2 = (w2_hw == h_act[None, :]).astype(np.int32)
        pop2 = np.sum(xnor2, axis=1)
        preds.append(int(np.argmax(pop2)))
    return np.array(preds, dtype=np.int32)


def estimate_slg47910_resources(in_bits: int, hidden_units: int, num_classes: int):
    max_width = max(in_bits, hidden_units)
    total_neurons = hidden_units + num_classes
    pop_width = math.ceil(math.log2(max_width + 2))

    weight_rom_bits = total_neurons * max_width
    thresh_rom_bits = total_neurons * pop_width
    total_rom_bits = weight_rom_bits + thresh_rom_bits

    # Conservative 5-input LUT estimates for the time-multiplexed core
    lut_xnor = math.ceil(max_width / 2)
    lut_popcount = int(max_width * 1.75)
    lut_input_mux = max_width
    lut_ctrl_argmax = 45 + pop_width * 4
    lut_rom_if_distributed = math.ceil(total_rom_bits / 16)

    total_luts_bram = lut_xnor + lut_popcount + lut_input_mux + lut_ctrl_argmax
    total_luts_dist = total_luts_bram + lut_rom_if_distributed

    print("\n--- Estimated SLG47910 Resource Usage (1,120 LUTs / 32 kb BRAM) ---")
    print(f"  Total ROM Storage:        {total_rom_bits} bits ({total_rom_bits / 32768 * 100:.2f}% of 32 kb BRAM)")
    print(f"  LUTs (if ROM in BRAM):   ~{total_luts_bram} LUTs ({total_luts_bram / 1120 * 100:.1f}% of 1,120)")
    print(f"  LUTs (if ROM in LUTs):   ~{total_luts_dist} LUTs ({total_luts_dist / 1120 * 100:.1f}% of 1,120)")
    print(f"  Latency per Inference:    {total_neurons + 2} clock cycles")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    data_dir.mkdir(exist_ok=True)

    # 1. Load 8x8 Digits dataset (pixels 0..16) and binarize at threshold > 4
    digits = load_digits()
    X_hw_all = (digits.data > 4.0).astype(np.uint8)
    y_all = digits.target

    X_train_hw, X_test_hw, y_train, y_test = train_test_split(
        X_hw_all, y_all, test_size=0.20, random_state=SEED, stratify=y_all
    )

    X_train_bip = torch.tensor((X_train_hw.astype(np.float32) * 2.0) - 1.0)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_bip = torch.tensor((X_test_hw.astype(np.float32) * 2.0) - 1.0)

    # 2. Train 64 -> 16 -> 10 BNN
    in_bits, hidden_units, num_classes = 64, 16, 10
    model = DigitsBNN(in_bits=in_bits, hidden_units=hidden_units, num_classes=num_classes)
    optimizer = optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()

    print(f"Training {in_bits} -> {hidden_units} -> {num_classes} BNN on 8x8 load_digits...")
    for epoch in range(1, 301):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_bip)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for param in [model.fc1.weight, model.fc2.weight]:
                param.clamp_(-1.0, 1.0)

    # 3. Verify PyTorch <-> Integer Hardware Match
    model.eval()
    with torch.no_grad():
        pytorch_preds = torch.argmax(model(X_test_bip), dim=1).numpy()

    w1_hw, t1_hw, w2_hw = export_to_hardware_params(model)
    hw_preds = hardware_integer_inference(X_test_hw, w1_hw, t1_hw, w2_hw)

    pt_acc = np.mean(pytorch_preds == y_test) * 100.0
    hw_acc = np.mean(hw_preds == y_test) * 100.0
    match_rate = np.mean(pytorch_preds == hw_preds) * 100.0

    print(f"\n--- Evaluation Results ({len(y_test)} Test Samples) ---")
    print(f"PyTorch BNN Test Accuracy:       {pt_acc:.2f}%")
    print(f"Integer Hardware Model Accuracy: {hw_acc:.2f}%")
    print(f"PyTorch <-> Hardware Match Rate: {match_rate:.2f}%")

    # 4. Export JSON (keep first 50 test samples for fast Verilog verification)
    num_tb = 50
    export_payload = {
        "architecture": {
            "in_bits": in_bits,
            "hidden_units": hidden_units,
            "num_classes": num_classes,
            "class_names": [str(i) for i in range(10)],
        },
        "layer1": {
            "weights": w1_hw.tolist(),
            "thresholds": t1_hw.tolist(),
        },
        "layer2": {
            "weights": w2_hw.tolist(),
        },
        "test_samples": {
            "inputs_hw": X_test_hw[:num_tb].tolist(),
            "labels": y_test[:num_tb].tolist(),
            "expected_preds": hw_preds[:num_tb].tolist(),
        },
    }

    model_path = data_dir / "digits_bnn_model.json"
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    print(f"\nSaved model to: {model_path}")
    estimate_slg47910_resources(in_bits, hidden_units, num_classes)

    # 5. Automatically compile into time-multiplexed Verilog RTL + testbench
    compile_model_to_seq_verilog(model_path, repo_root)
    print("\nAuto-generated rtl/generated/bnn_seq_top.v and tb/generated/tb_bnn_seq_top.v for 8x8 digits!")


if __name__ == "__main__":
    main()