# scripts/train_iris_bnn.py
# Phase 4: Train a Binarized Neural Network (BNN) on the Iris dataset in PyTorch,
# fold BatchNorm into integer popcount thresholds, verify bit-exact equivalence
# with pure integer XNOR+Popcount math, and export to JSON for Verilog generation.

import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


# -----------------------------------------------------------------------------
# 1. Reproducibility
# -----------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# -----------------------------------------------------------------------------
# 2. Thermometer Encoder (Continuous Features -> Binary {-1, +1} & Hardware {0, 1})
# -----------------------------------------------------------------------------
class ThermometerEncoder:
    def __init__(self, bits_per_feature: int = 4):
        self.bits_per_feature = bits_per_feature
        self.thresholds = None  # shape: (num_features, bits_per_feature)

    def fit(self, X: np.ndarray):
        # Compute evenly spaced quantiles (e.g., 20%, 40%, 60%, 80% for 4 bits)
        quantiles = np.linspace(0, 1, self.bits_per_feature + 2)[1:-1]
        self.thresholds = np.quantile(X, quantiles, axis=0).T  # (F, B)
        return self

    def transform_hw_bits(self, X: np.ndarray) -> np.ndarray:
        """Returns uint8 array of shape (N, F * B) with values in {0, 1}."""
        N, F = X.shape
        B = self.bits_per_feature
        out = np.zeros((N, F, B), dtype=np.uint8)
        for f in range(F):
            for b in range(B):
                out[:, f, b] = (X[:, f] > self.thresholds[f, b]).astype(np.uint8)
        return out.reshape(N, F * B)

    def transform_bipolar(self, X: np.ndarray) -> np.ndarray:
        """Returns float32 array of shape (N, F * B) with values in {-1.0, +1.0}."""
        hw_bits = self.transform_hw_bits(X)
        return (hw_bits.astype(np.float32) * 2.0) - 1.0


# -----------------------------------------------------------------------------
# 3. Straight-Through Estimator (STE) Binarization Layers
# -----------------------------------------------------------------------------
class BinarySignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor):
        ctx.save_for_backward(input_tensor)
        # Map >= 0 to +1.0, < 0 to -1.0
        return torch.where(input_tensor >= 0, torch.ones_like(input_tensor), -torch.ones_like(input_tensor))

    @staticmethod
    def backward(ctx, grad_output):
        (input_tensor,) = ctx.saved_tensors
        # Pass gradient straight through only inside [-1, 1]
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


# -----------------------------------------------------------------------------
# 4. 2-Layer Iris BNN Model (16 -> 12 -> 3)
# -----------------------------------------------------------------------------
class IrisBNN(nn.Module):
    def __init__(self, in_bits: int = 16, hidden_units: int = 12, num_classes: int = 3):
        super().__init__()
        self.fc1 = BinaryLinear(in_bits, hidden_units)
        self.bn1 = nn.BatchNorm1d(hidden_units, eps=1e-5)
        self.fc2 = BinaryLinear(hidden_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Hidden layer: BinaryLinear -> BatchNorm -> BinarySign (+1/-1)
        h = self.fc1(x)
        h = self.bn1(h)
        h = binarize_ste(h)
        # Output layer: raw dot products (argmax in hardware corresponds to max popcount)
        logits = self.fc2(h)
        return logits


# -----------------------------------------------------------------------------
# 5. Export & BatchNorm Folding to Hardware Integer Thresholds
# -----------------------------------------------------------------------------
def export_to_hardware_params(model: IrisBNN):
    """
    Converts PyTorch weights and folded BatchNorm parameters into pure
    hardware bits {0, 1} and integer popcount thresholds.
    """
    model.eval()
    with torch.no_grad():
        # --- Layer 1 (Hidden: 16 -> 12) ---
        w1_bipolar = torch.where(model.fc1.weight >= 0, 1.0, -1.0).cpu().numpy()
        N1 = w1_bipolar.shape[1]  # 16

        gamma = model.bn1.weight.cpu().numpy()
        beta = model.bn1.bias.cpu().numpy()
        mean = model.bn1.running_mean.cpu().numpy()
        std = np.sqrt(model.bn1.running_var.cpu().numpy() + model.bn1.eps)

        w1_hw = (w1_bipolar > 0).astype(np.uint8)
        t1_hw = np.zeros(w1_bipolar.shape[0], dtype=np.int32)

        for idx in range(w1_bipolar.shape[0]):
            # Solve gamma * (dot - mean)/std + beta >= 0 where dot = 2*popcount - N1
            dot_thresh = mean[idx] - (beta[idx] * std[idx] / gamma[idx])
            if gamma[idx] >= 0:
                # Need dot >= dot_thresh -> popcount >= ceil((N1 + dot_thresh) / 2)
                t_val = math.ceil((N1 + dot_thresh) / 2.0 - 1e-9)
                t1_hw[idx] = int(np.clip(t_val, 0, N1 + 1))
            else:
                # If gamma < 0, inequality flips: dot <= dot_thresh.
                # Inverting all weight bits transforms popcount -> (N1 - popcount),
                # turning <= into >= so hardware only ever needs a single '>=' comparator!
                w1_hw[idx] = 1 - w1_hw[idx]
                t_val = math.ceil((N1 - dot_thresh) / 2.0 - 1e-9)
                t1_hw[idx] = int(np.clip(t_val, 0, N1 + 1))

        # --- Layer 2 (Output: 12 -> 3, Argmax over Popcounts) ---
        w2_bipolar = torch.where(model.fc2.weight >= 0, 1.0, -1.0).cpu().numpy()
        w2_hw = (w2_bipolar > 0).astype(np.uint8)

    return w1_hw, t1_hw, w2_hw


def hardware_integer_inference(X_hw: np.ndarray, w1_hw: np.ndarray, t1_hw: np.ndarray, w2_hw: np.ndarray):
    """
    Pure integer XNOR + Popcount + Threshold + Argmax simulation of the FPGA hardware.
    """
    preds = []
    for x in X_hw:
        # Hidden layer: XNOR -> Popcount -> Threshold
        xnor1 = (w1_hw == x[None, :]).astype(np.int32)
        pop1 = np.sum(xnor1, axis=1)
        h_act = (pop1 >= t1_hw).astype(np.uint8)

        # Output layer: XNOR -> Popcount -> Argmax
        xnor2 = (w2_hw == h_act[None, :]).astype(np.int32)
        pop2 = np.sum(xnor2, axis=1)
        pred_class = int(np.argmax(pop2))
        preds.append(pred_class)
    return np.array(preds, dtype=np.int32)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    data_dir.mkdir(exist_ok=True)

    # 1. Load & Split Iris Dataset (120 train, 30 test)
    iris = load_iris()
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.20, random_state=SEED, stratify=iris.target
    )

    # 2. Thermometer Encode (4 features x 4 bits = 16 bits)
    encoder = ThermometerEncoder(bits_per_feature=4).fit(X_train_raw)
    X_train_bip = torch.tensor(encoder.transform_bipolar(X_train_raw), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)

    X_test_bip = torch.tensor(encoder.transform_bipolar(X_test_raw), dtype=torch.float32)
    X_test_hw = encoder.transform_hw_bits(X_test_raw)

    # 3. Train BNN in PyTorch
    model = IrisBNN(in_bits=16, hidden_units=12, num_classes=3)
    optimizer = optim.Adam(model.parameters(), lr=0.03)
    criterion = nn.CrossEntropyLoss()

    print("Training 16 -> 12 -> 3 Binarized Neural Network on Iris...")
    for epoch in range(1, 401):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_bip)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        # Clamp latent shadow weights to [-1, 1] (standard BNN training practice)
        with torch.no_grad():
            for param in [model.fc1.weight, model.fc2.weight]:
                param.clamp_(-1.0, 1.0)

    # 4. Evaluate Floating-Point PyTorch BNN vs. Folded Integer Hardware Model
    model.eval()
    with torch.no_grad():
        pytorch_preds = torch.argmax(model(X_test_bip), dim=1).numpy()

    w1_hw, t1_hw, w2_hw = export_to_hardware_params(model)
    hw_preds = hardware_integer_inference(X_test_hw, w1_hw, t1_hw, w2_hw)

    pytorch_acc = np.mean(pytorch_preds == y_test) * 100.0
    hw_acc = np.mean(hw_preds == y_test) * 100.0
    match_rate = np.mean(pytorch_preds == hw_preds) * 100.0

    print("\n--- Evaluation Results (30 Test Samples) ---")
    print(f"PyTorch BNN Test Accuracy:       {pytorch_acc:.2f}% ({np.sum(pytorch_preds == y_test)}/30)")
    print(f"Integer Hardware Model Accuracy: {hw_acc:.2f}% ({np.sum(hw_preds == y_test)}/30)")
    print(f"PyTorch <-> Hardware Match Rate: {match_rate:.2f}%")

    # 5. Export Weights, Thresholds, and Test Vectors to JSON
    export_payload = {
        "architecture": {
            "in_bits": 16,
            "hidden_units": 12,
            "num_classes": 3,
            "class_names": list(iris.target_names),
        },
        "encoder_thresholds": encoder.thresholds.tolist(),
        "layer1": {
            "weights": w1_hw.tolist(),      # shape (12, 16)
            "thresholds": t1_hw.tolist(),   # shape (12,)
        },
        "layer2": {
            "weights": w2_hw.tolist(),      # shape (3, 12)
        },
        "test_samples": {
            "inputs_hw": X_test_hw.tolist(),       # 30 x 16 bits
            "labels": y_test.tolist(),             # 30 ground-truth labels
            "expected_preds": hw_preds.tolist(),   # 30 hardware predictions
        },
    }

    out_path = data_dir / "iris_bnn_model.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    print(f"\nExported hardware weights, thresholds, and test vectors to:\n  {out_path}")


if __name__ == "__main__":
    main()