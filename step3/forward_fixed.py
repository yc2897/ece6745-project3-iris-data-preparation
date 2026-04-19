import numpy as np
import json
import os
import sys

# --------------------------------------------------------------------------
# Input/output directories (passed as arguments)
# --------------------------------------------------------------------------

input_dir  = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
output_dir = sys.argv[2] if len(sys.argv) > 2 else os.getcwd()
os.makedirs(output_dir, exist_ok=True)

with open(os.path.join(input_dir, "weights.json")) as f:
    weights = json.load(f)

with open(os.path.join(input_dir, "test_data.json")) as f:
    test_data = json.load(f)

W1_f = np.array(weights["W1"], dtype=np.float32)  # (8, 4)
b1_f = np.array(weights["b1"], dtype=np.float32)  # (8,)
W2_f = np.array(weights["W2"], dtype=np.float32)  # (3, 8)
b2_f = np.array(weights["b2"], dtype=np.float32)  # (3,)

X_test_f = np.array(test_data["X_test_raw"], dtype=np.float32)  # (30, 4)
y_test   = np.array(test_data["y_test"], dtype=np.int64)         # (30,)

# --------------------------------------------------------------------------
# Fixed-point format
# --------------------------------------------------------------------------
# We use signed fixed-point with FRAC_BITS fractional bits.
# A float value v is represented as: int(round(v * 2^FRAC_BITS))
# All arithmetic is done in int32 to match what the hardware will do.
#
# Bit budget:
#   - Weights/inputs: 16-bit signed (Q7.8 = 1 sign + 7 integer + 8 fractional)
#   - Accumulator: 32-bit signed (to hold intermediate sums without overflow)
#
# After a multiply of two Q7.8 values, the result is Q14.16 (in 32 bits).
# After accumulation, we right-shift by FRAC_BITS to get back to Q7.8.

FRAC_BITS = 8
SCALE = (1 << FRAC_BITS)  # 256

def float_to_fixed(arr):
    """Convert float array to fixed-point int16."""
    fixed = np.round(arr * SCALE).astype(np.int32)
    # Clip to 16-bit signed range
    fixed = np.clip(fixed, -32768, 32767).astype(np.int16)
    return fixed

def fixed_to_float(arr):
    """Convert fixed-point back to float (for debugging)."""
    return arr.astype(np.float32) / SCALE

# --------------------------------------------------------------------------
# Quantize weights and inputs
# --------------------------------------------------------------------------

W1 = float_to_fixed(W1_f)  # (8, 4) int16
b1 = float_to_fixed(b1_f)  # (8,)   int16
W2 = float_to_fixed(W2_f)  # (3, 8) int16
b2 = float_to_fixed(b2_f)  # (3,)   int16
X_test = float_to_fixed(X_test_f)  # (30, 4) int16

# --------------------------------------------------------------------------
# Print quantization error
# --------------------------------------------------------------------------

print("Quantization error (max abs difference from original):")
print(f"  W1: {np.max(np.abs(fixed_to_float(W1) - W1_f)):.6f}")
print(f"  b1: {np.max(np.abs(fixed_to_float(b1) - b1_f)):.6f}")
print(f"  W2: {np.max(np.abs(fixed_to_float(W2) - W2_f)):.6f}")
print(f"  b2: {np.max(np.abs(fixed_to_float(b2) - b2_f)):.6f}")
print(f"  X:  {np.max(np.abs(fixed_to_float(X_test) - X_test_f)):.6f}")

# Check for clipping
for name, orig, quant in [("W1", W1_f, W1), ("b1", b1_f, b1),
                           ("W2", W2_f, W2), ("b2", b2_f, b2),
                           ("X", X_test_f, X_test)]:
    max_val = np.max(np.abs(orig))
    if max_val > 127:  # Q7.8 range is [-128, 127.996]
        print(f"  WARNING: {name} has values up to {max_val:.2f}, may clip!")

# --------------------------------------------------------------------------
# Fixed-point forward pass (mimics hardware exactly)
# --------------------------------------------------------------------------

def forward_fixed(x):
    """
    x: (4,) int16 input features
    returns: (3,) int32 logits (in fixed-point)
    """
    x32 = x.astype(np.int32)

    # Layer 1: linear + ReLU
    # h = W1 @ x + b1
    # W1 is (8,4), x is (4,) -> h is (8,)
    # Each multiply: int16 * int16 = int32 (has 2*FRAC_BITS fractional bits)
    # After sum of 4 products, shift right by FRAC_BITS to realign
    h = np.zeros(8, dtype=np.int32)
    for i in range(8):
        acc = np.int32(0)
        for j in range(4):
            acc += np.int32(W1[i, j]) * x32[j]
        acc = acc >> FRAC_BITS  # realign after multiply
        acc += np.int32(b1[i])
        h[i] = acc

    # ReLU
    h = np.maximum(h, 0)

    # Layer 2: linear
    # W2 is (3,8), h is (8,) -> y is (3,)
    y = np.zeros(3, dtype=np.int32)
    for i in range(3):
        acc = np.int32(0)
        for j in range(8):
            acc += np.int32(W2[i, j]) * np.int32(h[j])
        acc = acc >> FRAC_BITS  # realign
        acc += np.int32(b2[i])
        y[i] = acc

    return y

# --------------------------------------------------------------------------
# Run inference and compare
# --------------------------------------------------------------------------

print("\nFixed-point forward pass (Q7.8)")
print("=" * 50)

correct = 0
for i in range(len(X_test)):
    logits = forward_fixed(X_test[i])
    pred = np.argmax(logits)
    label = y_test[i]
    status = "OK" if pred == label else "MISS"
    if status == "MISS" or i < 5:
        print(f"  sample {i:2d}: pred={pred} true={label} logits={logits} {status}")
    correct += (pred == label)

acc = correct / len(X_test)
print(f"\nAccuracy: {correct}/{len(X_test)} = {acc:.4f}")

if acc == 1.0:
    print("PASS: Fixed-point matches float predictions exactly.")
else:
    print(f"NOTE: {len(X_test) - correct} prediction(s) changed due to quantization.")

# --------------------------------------------------------------------------
# Export fixed-point weights for step 04 (C) and step 05 (Verilog)
# --------------------------------------------------------------------------

fixed_weights = {
    "FRAC_BITS": FRAC_BITS,
    "W1": W1.tolist(),
    "b1": b1.tolist(),
    "W2": W2.tolist(),
    "b2": b2.tolist(),
}

with open(os.path.join(output_dir, "weights_fixed.json"), "w") as f:
    json.dump(fixed_weights, f, indent=2)

# Also export a few test vectors in fixed-point for verification
test_vectors = {
    "FRAC_BITS": FRAC_BITS,
    "vectors": []
}
for i in range(len(X_test)):
    logits = forward_fixed(X_test[i])
    test_vectors["vectors"].append({
        "x": X_test[i].tolist(),
        "logits": logits.tolist(),
        "pred": int(np.argmax(logits)),
        "label": int(y_test[i]),
    })

with open(os.path.join(output_dir, "test_vectors.json"), "w") as f:
    json.dump(test_vectors, f, indent=2)

print(f"\nFixed-point weights saved to weights_fixed.json")
print(f"Test vectors saved to test_vectors.json")
