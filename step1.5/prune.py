"""step1.5: one-shot global magnitude pruning.

Pure functions at the top, procedural sweep + I/O below.
"""
import numpy as np


def prune_global_magnitude(W1, W2, ratio):
    """Zero out the smallest-magnitude weights across W1 and W2 combined.

    ratio=0.0 -> keep everything. ratio=1.0 -> zero everything.

    Returns (W1_pruned, W2_pruned, threshold, M1, M2) where M1/M2 are
    boolean keep-masks (True means keep, False means zero).
    """
    if ratio <= 0.0:
        M1 = np.ones_like(W1, dtype=bool)
        M2 = np.ones_like(W2, dtype=bool)
        return W1.copy(), W2.copy(), 0.0, M1, M2
    if ratio >= 1.0:
        M1 = np.zeros_like(W1, dtype=bool)
        M2 = np.zeros_like(W2, dtype=bool)
        return np.zeros_like(W1), np.zeros_like(W2), np.inf, M1, M2

    combined_abs = np.concatenate([np.abs(W1).ravel(), np.abs(W2).ravel()])
    # np.quantile with the default interpolation gives a stable threshold.
    threshold = float(np.quantile(combined_abs, ratio))
    M1 = np.abs(W1) > threshold
    M2 = np.abs(W2) > threshold
    return W1 * M1, W2 * M2, threshold, M1, M2


def forward_float(W1, b1, W2, b2, X):
    """Run the 4 -> 8 (ReLU) -> 3 net over a batch X of shape (N, D_in).

    Returns logits of shape (N, D_out). Uses the same algebra as
    step2/forward.py: relu(W1 @ x + b1) then W2 @ h + b2.
    """
    # X: (N, D_in)   W1: (H, D_in)   -> H = (N, H)
    H = np.maximum(X @ W1.T + b1, 0)
    # H: (N, H)      W2: (D_out, H)  -> (N, D_out)
    return H @ W2.T + b2


# --------------------------------------------------------------------------
# Script section: load dense weights, sweep sparsity, save pruned weights.
#   argv[1] = input_dir   (has weights.json + test_data.json)
#   argv[2] = output_dir
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import os
    import shutil
    import sys

    input_dir  = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    output_dir = sys.argv[2] if len(sys.argv) > 2 else os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(input_dir, "weights.json")) as f:
        weights = json.load(f)
    with open(os.path.join(input_dir, "test_data.json")) as f:
        test_data = json.load(f)

    W1 = np.array(weights["W1"], dtype=np.float32)  # (8, 4)
    b1 = np.array(weights["b1"], dtype=np.float32)  # (8,)
    W2 = np.array(weights["W2"], dtype=np.float32)  # (3, 8)
    b2 = np.array(weights["b2"], dtype=np.float32)  # (3,)

    X_test = np.array(test_data["X_test_raw"], dtype=np.float32)  # (30, 4)
    y_test = np.array(test_data["y_test"], dtype=np.int64)        # (30,)
    n_test = len(y_test)

    total_weights = W1.size + W2.size  # 32 + 24 = 56

    grid = np.round(np.arange(0.0, 1.0, 0.05), 2)  # 0.00, 0.05, ..., 0.95
    sweep_rows = []
    best_ratio = 0.0

    print("=" * 50)
    print("step1.5: one-shot global magnitude pruning sweep")
    print("=" * 50)
    print(f"{'sparsity':>10}  {'correct':>8}  {'accuracy':>9}")

    for r in grid:
        W1p, W2p, threshold, M1, M2 = prune_global_magnitude(W1, W2, float(r))
        logits = forward_float(W1p, b1, W2p, b2, X_test)
        preds = np.argmax(logits, axis=1)
        correct = int((preds == y_test).sum())
        accuracy = correct / n_test
        sweep_rows.append({
            "sparsity": float(r),
            "correct": correct,
            "total": n_test,
            "accuracy": accuracy,
        })
        if accuracy == 1.0:
            best_ratio = float(r)
        marker = " <- chosen so far" if accuracy == 1.0 else ""
        print(f"{r:>10.2f}  {correct:>8d}  {accuracy:>9.4f}{marker}")

    # Sanity check: dense should always be 30/30 (step1 already verified this).
    if sweep_rows[0]["accuracy"] != 1.0:
        sys.exit("ERROR: dense baseline does not hit 30/30. Re-run step1.")

    # Apply the chosen ratio once more for the final weights.
    W1f, W2f, threshold_f, M1f, M2f = prune_global_magnitude(W1, W2, best_ratio)
    nonzero_W1 = int(M1f.sum())
    nonzero_W2 = int(M2f.sum())
    total_nonzero = nonzero_W1 + nonzero_W2

    print()
    print(f"chosen_sparsity   = {best_ratio:.2f}")
    print(f"threshold         = {threshold_f:.6f}")
    print(f"nonzero W1        = {nonzero_W1}/{W1.size}")
    print(f"nonzero W2        = {nonzero_W2}/{W2.size}")
    print(f"total nonzero     = {total_nonzero}/{total_weights}")

    # ---- write pruned weights.json (same top-level schema as step1) ----
    pruned = {
        "W1": W1f.tolist(),
        "b1": b1.tolist(),
        "W2": W2f.tolist(),
        "b2": b2.tolist(),
        "scaler_mean":  weights["scaler_mean"],
        "scaler_scale": weights["scaler_scale"],
        "pruning": {
            "method":        "magnitude_oneshot",
            "granularity":   "global",
            "gate_metric":   "float_test_accuracy",
            "ratio":         best_ratio,
            "threshold":     threshold_f,
            "nonzero_W1":    nonzero_W1,
            "total_W1":      int(W1.size),
            "nonzero_W2":    nonzero_W2,
            "total_W2":      int(W2.size),
            "total_nonzero": total_nonzero,
            "total_weights": int(total_weights),
        },
    }
    with open(os.path.join(output_dir, "weights.json"), "w") as f:
        json.dump(pruned, f, indent=2)

    # ---- copy test_data.json through unchanged ----
    shutil.copyfile(
        os.path.join(input_dir,  "test_data.json"),
        os.path.join(output_dir, "test_data.json"),
    )

    # ---- write sweep.json ----
    sweep_out = {
        "metric":           "float_test_accuracy",
        "method":           "magnitude_oneshot_global",
        "grid_step":        0.05,
        "chosen_sparsity":  best_ratio,
        "sweep":            sweep_rows,
    }
    with open(os.path.join(output_dir, "sweep.json"), "w") as f:
        json.dump(sweep_out, f, indent=2)

    print()
    print(f"wrote {os.path.join(output_dir, 'weights.json')}")
    print(f"wrote {os.path.join(output_dir, 'sweep.json')}")
    print(f"wrote {os.path.join(output_dir, 'test_data.json')}")
