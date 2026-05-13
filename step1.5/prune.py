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
