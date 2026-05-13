"""Unit tests for the pure functions in step1.5/prune.py.

Run with: python3 step1.5/test_prune.py
"""
import os
import sys
import numpy as np

# Make this directory importable when run from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prune import prune_global_magnitude, forward_float


def test_ratio_zero_leaves_weights_unchanged():
    W1 = np.array([[1.0, -2.0], [3.0, 0.5]], dtype=np.float32)
    W2 = np.array([[-4.0, 0.1]], dtype=np.float32)
    W1p, W2p, threshold, M1, M2 = prune_global_magnitude(W1, W2, ratio=0.0)
    assert np.array_equal(W1p, W1), f"W1 changed: {W1p}"
    assert np.array_equal(W2p, W2), f"W2 changed: {W2p}"
    assert M1.all() and M2.all(), "all weights should be kept at ratio=0"


def test_ratio_zeros_smallest_first():
    # Six weights total. |w| sorted: 0.1, 0.5, 1.0, 2.0, 3.0, 4.0
    W1 = np.array([[1.0, -2.0], [3.0, 0.5]], dtype=np.float32)  # 4 weights
    W2 = np.array([[-4.0, 0.1]], dtype=np.float32)              # 2 weights
    # At ratio 0.5 (50%) we should zero the 3 smallest: 0.1, 0.5, 1.0
    W1p, W2p, threshold, M1, M2 = prune_global_magnitude(W1, W2, ratio=0.5)
    # The 1.0 entry in W1[0,0] should be zeroed (it's the 3rd smallest)
    assert W1p[0, 0] == 0.0, f"expected W1[0,0]=0, got {W1p[0,0]}"
    # The 0.5 entry in W1[1,1] should be zeroed
    assert W1p[1, 1] == 0.0, f"expected W1[1,1]=0, got {W1p[1,1]}"
    # The 0.1 entry in W2[0,1] should be zeroed
    assert W2p[0, 1] == 0.0, f"expected W2[0,1]=0, got {W2p[0,1]}"
    # The big ones (-2, 3, -4) should survive
    assert W1p[0, 1] == -2.0
    assert W1p[1, 0] == 3.0
    assert W2p[0, 0] == -4.0
    # Total nonzeros: 3
    assert int(M1.sum() + M2.sum()) == 3


def test_ratio_one_zeros_everything():
    W1 = np.array([[1.0, -2.0]], dtype=np.float32)
    W2 = np.array([[-3.0]], dtype=np.float32)
    W1p, W2p, threshold, M1, M2 = prune_global_magnitude(W1, W2, ratio=1.0)
    assert (W1p == 0).all(), f"W1 should be all zero, got {W1p}"
    assert (W2p == 0).all(), f"W2 should be all zero, got {W2p}"


def test_forward_float_shape_and_value():
    # Identity-ish toy: W1 maps 1-d input to 2 hidden via [1, 0]^T (after ReLU)
    # then W2 maps 2 hidden to 1 output via [1, 1]
    W1 = np.array([[1.0], [-1.0]], dtype=np.float32)   # (2, 1)
    b1 = np.array([0.0, 0.0], dtype=np.float32)        # (2,)
    W2 = np.array([[1.0, 1.0]], dtype=np.float32)      # (1, 2)
    b2 = np.array([0.0], dtype=np.float32)             # (1,)
    X = np.array([[2.0], [-3.0]], dtype=np.float32)    # 2 samples, dim 1
    logits = forward_float(W1, b1, W2, b2, X)
    # Sample 0: h = relu([1*2, -1*2]) = [2, 0] -> y = [1*2 + 1*0] = [2]
    # Sample 1: h = relu([1*-3, -1*-3]) = [0, 3] -> y = [1*0 + 1*3] = [3]
    assert logits.shape == (2, 1), f"bad shape: {logits.shape}"
    assert np.allclose(logits[0], [2.0]), f"sample 0 wrong: {logits[0]}"
    assert np.allclose(logits[1], [3.0]), f"sample 1 wrong: {logits[1]}"


if __name__ == "__main__":
    tests = [
        test_ratio_zero_leaves_weights_unchanged,
        test_ratio_zeros_smallest_first,
        test_ratio_one_zeros_everything,
        test_forward_float_shape_and_value,
    ]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print()
    if failures:
        print(f"{failures}/{len(tests)} tests failed")
        sys.exit(1)
    else:
        print(f"all {len(tests)} tests passed")
