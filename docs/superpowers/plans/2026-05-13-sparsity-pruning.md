# Sparsity Pruning (step1.5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Insert a new `step1.5/` between training and float verification that one-shot prunes the smallest-magnitude weights in `W1`/`W2`, sweeping sparsity ratios from 0% to 95% in 5% steps and picking the highest one that still hits 30/30 on the test set. Save the full sweep for later plotting.

**Architecture:** A standalone Python script (`step1.5/prune.py`) loads `step1/output/weights.json`, runs a global-magnitude pruning sweep, picks the maximum sparsity that keeps 30/30 float accuracy, and writes a pruned `weights.json` with the same schema. The sweep table goes to `sweep.json`. Step2/step3 are re-pointed at `step1.5/output/` via one-line changes in their `run` scripts. No changes to step2/step3 Python code.

**Tech Stack:** Python 3, NumPy, bash. No new dependencies. No pytest in this project — unit tests are plain Python scripts using `assert`, runnable as `python3 step1.5/test_prune.py`.

**Spec:** `docs/superpowers/specs/2026-05-13-sparsity-pruning-design.md`

---

## File Structure

**New files:**
- `step1.5/prune.py` — main script. Contains two pure functions at the top (`prune_global_magnitude`, `forward_float`) and a procedural sweep + I/O section below. Mirrors the style of `step2/forward.py` and `step3/forward_fixed.py`.
- `step1.5/test_prune.py` — unit tests for the pure functions. Runs as `python3 step1.5/test_prune.py` (no pytest needed).
- `step1.5/summarize.py` — reads `weights.json` + `sweep.json` and writes `summary.txt`. Mirrors the other steps' `summarize.py` files.
- `step1.5/run` — bash wrapper, mirrors `step1/run`.

**Modified files:**
- `step2/run` — change `STEP1_OUT` to point at `step1.5/output/`.
- `step3/run` — change `STEP1_OUT` to point at `step1.5/output/`. Also update the "reads from" label in `step3/summarize.py` (it's a hardcoded string).
- `step2/summarize.py` — update the "reads from" label string.
- `run` (top-level) — insert `./step1.5/run` between step1 and step2.
- `readme.md` — document the new step and the sweep output.

---

## Task 1: Scaffold step1.5 directory + failing unit tests

**Files:**
- Create: `step1.5/test_prune.py`
- Create: `step1.5/prune.py` (stub only)

- [ ] **Step 1: Create the directory**

```bash
mkdir -p step1.5/output
```

- [ ] **Step 2: Write the failing unit tests in `step1.5/test_prune.py`**

This is a plain Python test script. It imports from `prune` in the same directory and uses `assert` statements. Runnable directly without pytest.

```python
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
```

- [ ] **Step 3: Write a stub `step1.5/prune.py` so the import doesn't fail with a missing-module error**

```python
"""step1.5: one-shot global magnitude pruning.

Pure functions at the top, procedural sweep + I/O below.
"""
import numpy as np


def prune_global_magnitude(W1, W2, ratio):
    raise NotImplementedError


def forward_float(W1, b1, W2, b2, X):
    raise NotImplementedError
```

- [ ] **Step 4: Run the tests to confirm they fail with `NotImplementedError`**

```bash
python3 step1.5/test_prune.py
```

Expected: all 4 tests FAIL (NotImplementedError is caught as AssertionError? no — it will bubble up). Actually, the tests catch only AssertionError. NotImplementedError will crash the runner. That's fine — failure is the signal. The output will show a traceback for the first test and the script will exit non-zero.

- [ ] **Step 5: Commit**

```bash
git add step1.5/test_prune.py step1.5/prune.py
git commit -m "step1.5: scaffold pruning module and failing unit tests"
```

---

## Task 2: Implement `prune_global_magnitude` and `forward_float`

**Files:**
- Modify: `step1.5/prune.py` (replace the two stubs)

- [ ] **Step 1: Replace `prune.py` with the real implementations of the two pure functions (sweep + I/O still missing for now)**

```python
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
```

- [ ] **Step 2: Run the tests and verify all 4 pass**

```bash
python3 step1.5/test_prune.py
```

Expected output (last line):

```
all 4 tests passed
```

- [ ] **Step 3: Commit**

```bash
git add step1.5/prune.py
git commit -m "step1.5: implement global magnitude pruning and forward pass"
```

---

## Task 3: Implement the sweep + I/O section of `prune.py`

**Files:**
- Modify: `step1.5/prune.py` (append script section at the bottom)

- [ ] **Step 1: Append the sweep + I/O code to `step1.5/prune.py` (below the two functions; do NOT remove what's there)**

```python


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
```

- [ ] **Step 2: Run prune.py directly against step1's output to verify it produces all three files**

```bash
./step1/run     # only if step1/output/ is empty or stale
python3 step1.5/prune.py step1/output step1.5/output
```

Expected: prints a sweep table from 0.00 to 0.95, a "chosen_sparsity = 0.XX" line (some positive value), and three "wrote ..." lines.

- [ ] **Step 3: Inspect the outputs by reading the files**

```bash
ls -la step1.5/output/
```

Expected: `weights.json`, `sweep.json`, `test_data.json` all present.

Read `step1.5/output/sweep.json` and confirm:
- Has 20 entries (sparsity 0.00, 0.05, ..., 0.95).
- First entry has `accuracy: 1.0` (dense baseline).
- `chosen_sparsity` equals the highest sparsity with `accuracy: 1.0`.

Read `step1.5/output/weights.json` and confirm:
- Has the same top-level keys as `step1/output/weights.json` plus a new `pruning` block.
- `pruning.total_weights` is 56.
- `pruning.total_nonzero` matches what the sweep would expect: roughly `56 * (1 - chosen_sparsity)`.

- [ ] **Step 4: Commit**

```bash
git add step1.5/prune.py
git commit -m "step1.5: add sparsity sweep and I/O"
```

---

## Task 4: Create `step1.5/summarize.py`

**Files:**
- Create: `step1.5/summarize.py`

- [ ] **Step 1: Write `step1.5/summarize.py`**

This mirrors the style of the other steps' summarize scripts. It reads `weights.json` and `sweep.json`, prints a formatted summary to stdout, and writes it to `summary.txt`.

```python
#!/usr/bin/env python3
"""step1.5 summary: one-shot magnitude pruning."""

import json
import os
import sys
from datetime import datetime

out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output")

with open(os.path.join(out_dir, "weights.json")) as f:
    w = json.load(f)
with open(os.path.join(out_dir, "sweep.json")) as f:
    sw = json.load(f)

p = w["pruning"]

W = 24
lines = []
def emit(s=""):
    lines.append(s)
    print(s)

emit("=" * 60)
emit(" step1.5: One-Shot Magnitude Pruning")
emit("=" * 60)
emit(f" {'timestamp':<{W}} = {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
emit(f" {'method':<{W}} = {p['method']}")
emit(f" {'granularity':<{W}} = {p['granularity']}")
emit(f" {'gate_metric':<{W}} = {p['gate_metric']}")
emit(f" {'reads from':<{W}} = step1/output/")
emit(f" {'sweep_grid_step':<{W}} = {sw['grid_step']}")
emit(f" {'chosen_sparsity':<{W}} = {p['ratio']:.2f}")
emit(f" {'threshold':<{W}} = {p['threshold']:.6f}")
emit(f" {'nonzero_W1':<{W}} = {p['nonzero_W1']}/{p['total_W1']}")
emit(f" {'nonzero_W2':<{W}} = {p['nonzero_W2']}/{p['total_W2']}")
emit(f" {'total_nonzero':<{W}} = {p['total_nonzero']}/{p['total_weights']}")
emit(f" {'outputs':<{W}} = weights.json, test_data.json, sweep.json")
emit("")
emit(" sweep (sparsity -> accuracy):")
for row in sw["sweep"]:
    marker = "  <- chosen" if abs(row["sparsity"] - p["ratio"]) < 1e-9 else ""
    emit(f"   {row['sparsity']:>5.2f}  {row['correct']:>2d}/{row['total']:<2d}  {row['accuracy']:.4f}{marker}")
emit("")
status = "PASS" if p["ratio"] > 0.0 else "FAIL"
emit(f" STATUS = {status}")
emit("")

with open(os.path.join(out_dir, "summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
```

- [ ] **Step 2: Run it and check the output**

```bash
python3 step1.5/summarize.py step1.5/output
```

Expected: prints a formatted summary block ending with `STATUS = PASS`. Also writes `step1.5/output/summary.txt`.

- [ ] **Step 3: Commit**

```bash
git add step1.5/summarize.py
git commit -m "step1.5: add summarize.py"
```

---

## Task 5: Create `step1.5/run` bash wrapper

**Files:**
- Create: `step1.5/run` (executable)

- [ ] **Step 1: Write `step1.5/run`**

Mirrors the shape of `step1/run` / `step2/run`.

```bash
#!/bin/bash
set -e
STEP_DIR="$(cd "$(dirname "$0")" && pwd)"
STEP1_OUT="$STEP_DIR/../step1/output"
OUT="$STEP_DIR/output"
mkdir -p "$OUT"
echo "=== step1.5: One-Shot Magnitude Pruning ==="
python3 "$STEP_DIR/prune.py" "$STEP1_OUT" "$OUT"
python3 "$STEP_DIR/summarize.py" "$OUT"
echo "=== step1.5 DONE ==="
```

- [ ] **Step 2: Mark it executable and run it**

```bash
chmod +x step1.5/run
./step1.5/run
```

Expected: prints the sweep table, the summary block (`STATUS = PASS`), and `=== step1.5 DONE ===`.

- [ ] **Step 3: Commit**

```bash
git add step1.5/run
git commit -m "step1.5: add run wrapper"
```

---

## Task 6: Re-point step2 at step1.5

**Files:**
- Modify: `step2/run` (one line)
- Modify: `step2/summarize.py` (one string)

- [ ] **Step 1: Edit `step2/run` so it reads from `step1.5/output/` instead of `step1/output/`**

Change the `STEP1_OUT` line from:

```bash
STEP1_OUT="$STEP_DIR/../step1/output"
```

to:

```bash
STEP1_OUT="$STEP_DIR/../step1.5/output"
```

- [ ] **Step 2: Edit `step2/summarize.py` to reflect the new input source**

Change the line:

```python
emit(f" {'reads from':<{W}} = step1/output/")
```

to:

```python
emit(f" {'reads from':<{W}} = step1.5/output/")
```

- [ ] **Step 3: Run step2 against the already-generated step1.5 output**

```bash
./step2/run
```

Expected: prints `NumPy float forward pass`, `Accuracy: 30/30 = 1.0000`, `Matches PyTorch: True`, and a summary block with `STATUS = PASS`. The `reads from` line should now say `step1.5/output/`.

- [ ] **Step 4: Commit**

```bash
git add step2/run step2/summarize.py
git commit -m "step2: read pruned weights from step1.5/output/"
```

---

## Task 7: Re-point step3 at step1.5

**Files:**
- Modify: `step3/run` (one line)
- Modify: `step3/summarize.py` (one string)

- [ ] **Step 1: Edit `step3/run` so it reads from `step1.5/output/`**

Change:

```bash
STEP1_OUT="$STEP_DIR/../step1/output"
```

to:

```bash
STEP1_OUT="$STEP_DIR/../step1.5/output"
```

- [ ] **Step 2: Edit `step3/summarize.py` to reflect the new input source**

Change:

```python
emit(f" {'reads from':<{W}} = step1/output/")
```

to:

```python
emit(f" {'reads from':<{W}} = step1.5/output/")
```

- [ ] **Step 3: Run step3 in both precisions**

```bash
./step3/run
```

Expected: `Accuracy: 30/30 = 1.0000`, `PASS: Fixed-point matches float predictions exactly.`, summary block with `STATUS = PASS`.

```bash
./step3/run 16
```

Expected: same, with 16-bit format.

If either run shows fewer than 30/30, that means fixed-point quantization broke at the chosen sparsity level. Do NOT change the spec or override the ratio — report it back. (Out of scope: the spec calls for the user to handle this case manually.)

- [ ] **Step 4: Commit**

```bash
git add step3/run step3/summarize.py
git commit -m "step3: read pruned weights from step1.5/output/"
```

---

## Task 8: Wire step1.5 into the top-level `run`

**Files:**
- Modify: `run` (top-level)

- [ ] **Step 1: Edit `run` to call step1.5 between step1 and step2**

Change the file from:

```bash
#!/usr/bin/env bash
# Usage:
#   ./run          -> 8-bit (Q3.4) fixed-point at step3 (default)
#   ./run 16       -> 16-bit (Q7.8)
#   PRECISION=16 ./run

./step1/run
./step2/run
./step3/run "${1:-${PRECISION:-8}}"
```

to:

```bash
#!/usr/bin/env bash
# Usage:
#   ./run          -> 8-bit (Q3.4) fixed-point at step3 (default)
#   ./run 16       -> 16-bit (Q7.8)
#   PRECISION=16 ./run

./step1/run
./step1.5/run
./step2/run
./step3/run "${1:-${PRECISION:-8}}"
```

- [ ] **Step 2: Run the full pipeline end-to-end from a clean state**

```bash
./run
```

Expected output ends with:
- step1 summary: PyTorch 30/30, `STATUS = PASS`
- step1.5 summary: chosen sparsity > 0.0, sweep table, `STATUS = PASS`
- step2 summary: NumPy float 30/30, matches_pytorch yes, `STATUS = PASS`
- step3 summary: fixed-point 30/30, `STATUS = PASS`

```bash
./run 16
```

Expected: same, but step3 uses 16-bit Q7.8.

- [ ] **Step 3: Commit**

```bash
git add run
git commit -m "run: insert step1.5 (pruning) between step1 and step2"
```

---

## Task 9: Update `readme.md`

**Files:**
- Modify: `readme.md`

- [ ] **Step 1: Update the top-level intro to mention step1.5**

In `readme.md`, change the "three steps" intro block:

Old:

```markdown
This repo prepares data for an ECE 6745 hardware accelerator that classifies
Iris flowers. It has three steps run by `./run`:

- **Step 1:** Train a small 4 → 8 → 3 neural net in PyTorch and save the weights (float32).
- **Step 2:** Redo the forward pass in NumPy floats (float32) to confirm it matches PyTorch.
- **Step 3:** Convert everything (float32) to signed fixed-point integers and check predictions still match.
```

New:

```markdown
This repo prepares data for an ECE 6745 hardware accelerator that classifies
Iris flowers. It runs four steps via `./run`:

- **Step 1:**   Train a small 4 → 8 → 3 neural net in PyTorch and save the weights (float32).
- **Step 1.5:** One-shot magnitude pruning — zero out the smallest weights so the
                hardware has fewer multiplies. Sweeps sparsity from 0% to 95% in
                5% steps and picks the highest one that still hits 30/30 on the
                test set.
- **Step 2:**   Redo the forward pass in NumPy floats (float32) to confirm it
                matches PyTorch on the pruned weights.
- **Step 3:**   Convert everything (float32) to signed fixed-point integers and
                check predictions still match.
```

- [ ] **Step 2: Add a new section after "Precision (step 3)" that documents step1.5 outputs**

Insert this section just before "## Reproduce result":

```markdown
## Sparsity (step 1.5)

Step 1.5 applies one-shot global magnitude pruning to the trained weights:

- All weights from `W1` (32) and `W2` (24) — 56 total — are ranked together
  by absolute value. Biases are not pruned.
- A sweep runs the float forward pass at sparsity 0.00, 0.05, ..., 0.95.
- The highest sparsity ratio that keeps **30/30** on the test set is chosen
  as the final weight set.

Outputs (`step1.5/output/`):

- `weights.json` — pruned `W1`/`W2` (same top-level schema as `step1`),
  plus a `pruning` metadata block (`ratio`, `threshold`, `nonzero_W1`,
  `nonzero_W2`, `total_nonzero`, `total_weights`).
- `test_data.json` — copied through unchanged from `step1`.
- `sweep.json` — full sparsity/accuracy table. Plot `sparsity` on the x-axis
  and `accuracy` on the y-axis to see how accuracy drops as more weights are
  zeroed.
- `summary.txt` — human-readable summary.

Step 2 and step 3 read from `step1.5/output/` (not `step1/output/`), so the
fixed-point conversion is applied to the pruned weights.
```

- [ ] **Step 3: Verify the README reads coherently**

Read `readme.md` and confirm the four-step description, the new "Sparsity (step 1.5)" section, and existing sections all flow together.

- [ ] **Step 4: Commit**

```bash
git add readme.md
git commit -m "docs: document step1.5 (pruning) in readme"
```

---

## Self-Review

Done after writing the plan. Issues found and fixed inline:

- Spec says `np.quantile`; algorithm uses `np.quantile`. ✓
- Spec mask condition: "Set W1[|W1| < threshold] = 0" → in code I used `|W| > threshold` for the *keep* mask, which is the inverse. Consistent because the mask is what we multiply by (keep = True/1, drop = False/0). ✓
- Spec says biases unchanged: `b1`, `b2` are passed through. ✓
- Spec says scaler unchanged: `scaler_mean`/`scaler_scale` copied verbatim. ✓
- Spec says grid is 0.00 to 0.95 in 5% steps, 20 points: `np.arange(0.0, 1.0, 0.05)` gives exactly those 20 values. ✓
- Spec says `test_data.json` copied through: `shutil.copyfile` does this. ✓
- Spec says metadata fields `ratio, threshold, nonzero_W1, total_W1, nonzero_W2, total_W2, total_nonzero, total_weights, granularity, method, gate_metric`: all present. ✓
- Spec says step3 still verifies fixed-point at chosen ratio: handled because step3 just consumes whatever weights step1.5 produces. Task 7 explicitly runs `./step3/run` in both precisions. ✓
- Spec says `STATUS = PASS` if some pruning happened (`chosen_sparsity > 0`): summarize.py does that check. ✓
- The plan never references a function or type not defined in an earlier task. ✓
- No "TODO", "TBD", "implement later", or "add error handling" placeholders. ✓

---

## Execution

After running all 9 tasks, `./run` produces:

```
step1/output/        dense weights (untouched by pruning, kept as reference)
step1.5/output/      pruned weights, sweep data, test data passthrough
step2/output/        float forward-pass verification (against pruned weights)
step3/output/        fixed-point golden reference (against pruned weights)
```

The user can plot `step1.5/output/sweep.json` to visualize sparsity vs. accuracy.
