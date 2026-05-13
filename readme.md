# ece6745 iris data preparation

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

The final fixed-point weights and test vectors become the golden reference
for the C and Verilog versions built later.

## Precision (step 3)

Step 3 supports two fixed-point formats:

| Value | Format | Range | Frac bits | Storage | Accumulator |
|---|---|---|---|---|---|
| **`8` (default)**  | Q3.4 signed | ±7.9375    | 4 | int8  | int32 |
| `16`               | Q7.8 signed | ±127.996   | 8 | int16 | int32 |

Both achieve 30/30 accuracy on the Iris test set.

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

## Reproduce result

1. Clone:

    ```sh
    git clone git@github.com:yc2897/ece6745-project3-iris-data-preparation.git
    cd ece6745-project3-iris-data-preparation
    ```

2. Run all three steps (8-bit default):

    ```sh
    ./run
    ```

3. Or with 16-bit precision at step 3:

    ```sh
    ./run 16
    # or
    PRECISION=16 ./run
    ```

4. Run only step 3 in the other precision, keeping step 1/2 output:

    ```sh
    ./step3/run 16
    ```

Default seed at the training step is 42, so the result is reproducible.

## Example output (default 8-bit)

```sh
=== step3: NumPy Fixed-Point Forward Pass (8-bit) ===
Precision: 8-bit Q3.4 (frac_bits=4, range +-7.9375)
Quantization error (max abs difference from original):
  W1: 0.031...
  ...

Fixed-point forward pass (Q3.4)
==================================================
  sample  0: pred=1 true=1 logits=[-49, 64, -20] OK
  sample  1: pred=0 true=0 logits=[72, -29, -135] OK
  ...

Accuracy: 30/30 = 1.0000
PASS: Fixed-point matches float predictions exactly.

============================================================
 step3: NumPy Fixed-Point Forward Pass
============================================================
 format                   = Q3.4 signed
 data_width               = 8-bit
 accum_width              = 32-bit
 frac_bits                = 4
 num_test_vectors         = 30
 fixed_point_accuracy     = 30/30 (100.0%)

 STATUS = PASS
```

## Outputs (step3/output/)

- `weights_fixed.json` — quantized W1, b1, W2, b2 with metadata:
  `FRAC_BITS`, `WEIGHT_BITS`, `ACC_BITS`
- `test_vectors.json` — 30 input vectors with their expected fixed-point
  logits and labels
- `summary.txt` — human-readable summary printed to screen

Switching precision overwrites these files, so if you want both preserved,
rename the `step3/output/` directory between runs.

## Generate C headers

Convert the JSON outputs into C headers (`weights_<bits>.h` and
`test_vectors_<bits>.h`) for the C/Verilog testbenches:

```sh
python3 gen_headers.py --dir 8bits
```

The bit width is read from `WEIGHT_BITS` in `weights_fixed.json`. Headers are
written into the same directory by default; use `--out-dir` to redirect.
