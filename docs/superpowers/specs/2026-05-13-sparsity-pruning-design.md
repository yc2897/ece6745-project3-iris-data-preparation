# Sparsity via One-Shot Magnitude Pruning

**Date:** 2026-05-13
**Status:** Design approved, awaiting user spec review

## Goal

Introduce weight sparsity into the Iris classifier so the downstream
hardware accelerator does fewer multiplications. Specifically, zero out as
many weights as possible in the trained 4 → 8 → 3 network while keeping
test accuracy at 30/30.

The sweep data must also be persisted so the user can plot a
sparsity-vs-accuracy curve.

## Non-Goals

- No retraining or fine-tuning. One-shot pruning only.
- No structured pruning (no removing entire neurons or restructuring the
  network). The shapes stay 4 → 8 → 3.
- No L1-regularized training from scratch.
- No bias pruning (only W1 and W2 weights are candidates).
- No changes to the scaler parameters.

## Approach: One-Shot Global Magnitude Pruning

Rank all weights in `W1` (8×4 = 32) and `W2` (3×8 = 24) together by
absolute value. Zero out the smallest fraction. Verify the float test
accuracy still matches the dense baseline. Sweep over a grid of sparsity
ratios and pick the highest one that keeps 30/30.

"Global" means W1 and W2 share a single threshold rather than being
pruned to the same per-layer ratio. With two layers of different scales,
global ranking lets the algorithm prune whichever layer's weights happen
to be smallest, giving better accuracy at the same total sparsity.

## Architecture

A new `step1.5/` directory sits between step1 (training) and step2
(NumPy float verification):

```
step1/output/weights.json        (dense, from PyTorch training)
         │
         ▼
step1.5/prune.py                 (sweeps, prunes, writes pruned weights)
         │
         ▼
step1.5/output/weights.json      (sparse, same JSON schema as step1)
step1.5/output/test_data.json    (copied through unchanged)
step1.5/output/sweep.json        (full sparsity/accuracy sweep)
step1.5/output/summary.txt       (human-readable summary)
         │
         ▼
step2/forward.py                 (no logic change, reads from step1.5)
step3/forward_fixed.py           (no logic change, reads from step1.5)
```

Step2 and step3 currently read from `step1/output/`. They will be
re-pointed at `step1.5/output/` by changing one line in each step's
`run` script. Their Python forward-pass code is untouched — they just
see weights that happen to have many zeros.

## Files Added

- `step1.5/prune.py` — main pruning script
- `step1.5/summarize.py` — produces `summary.txt` from `weights.json`
  and `sweep.json` (matches the style of `step1/summarize.py`)
- `step1.5/run` — bash wrapper, same shape as other steps' `run` scripts
- `step1.5/output/` — created on first run

## Files Modified

- `step2/run` — change `STEP1_OUT` to point at `step1.5/output/`
- `step3/run` — change `STEP1_OUT` to point at `step1.5/output/`
- `run` (top-level) — insert `./step1.5/run` between step1 and step2
- `readme.md` — document the new step and the sweep output

## Pruning Algorithm (in `step1.5/prune.py`)

Inputs (positional, matching the convention of the other steps):

```
python3 step1.5/prune.py <input_dir> <output_dir>
```

`<input_dir>` defaults to `step1/output/`. `<output_dir>` defaults to
`step1.5/output/`.

Steps:

1. Load `weights.json` and `test_data.json` from `input_dir`.
2. Extract `W1`, `b1`, `W2`, `b2` as float32 NumPy arrays. Pull
   `X_test_raw` and `y_test` from `test_data.json`. (The gate
   criterion compares predictions to `y_test`, not to `pytorch_preds`,
   since 30/30 against ground truth is what matters for the
   accelerator's golden reference.)
3. Define the sparsity grid: 20 points at 5% steps from 0.00 to 0.95
   inclusive: `[0.00, 0.05, 0.10, ..., 0.95]`.
4. For each ratio `r` in ascending order:
   - Flatten `|W1|` and `|W2|` into one combined array of 56 magnitudes.
   - Compute `threshold = np.quantile(combined_abs, r)`. (`r=0` yields
     threshold 0, leaving weights untouched.)
   - Build masks: `M1 = |W1| >= threshold`, `M2 = |W2| >= threshold`.
   - Apply: `W1_p = W1 * M1`, `W2_p = W2 * M2`. Biases unchanged.
   - Run the NumPy float forward pass over the 30 test samples using
     the same `relu(W1·x + b1)` then `W2·h + b2` formulation as
     `step2/forward.py`.
   - Record `(r, correct, total, accuracy)`.
5. Choose `r*` = highest `r` in the grid whose `accuracy == 1.0`. If
   `r=0.0` already fails (impossible given step1 hits 30/30, but
   defensive), abort with an error.
6. Apply the mask for `r*` once more to get the final `W1_final` and
   `W2_final`. Count nonzeros for metadata.
7. Write `output_dir/weights.json` with the same top-level schema as
   `step1/output/weights.json`:
   - `W1`, `b1`, `W2`, `b2`, `scaler_mean`, `scaler_scale` (unchanged
     for biases and scaler; W1/W2 are the pruned versions)
   - New top-level `pruning` block with: `ratio`, `threshold`,
     `nonzero_W1`, `total_W1` (=32), `nonzero_W2`, `total_W2` (=24),
     `total_nonzero`, `total_weights` (=56), `granularity` ("global"),
     `method` ("magnitude_oneshot"), `gate_metric` ("float_test_accuracy")
8. Copy `test_data.json` verbatim from `input_dir` to `output_dir`.
9. Write `output_dir/sweep.json`:
   ```json
   {
     "metric": "float_test_accuracy",
     "method": "magnitude_oneshot_global",
     "grid_step": 0.05,
     "chosen_sparsity": 0.70,
     "sweep": [
       {"sparsity": 0.00, "correct": 30, "total": 30, "accuracy": 1.0},
       {"sparsity": 0.05, "correct": 30, "total": 30, "accuracy": 1.0},
       ...
       {"sparsity": 0.95, "correct":  9, "total": 30, "accuracy": 0.30}
     ]
   }
   ```
10. `step1.5/summarize.py` reads the two JSON files and writes
    `summary.txt` showing:
    - The sweep table (sparsity → accuracy)
    - The chosen ratio
    - Nonzero counts per layer
    - A status line: `STATUS = PASS` if `chosen_sparsity > 0.0` (some
      pruning happened), `STATUS = FAIL` otherwise.

## Data Flow

The schema of `weights.json` is unchanged at the top level so step2 and
step3 do not need to learn about pruning. The pruned `W1` and `W2` are
ordinary dense arrays with many zero entries.

`test_data.json` is copied through unchanged so step2/step3 can read it
from `step1.5/output/` and never have to look back at `step1/output/`.
This means after a pruning run, `step1.5/output/` is the single source
of truth for the rest of the pipeline.

## Error Handling

- If `step1/output/weights.json` or `test_data.json` is missing, abort
  with a clear error directing the user to run `./step1/run` first.
- If the dense baseline (`r=0`) doesn't hit 30/30, abort. This would
  indicate something is wrong with step1's saved weights.
- If no ratio in the grid keeps 30/30 except `r=0`, save the dense
  weights anyway (effectively a passthrough) and exit with status
  `FAIL`. Downstream still works.
- If step3 (fixed-point) breaks at the chosen sparsity, that is
  surfaced by step3's normal accuracy check, not handled here. The
  user can re-run step1.5 manually with a hand-picked lower ratio if
  needed. (Not in scope for this design; an override flag could be
  added later.)

## Testing

This pipeline already produces a deterministic golden reference
(seed 42, 30/30 in float, 30/30 in fixed-point Q3.4 and Q7.8). Adding
sparsity must preserve that property.

Verification steps after implementation:

1. `./step1/run` — produces dense `weights.json` as before.
2. `./step1.5/run` — produces pruned `weights.json`, `sweep.json`, and
   `summary.txt`. Manually inspect `sweep.json` to confirm:
   - 20 entries from 0.00 to 0.95 in 0.05 steps
   - First entry (`r=0`) has accuracy 1.0
   - `chosen_sparsity` is the largest `r` with accuracy 1.0
3. `./step2/run` — runs against pruned weights, still passes 30/30
   (matching the chosen-ratio row in `sweep.json`).
4. `./step3/run` (8-bit) — fixed-point still hits 30/30. If not, this is
   visible in step3's summary; the user decides what to do.
5. `./step3/run 16` — 16-bit fixed-point still hits 30/30.
6. `./run` end-to-end — all steps pass.
7. `python3 results/gen_headers_for_app.py --dir 8bits` — the C headers
   regenerate without issue. (Many zero entries in the header are fine.)

The sweep data feeds the plot the user wants to produce: x =
`sparsity` field, y = `accuracy` field. Each row is one point.
