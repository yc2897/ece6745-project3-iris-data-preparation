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
