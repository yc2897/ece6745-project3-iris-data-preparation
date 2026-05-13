#!/usr/bin/env python3
"""step3 summary: numpy fixed-point forward pass."""

import json
import os
import sys
from datetime import datetime

out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output")

with open(os.path.join(out_dir, "weights_fixed.json")) as f:
    wf = json.load(f)
with open(os.path.join(out_dir, "test_vectors.json")) as f:
    tv = json.load(f)

vectors = tv["vectors"]
num_tests = len(vectors)
num_correct = sum(1 for v in vectors if v["pred"] == v["label"])
acc = num_correct / num_tests if num_tests else 0

W = 24
lines = []
def emit(s=""):
    lines.append(s)
    print(s)

emit("=" * 60)
emit(" step3: NumPy Fixed-Point Forward Pass")
emit("=" * 60)
emit(f" {'timestamp':<{W}} = {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
weight_bits = wf.get("WEIGHT_BITS", 16)
acc_bits    = wf.get("ACC_BITS", 32)
int_bits    = weight_bits - 1 - wf['FRAC_BITS']
emit(f" {'format':<{W}} = Q{int_bits}.{wf['FRAC_BITS']} signed")
emit(f" {'data_width':<{W}} = {weight_bits}-bit")
emit(f" {'accum_width':<{W}} = {acc_bits}-bit")
emit(f" {'frac_bits':<{W}} = {wf['FRAC_BITS']}")
emit(f" {'reads from':<{W}} = step1.5/output/")
emit(f" {'num_test_vectors':<{W}} = {num_tests}")
emit(f" {'fixed_point_accuracy':<{W}} = {num_correct}/{num_tests} ({100*acc:.1f}%)")
emit(f" {'outputs':<{W}} = weights_fixed.json, test_vectors.json")
emit("")
status = "PASS" if num_correct == num_tests else "FAIL"
emit(f" STATUS = {status}")
emit("")

with open(os.path.join(out_dir, "summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
