# ece6745 iris data preparation

● This repo prepares data for an ECE 6745 hardware accelerator that classifies Iris flowers. It has three steps run by ./run:       
  - Step 1: Train a small 4 → 8 → 3 neural net in PyTorch and save the weights (float32).
  - Step 2: Redo the forward pass in NumPy floats (float32) to confirm it matches PyTorch.
  - Step 3: Convert everything (float32) to Q7.8 fixed-point integers and check predictions still match.
  The final fixed-point weights and test vectors become the golden reference for the C and Verilog versions built later.    

## Reproduce result
1. clone this repo
    ```sh
    git clone git@github.com:yc2897/ece6745-project3-iris-data-preparation.git
    ```
2. Run step 1, 2, and 3
    ```sh
    cd ece6745-project3-iris-data-preparation
    ./run
    ```

Default seed at the training step is 42, so the result should be the same every time.

This is an example of the output log when seed = 42.
```sh
ECE6745: ~/ece6745/ece6745-project3-iris-data-preparation % ./run 
=== step1: PyTorch Train (float) ===
Epoch  50  loss=0.2663  test_acc=0.9333
Epoch 100  loss=0.1039  test_acc=1.0000
Epoch 150  loss=0.0691  test_acc=1.0000
Epoch 200  loss=0.0576  test_acc=1.0000

Final test accuracy: 1.0000

Per-sample predictions (test set):
  sample  0: pred=1 true=1 OK
  sample  1: pred=0 true=0 OK
  sample  2: pred=2 true=2 OK
  sample  3: pred=1 true=1 OK
  sample  4: pred=1 true=1 OK
  sample  5: pred=0 true=0 OK
  sample  6: pred=1 true=1 OK
  sample  7: pred=2 true=2 OK
  sample  8: pred=1 true=1 OK
  sample  9: pred=1 true=1 OK
  sample 10: pred=2 true=2 OK
  sample 11: pred=0 true=0 OK
  sample 12: pred=0 true=0 OK
  sample 13: pred=0 true=0 OK
  sample 14: pred=0 true=0 OK
  sample 15: pred=1 true=1 OK
  sample 16: pred=2 true=2 OK
  sample 17: pred=1 true=1 OK
  sample 18: pred=1 true=1 OK
  sample 19: pred=2 true=2 OK
  sample 20: pred=0 true=0 OK
  sample 21: pred=2 true=2 OK
  sample 22: pred=0 true=0 OK
  sample 23: pred=2 true=2 OK
  sample 24: pred=2 true=2 OK
  sample 25: pred=2 true=2 OK
  sample 26: pred=2 true=2 OK
  sample 27: pred=2 true=2 OK
  sample 28: pred=0 true=0 OK
  sample 29: pred=0 true=0 OK

Weights saved to /home/yc2897/ece6745/ece6745-project3-iris-data-preparation/step1/output/weights.json
Test data saved to /home/yc2897/ece6745/ece6745-project3-iris-data-preparation/step1/output/test_data.json

Weight shapes:
  W1: torch.Size([8, 4])  (8x4)
  b1: torch.Size([8])    (8)
  W2: torch.Size([3, 8])  (3x8)
  b2: torch.Size([3])    (3)
============================================================
 step1: PyTorch Train (float)
============================================================
 timestamp                = 2026-04-18 22:18:20
 model                    = 4 -> 8 (ReLU) -> 3
 framework                = PyTorch (float32)
 seed                     = 42
 W1 shape                 = 8x4
 b1 shape                 = 8
 W2 shape                 = 3x8
 b2 shape                 = 3
 num_params               = 67
 test_samples             = 30
 pytorch_accuracy         = 30/30 (100.0%)
 outputs                  = weights.json, test_data.json

 STATUS = PASS

=== step1 DONE ===
=== step2: NumPy Float Reproduction ===
NumPy float forward pass
==================================================
  sample  0: pred=1 true=1 logits=[-3.0628524  3.8542414 -1.1406698] OK
  sample  1: pred=0 true=0 logits=[ 4.4091425 -1.9161568 -8.225805 ] OK
  sample  2: pred=2 true=2 logits=[-7.484227 -4.030907  9.481096] OK
  sample  3: pred=1 true=1 logits=[-2.972139    2.996335    0.05444443] OK
  sample  4: pred=1 true=1 logits=[-4.173475    3.413872    0.05513513] OK

Accuracy: 30/30 = 1.0000
Matches PyTorch: True
============================================================
 step2: NumPy Float Reproduction
============================================================
 timestamp                = 2026-04-18 22:18:20
 framework                = NumPy (float32)
 reads from               = step1/output/
 num_test_vectors         = 30
 numpy_accuracy           = 30/30 (100.0%)
 matches_pytorch          = yes
 outputs                  = test_vectors_float.json

 STATUS = PASS

=== step2 DONE ===
=== step3: NumPy Fixed-Point Forward Pass ===
Quantization error (max abs difference from original):
  W1: 0.001916
  b1: 0.001849
  W2: 0.001729
  b2: 0.001882
  X:  0.001932

Fixed-point forward pass (Q7.8)
==================================================
  sample  0: pred=1 true=1 logits=[-785  986 -292] OK
  sample  1: pred=0 true=0 logits=[ 1126  -492 -2106] OK
  sample  2: pred=2 true=2 logits=[-1916 -1030  2426] OK
  sample  3: pred=1 true=1 logits=[-761  769   11] OK
  sample  4: pred=1 true=1 logits=[-1068   877    10] OK

Accuracy: 30/30 = 1.0000
PASS: Fixed-point matches float predictions exactly.

Fixed-point weights saved to weights_fixed.json
Test vectors saved to test_vectors.json
============================================================
 step3: NumPy Fixed-Point Forward Pass
============================================================
 timestamp                = 2026-04-18 22:18:20
 format                   = Q7.8 signed
 data_width               = 16-bit
 accum_width              = 32-bit
 frac_bits                = 8
 reads from               = step1/output/
 num_test_vectors         = 30
 fixed_point_accuracy     = 30/30 (100.0%)
 outputs                  = weights_fixed.json, test_vectors.json

 STATUS = PASS

=== step3 DONE ===
ECE6745: ~/ece6745/ece6745-project3-iris-data-preparation % 
```

