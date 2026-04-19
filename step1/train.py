import torch
import torch.nn as nn
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import json
import os
import sys

# --------------------------------------------------------------------------
# Output directory (passed as argument, defaults to cwd)
# --------------------------------------------------------------------------

output_dir = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------------------------------------
# Reproducibility: fix all random seeds
# --------------------------------------------------------------------------

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# --------------------------------------------------------------------------
# Load and preprocess Iris dataset
# --------------------------------------------------------------------------

iris = load_iris()
X = iris.data.astype(np.float32)   # (150, 4)
y = iris.target.astype(np.int64)   # (150,)

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize features (zero mean, unit variance)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

X_train_t = torch.from_numpy(X_train)
X_test_t  = torch.from_numpy(X_test.astype(np.float32))
y_train_t = torch.from_numpy(y_train)
y_test_t  = torch.from_numpy(y_test)

# --------------------------------------------------------------------------
# Define model: 4 -> 8 (ReLU) -> 3
# --------------------------------------------------------------------------
#
# Why no softmax?
# ---------------
# Softmax is a monotonic function — it preserves the order of values.
# For classification we only need argmax to pick the winning class, and
# argmax(logits) == argmax(softmax(logits)).
#
# Toy example:
#   raw logits    = [-3.06,  3.85, -1.14]   -> argmax = 1
#   after softmax = [ 0.0009, 0.9913, 0.0078] -> argmax = 1  (same!)
#
# So softmax is only useful if you want probabilities (e.g. "87% sure").
# For picking the predicted class, it's redundant — and in hardware it's
# very expensive (requires exponentials and division), so we drop it.
#
# During training, nn.CrossEntropyLoss internally applies log_softmax in
# a numerically stable way, so we pass it raw logits. No softmax layer is
# added to the model itself.
#
# In hardware: the accelerator just outputs the 3 raw logits and does
# argmax with two comparators — cheap and exact.
#
model = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 3),
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# --------------------------------------------------------------------------
# Train
# --------------------------------------------------------------------------

num_epochs = 200

for epoch in range(num_epochs):
    logits = model(X_train_t)
    loss = criterion(logits, y_train_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        with torch.no_grad():
            preds = model(X_test_t).argmax(dim=1)
            acc = (preds == y_test_t).float().mean().item()
        print(f"Epoch {epoch+1:3d}  loss={loss.item():.4f}  test_acc={acc:.4f}")

# --------------------------------------------------------------------------
# Final evaluation
# --------------------------------------------------------------------------

with torch.no_grad():
    preds = model(X_test_t).argmax(dim=1)
    acc = (preds == y_test_t).float().mean().item()
print(f"\nFinal test accuracy: {acc:.4f}")

# Print per-sample results for verification
print("\nPer-sample predictions (test set):")
with torch.no_grad():
    logits = model(X_test_t)
    for i in range(len(X_test)):
        pred = logits[i].argmax().item()
        label = y_test[i]
        status = "OK" if pred == label else "MISS"
        print(f"  sample {i:2d}: pred={pred} true={label} {status}")

# --------------------------------------------------------------------------
# Export weights, scaler params, and test data for next steps
# --------------------------------------------------------------------------

weights = {
    "W1": model[0].weight.detach().numpy().tolist(),  # (8, 4)
    "b1": model[0].bias.detach().numpy().tolist(),     # (8,)
    "W2": model[2].weight.detach().numpy().tolist(),   # (3, 8)
    "b2": model[2].bias.detach().numpy().tolist(),     # (3,)
    "scaler_mean": scaler.mean_.tolist(),               # (4,)
    "scaler_scale": scaler.scale_.tolist(),             # (4,)
}

with open(os.path.join(output_dir, "weights.json"), "w") as f:
    json.dump(weights, f, indent=2)

# Save test data for golden reference
num_correct = int((preds == y_test_t).sum().item())
test_data = {
    "X_test_raw": X_test_t.numpy().tolist(),  # already scaled
    "y_test": y_test.tolist(),
    "pytorch_preds": preds.tolist(),
    "pytorch_num_correct": num_correct,
    "pytorch_num_tests": len(y_test),
    "pytorch_accuracy": acc,
}

with open(os.path.join(output_dir, "test_data.json"), "w") as f:
    json.dump(test_data, f, indent=2)

print(f"\nWeights saved to {os.path.join(output_dir, 'weights.json')}")
print(f"Test data saved to {os.path.join(output_dir, 'test_data.json')}")

# Print weight shapes for reference
print("\nWeight shapes:")
print(f"  W1: {model[0].weight.shape}  (8x4)")
print(f"  b1: {model[0].bias.shape}    (8)")
print(f"  W2: {model[2].weight.shape}  (3x8)")
print(f"  b2: {model[2].bias.shape}    (3)")
