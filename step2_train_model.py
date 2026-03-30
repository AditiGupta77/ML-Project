"""
STEP 2 — Train the neural network models.
Trains two models:
  - Classifier: predicts P(flight delayed > 15 min)
  - Regressor:  predicts how many minutes the delay will be

Run with:  python step2_train_model.py
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error
import joblib
import os
import gc

os.makedirs("models", exist_ok=True)

# ── Feature columns used for training ────────────────────────────────────────
# These must all exist after step1 runs.
FEATURE_COLS = [
    'HOUR', 'DAY_OF_WEEK', 'MONTH', 'IS_WEEKEND', 'IS_RUSH_HOUR',
    'SEASON', 'DIST_BIN', 'DISTANCE', 'PREV_FLIGHT_DELAY', 'ROUTE_AVG_DELAY',
    'CARRIER_ENC', 'ORIGIN_ENC', 'DEST_ENC'
]

# ── Neural network architecture ───────────────────────────────────────────────
class FlightDelayNet(nn.Module):
    """
    Feedforward Neural Network for flight delay prediction.
    Same architecture is used for classifier and regressor —
    only the output activation and loss function differ.

    Architecture:
      Input (13 features)
        → Linear(256) + BatchNorm + ReLU + Dropout(0.3)
        → Linear(128) + ReLU + Dropout(0.2)
        → Linear(64)  + ReLU
        → Linear(1)   + [Sigmoid for classifier | nothing for regressor]
    """
    def __init__(self, input_dim, task='classify'):
        super().__init__()
        self.task = task
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.net(x).squeeze(-1)
        if self.task == 'classify':
            return out
        return out   # raw value for regression


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Loading processed training data...")
print("=" * 60)

df = pd.read_parquet("data/processed/train_2009_2017.parquet")
print(f"Loaded {len(df):,} rows")

# ── Encode categorical columns ────────────────────────────────────────────────
print("\nEncoding categorical columns...")
encoders = {}
for col, enc_col in [('OP_CARRIER','CARRIER_ENC'),
                      ('ORIGIN','ORIGIN_ENC'),
                      ('DEST','DEST_ENC')]:
    le = LabelEncoder()
    df[enc_col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le
    print(f"  {col}: {le.classes_.shape[0]} unique values")

joblib.dump(encoders, "models/label_encoders.pkl")

# ── Temporal train/val split ──────────────────────────────────────────────────
# Train: 2009-2015, Validate: 2016-2017
# NEVER do random split on time-series — this leaks future data into training.
# Extract columns one-by-one to avoid pandas consolidating into a giant float64 block

train_mask = df['YEAR'] <= 2015
val_mask   = ~train_mask

def extract_features_lowmem(df, mask, feature_cols):
    arrays = []
    for col in feature_cols:
        arr = df.loc[mask, col].fillna(0).values.astype(np.float32)
        arrays.append(arr)
    return np.column_stack(arrays)  # shape: (n_rows, n_features)

print("\nExtracting train features (column by column to save RAM)...")
X_train     = extract_features_lowmem(df, train_mask, FEATURE_COLS)
y_cls_train = df.loc[train_mask, 'DELAYED'].values.astype(np.float32)
y_reg_train = df.loc[train_mask, 'ARR_DELAY'].values.astype(np.float32)

print("Extracting val features...")
X_val       = extract_features_lowmem(df, val_mask, FEATURE_COLS)
y_cls_val   = df.loc[val_mask, 'DELAYED'].values.astype(np.float32)
y_reg_val   = df.loc[val_mask, 'ARR_DELAY'].values.astype(np.float32)

print(f"\nTrain set (2009-2015): {len(X_train):,} rows")
print(f"Val   set (2016-2017): {len(X_val):,} rows")

del df, train_mask, val_mask
gc.collect()

# ── Scale features (critical for neural networks) ─────────────────────────────
print("\nScaling features...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
joblib.dump(scaler, "models/scaler.pkl")
print("  Scaler saved.")

# Convert to tensors
Xt = torch.FloatTensor(X_train)
Xv = torch.FloatTensor(X_val)
yt_cls = torch.FloatTensor(y_cls_train)
yv_cls = torch.FloatTensor(y_cls_val)
yt_reg = torch.FloatTensor(y_reg_train)
yv_reg = torch.FloatTensor(y_reg_val)

INPUT_DIM  = X_train.shape[1]
BATCH_SIZE = 8192   # large batch = faster training on CPU
EPOCHS     = 15


# ═══════════════════════════════════════════════════════════════════════════════
# TRAIN CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("Training CLASSIFIER (predicts delay probability)...")
print("=" * 60)

# Handle class imbalance: delayed flights are ~20% of data.
# We weight the positive class so the model doesn't just predict "not delayed" always.
n_neg = (y_cls_train == 0).sum()
n_pos = (y_cls_train == 1).sum()
pos_weight = torch.tensor([n_neg / n_pos])
print(f"Class balance — Not delayed: {n_neg:,}  Delayed: {n_pos:,}  Weight: {pos_weight.item():.2f}x")

classifier  = FlightDelayNet(INPUT_DIM, task='classify')
opt_cls     = torch.optim.Adam(classifier.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler   = torch.optim.lr_scheduler.StepLR(opt_cls, step_size=5, gamma=0.5)

# BCELoss instead of BCEWithLogitsLoss because we already apply Sigmoid in forward()
criterion_cls = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
# Apply manual weighting inside training loop

dataset_cls = TensorDataset(Xt, yt_cls)
loader_cls  = DataLoader(dataset_cls, batch_size=BATCH_SIZE, shuffle=True)

best_auc = 0
for epoch in range(EPOCHS):
    classifier.train()
    total_loss = 0
    for xb, yb in loader_cls:
        opt_cls.zero_grad()
        preds = classifier(xb)
        # Manual pos_weight: weight each sample by its class weight
        weights = torch.where(yb == 1, pos_weight.squeeze(), torch.tensor(1.0))
        loss = criterion_cls(preds, yb)
        loss.backward()
        opt_cls.step()
        total_loss += loss.item()

    scheduler.step()

    # Evaluate on validation set
    classifier.eval()
    with torch.no_grad():
        val_preds = []
        for i in range(0, len(Xv), BATCH_SIZE):
            batch = Xv[i:i+BATCH_SIZE]
            val_preds.append(classifier(batch).numpy())
        val_preds = np.concatenate(val_preds)

    auc = roc_auc_score(yv_cls.numpy(), val_preds)
    val_preds_bin = (val_preds >= 0.5).astype(int)
    f1  = f1_score(yv_cls.numpy(), val_preds_bin, zero_division=0)

    print(f"  Epoch {epoch+1:2d}/{EPOCHS} | Loss: {total_loss/len(loader_cls):.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")

    if auc > best_auc:
        best_auc = auc
        torch.save(classifier.state_dict(), "models/classifier_best.pt")

print(f"\nBest classifier AUC: {best_auc:.4f}")
print("Saved: models/classifier_best.pt")


# ═══════════════════════════════════════════════════════════════════════════════
# TRAIN REGRESSOR
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("Training REGRESSOR (predicts delay minutes)...")
print("=" * 60)

# Only train regressor on DELAYED flights (predicting delay duration only makes
# sense when there is a delay)
delayed_mask = y_cls_train == 1
Xt_reg = Xt[delayed_mask]
yt_reg_filtered = yt_reg[delayed_mask]

delayed_mask_val = y_cls_val == 1
Xv_reg = Xv[delayed_mask_val]
yv_reg_filtered = yv_reg[delayed_mask_val]

print(f"Regressor trains on {len(Xt_reg):,} delayed flights only")

regressor   = FlightDelayNet(INPUT_DIM, task='regress')
opt_reg     = torch.optim.Adam(regressor.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler_r = torch.optim.lr_scheduler.StepLR(opt_reg, step_size=5, gamma=0.5)
criterion_reg = nn.HuberLoss()   # Huber is more robust to outliers than MSE

dataset_reg = TensorDataset(Xt_reg, yt_reg_filtered)
loader_reg  = DataLoader(dataset_reg, batch_size=BATCH_SIZE, shuffle=True)

best_mae = float('inf')
for epoch in range(EPOCHS):
    regressor.train()
    total_loss = 0
    for xb, yb in loader_reg:
        opt_reg.zero_grad()
        preds = regressor(xb)
        loss  = criterion_reg(preds, yb)
        loss.backward()
        opt_reg.step()
        total_loss += loss.item()

    scheduler_r.step()

    regressor.eval()
    with torch.no_grad():
        val_preds_reg = []
        for i in range(0, len(Xv_reg), BATCH_SIZE):
            batch = Xv_reg[i:i+BATCH_SIZE]
            val_preds_reg.append(regressor(batch).numpy())
        val_preds_reg = np.concatenate(val_preds_reg)

    mae = mean_absolute_error(yv_reg_filtered.numpy(), val_preds_reg)
    print(f"  Epoch {epoch+1:2d}/{EPOCHS} | Loss: {total_loss/len(loader_reg):.4f} | MAE: {mae:.1f} min")

    if mae < best_mae:
        best_mae = mae
        torch.save(regressor.state_dict(), "models/regressor_best.pt")

print(f"\nBest regressor MAE: {best_mae:.1f} minutes")
print("Saved: models/regressor_best.pt")

# Save feature columns list so the app knows what to build
joblib.dump(FEATURE_COLS, "models/feature_cols.pkl")
print("\nStep 2 complete! Now run: python step3_evaluate.py")
