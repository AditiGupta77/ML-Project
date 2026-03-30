"""
STEP 3 — Evaluate models on 2018 data and produce accuracy report.
This shows your model's real-world performance on data it has never seen.

Run with:  python step3_evaluate.py
Outputs:   evaluation_report.png   (confusion matrix + ROC curve + more)
"""

import pandas as pd
import numpy as np
import torch
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    roc_auc_score, roc_curve, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error
)


# ── Re-define model class (copy from step2) ───────────────────────────────────
import torch.nn as nn

class FlightDelayNet(nn.Module):
    def __init__(self, input_dim, task='classify'):
        super().__init__()
        self.task = task
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.net(x).squeeze(-1)
        if self.task == 'classify':
            return self.sigmoid(out)
        return out


# ── Load models and preprocessing artifacts ───────────────────────────────────
print("Loading models and 2018 data...")

scaler    = joblib.load("models/scaler.pkl")
encoders  = joblib.load("models/label_encoders.pkl")
feat_cols = joblib.load("models/feature_cols.pkl")
route_avg = joblib.load("models/route_avg_lookup.pkl")

INPUT_DIM = len(feat_cols)

classifier = FlightDelayNet(INPUT_DIM, task='classify')
classifier.load_state_dict(torch.load("models/classifier_best.pt"))
classifier.eval()

regressor = FlightDelayNet(INPUT_DIM, task='regress')
regressor.load_state_dict(torch.load("models/regressor_best.pt"))
regressor.eval()

# ── Load and prepare 2018 data ────────────────────────────────────────────────
df = pd.read_parquet("data/processed/live_2018.parquet")
print(f"2018 rows: {len(df):,}")

# Drop unneeded columns immediately
KEEP = list(set(['OP_CARRIER', 'ORIGIN', 'DEST', 'DELAYED', 'ARR_DELAY', 'HOUR'] + feat_cols))
df = df[[c for c in KEEP if c in df.columns]]
import gc; gc.collect()
print("Trimmed columns.")

# Encode categoricals — vectorised (no .apply())
print("Encoding categoricals...")
for col, enc_col in [('OP_CARRIER','CARRIER_ENC'),
                      ('ORIGIN','ORIGIN_ENC'),
                      ('DEST','DEST_ENC')]:
    le = encoders[col]
    lookup = {cls: i for i, cls in enumerate(le.classes_)}
    df[enc_col] = df[col].astype(str).map(lookup).fillna(-1).astype(np.int32)
print("Done encoding.")

# Route avg — vectorised
print("Computing route averages...")
df['ROUTE_AVG_DELAY'] = [
    route_avg.get((o, d), 10.0)
    for o, d in zip(df['ORIGIN'].astype(str), df['DEST'].astype(str))
]
print("Done route avg.")

# Build feature matrix column by column (avoids float64 consolidation OOM)
print("Extracting features...")
arrays = []
for col in feat_cols:
    if col in df.columns:
        arrays.append(df[col].fillna(0).values.astype(np.float32))
    else:
        print(f"  WARNING: {col} missing — filling zeros")
        arrays.append(np.zeros(len(df), dtype=np.float32))
X = np.column_stack(arrays)
del arrays; gc.collect()

# Validate before scaling
assert X.shape[1] == scaler.n_features_in_, (
    f"Feature mismatch: got {X.shape[1]}, scaler expects {scaler.n_features_in_}"
)
print(f"Feature matrix: {X.shape}")

print("Scaling...")
X = scaler.transform(X)
Xt = torch.FloatTensor(X)
del X; gc.collect()

# True labels
y_true_cls = df['DELAYED'].values
y_true_reg = df['ARR_DELAY'].values
# ── Run predictions ───────────────────────────────────────────────────────────
print("Running predictions on 2018 data...")
BATCH_SIZE = 16384
with torch.no_grad():
    # Classifier in batches
    y_prob_parts = []
    for i in range(0, len(Xt), BATCH_SIZE):
        y_prob_parts.append(classifier(Xt[i:i+BATCH_SIZE]).numpy())
    y_prob     = np.concatenate(y_prob_parts)
    y_pred_cls = (y_prob >= 0.5).astype(int)

    # Regressor in batches (delayed flights only)
    delayed_mask = y_pred_cls == 1
    Xt_delayed   = Xt[delayed_mask]
    y_pred_min_parts = []
    for i in range(0, len(Xt_delayed), BATCH_SIZE):
        y_pred_min_parts.append(regressor(Xt_delayed[i:i+BATCH_SIZE]).numpy())
    y_pred_min = np.concatenate(y_pred_min_parts) if y_pred_min_parts else np.array([])
    y_true_reg_delayed = y_true_reg[delayed_mask]  

# ── Print text report ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CLASSIFIER PERFORMANCE ON 2018 DATA")
print("=" * 60)
print(classification_report(y_true_cls, y_pred_cls,
                             target_names=['On Time','Delayed']))
print(f"AUC-ROC:  {roc_auc_score(y_true_cls, y_prob):.4f}")
print(f"F1 Score: {f1_score(y_true_cls, y_pred_cls):.4f}")

if len(y_pred_min) > 0:
    mae  = mean_absolute_error(y_true_reg_delayed, y_pred_min)
    rmse = np.sqrt(mean_squared_error(y_true_reg_delayed, y_pred_min))
    print("\nREGRESSOR PERFORMANCE (on delayed flights only)")
    print(f"MAE:  {mae:.1f} minutes")
    print(f"RMSE: {rmse:.1f} minutes")

# ── Plot evaluation report ────────────────────────────────────────────────────
print("\nGenerating evaluation_report.png ...")

fig = plt.figure(figsize=(16, 10))
fig.suptitle("Flight Delay Predictor — Evaluation on 2018 Data",
             fontsize=16, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# 1. Confusion matrix
ax1 = fig.add_subplot(gs[0, 0])
cm = confusion_matrix(y_true_cls, y_pred_cls)
im = ax1.imshow(cm, interpolation='nearest', cmap='Blues')
ax1.set_title("Confusion Matrix", fontweight='bold')
ax1.set_xlabel("Predicted"); ax1.set_ylabel("Actual")
ax1.set_xticks([0,1]); ax1.set_yticks([0,1])
ax1.set_xticklabels(['On Time','Delayed']); ax1.set_yticklabels(['On Time','Delayed'])
for i in range(2):
    for j in range(2):
        ax1.text(j, i, f"{cm[i,j]:,}", ha='center', va='center',
                 color='white' if cm[i,j] > cm.max()/2 else 'black', fontsize=12)

# 2. ROC Curve
ax2 = fig.add_subplot(gs[0, 1])
fpr, tpr, _ = roc_curve(y_true_cls, y_prob)
auc = roc_auc_score(y_true_cls, y_prob)
ax2.plot(fpr, tpr, color='steelblue', lw=2, label=f"AUC = {auc:.3f}")
ax2.plot([0,1],[0,1],'k--', lw=1, label="Random baseline")
ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curve", fontweight='bold')
ax2.legend(); ax2.set_xlim([0,1]); ax2.set_ylim([0,1])

# 3. Delay probability distribution
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(y_prob[y_true_cls==0], bins=50, alpha=0.6, color='steelblue', label='On Time', density=True)
ax3.hist(y_prob[y_true_cls==1], bins=50, alpha=0.6, color='coral', label='Delayed', density=True)
ax3.axvline(0.5, color='black', linestyle='--', linewidth=1, label='Decision threshold')
ax3.set_xlabel("Predicted Delay Probability")
ax3.set_ylabel("Density")
ax3.set_title("Probability Distribution", fontweight='bold')
ax3.legend()

# 4. Delay rate by hour of day
ax4 = fig.add_subplot(gs[1, 0])
df['PRED_DELAYED'] = y_pred_cls
hourly = df.groupby('HOUR').agg(
    actual_rate=('DELAYED','mean'),
    pred_rate=('PRED_DELAYED','mean')
).reset_index()
ax4.plot(hourly['HOUR'], hourly['actual_rate']*100, 'o-', color='coral', label='Actual %')
ax4.plot(hourly['HOUR'], hourly['pred_rate']*100, 's--', color='steelblue', label='Predicted %')
ax4.set_xlabel("Departure Hour"); ax4.set_ylabel("Delay Rate (%)")
ax4.set_title("Delay Rate by Hour", fontweight='bold')
ax4.legend(); ax4.set_xticks(range(0,24,2))

# 5. Predicted vs actual delay minutes (regressor)
ax5 = fig.add_subplot(gs[1, 1])
if len(y_pred_min) > 0:
    # Sample for readability
    n = min(5000, len(y_pred_min))
    idx = np.random.choice(len(y_pred_min), n, replace=False)
    ax5.scatter(y_true_reg_delayed[idx], y_pred_min[idx],
                alpha=0.3, s=5, color='steelblue')
    max_val = max(y_true_reg_delayed.max(), y_pred_min.max())
    ax5.plot([0, max_val],[0, max_val],'r--', lw=1, label="Perfect prediction")
    ax5.set_xlabel("Actual Delay (minutes)")
    ax5.set_ylabel("Predicted Delay (minutes)")
    ax5.set_title(f"Predicted vs Actual Delay\nMAE: {mae:.1f} min  RMSE: {rmse:.1f} min",
                  fontweight='bold')
    ax5.set_xlim(0, 300); ax5.set_ylim(0, 300)
    ax5.legend()

# 6. Summary metrics box
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')
metrics_text = (
    f"2018 Test Set Results\n"
    f"{'─'*28}\n\n"
    f"Total flights:  {len(df):>12,}\n"
    f"Actual delays:  {y_true_cls.sum():>12,} ({y_true_cls.mean()*100:.1f}%)\n"
    f"Pred  delays:   {y_pred_cls.sum():>12,} ({y_pred_cls.mean()*100:.1f}%)\n\n"
    f"AUC-ROC:        {auc:>11.4f}\n"
    f"F1 Score:       {f1_score(y_true_cls, y_pred_cls):>11.4f}\n"
)
if len(y_pred_min) > 0:
    metrics_text += f"\nDelay duration:\n  MAE:  {mae:>8.1f} min\n  RMSE: {rmse:>8.1f} min"

ax6.text(0.05, 0.95, metrics_text,
         transform=ax6.transAxes,
         fontfamily='monospace', fontsize=11,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.savefig("evaluation_report.png", dpi=150, bbox_inches='tight')
print("Saved: evaluation_report.png")
print("\nStep 3 complete! Now run: streamlit run step4_app.py")
