"""
STEP 4 — Interactive Streamlit web app.
Uses 2018 data as the "live" dataset for demo.

Run with:  streamlit run step4_app.py
Your browser will open automatically at http://localhost:8501
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ══════════════════════════════════════════════════════════════════════════════
# Page config — must be FIRST streamlit call
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Flight Delay Predictor",
    page_icon="✈️",
    layout="wide"
)

# ══════════════════════════════════════════════════════════════════════════════
# Model definition (must match step2 exactly)
# ══════════════════════════════════════════════════════════════════════════════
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


# ══════════════════════════════════════════════════════════════════════════════
# Load everything once and cache it
# ══════════════════════════════════════════════════════════════════════════════
FEATURE_COLS = [
    'HOUR', 'DAY_OF_WEEK', 'MONTH', 'IS_WEEKEND', 'IS_RUSH_HOUR',
    'SEASON', 'DIST_BIN', 'DISTANCE', 'PREV_FLIGHT_DELAY', 'ROUTE_AVG_DELAY',
    'CARRIER_ENC', 'ORIGIN_ENC', 'DEST_ENC'
]

@st.cache_resource
def load_models():
    scaler   = joblib.load("models/scaler.pkl")
    encoders = joblib.load("models/label_encoders.pkl")
    route_avg= joblib.load("models/route_avg_lookup.pkl")
    feat_cols= joblib.load("models/feature_cols.pkl")

    n_feats = len(feat_cols)
    clf = FlightDelayNet(n_feats, task='classify')
    clf.load_state_dict(torch.load("models/classifier_best.pt", map_location='cpu'))
    clf.eval()

    reg = FlightDelayNet(n_feats, task='regress')
    reg.load_state_dict(torch.load("models/regressor_best.pt", map_location='cpu'))
    reg.eval()

    return clf, reg, scaler, encoders, route_avg, feat_cols

@st.cache_data
def load_2018():
    df = pd.read_parquet("data/processed/live_2018.parquet")
    # Parse date if not already datetime
    df['FL_DATE'] = pd.to_datetime(df['FL_DATE'], errors='coerce')
    return df


def prepare_features(df, encoders, route_avg):
    """Apply same feature engineering as training."""
    df = df.copy()

    # Encode categoricals — handle unseen labels safely
    for col, enc_col in [('OP_CARRIER','CARRIER_ENC'),
                          ('ORIGIN','ORIGIN_ENC'),
                          ('DEST','DEST_ENC')]:
        le = encoders[col]
        df[enc_col] = df[col].astype(str).apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )

    df['ROUTE_AVG_DELAY'] = df.apply(
        lambda r: route_avg.get((r['ORIGIN'], r['DEST']), 10.0), axis=1
    )
    return df


def predict(df, clf, reg, scaler, feat_cols):
    """Run both models and return results."""
    X = df[feat_cols].fillna(0).values.astype(np.float32)
    X = scaler.transform(X)
    Xt = torch.FloatTensor(X)

    with torch.no_grad():
        probs = clf(Xt).numpy()

    # Regressor on predicted-delayed flights
    pred_cls = (probs >= 0.5).astype(int)
    delay_mask = pred_cls == 1
    est_minutes = np.zeros(len(df))

    if delay_mask.sum() > 0:
        with torch.no_grad():
            est_minutes[delay_mask] = reg(Xt[delay_mask]).numpy()
        est_minutes = np.clip(est_minutes, 0, 600)

    return probs, pred_cls, est_minutes


def risk_badge(prob):
    if prob >= 0.65:
        return "🔴 High"
    elif prob >= 0.40:
        return "🟡 Medium"
    else:
        return "🟢 Low"


# ══════════════════════════════════════════════════════════════════════════════
# App UI
# ══════════════════════════════════════════════════════════════════════════════
st.title("✈️ U.S. Flight Delay Predictor")
st.caption("Powered by a neural network trained on 2009–2017 flight data. Showing predictions on 2018 flights.")

# Load
try:
    clf, reg, scaler, encoders, route_avg, feat_cols = load_models()
    df2018 = load_2018()
except FileNotFoundError as e:
    st.error(f"Missing file: {e}\nMake sure you've run step1 and step2 first.")
    st.stop()

# ── Sidebar: Route selector ───────────────────────────────────────────────────
st.sidebar.header("🔍 Search a Route")

all_origins = sorted(df2018['ORIGIN'].dropna().unique())
origin = st.sidebar.selectbox("Origin airport (IATA code)", all_origins, index=all_origins.index('ATL') if 'ATL' in all_origins else 0)

dest_options = sorted(df2018[df2018['ORIGIN']==origin]['DEST'].dropna().unique())
if not dest_options:
    st.warning("No destinations found for this origin."); st.stop()

dest = st.sidebar.selectbox("Destination airport", dest_options)

carrier_options = sorted(df2018[
    (df2018['ORIGIN']==origin) & (df2018['DEST']==dest)
]['OP_CARRIER'].dropna().unique())
carrier_options = ['All carriers'] + list(carrier_options)
carrier = st.sidebar.selectbox("Carrier", carrier_options)

month_options = list(range(1, 13))
month_names   = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
month = st.sidebar.selectbox("Month", month_options,
                              format_func=lambda m: month_names[m-1])

st.sidebar.markdown("---")
threshold = st.sidebar.slider(
    "Delay probability threshold",
    min_value=0.20, max_value=0.80, value=0.50, step=0.05,
    help="Flights above this threshold are classified as 'likely delayed'"
)

# ── Filter flights ────────────────────────────────────────────────────────────
mask = (
    (df2018['ORIGIN'] == origin) &
    (df2018['DEST']   == dest) &
    (df2018['MONTH']  == month)
)
if carrier != 'All carriers':
    mask &= (df2018['OP_CARRIER'] == carrier)

flights = df2018[mask].copy()

if len(flights) == 0:
    st.warning("No flights found for this combination. Try a different month or carrier.")
    st.stop()

# ── Prepare features and predict ──────────────────────────────────────────────
flights = prepare_features(flights, encoders, route_avg)
probs, pred_cls, est_min = predict(flights, clf, reg, scaler, feat_cols)
flights['PRED_PROB']    = probs
flights['PRED_DELAYED'] = (probs >= threshold).astype(int)
flights['EST_DELAY_MIN']= est_min
flights['RISK']         = flights['PRED_PROB'].apply(risk_badge)

# ── Summary metrics ───────────────────────────────────────────────────────────
st.subheader(f"Route: {origin} → {dest}   |   {month_names[month-1]} 2018")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total flights", f"{len(flights):,}")
col2.metric("Avg delay probability", f"{probs.mean()*100:.1f}%")
col3.metric("Actual delay rate", f"{flights['DELAYED'].mean()*100:.1f}%")
col4.metric("Model-flagged delays",
            f"{flights['PRED_DELAYED'].sum():,}",
            f"{flights['PRED_DELAYED'].mean()*100:.1f}%")

st.markdown("---")

# ── Two charts side by side ───────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Delay risk by departure hour")
    hourly = flights.groupby('HOUR').agg(
        pred_prob=('PRED_PROB','mean'),
        actual_rate=('DELAYED','mean'),
        count=('DELAYED','count')
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(hourly['HOUR'], hourly['pred_prob']*100,
                  color=['#e05252' if p >= threshold else '#5282e0'
                         for p in hourly['pred_prob']],
                  alpha=0.85, edgecolor='white')
    ax.plot(hourly['HOUR'], hourly['actual_rate']*100,
            'ko--', linewidth=1.5, markersize=4, label='Actual %')
    ax.axhline(threshold*100, color='red', linestyle=':', linewidth=1, label=f'Threshold ({threshold*100:.0f}%)')
    ax.set_xlabel("Departure hour"); ax.set_ylabel("Delay probability (%)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=8)
    ax.set_ylim(0, 100)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_right:
    st.subheader("Predicted vs actual delay rate by day of week")
    days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    dow = flights.groupby('DAY_OF_WEEK').agg(
        pred=('PRED_PROB','mean'),
        actual=('DELAYED','mean')
    ).reset_index()

    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(dow))
    ax2.bar(x - 0.2, dow['pred']*100, 0.35, label='Predicted %', color='steelblue', alpha=0.85)
    ax2.bar(x + 0.2, dow['actual']*100, 0.35, label='Actual %', color='coral', alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels([days[int(d)] for d in dow['DAY_OF_WEEK']])
    ax2.set_ylabel("Delay rate (%)")
    ax2.legend(); ax2.set_ylim(0, 100)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

st.markdown("---")

# ── Per-flight table ──────────────────────────────────────────────────────────
st.subheader("Individual flight predictions")

display_cols = {
    'FL_DATE': 'Date',
    'CRS_DEP_TIME': 'Sched Dep',
    'OP_CARRIER': 'Carrier',
    'RISK': 'Risk Level',
    'PRED_PROB': 'Delay Probability',
    'EST_DELAY_MIN': 'Est. Delay (min)',
    'ARR_DELAY': 'Actual Delay (min)'
}

disp = flights[list(display_cols.keys())].rename(columns=display_cols).copy()
disp['Delay Probability'] = disp['Delay Probability'].apply(lambda x: f"{x*100:.1f}%")
disp['Est. Delay (min)']  = disp['Est. Delay (min)'].apply(lambda x: f"{x:.0f}" if x > 0 else "—")
disp['Actual Delay (min)']= disp['Actual Delay (min)'].apply(
    lambda x: f"{x:.0f}" if pd.notna(x) else "—"
)

disp = disp.sort_values('Risk Level', ascending=True)

st.dataframe(
    disp,
    use_container_width=True,
    height=400,
    column_config={
        "Risk Level": st.column_config.TextColumn(width="small"),
        "Delay Probability": st.column_config.TextColumn(width="small"),
    }
)

# ── Model accuracy box (shown at bottom) ─────────────────────────────────────
with st.expander("📊 Model accuracy on this route"):
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
    y_true = flights['DELAYED'].values
    y_prob_arr = flights['PRED_PROB'].values
    y_pred_arr = flights['PRED_DELAYED'].values

    if y_true.sum() > 0 and y_true.sum() < len(y_true):
        acc = accuracy_score(y_true, y_pred_arr)
        f1  = f1_score(y_true, y_pred_arr, zero_division=0)
        auc = roc_auc_score(y_true, y_prob_arr)

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Accuracy",  f"{acc*100:.1f}%")
        mc2.metric("F1 Score",  f"{f1:.3f}")
        mc3.metric("AUC-ROC",   f"{auc:.3f}")
    else:
        st.info("Not enough class variety on this filtered route to compute AUC.")

st.markdown("---")
st.caption("Trained on BTS On-Time Performance data, 2009–2017. Demo data: 2018.")
