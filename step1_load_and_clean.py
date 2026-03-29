"""
STEP 1 — Load, clean, and merge all yearly CSV files.
FIXED: Processes one year at a time to stay within RAM limits.
       Each year is cleaned and reduced BEFORE being kept in memory,
       so you never hold all 49M raw rows at once.

Also fixes: 2009.csv truncation warning (Excel 1M row limit).

Run with:  python step1_load_and_clean.py
"""

import joblib
import pandas as pd
import numpy as np
import os
import gc   # garbage collector — forces Python to free memory after each year

# ── Only load columns we actually need ───────────────────────────────────────
# This alone cuts per-year RAM usage by ~60% vs loading all columns.
KEEP_COLS = [
    'FL_DATE', 'OP_CARRIER', 'OP_CARRIER_FL_NUM', 'ORIGIN', 'DEST',
    'CRS_DEP_TIME', 'DEP_TIME', 'DEP_DELAY',
    'CRS_ARR_TIME', 'ARR_TIME', 'ARR_DELAY',
    'CANCELLED', 'DIVERTED',
    'CRS_ELAPSED_TIME', 'ACTUAL_ELAPSED_TIME', 'AIR_TIME', 'DISTANCE',
    'CARRIER_DELAY', 'WEATHER_DELAY', 'NAS_DELAY',
    'SECURITY_DELAY', 'LATE_AIRCRAFT_DELAY',
    'TAIL_NUM'
]

# Use float32 for ALL numeric columns at read time.
# We cannot use int32 for time columns because some years have NaN values in
# them (e.g. CRS_DEP_TIME), and integers cannot represent NaN — pandas crashes.
# We downcast after cleaning once NaNs are removed.
DTYPE_MAP = {
    'CRS_DEP_TIME':       'float32',
    'DEP_TIME':           'float32',
    'DEP_DELAY':          'float32',
    'CRS_ARR_TIME':       'float32',
    'ARR_TIME':           'float32',
    'ARR_DELAY':          'float32',
    'CANCELLED':          'float32',
    'DIVERTED':           'float32',
    'CRS_ELAPSED_TIME':   'float32',
    'ACTUAL_ELAPSED_TIME': 'float32',
    'AIR_TIME':           'float32',
    'DISTANCE':           'float32',
    'CARRIER_DELAY':      'float32',
    'WEATHER_DELAY':      'float32',
    'NAS_DELAY':          'float32',
    'SECURITY_DELAY':     'float32',
    'LATE_AIRCRAFT_DELAY': 'float32',
}

RAW_FOLDER = "data/raw/"
PROC_FOLDER = "data/processed/"

os.makedirs(PROC_FOLDER, exist_ok=True)
os.makedirs("models", exist_ok=True)


def load_and_clean_one_year(year):
    """
    Load a single year CSV, immediately clean it, and return only
    the rows we need. Peak RAM is limited to ~1 year at a time.
    """
    path = os.path.join(RAW_FOLDER, f"{year}.csv")
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found — skipping.")
        return None

    # Read with explicit dtypes and only needed columns
    df = pd.read_csv(
        path,
        usecols=lambda c: c in KEEP_COLS,
        dtype={k: v for k, v in DTYPE_MAP.items() if k in KEEP_COLS},
        low_memory=False
    )

    raw_count = len(df)

    # Warn if 2009 looks truncated (Excel exports cap at 1,048,576 rows)
    if year == 2009 and raw_count == 1_048_575:
        print(f"  WARNING: 2009.csv has exactly 1,048,575 rows — this is the Excel")
        print(f"           row limit. Your file was likely exported via Excel and is")
        print(f"           TRUNCATED (~7M rows missing). Download the original CSV")
        print(f"           directly from the BTS website for complete data.")
        print(f"           Continuing with truncated data for now.")

    # Step 1: Fix CANCELLED/DIVERTED — fill NaN with 0, then filter
    # Both columns are already float32; NaN means not cancelled/diverted
    for col in ['CANCELLED', 'DIVERTED']:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Step 2: Drop cancelled and diverted flights immediately
    df = df[(df['CANCELLED'] == 0) & (df['DIVERTED'] == 0)]
    df = df.drop(columns=['CANCELLED', 'DIVERTED'], errors='ignore')

    # Step 3: Drop rows without arrival delay
    df = df[df['ARR_DELAY'].notna()]

    # Step 4: Parse date
    df['FL_DATE'] = pd.to_datetime(df['FL_DATE'], errors='coerce')
    df = df[df['FL_DATE'].notna()]

    # Step 5: Clip extreme delays
    df['ARR_DELAY'] = df['ARR_DELAY'].clip(-120, 1440)
    if 'DEP_DELAY' in df.columns:
        df['DEP_DELAY'] = df['DEP_DELAY'].clip(-120, 1440).fillna(0)

    # Step 6: Fill delay-cause NaNs with 0
    for col in ['CARRIER_DELAY', 'WEATHER_DELAY', 'NAS_DELAY', 'SECURITY_DELAY', 'LATE_AIRCRAFT_DELAY']:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Step 7: Downcast string columns to category (much smaller in RAM)
    if 'TAIL_NUM' in df.columns:
        df['TAIL_NUM'] = df['TAIL_NUM'].fillna('UNKNOWN').astype('category')
    for col in ['OP_CARRIER', 'ORIGIN', 'DEST']:
        if col in df.columns:
            df[col] = df[col].astype('category')

    df['YEAR'] = np.int16(year)

    kept = len(df)
    removed = raw_count - kept
    print(
        f"  {year}: {raw_count:>9,} raw  ->  {kept:>9,} kept  ({removed:,} removed)")
    return df


def add_features(df, route_avg_lookup=None):
    """Add all engineered features to the merged DataFrame."""
    print("  Adding temporal features...")
    df = df.copy()

    df['HOUR'] = (df['CRS_DEP_TIME'].fillna(0).astype(
        int) // 100).clip(0, 23).astype('int8')
    df['DAY_OF_WEEK'] = df['FL_DATE'].dt.dayofweek.astype('int8')
    df['MONTH'] = df['FL_DATE'].dt.month.astype('int8')
    df['IS_WEEKEND'] = df['DAY_OF_WEEK'].isin([5, 6]).astype('int8')
    df['IS_RUSH_HOUR'] = df['HOUR'].isin(
        [7, 8, 9, 16, 17, 18, 19]).astype('int8')

    df['SEASON'] = pd.cut(
        df['MONTH'], bins=[0, 3, 6, 9, 12], labels=[0, 1, 2, 3], include_lowest=True
    ).astype('int8')

    df['DIST_BIN'] = pd.cut(
        df['DISTANCE'], bins=[0, 500, 1000, 2000, 99999], labels=[0, 1, 2, 3], include_lowest=True
    ).astype('int8')

    # Lag feature — sort by tail + date + time, then shift within each tail group
    print("  Computing lag feature (previous flight delay per tail number)...")
    if 'TAIL_NUM' in df.columns:
        df = df.sort_values(['TAIL_NUM', 'FL_DATE', 'CRS_DEP_TIME'])
        df['PREV_FLIGHT_DELAY'] = (
            df.groupby('TAIL_NUM')['ARR_DELAY']
            .shift(1)
            .fillna(0)
            .astype('float32')
        )
    else:
        df['PREV_FLIGHT_DELAY'] = np.float32(0)

    # Route average delay lookup (vectorised — much faster than .apply())
    print("  Adding route average delay...")
    if route_avg_lookup is not None:
        origin_str = df['ORIGIN'].astype(str)
        dest_str = df['DEST'].astype(str)
        df['ROUTE_AVG_DELAY'] = [
            route_avg_lookup.get((o, d), 10.0)
            for o, d in zip(origin_str, dest_str)
        ]
    else:
        route_avg = df.groupby(['ORIGIN', 'DEST'])['ARR_DELAY'].mean()
        df['ROUTE_AVG_DELAY'] = df.set_index(
            ['ORIGIN', 'DEST']).index.map(route_avg).values

    df['ROUTE_AVG_DELAY'] = df['ROUTE_AVG_DELAY'].fillna(
        10.0).astype('float32')

    # Binary target label
    df['DELAYED'] = (df['ARR_DELAY'] > 15).astype('int8')

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN — clean year-by-year, concat cleaned frames, then add features
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Processing training data year by year (2009-2017)...")
print("Each year is cleaned before the next is loaded to save RAM.")
print("=" * 60)

train_dfs = []
for year in range(2009, 2018):
    df_year = load_and_clean_one_year(year)
    if df_year is not None:
        train_dfs.append(df_year)
    gc.collect()   # free the raw read from memory before loading next year

print(f"\nMerging {len(train_dfs)} cleaned yearly files...")
train_clean = pd.concat(train_dfs, ignore_index=True)
del train_dfs
gc.collect()
print(f"Merged training set: {len(train_clean):,} rows")

# Compute route avg on training data ONLY (no leakage)
print("\nComputing route average delays from training data...")
route_avg_series = train_clean.groupby(
    [train_clean['ORIGIN'].astype(str), train_clean['DEST'].astype(str)]
)['ARR_DELAY'].mean()
route_avg_lookup = route_avg_series.to_dict()
print(f"  Found {len(route_avg_lookup):,} unique routes")

# Add features
print("\n" + "=" * 60)
print("Adding features to training data...")
print("=" * 60)
train_final = add_features(train_clean, route_avg_lookup=route_avg_lookup)
del train_clean
gc.collect()

# Save
print("\nSaving train_2009_2017.parquet ...")
train_final.to_parquet(PROC_FOLDER + "train_2009_2017.parquet", index=False)
print(f"  Saved ({len(train_final):,} rows)")

# Grab summary stats before freeing the training DataFrame
delay_rate = train_final['DELAYED'].mean() * 100
n_carriers = train_final['OP_CARRIER'].nunique()
n_airports = train_final['ORIGIN'].nunique()
n_train = len(train_final)
del train_final
gc.collect()

# ── Process 2018 separately ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Processing 2018 live demo data...")
print("=" * 60)
live_clean = load_and_clean_one_year(2018)

if live_clean is not None:
    print("\nAdding features to 2018 data...")
    live_final = add_features(live_clean, route_avg_lookup=route_avg_lookup)
    del live_clean
    gc.collect()

    print("Saving live_2018.parquet ...")
    live_final.to_parquet(PROC_FOLDER + "live_2018.parquet", index=False)
    print(f"  Saved ({len(live_final):,} rows)")
    del live_final
    gc.collect()

# Save route lookup
joblib.dump(route_avg_lookup, "models/route_avg_lookup.pkl")
print("  Saved models/route_avg_lookup.pkl")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Training rows:         {n_train:>10,}")
print(f"Overall delay rate:    {delay_rate:>9.1f}%")
print(f"Unique carriers:       {n_carriers:>10}")
print(f"Unique origin airports:{n_airports:>10}")
print(f"Unique routes:         {len(route_avg_lookup):>10,}")
print("\nStep 1 complete! Now run: python step2_train_model.py")
