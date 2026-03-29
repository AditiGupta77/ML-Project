# Flight Delay Predictor — Complete Setup Guide

## How to run this project (step by step)

### Step 1 — Install Python
Go to https://www.python.org/downloads/ and download Python 3.10 or 3.11.
During installation, CHECK the box that says "Add Python to PATH".

### Step 2 — Open a terminal
- Windows: Press Win+R, type `cmd`, press Enter
- Mac: Press Cmd+Space, type `terminal`, press Enter

### Step 3 — Navigate to your project folder
```
cd path/to/your/flight_delay_project
```
Example: `cd C:\Users\YourName\Desktop\flight_delay_project`

### Step 4 — Install dependencies
```
pip install pandas numpy scikit-learn torch streamlit pyarrow joblib matplotlib seaborn
```
This will take 2-5 minutes. Do it once.

### Step 5 — Put your CSV files in the data/raw/ folder
Name them exactly: 2009.csv, 2010.csv, ..., 2018.csv

### Step 6 — Run the scripts IN ORDER
```
python step1_load_and_clean.py
python step2_train_model.py
python step3_evaluate.py
streamlit run step4_app.py
```

The last command will open your browser automatically with the interactive UI.

---

## Project folder structure
```
flight_delay_project/
├── data/
│   ├── raw/          ← Put your 2009.csv to 2018.csv here
│   └── processed/    ← Auto-created by step1
├── models/           ← Auto-created by step2
├── step1_load_and_clean.py
├── step2_train_model.py
├── step3_evaluate.py
├── step4_app.py
└── README.md
```
