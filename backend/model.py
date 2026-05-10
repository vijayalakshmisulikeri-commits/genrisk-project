"""
model.py
────────
Trains a multi-output Random Forest on training_data.csv
(real Kaggle/UCI datasets merged by download_datasets.py).
Falls back to synthetic data if the CSV doesn't exist yet.
"""

import os, pickle, warnings
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

warnings.filterwarnings("ignore")

DISEASES = [
    "Diabetes", "Heart_Disease", "Obesity", "Hypertension",
    "Kidney_Disease", "Liver_Disease", "Stroke", "Cancer"
]
FEATURES = [
    "Age", "BMI", "Smoking", "Exercise", "Family_History",
    "Alcohol", "Diet", "BP_Systolic", "Cholesterol",
    "Glucose", "Creatinine", "ALT"
]
DISEASE_LABELS = {
    "Diabetes":       "Diabetes",
    "Heart_Disease":  "Heart Disease",
    "Obesity":        "Obesity",
    "Hypertension":   "Hypertension",
    "Kidney_Disease": "Kidney Disease",
    "Liver_Disease":  "Liver Disease",
    "Stroke":         "Stroke",
    "Cancer":         "Cancer (General Risk)"
}

_DIR       = os.path.dirname(__file__)
MODEL_PATH = os.path.join(_DIR, "model.pkl")
DATA_PATH  = os.path.join(_DIR, "..", "data", "training_data.csv")


def _load_or_generate_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        missing = [c for c in FEATURES + DISEASES if c not in df.columns]
        if not missing:
            print(f"  Loaded {len(df)} rows from training_data.csv")
            return df
        print(f"  training_data.csv missing columns {missing}, regenerating…")

    print("  training_data.csv not found — using synthetic data.")
    print("  Tip: run  python data/download_datasets.py  for real Kaggle data.\n")
    return _synthetic_data()


def _synthetic_data(n=2000):
    np.random.seed(42)
    df = pd.DataFrame({
        "Age":            np.random.randint(18, 90, n),
        "BMI":            np.clip(np.round(np.random.normal(27,6,n),1), 15, 55),
        "Smoking":        np.random.choice([0,1], n, p=[.65,.35]),
        "Exercise":       np.random.choice([0,1], n, p=[.40,.60]),
        "Family_History": np.random.choice([0,1], n, p=[.50,.50]),
        "Alcohol":        np.random.choice([0,1], n, p=[.60,.40]),
        "Diet":           np.random.choice([0,1], n, p=[.45,.55]),
        "BP_Systolic":    np.random.randint(90, 180, n),
        "Cholesterol":    np.random.randint(150, 300, n),
        "Glucose":        np.random.randint(70, 200, n),
        "Creatinine":     np.clip(np.round(np.random.normal(1.,.4,n),2), .5, 5.),
        "ALT":            np.random.randint(7, 100, n),
    })
    def dia(r): return int((2*(r.BMI>30)+(r.Age>45)+3*(r.Glucose>140)+2*r.Family_History+(not r.Exercise)+(r.Diet==0))>=5)
    def hrt(r): return int((2*r.Smoking+2*(r.Cholesterol>240)+2*(r.BP_Systolic>140)+(r.Age>55)+(r.BMI>30)+r.Family_History)>=4)
    def htn(r): return int((3*(r.BP_Systolic>130)+(r.BMI>28)+(r.Age>50)+r.Smoking+r.Alcohol)>=4)
    def kdn(r): return int((3*(r.Creatinine>1.5)+2*(r.Glucose>150)+2*(r.BP_Systolic>140)+(r.Age>60))>=4)
    def lvr(r): return int((2*(r.ALT>56)+2*r.Alcohol+(r.BMI>30)+(r.Age>40))>=3)
    def stk(r): return int((3*(r.BP_Systolic>150)+2*(r.Age>65)+r.Smoking+(r.Cholesterol>250)+r.Family_History)>=4)
    def cnc(r): return int((2*r.Smoking+2*(r.Age>50)+2*r.Family_History+(r.BMI>30)+r.Alcohol)>=4)

    df["Diabetes"]       = df.apply(dia, axis=1)
    df["Heart_Disease"]  = df.apply(hrt, axis=1)
    df["Obesity"]        = (df["BMI"]>=30).astype(int)
    df["Hypertension"]   = df.apply(htn, axis=1)
    df["Kidney_Disease"] = df.apply(kdn, axis=1)
    df["Liver_Disease"]  = df.apply(lvr, axis=1)
    df["Stroke"]         = df.apply(stk, axis=1)
    df["Cancer"]         = df.apply(cnc, axis=1)

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def train_and_save():
    print("\nTraining model…")
    df = _load_or_generate_data()
    X  = df[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)
    y  = df[DISEASES].clip(0,1).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    MultiOutputClassifier(
            RandomForestClassifier(
                n_estimators=300, max_depth=12,
                min_samples_leaf=2, class_weight="balanced",
                random_state=42, n_jobs=-1)))
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("\n── Performance ────────────────────────────────────────────")
    for i, d in enumerate(DISEASES):
        r   = classification_report(y_test.iloc[:,i], y_pred[:,i], output_dict=True, zero_division=0)
        print(f"  {d:20s}  acc={r['accuracy']:.2f}  f1={r.get('weighted avg',{}).get('f1-score',0):.2f}")
    print("───────────────────────────────────────────────────────────\n")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved → {MODEL_PATH}\n")
    return pipeline


def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(model, user_input: dict, genetic_data: dict = None) -> dict:
    row  = [float(user_input.get(f, 0)) for f in FEATURES]
    X    = pd.DataFrame([row], columns=FEATURES)
    prbs = model.predict_proba(X)

    results = {}
    for i, disease in enumerate(DISEASES):
        base     = float(prbs[i][0][1])
        modifier = float((genetic_data or {}).get(disease, 0.0))
        adj      = float(np.clip(base + modifier, 0.0, 1.0))
        results[disease] = {
            "label":            DISEASE_LABELS[disease],
            "probability":      round(adj * 100, 1),
            "risk_level":       "Low" if adj < 0.35 else "Moderate" if adj < 0.65 else "High",
            "genetic_modifier": round(modifier * 100, 1),
        }
    return results
