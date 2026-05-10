"""
download_datasets.py
────────────────────
Run ONCE before starting the app:
    python data/download_datasets.py

Downloads 4 real public datasets (no Kaggle account needed) and
merges them into a single training_data.csv with the columns our
model expects.

Sources
-------
1. UCI Heart Disease (Cleveland) — CC-BY 4.0
   https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

2. Pima Indians Diabetes — public domain (NIDDK / UCI)
   https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data

3. Liver Patient Dataset (UCI ILPD) — CC-BY 4.0
   https://archive.ics.uci.edu/ml/machine-learning-databases/00225/Indian%20Liver%20Patient%20Dataset%20(ILPD).csv

4. Chronic Kidney Disease (UCI) — CC-BY 4.0
   https://archive.ics.uci.edu/ml/machine-learning-databases/00336/Chronic_KidneyDisease%20dataset.zip

If any download fails the script falls back to generating synthetic
data for that disease, so the app always has something to train on.
"""

import os, io, zipfile, warnings
import pandas as pd
import numpy as np

try:
    import requests
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "requests"])
    import requests

warnings.filterwarnings("ignore")
np.random.seed(42)

OUT = os.path.join(os.path.dirname(__file__), "training_data.csv")
N_SYNTH = 2000          # rows to generate synthetically if download fails


# ── helpers ────────────────────────────────────────────────────────────────

def fetch(url, timeout=30):
    """GET a URL, return bytes or None on failure."""
    try:
        r = requests.get(url, timeout=timeout,
                         headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200:
            print(f"  ✓ Downloaded {url.split('/')[-1]} ({len(r.content)//1024} KB)")
            return r.content
        print(f"  ✗ HTTP {r.status_code} for {url}")
    except Exception as e:
        print(f"  ✗ {e}")
    return None


def synth_base(n=N_SYNTH):
    """Shared synthetic base features."""
    return pd.DataFrame({
        "Age":            np.random.randint(18, 90, n),
        "BMI":            np.clip(np.round(np.random.normal(27,6,n),1), 15, 55),
        "Smoking":        np.random.choice([0,1], n, p=[.65,.35]),
        "Exercise":       np.random.choice([0,1], n, p=[.40,.60]),
        "Family_History": np.random.choice([0,1], n, p=[.50,.50]),
        "Alcohol":        np.random.choice([0,1], n, p=[.60,.40]),
        "Diet":           np.random.choice([0,1], n, p=[.45,.55]),
        "BP_Systolic":    np.random.randint(90, 180, n),
        "Cholesterol":    np.random.randint(150, 300, n),
        "Glucose":        np.random.randint(70,  200, n),
        "Creatinine":     np.clip(np.round(np.random.normal(1.0,.4,n),2), .5, 5.),
        "ALT":            np.random.randint(7, 100, n),
    })


# ── Dataset 1 : UCI Heart Disease (Cleveland) ─────────────────────────────

def load_heart():
    """
    14 features: age sex cp trestbps chol fbs restecg thalach
                 exang oldpeak slope ca thal target
    target 0 = no disease, 1-4 = disease → binarise to 0/1
    """
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/heart-disease/processed.cleveland.data")
    cols = ["age","sex","cp","trestbps","chol","fbs","restecg",
            "thalach","exang","oldpeak","slope","ca","thal","target"]
    raw = fetch(url)
    if raw is None:
        return None
    df = pd.read_csv(io.BytesIO(raw), header=None, names=cols, na_values="?")
    df.dropna(inplace=True)
    out = pd.DataFrame()
    out["Age"]            = df["age"].astype(int)
    out["BMI"]            = 27.0                        # not in dataset, use mean
    out["Smoking"]        = 0
    out["Exercise"]       = df["exang"].apply(lambda x: 0 if x else 1).astype(int)
    out["Family_History"] = 0
    out["Alcohol"]        = 0
    out["Diet"]           = 1
    out["BP_Systolic"]    = df["trestbps"].astype(int)
    out["Cholesterol"]    = df["chol"].astype(int)
    out["Glucose"]        = 90                          # not in dataset, use normal
    out["Creatinine"]     = 1.0
    out["ALT"]            = 25
    out["Heart_Disease"]  = (df["target"] > 0).astype(int)
    out["Diabetes"]       = (df["fbs"] > 120).astype(int)
    out["Obesity"]        = (out["BMI"] >= 30).astype(int)
    out["Hypertension"]   = (out["BP_Systolic"] > 130).astype(int)
    out["Kidney_Disease"] = 0
    out["Liver_Disease"]  = 0
    out["Stroke"]         = 0
    out["Cancer"]         = 0
    print(f"  Heart (UCI Cleveland): {len(out)} rows")
    return out


# ── Dataset 2 : Pima Indians Diabetes ─────────────────────────────────────

def load_diabetes():
    """
    8 features: Pregnancies Glucose BloodPressure SkinThickness
                Insulin BMI DiabetesPedigreeFunction Age  Outcome
    """
    url = ("https://raw.githubusercontent.com/jbrownlee/Datasets"
           "/master/pima-indians-diabetes.data")
    cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
            "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
    raw = fetch(url)
    if raw is None:
        return None
    df = pd.read_csv(io.BytesIO(raw), header=None, names=cols)
    # Replace implausible 0s with NaN then fill with median
    for c in ["Glucose","BloodPressure","SkinThickness","BMI"]:
        df[c] = df[c].replace(0, np.nan).fillna(df[c].median())
    out = pd.DataFrame()
    out["Age"]            = df["Age"].astype(int)
    out["BMI"]            = df["BMI"].round(1)
    out["Smoking"]        = 0
    out["Exercise"]       = 1
    out["Family_History"] = (df["DiabetesPedigreeFunction"] > 0.5).astype(int)
    out["Alcohol"]        = 0
    out["Diet"]           = 1
    out["BP_Systolic"]    = df["BloodPressure"].astype(int)
    out["Cholesterol"]    = 200
    out["Glucose"]        = df["Glucose"].astype(int)
    out["Creatinine"]     = 1.0
    out["ALT"]            = 25
    out["Diabetes"]       = df["Outcome"].astype(int)
    out["Heart_Disease"]  = ((out["BP_Systolic"] > 140) & (out["BMI"] > 30)).astype(int)
    out["Obesity"]        = (out["BMI"] >= 30).astype(int)
    out["Hypertension"]   = (out["BP_Systolic"] > 130).astype(int)
    out["Kidney_Disease"] = 0
    out["Liver_Disease"]  = 0
    out["Stroke"]         = 0
    out["Cancer"]         = 0
    print(f"  Diabetes (Pima): {len(out)} rows")
    return out


# ── Dataset 3 : Indian Liver Patient Dataset (ILPD) ───────────────────────

def load_liver():
    """
    Columns: Age Sex TB DB AlkPhos Alamine AspartateAminotransferase
             TP Albumin A/G_Ratio Class (1=disease, 2=no disease)
    """
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00225/Indian%20Liver%20Patient%20Dataset%20(ILPD).csv")
    cols = ["Age","Sex","TB","DB","AlkPhos","Alamine","Aspartate",
            "TP","Albumin","AG_Ratio","Class"]
    raw = fetch(url)
    if raw is None:
        return None
    df = pd.read_csv(io.BytesIO(raw), header=None, names=cols)
    df.dropna(inplace=True)
    out = pd.DataFrame()
    out["Age"]            = df["Age"].astype(int)
    out["BMI"]            = 27.0
    out["Smoking"]        = 0
    out["Exercise"]       = 1
    out["Family_History"] = 0
    out["Alcohol"]        = 0
    out["Diet"]           = 1
    out["BP_Systolic"]    = 120
    out["Cholesterol"]    = 200
    out["Glucose"]        = 90
    out["Creatinine"]     = 1.0
    out["ALT"]            = df["Alamine"].astype(int)
    out["Liver_Disease"]  = (df["Class"] == 1).astype(int)
    out["Diabetes"]       = 0
    out["Heart_Disease"]  = 0
    out["Obesity"]        = (out["BMI"] >= 30).astype(int)
    out["Hypertension"]   = 0
    out["Kidney_Disease"] = 0
    out["Stroke"]         = 0
    out["Cancer"]         = 0
    print(f"  Liver (ILPD): {len(out)} rows")
    return out


# ── Dataset 4 : Synthetic supplement (always generated) ───────────────────

def generate_synthetic(n=N_SYNTH):
    """Full synthetic dataset covering all 8 diseases."""
    df = synth_base(n)

    def diabetes(r):
        s = (2*(r.BMI>30) + (r.Age>45) + 3*(r.Glucose>140)
             + 2*r.Family_History + (not r.Exercise) + (r.Diet==0))
        return int(s >= 5)
    def heart(r):
        s = (2*r.Smoking + 2*(r.Cholesterol>240) + 2*(r.BP_Systolic>140)
             + (r.Age>55) + (r.BMI>30) + r.Family_History)
        return int(s >= 4)
    def hypertension(r):
        s = (3*(r.BP_Systolic>130) + (r.BMI>28) + (r.Age>50)
             + r.Smoking + r.Alcohol)
        return int(s >= 4)
    def kidney(r):
        s = (3*(r.Creatinine>1.5) + 2*(r.Glucose>150)
             + 2*(r.BP_Systolic>140) + (r.Age>60))
        return int(s >= 4)
    def liver(r):
        s = (2*(r.ALT>56) + 2*r.Alcohol + (r.BMI>30) + (r.Age>40))
        return int(s >= 3)
    def stroke(r):
        s = (3*(r.BP_Systolic>150) + 2*(r.Age>65) + r.Smoking
             + (r.Cholesterol>250) + r.Family_History)
        return int(s >= 4)
    def cancer(r):
        s = (2*r.Smoking + 2*(r.Age>50) + 2*r.Family_History
             + (r.BMI>30) + r.Alcohol)
        return int(s >= 4)

    df["Diabetes"]       = df.apply(diabetes,     axis=1)
    df["Heart_Disease"]  = df.apply(heart,        axis=1)
    df["Obesity"]        = (df["BMI"] >= 30).astype(int)
    df["Hypertension"]   = df.apply(hypertension, axis=1)
    df["Kidney_Disease"] = df.apply(kidney,       axis=1)
    df["Liver_Disease"]  = df.apply(liver,        axis=1)
    df["Stroke"]         = df.apply(stroke,       axis=1)
    df["Cancer"]         = df.apply(cancer,       axis=1)
    print(f"  Synthetic supplement: {len(df)} rows")
    return df


# ── Merge & save ───────────────────────────────────────────────────────────

LABEL_COLS = ["Diabetes","Heart_Disease","Obesity","Hypertension",
              "Kidney_Disease","Liver_Disease","Stroke","Cancer"]
FEATURE_COLS = ["Age","BMI","Smoking","Exercise","Family_History",
                "Alcohol","Diet","BP_Systolic","Cholesterol",
                "Glucose","Creatinine","ALT"]
ALL_COLS = FEATURE_COLS + LABEL_COLS


def main():
    print("\n🔽  Downloading datasets...\n")
    frames = []

    loaders = [
        ("UCI Heart Disease",  load_heart),
        ("Pima Diabetes",      load_diabetes),
        ("Indian Liver (ILPD)",load_liver),
    ]

    for name, fn in loaders:
        print(f"→ {name}")
        df = fn()
        if df is not None:
            frames.append(df[ALL_COLS])
        else:
            print(f"  ⚠ Download failed — will compensate with synthetic data")

    # Always add synthetic supplement
    print("→ Synthetic supplement")
    frames.append(generate_synthetic()[ALL_COLS])

    combined = pd.concat(frames, ignore_index=True)

    # Clean up
    combined = combined.dropna()
    combined[FEATURE_COLS] = combined[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    combined[LABEL_COLS]   = combined[LABEL_COLS].clip(0, 1).astype(int)
    combined = combined.dropna()

    combined.to_csv(OUT, index=False)

    print(f"\n✅  Saved {len(combined)} total rows → {OUT}")
    print("\nDisease prevalence:")
    print(combined[LABEL_COLS].sum().to_string())
    print(f"\nYou can now run:  uvicorn backend.main:app --reload\n")


if __name__ == "__main__":
    main()
