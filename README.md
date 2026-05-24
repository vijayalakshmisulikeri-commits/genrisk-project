# 🧬 GenRisk — Chronic Disease Risk Predictor

An ML-powered web application that predicts the risk of **8 chronic diseases** from clinical inputs and optional genetic data (VCF/CSV).

---

## 🚀 Tech Stack

| Layer      | Tech                              |
|------------|-----------------------------------|
| Backend    | FastAPI + Uvicorn                 |
| ML Model   | scikit-learn (Random Forest)      |
| Frontend   | HTML5 + CSS3 + Vanilla JS         |
| Genetics   | Custom VCF/CSV SNP parser         |

---

## 🏥 Diseases Predicted

1. Diabetes
2. Heart Disease
3. Obesity
4. Hypertension
5. Kidney Disease
6. Liver Disease
7. Stroke
8. Cancer (General Risk)

---

## 📁 Project Structure

```
mini-project/
├── backend/
│   ├── main.py            # FastAPI app + API routes
│   ├── model.py           # ML training & prediction pipeline
│   ├── genetic.py         # VCF/CSV SNP parser (30+ variants)
│   ├── model.pkl          # Saved model (auto-generated on first run)
│   └── requirements.txt
├── frontend/
│   ├── index.html         # Main UI
│   ├── style.css          # Styles
│   └── app.js             # Frontend logic
├── data/
│   ├── generate_data.py   # Script to regenerate training data
│   ├── training_data.csv  # Training dataset (2000 samples)
│   ├── sample_genetic.csv # Sample genetic file (CSV format)
│   └── sample_genetic.vcf # Sample genetic file (VCF format)
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/mini-project.git
cd mini-project
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r backend/requirements.txt
```

### 4. (Optional) Regenerate training data
```bash
python data/generate_data.py
```

### 5. Start the backend
```bash
uvicorn backend.main:app --reload
```

### 6. Open the app
Visit → **http://localhost:8000**

API Docs → **http://localhost:8000/docs**

---

## 🧬 Genetic File Format

### CSV Format
Your file must have at minimum an `rsid` column:
```csv
rsid,genotype
rs9939609,AT
rs738409,GG
rs7903146,CT
```

### VCF Format
Standard VCF 4.x format. The app reads the `ID` column (column 3) for rsIDs:
```
#CHROM  POS       ID          REF  ALT ...
16      53820527  rs9939609   T    A   ...
```

Sample files are provided in `/data/sample_genetic.csv` and `/data/sample_genetic.vcf`.

---

## 🔌 API Endpoints

| Method | Endpoint                  | Description                         |
|--------|---------------------------|-------------------------------------|
| GET    | `/`                       | Serves the frontend                 |
| GET    | `/health`                 | Health check                        |
| POST   | `/predict`                | Predict from clinical data only     |
| POST   | `/predict-with-genetics`  | Predict with clinical + genetic file|
| POST   | `/retrain`                | Retrain the model                   |
| GET    | `/snp-list`               | List all recognised SNPs            |
| GET    | `/docs`                   | Auto-generated Swagger API docs     |

### Example: `/predict` request body
```json
{
  "Age": 45,
  "BMI": 28.5,
  "Smoking": 1,
  "Exercise": 0,
  "Family_History": 1,
  "Alcohol": 0,
  "Diet": 1,
  "BP_Systolic": 138,
  "Cholesterol": 210,
  "Glucose": 105,
  "Creatinine": 1.1,
  "ALT": 32
}
```

---

## 🧠 How the ML Model Works

- **Algorithm**: Random Forest (200 trees) wrapped in a `MultiOutputClassifier`
- **Pipeline**: StandardScaler → MultiOutputClassifier
- **Training data**: 2000 synthetic samples generated with realistic clinical risk logic
- **Outputs**: Per-disease probability score (0–100%) + Low / Moderate / High risk level
- **Genetic modifier**: SNP risk deltas from 30+ known GWAS variants are added to base probabilities

---

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. It is **not** a medical diagnostic tool. Always consult a qualified healthcare professional for medical advice.

---

## 📄 License

MIT License — free to use, modify, and distribute.


## Screenshots

![Home Page](screenshots/home.png)
![Risk Results](screenshots/results.png)
![Genetic Analysis](screenshots/genetic.png)