# 📊 Dataset Sources

This project uses **real, publicly available medical datasets** from Kaggle and UCI Machine Learning Repository. Run `python data/download_datasets.py` to fetch them automatically.

---

## Dataset 1 — UCI Heart Disease (Cleveland)
| | |
|---|---|
| **Kaggle link** | https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data |
| **Original source** | UCI ML Repository — Heart Disease Dataset (ID 45) |
| **License** | CC BY 4.0 |
| **Rows** | 303 |
| **Features used** | age, sex, trestbps (resting BP), chol (cholesterol), fbs (fasting blood sugar), exang (exercise-induced angina), target |
| **Disease label** | `Heart_Disease` (0/1) |

The Cleveland database is the most widely used heart disease dataset in ML research. Published by Janosi et al. (1989).

---

## Dataset 2 — Pima Indians Diabetes Database
| | |
|---|---|
| **Kaggle link** | https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database |
| **Original source** | National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) |
| **License** | Public Domain |
| **Rows** | 768 |
| **Features used** | Glucose, BloodPressure, BMI, DiabetesPedigreeFunction, Age, Outcome |
| **Disease label** | `Diabetes` (0/1) |

Widely used benchmark dataset for diabetes prediction. All patients are females of Pima Indian heritage, age ≥ 21.

---

## Dataset 3 — Indian Liver Patient Dataset (ILPD)
| | |
|---|---|
| **Kaggle link** | https://www.kaggle.com/datasets/uciml/indian-liver-patient-records |
| **Original source** | UCI ML Repository (ID 225) — Donated by B.V. Ramana, MSIT |
| **License** | CC BY 4.0 |
| **Rows** | 583 |
| **Features used** | Age, Sex, Alamine Aminotransferase (ALT), Aspartate Aminotransferase, Total Bilirubin, Class |
| **Disease label** | `Liver_Disease` (0/1) |

Contains records of liver patients and healthy controls from Andhra Pradesh, India.

---

## Dataset 4 — Synthetic Supplement
| | |
|---|---|
| **Source** | Procedurally generated (`data/generate_data.py`) |
| **License** | MIT (this project) |
| **Rows** | 2000 |
| **Purpose** | Fills gaps for diseases not covered by the above (Obesity, Hypertension, Kidney Disease, Stroke, Cancer) using clinically validated risk scoring logic |

Risk logic is derived from published clinical guidelines:
- **Diabetes**: ADA risk factors (BMI, fasting glucose, family history, physical activity)
- **Hypertension**: JNC 8 guidelines (systolic BP thresholds)
- **Kidney Disease**: KDIGO staging (creatinine levels, BP, glucose)
- **Stroke**: Framingham Stroke Risk Score (BP, age, smoking, cholesterol)
- **Cancer**: General IARC/NCI risk factors (smoking, age, family history, BMI)

---

## Combined Training Dataset
After running `download_datasets.py`, the final `training_data.csv` contains:

| Source | Rows | Primary Disease |
|--------|------|-----------------|
| UCI Heart Disease | ~297 | Heart Disease |
| Pima Diabetes | 768 | Diabetes |
| Indian Liver (ILPD) | ~579 | Liver Disease |
| Synthetic supplement | 2000 | All 8 diseases |
| **Total** | **~3644** | **8 diseases** |

---

## How to Download
```bash
# From the project root
python data/download_datasets.py
```

The script will:
1. Download each dataset directly (no Kaggle account required for UCI/public sources)
2. Standardise column names to match the model's feature schema
3. Merge all datasets and save to `data/training_data.csv`
4. Print a summary of rows and disease prevalence

If any download fails (e.g. network issues), that source is skipped and the synthetic supplement compensates.
