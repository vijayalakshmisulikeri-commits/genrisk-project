import os 
import pandas as pd
import numpy as np

np.random.seed(42)
n = 2000

age = np.random.randint(18, 90, n)
bmi = np.round(np.random.normal(27, 6, n), 1)
bmi = np.clip(bmi, 15, 55)
smoking = np.random.choice([0, 1], n, p=[0.65, 0.35])
exercise = np.random.choice([0, 1], n, p=[0.4, 0.6])
family_history = np.random.choice([0, 1], n, p=[0.5, 0.5])
alcohol = np.random.choice([0, 1], n, p=[0.6, 0.4])
diet = np.random.choice([0, 1], n, p=[0.45, 0.55])  # 1 = healthy
bp_systolic = np.random.randint(90, 180, n)
cholesterol = np.random.randint(150, 300, n)
glucose = np.random.randint(70, 200, n)
creatinine = np.round(np.random.normal(1.0, 0.4, n), 2)
creatinine = np.clip(creatinine, 0.5, 5.0)
alt = np.random.randint(7, 100, n)  # liver enzyme

# Disease labels with realistic risk logic
def diabetes_risk(row):
    score = 0
    if row['BMI'] > 30: score += 2
    if row['Age'] > 45: score += 1
    if row['Glucose'] > 140: score += 3
    if row['Family_History']: score += 2
    if not row['Exercise']: score += 1
    if row['Diet'] == 0: score += 1
    return int(score >= 5)

def heart_risk(row):
    score = 0
    if row['Smoking']: score += 2
    if row['Cholesterol'] > 240: score += 2
    if row['BP_Systolic'] > 140: score += 2
    if row['Age'] > 55: score += 1
    if row['BMI'] > 30: score += 1
    if row['Family_History']: score += 1
    return int(score >= 4)

def obesity_risk(row):
    return int(row['BMI'] >= 30)

def hypertension_risk(row):
    score = 0
    if row['BP_Systolic'] > 130: score += 3
    if row['BMI'] > 28: score += 1
    if row['Age'] > 50: score += 1
    if row['Smoking']: score += 1
    if row['Alcohol']: score += 1
    return int(score >= 4)

def kidney_risk(row):
    score = 0
    if row['Creatinine'] > 1.5: score += 3
    if row['Glucose'] > 150: score += 2
    if row['BP_Systolic'] > 140: score += 2
    if row['Age'] > 60: score += 1
    return int(score >= 4)

def liver_risk(row):
    score = 0
    if row['ALT'] > 56: score += 2
    if row['Alcohol']: score += 2
    if row['BMI'] > 30: score += 1
    if row['Age'] > 40: score += 1
    return int(score >= 3)

def stroke_risk(row):
    score = 0
    if row['BP_Systolic'] > 150: score += 3
    if row['Age'] > 65: score += 2
    if row['Smoking']: score += 1
    if row['Cholesterol'] > 250: score += 1
    if row['Family_History']: score += 1
    return int(score >= 4)

def cancer_risk(row):
    score = 0
    if row['Smoking']: score += 2
    if row['Age'] > 50: score += 2
    if row['Family_History']: score += 2
    if row['BMI'] > 30: score += 1
    if row['Alcohol']: score += 1
    return int(score >= 4)

df = pd.DataFrame({
    'Age': age, 'BMI': bmi, 'Smoking': smoking, 'Exercise': exercise,
    'Family_History': family_history, 'Alcohol': alcohol, 'Diet': diet,
    'BP_Systolic': bp_systolic, 'Cholesterol': cholesterol,
    'Glucose': glucose, 'Creatinine': creatinine, 'ALT': alt
})

df['Diabetes'] = df.apply(diabetes_risk, axis=1)
df['Heart_Disease'] = df.apply(heart_risk, axis=1)
df['Obesity'] = df.apply(obesity_risk, axis=1)
df['Hypertension'] = df.apply(hypertension_risk, axis=1)
df['Kidney_Disease'] = df.apply(kidney_risk, axis=1)
df['Liver_Disease'] = df.apply(liver_risk, axis=1)
df['Stroke'] = df.apply(stroke_risk, axis=1)
df['Cancer'] = df.apply(cancer_risk, axis=1)

df.to_csv(os.path.join(os.path.dirname(__file__), 'training_data.csv'), index=False)
print("Dataset generated:", df.shape)
print(df[['Diabetes','Heart_Disease','Obesity','Hypertension','Kidney_Disease','Liver_Disease','Stroke','Cancer']].sum())
