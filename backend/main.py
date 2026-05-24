from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional
import os, json

from model import load_model, predict, train_and_save
from genetic import parse_genetic_file, summarise

# ── Prevention tips per disease ────────────────────────────────────────────
PREVENTIONS = {
    "Diabetes": {
        "low":      ["Maintain a balanced diet rich in fibre", "Exercise at least 30 mins a day", "Monitor blood sugar annually if family history exists"],
        "moderate": ["Reduce sugar and refined carbs intake", "Increase physical activity to 45 mins daily", "Get HbA1c tested every 6 months", "Maintain a healthy body weight (BMI < 25)"],
        "high":     ["Consult an endocrinologist immediately", "Start a medically supervised diet plan", "Monitor fasting glucose weekly", "Avoid sugary drinks and processed foods entirely", "Consider metformin therapy if advised by doctor"]
    },
    "Heart_Disease": {
        "low":      ["Eat a heart-healthy diet (low sodium, low saturated fat)", "Exercise regularly", "Avoid smoking"],
        "moderate": ["Monitor blood pressure and cholesterol every 3 months", "Reduce alcohol consumption", "Manage stress through yoga or meditation", "Eat more omega-3 rich foods like fish and flaxseed"],
        "high":     ["Consult a cardiologist immediately", "Get an ECG and echocardiogram done", "Take prescribed statins or blood pressure medication", "Quit smoking immediately", "Follow a strict cardiac diet — no fried or processed food"]
    },
    "Obesity": {
        "low":      ["Maintain current healthy weight", "Keep BMI below 25", "Eat whole foods and avoid ultra-processed snacks"],
        "moderate": ["Set a calorie deficit goal with a nutritionist", "Increase daily steps to 10,000", "Avoid late-night eating", "Cut out sugary beverages"],
        "high":     ["Consult a bariatric specialist", "Start a medically supervised weight loss programme", "Consider behavioural therapy for eating habits", "Avoid all refined carbs and trans fats", "Track daily calorie intake strictly"]
    },
    "Hypertension": {
        "low":      ["Reduce salt intake to less than 5g per day", "Exercise regularly", "Avoid stress"],
        "moderate": ["Monitor blood pressure at home twice daily", "Follow DASH diet (fruits, vegetables, low-fat dairy)", "Limit caffeine and alcohol", "Practise deep breathing exercises daily"],
        "high":     ["Consult a doctor for antihypertensive medication", "Strictly limit sodium to 1.5g per day", "Avoid all stimulants including caffeine", "Get kidney function tests done", "Monitor BP every day and maintain a log"]
    },
    "Kidney_Disease": {
        "low":      ["Stay well hydrated — drink 2-3 litres of water daily", "Avoid excess painkillers like NSAIDs", "Keep blood sugar and BP under control"],
        "moderate": ["Get creatinine and GFR tested every 3 months", "Reduce protein intake if advised", "Avoid nephrotoxic medications", "Control diabetes and hypertension strictly"],
        "high":     ["Consult a nephrologist immediately", "Follow a renal diet — low potassium, low phosphorus", "Monitor creatinine weekly", "Avoid all OTC painkillers", "Discuss dialysis preparedness with your doctor"]
    },
    "Liver_Disease": {
        "low":      ["Avoid excessive alcohol", "Maintain a healthy weight", "Get vaccinated for Hepatitis A and B"],
        "moderate": ["Stop alcohol consumption completely", "Get liver function tests (LFT) every 6 months", "Avoid fatty and fried foods", "Exercise regularly to reduce liver fat"],
        "high":     ["Consult a hepatologist immediately", "Get an ultrasound and liver biopsy if advised", "Stop all alcohol immediately", "Avoid all hepatotoxic drugs including paracetamol overuse", "Follow a strict low-fat liver-friendly diet"]
    },
    "Stroke": {
        "low":      ["Control blood pressure regularly", "Avoid smoking", "Exercise and maintain healthy cholesterol"],
        "moderate": ["Get a carotid artery ultrasound done", "Monitor blood pressure daily", "Take aspirin only if advised by doctor", "Manage atrial fibrillation if present"],
        "high":     ["Consult a neurologist immediately", "Get an MRI or CT scan of the brain", "Control hypertension aggressively", "Quit smoking immediately", "Watch for warning signs — sudden numbness, vision loss, severe headache"]
    },
    "Cancer": {
        "low":      ["Avoid tobacco in all forms", "Eat antioxidant-rich foods — berries, leafy greens", "Get regular cancer screening as per age guidelines"],
        "moderate": ["Schedule regular screening — colonoscopy, mammogram, PSA test", "Avoid prolonged sun exposure without SPF", "Reduce alcohol intake", "Maintain healthy weight"],
        "high":     ["Consult an oncologist for detailed screening", "Get genetic counselling if family history is strong", "Quit smoking and alcohol completely", "Get tumour marker blood tests done", "Follow up every 3 months with specialist"]
    }
}

def get_preventions(disease: str, risk_level: str) -> list:
    level_key = risk_level.lower()
    return PREVENTIONS.get(disease, {}).get(level_key, [])


# ── App setup ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Chronic Disease Risk Predictor API",
    description="Predicts risk of 8 chronic diseases using ML + optional genetic data.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

print("Loading model...")
model = load_model()
print("Model ready.")


# ── Schemas ────────────────────────────────────────────────────────────────
class UserInput(BaseModel):
    Age:            int   = Field(..., ge=1,   le=120)
    BMI:            float = Field(..., ge=10,  le=70)
    Smoking:        int   = Field(..., ge=0,   le=1)
    Exercise:       int   = Field(..., ge=0,   le=1)
    Family_History: int   = Field(..., ge=0,   le=1)
    Alcohol:        int   = Field(..., ge=0,   le=1)
    Diet:           int   = Field(..., ge=0,   le=1)
    BP_Systolic:    int   = Field(..., ge=60,  le=250)
    Cholesterol:    int   = Field(..., ge=100, le=400)
    Glucose:        int   = Field(..., ge=50,  le=400)
    Creatinine:     float = Field(..., ge=0.3, le=15.0)
    ALT:            int   = Field(..., ge=1,   le=500)


# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/health")
async def health():
    return {"status": "ok", "model": "loaded"}


@app.post("/predict")
async def predict_risk(user: UserInput):
    try:
        results = predict(model, user.dict())
        # Add preventions to each disease result
        for disease, val in results.items():
            val["preventions"] = get_preventions(disease, val["risk_level"])
        return {"success": True, "predictions": results, "genetic_summary": None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-with-genetics")
async def predict_with_genetics(
    data: str = Form(...),
    genetic_file: UploadFile = File(...)
):
    try:
        user_dict = json.loads(data)
        user = UserInput(**user_dict)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid user data: {e}")

    try:
        raw = await genetic_file.read()
        content = raw.decode("utf-8", errors="ignore")
        genetic_modifiers = parse_genetic_file(genetic_file.filename, content)
        genetic_summary   = summarise(genetic_modifiers)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse genetic file: {e}")

    try:
        results = predict(model, user.dict(), genetic_modifiers)
        for disease, val in results.items():
            val["preventions"] = get_preventions(disease, val["risk_level"])
        return {"success": True, "predictions": results, "genetic_summary": genetic_summary}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrain")
async def retrain():
    global model
    try:
        model = train_and_save()
        return {"success": True, "message": "Model retrained successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/snp-list")
async def snp_list():
    from genetic import SNP_RISK_MAP
    return {"snps": list(SNP_RISK_MAP.keys()), "count": len(SNP_RISK_MAP)}