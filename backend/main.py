from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional
import os, json

from model import load_model, predict, train_and_save
from genetic import parse_genetic_file, summarise

# ── Bootstrap ──────────────────────────────────────────────────────────────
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

# Serve frontend static files
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Load (or train) model at startup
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
    Diet:           int   = Field(..., ge=0,   le=1)   # 1 = healthy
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
    """Predict risk without genetic data."""
    try:
        results = predict(model, user.dict())
        return {"success": True, "predictions": results, "genetic_summary": None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-with-genetics")
async def predict_with_genetics(
    data: str = Form(...),           # JSON string of UserInput
    genetic_file: UploadFile = File(...)
):
    """Predict risk combining clinical inputs + genetic file (CSV or VCF)."""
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
        return {
            "success": True,
            "predictions": results,
            "genetic_summary": genetic_summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrain")
async def retrain():
    """Retrain the model (useful after updating training data)."""
    global model
    try:
        model = train_and_save()
        return {"success": True, "message": "Model retrained successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/snp-list")
async def snp_list():
    """Return the list of SNPs the system recognises."""
    from genetic import SNP_RISK_MAP
    return {"snps": list(SNP_RISK_MAP.keys()), "count": len(SNP_RISK_MAP)}
