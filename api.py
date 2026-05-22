"""
FastAPI Backend - Student Performance ML Project
Run: uvicorn api:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "cleaned_student.csv"
MODEL_PATH = "student_model.pkl"

app = FastAPI(
    title="Student Performance ML API",
    description="FastAPI backend for student grade prediction using cleaned_student.csv",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Pydantic Schemas
# -----------------------------
class StudentInput(BaseModel):
    school: str = "GP"
    sex: str = "F"
    age: int = Field(16, ge=10, le=25)
    address: str = "U"
    famsize: str = "GT3"
    Pstatus: str = "T"
    Medu: int = Field(2, ge=0, le=4)
    Fedu: int = Field(2, ge=0, le=4)
    Mjob: str = "other"
    Fjob: str = "other"
    reason: str = "course"
    guardian: str = "mother"
    traveltime: int = Field(1, ge=1, le=4)
    studytime: int = Field(2, ge=1, le=4)
    failures: int = Field(0, ge=0, le=4)
    schoolsup: str = "no"
    famsup: str = "yes"
    paid: str = "no"
    activities: str = "yes"
    nursery: str = "yes"
    higher: str = "yes"
    internet: str = "yes"
    romantic: str = "no"
    famrel: int = Field(4, ge=1, le=5)
    freetime: int = Field(3, ge=1, le=5)
    goout: int = Field(3, ge=1, le=5)
    Dalc: int = Field(1, ge=1, le=5)
    Walc: int = Field(1, ge=1, le=5)
    health: int = Field(3, ge=1, le=5)
    absences: int = Field(4, ge=0, le=100)
    G1: int = Field(10, ge=0, le=20)
    G2: int = Field(10, ge=0, le=20)


class BatchStudentInput(BaseModel):
    students: List[StudentInput]


class TrainRequest(BaseModel):
    target: str = Field("G3", description="Target column name")
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    random_state: int = 42
    task: str = Field("regression", description="regression or classification")


# -----------------------------
# Helper Functions
# -----------------------------
def load_data() -> pd.DataFrame:
    try:
        return pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="cleaned_student.csv not found")


def grade_status(score: float) -> str:
    if score >= 15:
        return "Excellent"
    if score >= 10:
        return "Pass"
    return "Fail"


def create_pipeline(df: pd.DataFrame, target: str, task: str):
    X = df.drop(columns=[target])
    y = df[target]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )

    if task == "classification":
        model = RandomForestClassifier(n_estimators=120, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=120, random_state=42)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    return pipeline, X, y


def train_and_save(target: str = "G3", test_size: float = 0.2, random_state: int = 42, task: str = "regression") -> Dict[str, Any]:
    df = load_data()
    if target not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{target}' not found")
    if task not in ["regression", "classification"]:
        raise HTTPException(status_code=400, detail="task must be regression or classification")

    pipeline, X, y = create_pipeline(df, target, task)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    if task == "classification":
        metrics = {"accuracy": round(float(accuracy_score(y_test, predictions)), 4)}
    else:
        metrics = {
            "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
            "r2_score": round(float(r2_score(y_test, predictions)), 4),
        }

    joblib.dump(
        {
            "pipeline": pipeline,
            "target": target,
            "task": task,
            "features": X.columns.tolist(),
            "metrics": metrics,
        },
        MODEL_PATH,
    )
    return {
        "message": "Model trained and saved successfully",
        "rows": len(df),
        "target": target,
        "task": task,
        "metrics": metrics,
        "features": X.columns.tolist(),
    }


def load_model() -> Dict[str, Any]:
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        return train_and_return_model()


def train_and_return_model() -> Dict[str, Any]:
    train_and_save()
    return joblib.load(MODEL_PATH)


# -----------------------------
# GET APIs
# -----------------------------
@app.get("/")
def home():
    return {
        "message": "Student Performance FastAPI backend is running",
        "docs": "http://127.0.0.1:8000/docs",
    }


@app.get("/health")
def health_check():
    return {"status": "OK", "backend": "FastAPI", "model_file": MODEL_PATH}


@app.get("/dataset/info")
def dataset_info():
    df = load_data()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "missing_values": df.isnull().sum().to_dict(),
    }


@app.get("/dataset/head")
def dataset_head(rows: int = Query(5, ge=1, le=50)):
    df = load_data()
    return df.head(rows).to_dict(orient="records")


@app.get("/dataset/stats")
def dataset_stats():
    df = load_data()
    return df.describe(include="all").replace({np.nan: None}).to_dict()


@app.get("/model/metrics")
def model_metrics():
    model_data = load_model()
    return {
        "target": model_data["target"],
        "task": model_data["task"],
        "metrics": model_data["metrics"],
        "features": model_data["features"],
    }


# -----------------------------
# POST APIs
# -----------------------------
@app.post("/model/train")
def train_model(request: TrainRequest):
    return train_and_save(
        target=request.target,
        test_size=request.test_size,
        random_state=request.random_state,
        task=request.task,
    )


@app.post("/predict")
def predict_student(data: StudentInput):
    model_data = load_model()
    pipeline = model_data["pipeline"]
    features = model_data["features"]

    input_df = pd.DataFrame([data.model_dump()])
    input_df = input_df[features]
    prediction = float(pipeline.predict(input_df)[0])
    prediction = max(0, min(20, prediction))

    return {
        "predicted_G3": round(prediction, 2),
        "status": grade_status(prediction),
        "message": f"Predicted final grade is {round(prediction, 2)} out of 20",
    }


@app.post("/predict/batch")
def batch_predict(payload: BatchStudentInput):
    model_data = load_model()
    pipeline = model_data["pipeline"]
    features = model_data["features"]

    input_df = pd.DataFrame([student.model_dump() for student in payload.students])
    input_df = input_df[features]
    predictions = pipeline.predict(input_df)

    results = []
    for i, pred in enumerate(predictions):
        pred = float(max(0, min(20, pred)))
        results.append({
            "student_no": i + 1,
            "predicted_G3": round(pred, 2),
            "status": grade_status(pred),
        })
    return {"count": len(results), "results": results}


@app.post("/student/analyze")
def analyze_student(data: StudentInput):
    risk_points = 0
    reasons = []

    if data.failures > 0:
        risk_points += 2
        reasons.append("Previous failures found")
    if data.studytime <= 1:
        risk_points += 1
        reasons.append("Low study time")
    if data.absences > 10:
        risk_points += 1
        reasons.append("High absences")
    if data.G1 < 10 or data.G2 < 10:
        risk_points += 2
        reasons.append("Low previous grades")
    if data.internet == "no":
        risk_points += 1
        reasons.append("No internet access")

    if risk_points >= 4:
        level = "High Risk"
    elif risk_points >= 2:
        level = "Medium Risk"
    else:
        level = "Low Risk"

    return {
        "risk_level": level,
        "risk_points": risk_points,
        "reasons": reasons if reasons else ["Student profile looks good"],
        "suggestion": "Increase study time, reduce absences, and focus on weak subjects",
    }
