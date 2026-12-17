from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pathlib import Path
import pandas as pd
import joblib

app = FastAPI(title="Fashion Return Prediction API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the saved pipeline once
model_path = Path(__file__).parent / "fashion_return_model.pkl"
model = joblib.load(model_path)

# Get valid categories from the trained encoder
nominal_columns = [
    "category", "fabric", "marketplace_region", "device", "fit_type"
]
encoder = model.named_steps["preprocessor"].named_transformers_["ohe"]
allowed_categories = {
    column: values.tolist()
    for column, values in zip(nominal_columns, encoder.categories_)
}

# Define the input structure
class OrderInput(BaseModel):
    price_usd: float = Field(gt=0)
    discount_pct: float = Field(ge=0, le=100)
    size_mismatch: float
    customer_prior_orders: int = Field(ge=0)
    customer_prior_return_rate: float = Field(ge=0)
    avg_review_rating: float = Field(ge=0, le=5)
    num_reviews: int = Field(ge=0)
    days_to_delivery: int = Field(ge=0)
    category: str
    fabric: str
    marketplace_region: str
    device: str
    fit_type: str
    ordered_multiple_sizes: int = Field(ge=0, le=1)
    reviews_read: int = Field(ge=0, le=1)
    size_chart_viewed: int = Field(ge=0, le=1)
    model_shown: int = Field(ge=0, le=1)
    return_shipping_free: int = Field(ge=0, le=1)
    is_gift: int = Field(ge=0, le=1)

# Home endpoint
@app.get("/")
def home():
    return {"message": "Welcome to Fashion Return Prediction API",
            "documentation": "/docs"}

# Web UI endpoint
@app.get("/ui")
def ui():
    return FileResponse(Path(__file__).parent / "index.html")

# Health check endpoint
@app.get("/health")
def health():
    return {"status": "running", "model_loaded": True}

# Display valid categories
@app.get("/categories")
def categories():
    return allowed_categories

# Prediction endpoint
@app.post("/predict")
def predict_return(order: OrderInput):
    input_data = order.model_dump()

    for column, valid_values in allowed_categories.items():
        if input_data[column] not in valid_values:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid {column}. Allowed values: {valid_values}"
            )

    input_df = pd.DataFrame([input_data])
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    probability_by_class = {
        int(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }

    if prediction == 1:
        result = "Likely to Return"
    else:
        result = "Unlikely to Return"

    return {
        "prediction": prediction,
        "result": result,
        "return_probability": round(probability_by_class[1] * 100, 2),
        "no_return_probability": round(probability_by_class[0] * 100, 2)
    }