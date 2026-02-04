import numpy as np

from joblib import load
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from .database import engine, Base, SessionLocal
from .models import Prediction

model = load("model/model.pkl")

app = FastAPI(title="Credit Risk Prediction API")

class CreditInput(BaseModel):
    features: list[float]

# Create Table (Database) if Not Exist
@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)

@app.post("/predict")
def predict(data: CreditInput):
    db: Session = SessionLocal()

    EXPECTED_FEATURES_COUNT = 23

    if len(data.features) != EXPECTED_FEATURES_COUNT:
        raise HTTPException(status_code=400, detail=f"Expected {EXPECTED_FEATURES_COUNT}, Got {len(data.features)}")
    
    # Invalid Values
    VALID_GENDER = [1, 2]
    VALID_EDU = [1, 2, 3, 4, 5, 6]
    VALID_MARITAL = [1, 2, 3]

    if data.features[1] not in VALID_GENDER:
        raise HTTPException(status_code=400, detail="Invalid Feature Value (Gender)!")
    
    if data.features[2] not in VALID_EDU:
        raise HTTPException(status_code=400, detail="Invalid Feature Value (Education)!")
    
    if data.features[3] not in VALID_MARITAL:
        raise HTTPException(status_code=400, detail="Invalid Feature Value (Marital Status)!")

    x = np.array(data.features).reshape(1, -1)
    prediction = model.predict(x)[0]

    record = Prediction(
        gender=data.features[1],
        age=data.features[4],
        limit_bal=data.features[0],
        prediction=int(prediction)
    )

    decision = "Approved" if int(prediction) == 0 else "Rejected"

    db.add(record)
    db.commit()
    db.refresh(record)
    db.close()

    return {
        "prediction": int(prediction),
        "decision": decision,
        "id": record.id
    }