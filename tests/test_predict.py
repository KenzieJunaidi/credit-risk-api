from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_predict_success():
    payload = {
        "features": [
            320000, # Limit Bal
            1, # Gender (1=male, 2=female)
            2, # Education (1=graduate school, 2=university, 3=high school, 4=others, 5=unknown, 6=unknown)
            2, # Marriage (1=married, 2=single, 3=others)
            29, # Age
            2, 2, 2, 2, 2, 2, # PAY_1 - PAY_6 / Repayment Status (-1=pay duly, 1=one month delay, 2=two month delay, ect.)
            58267, 59246, 60184, 58622, 62307, 63526, # BILL_AMT1 - BILL_AMT6
            2500, 2500, 0, 4800, 2400, 1600, # PAY_AMT1 - PAY_AMT6
        ]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200 # Success Code
    assert "prediction" in response.json()

def test_predict_missing_features():
    payload = {}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422 # FastAPI Validation Error Code

def test_predict_less_feature_count():
    payload = {
        "features": [
            1, 2, 3
        ]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 400

def test_predict_over_feature_count():
    payload = {
        "features": [
            320000,
            1,
            1, 
            2,
            2,
            29,
            2, 2, 2, 2, 2, 2,
            58267, 59246, 60184, 58622, 62307, 63526,
            2500, 2500, 0, 4800, 2400, 1600,
        ]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 400

def test_predict_non_numeric_value():
    payload = {
        "features": [
            140000,"Female","High School","Married",28,0,0,2,0,0,0,11285,14096,12108,12211,11793,3719,3329,0,432,1000,1000,1000
        ]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

def test_predict_invalid_value():
    payload = {
        "features": [
            14000,5,10,10,28,0,0,2,0,0,0,11285,14096,12108,12211,11793,3719,3329,0,432,1000,1000,1000
        ]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 400

def test_predict_null_value():
    payload = {
        "features": [
            None,2,3,1,28,0,0,2,0,0,0,11285,14096,12108,12211,11793,3719,3329,0,432,1000,1000,1000
        ]
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

# python -m pytest