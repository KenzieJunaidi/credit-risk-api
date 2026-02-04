import random
from locust import HttpUser, task, between

class CreditRiskUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def predict_stress_test(self):
        
        payload = {
            "features": [
                random.randint(10000, 500000),
                random.choice([1, 2]),
                random.choice([1, 2, 3, 4, 5, 6]),
                random.choice([1, 2, 3]),
                random.randint(21, 70),

                *[random.randint(-1, 8) for _ in range(6)],
                *[random.randint(0, 200000) for _ in range(6)],
                *[random.randint(0, 50000) for _ in range(6)],
            ]
        }

        self.client.post("/predict", json=payload)

# locust -f locust/locustfile.py --host http://localhost:8000
