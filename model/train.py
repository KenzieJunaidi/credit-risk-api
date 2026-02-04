import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from joblib import dump

# mlflow
import mlflow
import mlflow.sklearn

data = pd.read_csv('credit.csv')
# print(data.head(5))

x = data.drop(columns=["ID", "default.payment.next.month"])
y = data["default.payment.next.month"]

# Train Test Split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

mlflow.set_experiment("credit-risk")

with mlflow.start_run():
    model = LogisticRegression(max_iter=1000, solver="lbfgs")
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

mlflow.log_param("model_type", "LogisticRegression")
mlflow.log_param("max_iter", 1000)
mlflow.log_param("num_features", x.shape[1])

mlflow.log_metric("accuracy", accuracy)

mlflow.sklearn.log_model(
    sk_model=model,
    artifact_path="model"
)

dump(model, "model.pkl")
print("Model Training Success.")