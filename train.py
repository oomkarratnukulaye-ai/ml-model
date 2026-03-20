import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# Example dataset (Age vs Salary)
age = np.array([22, 25, 30, 35, 40, 45, 50]).reshape(-1, 1)
salary = np.array([20000, 25000, 40000, 50000, 65000, 80000, 90000])

model = LinearRegression()
model.fit(age, salary)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved!")
