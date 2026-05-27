import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# Create models folder
os.makedirs("models", exist_ok=True)

# Load processed dataset
df = pd.read_csv("data/processed/cleaned_housing.csv")

# Features and target
X = df.drop("MedInc", axis=1)

y = df["MedInc"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = AdaBoostRegressor(
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error: {mae}")

print(f"R2 Score: {r2}")

# Save model
joblib.dump(model, "models/adaboost_regressor.pkl")

print("Model saved successfully!")