import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
df = pd.read_csv("cleaned_students.csv")

# Input features
X = df[
    [
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Mock_Test_Marks"
    ]
]

# Target variable
y = df["Final_Marks"]

# Training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Students:", len(X_train))
print("Testing Students:", len(X_test))

# Create three models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []

# Train and evaluate models
for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    mae = mean_absolute_error(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, prediction)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

# Create comparison table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2 Score",
    ascending=False
)

print("\nModel Comparison:")
print(results_df.round(4).to_string(index=False))

print("\nBest Model on Test Data:")
print(results_df.iloc[0]["Model"])

# Save comparison results
results_df.to_csv("model_comparison.csv", index=False)

print("\nModel comparison saved successfully!")
import joblib

# Select best model
best_model_name = results_df.iloc[0]["Model"]

best_model = models[best_model_name]

# Retrain on complete dataset
best_model.fit(X, y)

# Save model
joblib.dump(best_model, "model.pkl")

print("\nBest model saved successfully!")