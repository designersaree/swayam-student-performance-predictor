import pandas as pd

from sklearn.model_selection import KFold, cross_val_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("cleaned_students.csv")

# Features
X = df[
    [
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Mock_Test_Marks"
    ]
]

# Target
y = df["Final_Marks"]

# Create models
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

# Create 5 folds
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

# Cross-validation
for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="r2"
    )

    print("\nModel:", name)
    print("Fold Scores:", scores.round(4))
    print("Average R2:", round(scores.mean(), 4))
    print("Standard Deviation:", round(scores.std(), 4))

    results.append({
        "Model": name,
        "Average R2": scores.mean(),
        "Standard Deviation": scores.std()
    })

# Comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Average R2",
    ascending=False
)

print("\nCross Validation Comparison:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "cross_validation_results.csv",
    index=False
)