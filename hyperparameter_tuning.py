import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    GridSearchCV,
    train_test_split,
    KFold
)
from sklearn.metrics import r2_score, mean_absolute_error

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

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Random Forest
model = RandomForestRegressor(
    random_state=42
)

# Hyperparameters
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2]
}

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Grid Search
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)

# Train
grid_search.fit(X_train, y_train)

# Best parameters
print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation R2:")
print(round(grid_search.best_score_, 4))

# Optimized model
best_model = grid_search.best_estimator_

prediction = best_model.predict(X_test)

print("\nTest R2 Score:")
print(round(r2_score(y_test, prediction), 4))

print("\nMean Absolute Error:")
print(round(mean_absolute_error(y_test, prediction), 4))

# Save grid search results
results = pd.DataFrame(grid_search.cv_results_)

results.to_csv("tuning_results.csv", index=False)