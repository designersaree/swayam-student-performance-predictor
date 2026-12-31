import pandas as pd
import numpy as np

np.random.seed(42)

n = 500

hours = np.random.uniform(1, 10, n).round(1)
attendance = np.random.randint(50, 101, n)
previous = np.random.randint(30, 96, n)
mock = np.random.randint(25, 96, n)

final_marks = (
    hours * 2
    + attendance * 0.15
    + previous * 0.25
    + mock * 0.45
    + np.random.normal(0, 5, n)
)

final_marks = np.clip(final_marks, 0, 100).round(1)

df = pd.DataFrame({
    "Student_ID": range(1, n + 1),
    "Study_Hours": hours,
    "Attendance": attendance,
    "Previous_Marks": previous,
    "Mock_Test_Marks": mock,
    "Final_Marks": final_marks
})

df.to_csv("students.csv", index=False)

print("Dataset created successfully!")
print("Total Students:", len(df))
print(df.head())