import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("students.csv")

# First 5 Rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset Size
print("\nDataset Shape:")
print(df.shape)

# Column Information
print("\nDataset Information:")
df.info()

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Data Cleaning
df = df.drop_duplicates()
df = df.dropna()

# Save Clean Dataset
df.to_csv("cleaned_students.csv", index=False)

print("\nCleaned Dataset Saved!")

# Correlation
correlation = df.drop(columns=["Student_ID"]).corr()

print("\nCorrelation Matrix:")
print(correlation)

# Heatmap
plt.figure(figsize=(10, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Student Performance Correlation")
plt.tight_layout()
plt.show()