import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Clean Dataset
df = pd.read_csv("cleaned_students.csv")

sns.set_theme(style="whitegrid")

# Create 4 Charts
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Chart 1: Histogram
sns.histplot(
    data=df,
    x="Final_Marks",
    bins=20,
    kde=True,
    color="blue",
    ax=axes[0, 0]
)

axes[0, 0].set_title("Final Marks Distribution")

# Chart 2: Scatter Plot
sns.regplot(
    data=df,
    x="Study_Hours",
    y="Final_Marks",
    ax=axes[0, 1],
    scatter_kws={"alpha": 0.5},
    line_kws={"color": "red"}
)

axes[0, 1].set_title("Study Hours vs Final Marks")

# Chart 3: Box Plot
sns.boxplot(
    data=df[
        ["Previous_Marks", "Mock_Test_Marks", "Final_Marks"]
    ],
    ax=axes[1, 0]
)

axes[1, 0].set_title("Marks Comparison")
axes[1, 0].tick_params(axis="x", rotation=15)

# Chart 4: Bar Chart
average = df[
    ["Previous_Marks", "Mock_Test_Marks", "Final_Marks"]
].mean()

average.plot(
    kind="bar",
    color=["orange", "green", "blue"],
    ax=axes[1, 1],
    rot=15
)

axes[1, 1].set_title("Average Marks")
axes[1, 1].set_ylabel("Marks")

# Main Title
fig.suptitle(
    "SWAYAM - Student Performance Dashboard",
    fontsize=18
)

plt.tight_layout()

# Save Dashboard
plt.savefig("student_dashboard.png", dpi=300)

plt.show()

print("Dashboard saved successfully!")