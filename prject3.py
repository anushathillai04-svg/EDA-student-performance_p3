import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("student_performance.csv")

# Display dataset
print("Student Performance Dataset:")
print(df)

# Dataset information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values
df = df.dropna()

print("\nDataset after removing missing values:")
print(df)

# Department-wise average marks
print("\nDepartment-wise Average Marks:")
print(df.groupby("Department")["Marks"].mean())

# Correlation between numerical columns
print("\nCorrelation:")
print(df.select_dtypes(include="number").corr())
# Department-wise Average Marks

dept_marks = df.groupby("Department")["Marks"].mean()

plt.bar(dept_marks.index, dept_marks.values)

plt.xlabel("Department")
plt.ylabel("Average Marks")
plt.title("Department-wise Average Marks")

plt.show()
# Study Hours vs Marks

plt.scatter(df["StudyHours"], df["Marks"])

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")

plt.show()
# Attendance vs Marks

plt.scatter(df["Attendance"], df["Marks"])

plt.xlabel("Attendance")
plt.ylabel("Marks")
plt.title("Attendance vs Marks")

plt.show()
# Assignment Score vs Marks

plt.scatter(df["AssignmentScore"], df["Marks"])

plt.xlabel("Assignment Score")
plt.ylabel("Marks")
plt.title("Assignment Score vs Marks")

plt.show()
# Correlation Heatmap

corr = df.select_dtypes(include="number").corr()

plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar()

plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)

plt.title("Student Performance Correlation Heatmap")

plt.tight_layout()
plt.show()