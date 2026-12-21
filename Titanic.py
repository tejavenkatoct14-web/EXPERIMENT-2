import time
import numpy as np
import pandas as pd

# 1. Load Titanic Dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

# 2. Inspect Dataset
print("Dataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isna().sum())

print("\nDuplicates:", df.duplicated().sum())

# 3. Clean Dataset
df = df.drop_duplicates()

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = df.drop(columns="Cabin")

df["Pclass"] = df["Pclass"].astype("category")

df["Sex"] = df["Sex"].astype("category")

# 4. Filter, Sort, Group

# Filter First-Class Women
women_first = df[(df["Sex"] == "female") & (df["Pclass"] == 1)]

print("\nFirst-Class Women:", len(women_first))

# Sort Passengers by Fare
print("\nTop 5 Highest Fares:")
print(df.sort_values("Fare", ascending=False)[["Name", "Fare"]].head())

# Survival Rate by Pclass and Sex
print("\nSurvival Rate by Pclass and Sex:")
print(df.groupby(["Pclass", "Sex"], observed=True)["Survived"].mean().round(2))

# Fare Statistics by Pclass
print("\nFare Statistics by Pclass:")
print(df.groupby("Pclass", observed=True)["Fare"].agg(["mean", "max"]).round(2))

# 5. NumPy vs Python Loop
# Add 10% tax to 1,000,000 fares

fares = np.tile(df["Fare"].to_numpy(), 1200)[:1_000_000]

# Python Loop
start = time.perf_counter()

loop_result = [f * 1.1 for f in fares.tolist()]

loop_time = time.perf_counter() - start

# NumPy Calculation
start = time.perf_counter()

numpy_result = fares * 1.1

numpy_time = time.perf_counter() - start

# Display Execution Time
print("\nPerformance Comparison:")

print(
    f"Loop: {loop_time:.4f}s | "
    f"NumPy: {numpy_time:.4f}s | "
    f"{loop_time / numpy_time:.0f}x faster"
)