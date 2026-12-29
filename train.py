import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

CSV_FILE = "housing.csv"
TARGET = "price"  # the column you want to predict

if not os.path.exists(CSV_FILE):
    print("housing.csv not found, creating made-up sample data")
    rng = np.random.default_rng(42)
    n = 300
    area = rng.integers(500, 3000, n)
    bedrooms = rng.integers(1, 5, n)
    age = rng.integers(0, 30, n)
    city = rng.choice(["Pune", "Mumbai", "Nagpur"], n)
    extra = pd.Series(city).map({"Pune": 1500000, "Mumbai": 5000000, "Nagpur": 0})
    price = 5000 * area + 400000 * bedrooms - 50000 * age + extra + rng.normal(0, 500000, n)
    sample = pd.DataFrame({"area_sqft": area.astype(float), "bedrooms": bedrooms,
                           "age_years": age, "city": city, "price": price.round()})
    sample.loc[rng.choice(n, 15, replace=False), "area_sqft"] = np.nan
    sample.to_csv(CSV_FILE, index=False)

df = pd.read_csv(CSV_FILE)
df.columns = df.columns.str.strip().str.lower()
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])  # rows without a price can't be used

X = df.drop(columns=[TARGET])
y = df[TARGET]
numbers = X.select_dtypes(include="number").columns.tolist()
categories = [c for c in X.columns if c not in numbers]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Missing values: numbers get the median, text gets the most common value
prepare = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numbers),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), categories),
])
model = make_pipeline(prepare, LinearRegression())
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"R2 score: {r2_score(y_test, pred):.2f}")
print(f"Average error: {mean_absolute_error(y_test, pred):,.0f}")

# Save the model and the details the app needs to build its input boxes
joblib.dump({
    "model": model,
    "columns": X.columns.tolist(),
    "numbers": {c: float(X[c].median()) for c in numbers},
    "categories": {c: sorted(X[c].dropna().unique().tolist()) for c in categories},
}, "model.joblib")
print("Saved model.joblib")
baseline = np.full(len(y_test), y_train.median())
print(f"Baseline MAE: {mean_absolute_error(y_test, baseline):,.0f}")
print(f"Model MAE: {mean_absolute_error(y_test, pred):,.0f}")