import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

data = {
    "Patient_ID": [1, 2, 3, 4, 5],
    "Glucose": [90, np.nan, 7.2, 400, 5.8],
    "Glucose_Unit": ["mg/dL", "mg/dL", "mmol/L", "mg/dL", "mmol/L"],
    "Cholesterol": [180, 6.5, 250, np.nan, 190],
    "Chol_Unit": ["mg/dL", "mmol/L", "mg/dL", "mg/dL", "mg/dL"]
}

df = pd.DataFrame(data)

def convert_glucose(value, unit):
    if pd.isna(value):
        return np.nan
    return value / 18 if unit == "mg/dL" else value

def convert_cholesterol(value, unit):
    if pd.isna(value):
        return np.nan
    return value / 38.67 if unit == "mg/dL" else value

df["Glucose_mmol"] = df.apply(
    lambda x: convert_glucose(x["Glucose"], x["Glucose_Unit"]), axis=1
)
df["Cholesterol_mmol"] = df.apply(
    lambda x: convert_cholesterol(x["Cholesterol"], x["Chol_Unit"]), axis=1
)

df["Glucose_mmol"].fillna(df["Glucose_mmol"].mean(), inplace=True)
df["Cholesterol_mmol"].fillna(df["Cholesterol_mmol"].mean(), inplace=True)

def handle_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return np.clip(series, lower, upper)

df["Glucose_mmol"] = handle_outliers(df["Glucose_mmol"])
df["Cholesterol_mmol"] = handle_outliers(df["Cholesterol_mmol"])

scaler = MinMaxScaler()
df[["Glucose_Normalized", "Cholesterol_Normalized"]] = scaler.fit_transform(
    df[["Glucose_mmol", "Cholesterol_mmol"]]
)

print(df[[
    "Patient_ID",
    "Glucose_mmol",
    "Cholesterol_mmol",
    "Glucose_Normalized",
    "Cholesterol_Normalized"
]])