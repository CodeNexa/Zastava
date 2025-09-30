
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import joblib

def train_classification_model(data_path="../data/sensor_data.csv"):
    df = pd.read_csv(data_path)
    X = df[["temperature","vibration","pressure"]]
    y = df["failure"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X,y)
    joblib.dump(model, "../models/rf_model.joblib")
    print("Classification model saved.")

def train_regression_model(data_path="../data/sensor_data.csv"):
    df = pd.read_csv(data_path)
    X = df[["temperature","vibration","pressure"]]
    y = df["temperature"]  # predicting temperature as regression example
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X,y)
    joblib.dump(model, "../models/rf_regressor.joblib")
    print("Regression model saved.")

if __name__ == "__main__":
    train_classification_model()
    train_regression_model()
