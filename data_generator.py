
import numpy as np
import pandas as pd

def generate_sensor_data(n_samples=1000):
    np.random.seed(42)
    df = pd.DataFrame({
        "temperature": np.random.normal(75, 10, n_samples),
        "vibration": np.random.normal(0.5, 0.1, n_samples),
        "pressure": np.random.normal(30, 5, n_samples),
        "failure": np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    })
    return df

if __name__ == "__main__":
    data = generate_sensor_data()
    data.to_csv("../data/sensor_data.csv", index=False)
    print("Sample data generated at ../data/sensor_data.csv")
