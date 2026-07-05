import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pickle


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "electricity_bill_dataset.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)

    # Show dataset info (optional)
    print("\n=== DATASET COLUMNS ===")
    print(df.columns)
    print("=======================\n")

    print(df.head())

    # ✅ USE CORRECT FEATURES (from your dataset)
    features = ['Fan', 'Refrigerator', 'AirConditioner', 'MonthlyHours', 'TariffRate']

    X = df[features]
    y = df['ElectricityBill']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model training
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

    # Save model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Model saved successfully!")


if __name__ == "__main__":
    main()