import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import numpy as np

# -------------------------------
# Step 1: TRAINING MODE
# -------------------------------
def train_models(training_file):  # creates and saves the regression model
    # Load dataset
    if training_file.lower().endswith((".xlsx", ".xls")):
        data = pd.read_excel(training_file)
    else:
        data = pd.read_csv(training_file)

    # Clean column names
    data.columns = [col.strip().replace(" ", "_").lower() for col in data.columns]
    print("Cleaned column names:", data.columns.tolist())

    # Remove completely empty columns like 'Unnamed'
    data = data.loc[:, ~data.columns.str.contains('^unnamed')]

    # Keep only the columns we need
    required_cols = ['choke_size', 'whp', 'total_gor', 'oil_rate']
    missing = [col for col in required_cols if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Convert only these to numeric
    for col in required_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    # Drop rows where required data is missing
    before = len(data)
    data = data.dropna(subset=required_cols)
    after = len(data)
    print(f"⚠️ Dropped {before - after} rows due to NaN values")

    # Stage 1: Predict GOR
    X1 = data[['choke_size', 'whp']]
    y1 = data['total_gor']
    gor_model = RandomForestRegressor(n_estimators=200, random_state=42)
    gor_model.fit(X1, y1)

    # Evaluate GOR model
    gor_pred = gor_model.predict(X1)
    gor_r2 = r2_score(y1, gor_pred)
    gor_rmse = np.sqrt(mean_squared_error(y1, gor_pred))
    print(f"📊 GOR Model — R²: {gor_r2:.4f}, RMSE: {gor_rmse:.4f}")

    # Stage 2: Predict Oil Rate
    X2 = data[['choke_size', 'whp', 'total_gor']]
    y2 = data['oil_rate']
    oil_model = RandomForestRegressor(n_estimators=200, random_state=42)
    oil_model.fit(X2, y2)

    # Evaluate Oil Rate model
    oil_pred = oil_model.predict(X2)
    oil_r2 = r2_score(y2, oil_pred)
    oil_rmse = np.sqrt(mean_squared_error(y2, oil_pred))
    print(f"📊 Oil Rate Model — R²: {oil_r2:.4f}, RMSE: {oil_rmse:.4f}")

    # Save
    joblib.dump(gor_model, "gor_predictor.pkl")
    joblib.dump(oil_model, "oil_rate_predictor.pkl")
    print("✅ Models trained and saved.")

# -------------------------------
# Step 2: PREDICTION MODE
# -------------------------------
def predict_from_choke_whp(new_file):
    # Load models
    gor_model = joblib.load("gor_predictor.pkl")
    oil_model = joblib.load("oil_rate_predictor.pkl")

    # Load new dataset (Excel or CSV)
    if new_file.lower().endswith((".xlsx", ".xls")):
        new_data = pd.read_excel(new_file)
    else:
        new_data = pd.read_csv(new_file)

    # Clean column names
    new_data.columns = [col.strip().replace(" ", "_").lower() for col in new_data.columns]
    new_data = new_data.loc[:, ~new_data.columns.str.contains('^unnamed')]

    # Ensure numeric for required columns
    required_cols = ['choke_size', 'whp']
    for col in required_cols:
        new_data[col] = pd.to_numeric(new_data[col], errors='coerce')

    # Drop rows with missing choke or whp
    new_data = new_data.dropna(subset=required_cols)

    # Predict GOR
    predicted_gor = gor_model.predict(new_data[['choke_size', 'whp']])
    new_data['predicted_gor'] = predicted_gor

    # Prepare features for Oil Rate model
    X2_new = new_data[['choke_size', 'whp', 'predicted_gor']].copy()
    X2_new = X2_new.rename(columns={'predicted_gor': 'total_gor'})  # match training name

    # Predict Oil Rate
    predicted_oil = oil_model.predict(X2_new)
    new_data['predicted_oil_rate'] = predicted_oil

    # Save results
    new_data.to_excel("predictions2.xlsx", index=False)
    print("✅ Predictions saved to predictions2.xlsx")

# -------------------------------
# Example usage:
# First, train models with full dataset:
train_models("Data for train model.xlsx")

# Later, predict on new dataset with only Choke_size & WHP:
predict_from_choke_whp("Data2.xlsx")
