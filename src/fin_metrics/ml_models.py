import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestRegressor

def train_prediction_model(df: pl.DataFrame, features: list[str], target: str) -> tuple:
    """
    Splits data chronologically and trains a Random Forest predictive regressor.
    
    Args:
        df: Feature-engineered Polars DataFrame.
        features: List of column strings to use as inputs.
        target: Column string mapping to the predictive target.
    """
    print(f" Preparing matrices for target: '{target}'...")
    
    X = df.select(features).to_numpy()
    y = df.select(target).to_numpy().ravel()
    
    # 80/20 sequential train/test split to protect temporal integrity
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f" Training Ensemble Regressor (Train size: {len(X_train)}, Test size: {len(X_test)})...")
    model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # Calculate out-of-sample performance
    r2_score = model.score(X_test, y_test)
    print(f" Model training complete. Out-of-sample R² evaluation score: {r2_score:.6f}")
    
    return model, X_train, X_test