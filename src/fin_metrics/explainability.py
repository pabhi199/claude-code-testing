import numpy as np
import shap

def evaluate_indicator_efficacy(model, X_train: np.ndarray, feature_names: list[str]):
    """
    Applies TreeSHAP values to map out feature importance dynamics.
    
    Args:
        model: Trained tree ensemble model.
        X_train: Training feature matrix.
        feature_names: List of column string names mapping to matrix columns.
    """
    print(" Initializing TreeSHAP Explainer Pipeline...")
    explainer = shap.TreeExplainer(model)
    
    # Sample down tracking constraints for efficient throughput computation
    sample_size = min(300, len(X_train))
    X_sample = X_train[:sample_size]
    
    shap_values = explainer.shap_values(X_sample)
    
    # Calculate global structural importance weight (Mean Absolute SHAP Value)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    print("\n=============================================")
    print("   FEATURE ATTRIBUTION RANKING (SHAP VALUES)  ")
    print("=============================================")
    
    rankings = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)
    for rank, (name, score) in enumerate(rankings, 1):
        print(f" {rank}. Feature: {name:<15} | Impact Weight: {score:.6f}")
    print("=============================================\n")