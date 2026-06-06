import os
from fin_metrics.data_loader import fetch_historical_data
from fin_metrics.features import add_technical_indicators
from fin_metrics.ml_models import train_prediction_model
from fin_metrics.explainability import evaluate_indicator_efficacy

def main():
    print("=============================================")
    print("   STARTING FIN-METRICS ML PIPELINE          ")
    print("=============================================\n")
    
    # 1. Fetch historical data for a stock or index (e.g., Apple 'AAPL' or Nifty 50 '^NSEI')
    # This is completely free and requires no API keys
    ticker = "AAPL" 
    df = fetch_historical_data(ticker, period="5y")
    
    # 2. Run the Polars feature engineering pipeline
    df_features = add_technical_indicators(df)
    
    # 3. Define features and target column, then train the model
    feature_cols = ["SMA_14", "SMA_50", "Volatility_14"]
    target_col = "Target_Return"
    
    model, X_train, X_test = train_prediction_model(
        df=df_features, 
        features=feature_cols, 
        target=target_col
    )
    
    # 4. Run the Explainable AI (XAI) breakdown using SHAP
    evaluate_indicator_efficacy(
        model=model, 
        X_train=X_train, 
        feature_names=feature_cols
    )

if __name__ == "__main__":
    main()