import polars as pl

def add_technical_indicators(df: pl.DataFrame) -> pl.DataFrame:
    """
    Engineers mathematical features and isolates the next-day return target.
    
    Args:
        df: Input Polars DataFrame containing 'Close' price tracking.
    """
    print(" Engineering technical indicators via Polars expressions...")
    
    processed_df = df.with_columns([
        pl.col("Close").rolling_mean(window_size=14).alias("SMA_14"),
        pl.col("Close").rolling_mean(window_size=50).alias("SMA_50"),
        pl.col("Close").rolling_std(window_size=14).alias("Volatility_14"),
        # Target formulation: Next day's percentage return
        ((pl.col("Close").shift(-1) / pl.col("Close")) - 1.0).alias("Target_Return")
    ])
    
    # Clean null rows introduced by rolling window offsets and future shifts
    initial_len = len(processed_df)
    clean_df = processed_df.drop_nulls(subset=["SMA_14", "SMA_50", "Volatility_14", "Target_Return"])
    
    print(f" Engineered features. Retained {len(clean_df)} of {initial_len} chronological entries.")
    return clean_df