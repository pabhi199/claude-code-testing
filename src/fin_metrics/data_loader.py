import yfinance as yf
import polars as pl

def fetch_historical_data(ticker: str, period: str = "5y") -> pl.DataFrame:
    """
    Fetches historical stock market data for free from Yahoo Finance.
    
    Args:
        ticker: Stock symbol (e.g., 'AAPL', '^NSEI').
        period: Time duration to fetch (e.g., '1y', '5y').
    """
    print(f" Downloading market data for {ticker} from Yahoo Finance...")
    df = yf.download(ticker, period=period, progress=False)
    
    if df.empty:
        raise ValueError(f"No market data returned for ticker: {ticker}")
        
    df = df.reset_index()
    
    # Flatten multi-index columns if returned by yfinance
    if hasattr(df.columns, 'to_flat_index'):
        df.columns = [
            col[0] if isinstance(col, tuple) and col[0] else str(col) 
            for col in df.columns
        ]
        
    return pl.from_pandas(df)