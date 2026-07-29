import yfinance as yf
import numpy as np

def get_prices(ticker, period="5y"):
    
    print(f"\n=== {ticker} ===")
    asset = yf.download(ticker, period = period)
    prices = asset['Close'].dropna().squeeze()
    print(prices.head())
    

    return prices

def get_log_returns(prices):
    returns = np.log(prices/prices.shift(1)).dropna()
    print(returns.head())
    

    return returns