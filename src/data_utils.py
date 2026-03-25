"""Utility functions for data downloading and cleaning."""

import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr
from datetime import datetime

# Time range for the study
START_DATE = "2000-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

# S&P 500 sector ETFs (SPDR series)
SECTOR_ETFS = {
    "XLF": "Financials",
    "XLK": "Technology",
    "XLE": "Energy",
    "XLV": "Health Care",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
    "XLU": "Utilities",
}


def fetch_fed_funds_rate(start=START_DATE, end=END_DATE):
    """
    Download the effective federal funds rate from FRED.
    Series ID: DFF (daily frequency)
    """
    df = pdr.get_data_fred("DFF", start=start, end=end)
    df.columns = ["fed_funds_rate"]
    df.index.name = "date"
    return df


def fetch_sector_etfs(start=START_DATE, end=END_DATE):
    """
    Download daily adjusted close prices for all S&P 500 sector ETFs.
    Returns a DataFrame with tickers as columns.
    """
    tickers = list(SECTOR_ETFS.keys())
    df = yf.download(tickers, start=start, end=end)["Adj Close"]
    df.index.name = "date"
    # Some ETFs launched after 2000 (XLRE in 2015, XLC in 2018)
    # NaNs before launch are expected
    return df


def fetch_control_variables(start=START_DATE, end=END_DATE):
    """
    Download control variables from FRED:
    - VIXCLS: CBOE Volatility Index (daily)
    - DGS10: 10-Year Treasury Constant Maturity Rate (daily)
    - BAMLC0A0CM: ICE BofA US Corporate Master Option-Adjusted Spread (daily)
    """
    series = ["VIXCLS", "DGS10", "BAMLC0A0CM"]
    df = pdr.get_data_fred(series, start=start, end=end)
    df.columns = ["vix", "treasury_10y", "credit_spread"]
    df.index.name = "date"
    return df


def compute_log_returns(prices_df):
    """
    Compute log returns from a price DataFrame.
    Log returns are preferred in financial econometrics because
    they are time-additive and approximately normally distributed.
    """
    import numpy as np
    returns = np.log(prices_df / prices_df.shift(1))
    returns = returns.dropna(how="all")
    return returns


def merge_all_data(fed_funds, sector_returns, controls):
    """
    Merge all datasets on date index.
    Uses inner join to keep only dates where all series are available.
    """
    merged = sector_returns.join(fed_funds, how="inner")
    merged = merged.join(controls, how="inner")
    merged = merged.dropna()
    return merged
