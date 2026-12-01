import numpy as np
import pandas as pd


def daily_log_returns(adjusted_closes, start_date, end_date):
    """Calculate daily log returns for each price column in a date range."""
    if not isinstance(adjusted_closes, pd.DataFrame):
        raise TypeError("adjusted_closes must be a pandas DataFrame")

    prices = adjusted_closes.copy()
    prices.index = pd.to_datetime(prices.index).normalize()

    if prices.index.has_duplicates:
        raise ValueError("The price data contains duplicate dates")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("The price dates must be in ascending order")

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("start_date must be on or before end_date")

    # Keep one earlier price so the first requested return can be calculated.
    earlier_dates = prices.index[prices.index < start]
    dates_in_range = prices.index[
        (prices.index >= start) & (prices.index <= end)
    ]

    if len(earlier_dates) == 0:
        raise ValueError("A price before start_date is needed to calculate returns")
    if len(dates_in_range) == 0:
        raise ValueError("No price dates found in the requested range")

    selected_dates = [earlier_dates[-1], *dates_in_range]
    selected_prices = prices.loc[selected_dates].apply(
        pd.to_numeric, errors="coerce"
    )

    if selected_prices.isna().any().any():
        raise ValueError("Prices must be numeric and cannot be missing")
    if not np.isfinite(selected_prices.to_numpy()).all():
        raise ValueError("Prices must be finite")
    if (selected_prices <= 0).any().any():
        raise ValueError("Prices must be greater than zero")

    returns = np.log(selected_prices / selected_prices.shift(1)).iloc[1:]
    returns.index.name = prices.index.name
    return returns