"""What one cent of spread and the broker's fee cost on each ETF, in basis points. Owner: Env.

The protocol charges 2 bps for each change of position: 1 bp of half-spread plus
1 bp of fee. That is what one cent of quoted spread (half is paid per trade) and
Interactive Brokers' fixed fee of 0.005 USD a share come to on a 50 USD share.
This script applies the same yardstick to the closing prices of the four ETFs,
to show where 2 bps is too high and where it is too low.

Two things the yardstick leaves out. The fee is per share only for orders of 200
shares or more; smaller orders pay the broker's minimum of 1 USD. And one cent is
the smallest quoted spread the rules allowed over this period, not a measured one.

It reads price levels only: it computes no return and scores no strategy, so it
is not a run and adds nothing to the run log.

    uv run python "2. Market Environment/cost_yardstick.py"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "results/data_revision/20261119T203414986964Z/raw"  # the frozen Yahoo snapshot
ETFS = ["SPY", "TLT", "GLD", "DBC"]
FIRST_TEST_DAY, LAST_DAY = "2009-07-01", "2025-12-31"  # the test period in the protocol

SPREAD_USD = 0.01          # one cent, the smallest quote step for these shares over the sample
FEE_USD_PER_SHARE = 0.005  # Interactive Brokers, fixed pricing
PROTOCOL_BPS = 2.0         # what the protocol charges
BPS = 10_000


def closing_prices(raw=RAW):
    """Unadjusted closes, on the days every ETF trades.

    ``Close`` is the price actually traded; ``Adj Close`` is lowered in the past
    to account for dividends, so it would overstate what a cent was worth.
    """
    columns = {}
    for etf in ETFS:
        table = pd.read_csv(Path(raw) / f"{etf}_original.csv")
        table.index = pd.to_datetime(table["Date"].str.slice(0, 10))
        columns[etf] = table["Close"].astype(float)
    return pd.concat(columns, axis=1).dropna().loc[FIRST_TEST_DAY:LAST_DAY]


def cost_in_bps(prices):
    """Half the spread plus the fee, in basis points of the price, for each day and ETF."""
    return (SPREAD_USD / 2 + FEE_USD_PER_SHARE) / prices * BPS


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default=RAW, help="folder with the <ETF>_original.csv price files")
    prices = closing_prices(parser.parse_args().raw)
    cost = cost_in_bps(prices)

    print(f"Test period {prices.index[0].date()} to {prices.index[-1].date()}, {len(prices)} sessions")
    print("One cent of spread (half is paid per trade) plus 0.005 USD a share, in bps of the close:\n")
    print("| ETF | Close: lowest | median | highest | Cost in bps: median | mean | lowest | highest |")
    print("|---|---|---|---|---|---|---|---|")
    for etf in ETFS:
        p, c = prices[etf], cost[etf]
        print(f"| {etf} | {p.min():.2f} | {p.median():.2f} | {p.max():.2f} "
              f"| {c.median():.2f} | {c.mean():.2f} | {c.min():.2f} | {c.max():.2f} |")
    print(f"| Average of the four rows | | | | {cost.median().mean():.2f} | {cost.mean().mean():.2f} | | |")

    # A portfolio that changes position equally often in the four ETFs pays their average.
    daily = cost.mean(axis=1)
    above = daily > PROTOCOL_BPS
    by_year = above.groupby(daily.index.year).sum()
    print(f"\nDay by day, the average of the four ranges from {daily.min():.2f} to {daily.max():.2f} bps.")
    print(f"It is above the protocol's {PROTOCOL_BPS:g} bps on {above.mean():.0%} of the days. Days above, by year: "
          + ", ".join(f"{year}: {days}" for year, days in by_year.items() if days) + ".")


if __name__ == "__main__":
    main()
