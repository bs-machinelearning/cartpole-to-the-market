"""Run buy and hold and always flat on the honest test windows and log them. Owner: Eval.

From the repo root:

    uv run --locked python "3. Honest Evaluation/run_honest_baselines.py"

Uses the frozen config (its data hashes are checked first) and the same 33 walk-forward
test windows (1 Jul 2009 to 31 Dec 2025, 4,152 test days) as run_market_training.py, so
the baselines are scored on exactly the days the agents are. The baselines do not train.
A baseline already logged for this code_version is skipped, so running twice is harmless.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.data.daily_log_returns import daily_log_returns  # noqa: E402
from Reference.data.walk_forward import build_walk_forward_windows  # noqa: E402
from Reference.evaluation import scoring  # noqa: E402
from Reference.evaluation.launch import logged_fits  # noqa: E402
from Reference.evaluation.market_config import DEFAULT_CONFIG, load_market_config, run_fingerprint  # noqa: E402

ETFS = ["SPY", "TLT", "GLD", "DBC"]
BASELINES = ("buy_hold", "flat")
ENVIRONMENT = "TradingEnv-v0"
RUN_LOG = scoring.DEFAULT_LOG
RETURNS_DIR = scoring.DEFAULT_RETURNS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--owner", default="Christina", help="Name to record in the run log")
    args = parser.parse_args()

    config = load_market_config()
    fingerprint = run_fingerprint(config)
    prices = pd.read_csv(REPO_ROOT / config["data"]["prices"], index_col="Date", parse_dates=True)[ETFS]
    quotes = pd.read_csv(
        REPO_ROOT / config["data"]["risk_free_quotes"], index_col="Date", parse_dates=True,
    ).iloc[:, 0]

    window_settings = {
        "first_test_start": "2009-07-01",
        "test_end_exclusive": "2026-01-01",
        "train_sessions": 756,
        "gap_sessions": config["k"],
    }
    returns = daily_log_returns(prices, prices.index[1], prices.index[-1])
    windows = build_walk_forward_windows(returns.index, **window_settings)
    test_days = [day for window in windows for day in window["test_days"]]
    if (len(windows), len(test_days)) != (33, 4152):
        raise ValueError("The frozen schedule requires 33 test windows and 4,152 test days")
    risk_free = scoring.risk_free_for_days(quotes, test_days)

    notes = {
        **fingerprint,
        **window_settings,
        "slice": "honest",
        "windows": len(windows),
        "k": config["k"],
        "cost_bps": config["cost_bps"],
    }
    already = logged_fits(ENVIRONMENT, config["code_version"], RUN_LOG)

    for name in BASELINES:
        if (0, name) in already:
            print(f"Skipping {name}: already in the run log", flush=True)
            continue
        histories = scoring.baseline_histories(
            name, returns, windows, k=config["k"], cost_bps=config["cost_bps"], protocol_frozen=True,
        )
        rows, r = scoring.log_runs(
            {0: histories}, risk_free,
            algorithm=name, owner=args.owner,
            config=DEFAULT_CONFIG.relative_to(REPO_ROOT).as_posix(), environment=ENVIRONMENT,
            run_name="honest", notes=notes, protocol_frozen=True,
            log_path=RUN_LOG, returns_dir=RETURNS_DIR,
        )
        print(
            f"{name:9s} {rows[0]['run_id']}\n"
            f"          days {r['n_days']}, daily Sharpe {r['sharpe_daily']:.4f} "
            f"(annualised {r['sharpe_annualised_display']:.2f}), annual return {r['annual_return']:.2%}, "
            f"max drawdown {r['max_drawdown']:.2%}, exposure {r['exposure']:.2f}",
            flush=True,
        )
    print("Both baselines are in the run log.", flush=True)


if __name__ == "__main__":
    main()
