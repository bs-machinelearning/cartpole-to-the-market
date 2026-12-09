"""Run the frozen honest market experiment, or a development-only rehearsal."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.data.daily_log_returns import daily_log_returns  # noqa: E402
from Reference.data.walk_forward import build_walk_forward_windows, run_walk_forward  # noqa: E402
from Reference.evaluation import scoring  # noqa: E402
from Reference.evaluation.market_config import DEFAULT_CONFIG, load_market_config, run_fingerprint  # noqa: E402

ETFS = ["SPY", "TLT", "GLD", "DBC"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Name to record in the run log")
    parser.add_argument("--seeds", nargs="+", required=True, type=int, choices=range(10))
    parser.add_argument("--algorithm", choices=["PPO", "DQN"], help="Run one algorithm instead of both")
    parser.add_argument("--development", action="store_true", help="Use only data before July 2009")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")

    config = load_market_config()
    fingerprint = run_fingerprint(config)
    prices = pd.read_csv(
        REPO_ROOT / config["data"]["prices"], index_col="Date", parse_dates=True,
    )[ETFS]
    quotes = pd.read_csv(
        REPO_ROOT / config["data"]["risk_free_quotes"], index_col="Date", parse_dates=True,
    ).iloc[:, 0]

    if args.development:
        dev_path = DEFAULT_CONFIG.with_name("config_dev_baselines.json")
        dev = json.loads(dev_path.read_text(encoding="utf-8"))
        prices = prices.loc[prices.index < scoring.DEVELOPMENT_END]
        quotes = quotes.loc[quotes.index < scoring.DEVELOPMENT_END]
        window_settings = {
            "first_test_start": dev["first_test_start"],
            "test_end_exclusive": dev["development_end_exclusive"],
            "train_sessions": dev["train_sessions"],
            "gap_sessions": dev["gap_sessions"],
        }
    else:
        window_settings = {
            "first_test_start": "2009-07-01",
            "test_end_exclusive": "2026-01-01",
            "train_sessions": 756,
            "gap_sessions": config["k"],
        }

    returns = daily_log_returns(prices, prices.index[1], prices.index[-1])
    windows = build_walk_forward_windows(returns.index, **window_settings)
    test_days = [day for window in windows for day in window["test_days"]]
    if not args.development and (len(windows), len(test_days)) != (33, 4152):
        raise ValueError("The frozen schedule requires 33 test windows and 4,152 test days")
    risk_free = scoring.risk_free_for_days(quotes, test_days)
    protocol_frozen = not args.development
    buy_hold = scoring.baseline_histories(
        "buy_hold", returns, windows, k=config["k"], cost_bps=config["cost_bps"],
        protocol_frozen=protocol_frozen,
    )
    run_name = "dev" if args.development else "honest"
    environment = "TradingEnv-v0-dev" if args.development else "TradingEnv-v0"
    notes = {
        **fingerprint,
        **window_settings,
        "slice": "development" if args.development else "honest",
        "windows": len(windows),
        "k": config["k"],
        "cost_bps": config["cost_bps"],
        "budget": config["budget"],
        "reward_scale": config["reward_scale"],
    }

    torch.set_num_threads(config["torch_threads"])
    algorithms = [args.algorithm] if args.algorithm else config["algorithms"]
    for seed in args.seeds:
        for algorithm in algorithms:
            fit_config = {
                "algorithm": algorithm,
                "seed": seed,
                "k": config["k"],
                "cost_bps": config["cost_bps"],
                "budget": config["budget"],
                "reward_scale": config["reward_scale"],
                "hyperparameters": {
                    **config["algorithms"][algorithm],
                    "device": config["device"],
                },
            }
            histories = {}
            for etf in ETFS:
                print(f"{run_name} {algorithm} seed {seed}: {etf}", flush=True)
                histories[etf] = run_walk_forward(windows, fit_config, returns[etf])

            rows, _ = scoring.log_runs(
                {seed: histories}, risk_free, algorithm=algorithm, owner=args.owner,
                config=DEFAULT_CONFIG.relative_to(REPO_ROOT).as_posix(), environment=environment,
                run_name=run_name, buy_hold=buy_hold, notes=notes, protocol_frozen=protocol_frozen,
            )
            print(f"Logged {rows[0]['run_id']}", flush=True)


if __name__ == "__main__":
    main()
