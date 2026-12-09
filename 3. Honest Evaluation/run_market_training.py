"""Run the frozen honest market experiment, or a development-only rehearsal."""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def run_sleeve(etf, windows, fit_config, returns, run_name):
    algorithm = fit_config["algorithm"]
    seed = fit_config["seed"]
    print(f"{run_name} {algorithm} seed {seed}: {etf}", flush=True)
    return run_walk_forward(windows, fit_config, returns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Name to record in the run log")
    parser.add_argument(
        "--seeds", nargs="+", required=True, type=int,
        help="Space-separated seeds (use 0 through 9 for the frozen grid)",
    )
    parser.add_argument(
        "--parallel-fits", type=int, default=4,
        help="Maximum number of simultaneous fits on this machine (default: %(default)s)",
    )
    parser.add_argument("--algorithm", choices=["PPO", "DQN"], help="Run one algorithm instead of both")
    parser.add_argument("--development", action="store_true", help="Use only data before July 2009")
    args = parser.parse_args()
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be integers between 0 and 4294967295")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    if args.parallel_fits < 1:
        parser.error("--parallel-fits must be at least 1")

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

    algorithms = [args.algorithm] if args.algorithm else config["algorithms"]
    worker_count = min(args.parallel_fits, len(args.seeds) * len(algorithms) * len(ETFS))
    # Each worker handles one ETF's windows in order so test positions carry forward.
    # Spawn gives each worker its own PyTorch and RNG state.
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=torch.set_num_threads,
        initargs=(config["torch_threads"],),
    ) as executor:
        futures = {}
        pending_histories = {}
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
                pending_histories[seed, algorithm] = {}
                for etf in ETFS:
                    future = executor.submit(
                        run_sleeve, etf, windows, fit_config, returns[etf], run_name,
                    )
                    futures[future] = (seed, algorithm, etf)

        try:
            for future in as_completed(futures):
                seed, algorithm, etf = futures[future]
                histories = pending_histories[seed, algorithm]
                try:
                    histories[etf] = future.result()
                except Exception as error:
                    error.add_note(f"{run_name} {algorithm} seed {seed}, ETF {etf}")
                    raise
                if len(histories) != len(ETFS):
                    continue

                # Only the launcher writes results, once all four ETFs have finished.
                rows, _ = scoring.log_runs(
                    {seed: {etf: histories[etf] for etf in ETFS}}, risk_free,
                    algorithm=algorithm, owner=args.owner,
                    config=DEFAULT_CONFIG.relative_to(REPO_ROOT).as_posix(), environment=environment,
                    run_name=run_name, buy_hold=buy_hold, notes=notes, protocol_frozen=protocol_frozen,
                )
                del pending_histories[seed, algorithm]
                print(f"Logged {rows[0]['run_id']}", flush=True)
        finally:
            for future in futures:
                future.cancel()


if __name__ == "__main__":
    main()
