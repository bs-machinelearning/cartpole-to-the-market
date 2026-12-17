"""Run the frozen market experiment, a break-it cell, or a development rehearsal."""

import argparse
import itertools
import json
import multiprocessing
import sys
from concurrent.futures import CancelledError, ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.data.daily_log_returns import daily_log_returns  # noqa: E402
from Reference.data.walk_forward import build_walk_forward_windows, run_walk_forward  # noqa: E402
from Reference.evaluation import scoring  # noqa: E402
from Reference.evaluation.launch import collect, logged_fits, print_failure  # noqa: E402
from Reference.evaluation.market_config import DEFAULT_CONFIG, load_market_config, run_fingerprint  # noqa: E402
from Reference.experiments.break_it import CELLS, cell_path, cell_switches, load_cell_config  # noqa: E402

ETFS = ["SPY", "TLT", "GLD", "DBC"]
RUN_LOG = scoring.DEFAULT_LOG
RETURNS_DIR = scoring.DEFAULT_RETURNS_DIR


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--development", action="store_true", help="Use only data before July 2009")
    mode.add_argument("--cell", choices=[cell for cell in CELLS if cell != "honest"],
                      help="Run a break-it cell using its frozen config")
    args = parser.parse_args()
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be integers between 0 and 4294967295")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    if args.parallel_fits < 1:
        parser.error("--parallel-fits must be at least 1")

    config_path = DEFAULT_CONFIG
    run_name = "dev" if args.development else "honest"
    environment = "TradingEnv-v0-dev" if args.development else "TradingEnv-v0"
    run_metadata = {"slice": "development" if args.development else "honest"}
    if args.cell:
        config_path = cell_path(args.cell)
        config = load_cell_config(args.cell)
        switches = cell_switches(config)
        if switches["random_split"] or switches["peek"]:
            parser.error(f"cell {args.cell} requires random-split or peek support in walk_forward.py")
        run_name = f"break_it_{switches['cell']}"
        run_metadata = {"slice": "break_it", "cell": switches["cell"]}
    else:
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
    notes = {
        **fingerprint,
        **window_settings,
        **run_metadata,
        "windows": len(windows),
        "k": config["k"],
        "cost_bps": config["cost_bps"],
        "budget": config["budget"],
        "reward_scale": config["reward_scale"],
    }

    algorithms = [args.algorithm] if args.algorithm else list(config["algorithms"])
    # A restarted job skips the fits it already logged, so it never logs a seed twice.
    already = logged_fits(environment, config["code_version"], RUN_LOG, cell=args.cell)
    todo = [(seed, algorithm) for seed in args.seeds for algorithm in algorithms
            if (seed, algorithm) not in already]
    for seed, algorithm in sorted(set(itertools.product(args.seeds, algorithms)) & already):
        print(f"Skipping {run_name} {algorithm} seed {seed}: already in the run log", flush=True)
    if not todo:
        print("Nothing to run: every requested fit is already in the run log.", flush=True)
        return
    worker_count = min(args.parallel_fits, len(todo) * len(ETFS))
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
        for seed, algorithm in todo:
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

        def on_result(label, history):
            seed, algorithm, etf = label
            histories = pending_histories.get((seed, algorithm))
            if histories is None:  # another ETF of this fit already failed
                return
            histories[etf] = history
            if len(histories) != len(ETFS):
                return
            # Only the launcher writes results, once all four ETFs have finished.
            del pending_histories[seed, algorithm]
            rows, _ = scoring.log_runs(
                {seed: {etf: histories[etf] for etf in ETFS}}, risk_free,
                algorithm=algorithm, owner=args.owner,
                config=config_path.relative_to(REPO_ROOT).as_posix(), environment=environment,
                run_name=run_name, buy_hold=buy_hold, notes=notes, protocol_frozen=protocol_frozen,
                log_path=RUN_LOG, returns_dir=RETURNS_DIR,
            )
            print(f"Logged {rows[0]['run_id']}", flush=True)

        def on_failure(label, error):
            # One failed ETF means this seed and algorithm cannot be logged: drop it,
            # stop its other ETFs if they have not started, and let every other fit go on.
            if isinstance(error, CancelledError):  # stopped on purpose after a sibling failed
                return
            seed, algorithm, etf = label
            pending_histories.pop((seed, algorithm), None)
            for future, other in futures.items():
                if other[:2] == (seed, algorithm):
                    future.cancel()
            print_failure(f"{run_name} {algorithm} seed {seed}, ETF {etf}", error)

        try:
            failures = collect(futures, on_result, on_failure)
        finally:
            for future in futures:
                future.cancel()

    failed = sorted({label[:2] for label, error in failures
                     if not isinstance(error, CancelledError)})
    if failed:
        listed = ", ".join(f"{algorithm} seed {seed}" for seed, algorithm in failed)
        print(f"\n{len(failed)} fit(s) failed and were not logged: {listed}.", flush=True)
        print("Fix the cause, then run the same command again: logged fits are skipped.", flush=True)
        sys.exit(1)
    print("All requested fits are in the run log.", flush=True)


if __name__ == "__main__":
    main()
