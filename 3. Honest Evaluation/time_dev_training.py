"""Time one full PPO and DQN fit each on the latest development window."""

import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.data.daily_log_returns import daily_log_returns  # noqa: E402
from Reference.data.walk_forward import (  # noqa: E402
    build_walk_forward_windows,
    train_and_test_window,
    train_market_agent,
)


def main():
    directory = Path(__file__).resolve().parent
    dev = json.loads((directory / "config_dev_baselines.json").read_text())
    settings = json.loads((directory / "config_market_training.json").read_text())
    end = pd.Timestamp(dev["development_end_exclusive"])
    if end > pd.Timestamp("2009-07-01"):
        raise ValueError("The timing input must end before July 2009")

    ticker = "SPY"
    seed = 0
    prices = pd.read_csv(
        REPO_ROOT / dev["prices"],
        usecols=["Date", ticker],
        index_col="Date",
        parse_dates=True,
    )
    prices = prices.loc[prices.index < end]
    returns = daily_log_returns(prices, prices.index[1], prices.index[-1])[ticker]
    windows = build_walk_forward_windows(
        returns.index,
        first_test_start=dev["first_test_start"],
        test_end_exclusive=dev["development_end_exclusive"],
        train_sessions=dev["train_sessions"],
        gap_sessions=dev["gap_sessions"],
    )
    window = windows[-1]
    torch.set_num_threads(settings["torch_threads"])
    print(f"{ticker}, seed {seed}, {settings['device']}, {torch.get_num_threads()} torch thread(s)")
    for label, days in window.items():
        print(f"{label}: {days[0].date()} to {days[-1].date()} ({len(days)} sessions)")

    timings = {}

    def timed_fit(env, config):
        start = perf_counter()
        model = train_market_agent(env, config)
        seconds = perf_counter() - start
        algorithm = config["algorithm"]
        timings[algorithm] = seconds
        print(f"{algorithm}: {seconds:.3f} s for {model.num_timesteps:,} steps", flush=True)
        return model

    for algorithm, hyperparameters in settings["algorithms"].items():
        config = {
            "algorithm": algorithm,
            "seed": seed,
            "k": settings["k"],
            "cost_bps": settings["cost_bps"],
            "budget": settings["budget"],
            "reward_scale": settings["reward_scale"],
            "hyperparameters": {**hyperparameters, "device": settings["device"]},
        }
        history = train_and_test_window(window, config, returns, train_agent=timed_fit)
        if history["date"].tolist() != window["test_days"]:
            raise RuntimeError("The harness did not return the full development test window")

    jobs_per_algorithm = 10 * 4 * 33
    hours = jobs_per_algorithm * sum(timings.values()) / 3600
    print(f"Primary: {len(timings) * jobs_per_algorithm:,} fits, {hours:.2f} serial training hours")
    print(f"Including the half-position check at equal runtime: {2 * hours:.2f} hours")


if __name__ == "__main__":
    main()
