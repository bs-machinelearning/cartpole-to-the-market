import math

import pandas as pd


def build_walk_forward_windows(
    sessions,
    *,
    first_test_start="2009-07-01",
    test_end_exclusive="2026-01-01",
    train_sessions=756,
    gap_sessions=20,
):
    """Return each window's day lists from a complete trading calendar."""
    dates = pd.DatetimeIndex(sessions).normalize().sort_values()
    if dates.hasnans or dates.has_duplicates:
        raise ValueError("Session dates must be valid and unique")
    if train_sessions < 1 or gap_sessions < 0:
        raise ValueError("Training must have at least one session and gap cannot be negative")

    first = pd.Timestamp(first_test_start).normalize()
    end = pd.Timestamp(test_end_exclusive).normalize()
    for boundary in (first, end):
        if pd.isna(boundary) or boundary.month not in (1, 7) or boundary.day != 1:
            raise ValueError("Test boundaries must fall on January 1 or July 1")
    if first >= end:
        raise ValueError("first_test_start must be before test_end_exclusive")

    windows = []
    for start in pd.date_range(first, end, freq="6MS", inclusive="left"):
        stop = start + pd.DateOffset(months=6)
        test_start = dates.searchsorted(start)
        test_stop = dates.searchsorted(stop)
        train_stop = test_start - gap_sessions
        train_start = train_stop - train_sessions

        if train_start < 0 or test_start == test_stop:
            continue

        windows.append({
            "train_days": dates[train_start:train_stop].tolist(),
            "gap_days": dates[train_stop:test_start].tolist(),
            "test_days": dates[test_start:test_stop].tolist(),
        })

    return windows


def join_test_windows(window_results):
    """Combine the daily records from one run into a single test history."""
    columns = ["date", "position", "return", "cost"]
    frames = [result.loc[:, columns] for result in window_results]
    if not frames:
        return pd.DataFrame(columns=columns)

    history = pd.concat(frames, ignore_index=True)
    history["date"] = pd.to_datetime(history["date"]).dt.normalize()
    if history["date"].isna().any():
        raise ValueError("A test record is missing its date")
    if history["date"].duplicated().any():
        raise ValueError("Test windows overlap: found duplicate dates")

    return history.sort_values("date", ignore_index=True)   


def train_and_test_window(
    window, config, log_returns, *, train_agent, start_position=0
):
    """Train on one window and return its daily test records."""
    from Reference.envs import TradingEnv, run_policy

    # log_returns is a Series for one ETF, indexed by trading date.
    returns = log_returns.copy()
    returns.index = pd.DatetimeIndex(returns.index).normalize()
    if returns.index.hasnans or returns.index.has_duplicates:
        raise ValueError("Return dates must be valid and unique")
    returns = returns.sort_index()

    train_days = window["train_days"]
    test_days = window["test_days"]
    all_days = [*train_days, *window["gap_days"], *test_days]
    indices = returns.index.get_indexer(all_days)

    if not train_days or not test_days or (indices < 0).any():
        raise ValueError("The window requires returns for every trading session")
    if (indices[1:] != indices[:-1] + 1).any():
        raise ValueError("Train, gap and test must follow in session order")

    k = config["k"]

    def make_env(days):
        first = returns.index.get_loc(days[0])
        last = returns.index.get_loc(days[-1])
        if first < k:
            raise ValueError("Not enough earlier returns for the observation window")

        batch = returns.iloc[first - k:last + 1]
        return TradingEnv(
            batch.to_numpy(),
            k=k,
            cost_bps=config["cost_bps"],
            days=list(range(k, len(batch))),
            dates=batch.index.tolist(),
            peek=False,
        )

    train_env = make_env(train_days)
    try:
        model = train_agent(train_env, config)
    finally:
        train_env.close()

    def policy(observation):
        action, _ = model.predict(observation, deterministic=True)
        return int(action)

    test_env = make_env(test_days)
    try:
        history = run_policy(test_env, policy, start_position=start_position)
    finally:
        test_env.close()

    return pd.DataFrame([
        {
            "date": date,
            "position": row["position"],
            "return": row["net_return"],
            "cost": row["cost"],
        }
        for date, row in zip(test_days, history, strict=True)
    ])


def train_market_agent(env, config):
    """Fit a PPO or DQN agent on the training environment."""
    from gymnasium.wrappers import TransformReward
    from stable_baselines3 import DQN, PPO

    algorithms = {"PPO": PPO, "DQN": DQN}
    algorithm = config["algorithm"].upper()
    if algorithm not in algorithms:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    budget = int(config["budget"])
    if budget <= 0:
        raise ValueError("The training budget must be positive")

    def linear_schedule(initial):
        return lambda progress_remaining: initial * progress_remaining

    hp = dict(config.get("hyperparameters", {}))
    for name in ("learning_rate", "clip_range", "clip_range_vf"):
        value = hp.get(name)
        if isinstance(value, str) and value.startswith("lin_"):
            hp[name] = linear_schedule(float(value[4:]))

    reward_scale = float(config.get("reward_scale", 1.0))
    if not math.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("The training reward scale must be finite and positive")
    if reward_scale != 1.0:
        env = TransformReward(env, lambda reward: reward * reward_scale)

    model = algorithms[algorithm](
        "MlpPolicy", env, seed=int(config["seed"]), verbose=0, **hp
    )
    model.learn(total_timesteps=budget)
    return model


def run_walk_forward(windows, config, log_returns, *, output_path=None):
    """Run the windows for one ETF and optionally save the test history."""
    windows = list(windows)
    if not windows:
        raise ValueError("No walk-forward windows were supplied")

    test_dates = pd.DatetimeIndex(
        [day for window in windows for day in window["test_days"]]
    )
    if test_dates.has_duplicates or not test_dates.is_monotonic_increasing:
        raise ValueError("Test windows must be in order and must not overlap")

    position = 0
    results = []
    for window in windows:
        result = train_and_test_window(
            window,
            config,
            log_returns,
            train_agent=train_market_agent,
            start_position=position,
        )
        results.append(result)
        position = int(result["position"].iloc[-1])

    history = join_test_windows(results)
    if output_path is not None:
        history.to_csv(output_path, index=False)
    return history
