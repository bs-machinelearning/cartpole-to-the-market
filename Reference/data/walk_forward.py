import math
import gymnasium as gym
import random
import pandas as pd
def _draw_random_split_chunks(returns_index, test_days, rules, k, rng):
    dates = pd.DatetimeIndex(returns_index).normalize()
    test_indices = dates.get_indexer(pd.DatetimeIndex(test_days).normalize())

    if len(test_indices) == 0 or (test_indices < 0).any():
        raise ValueError("Test days must exist in the returns index")

    chunks = int(rules["chunks"])
    chunk_sessions = int(rules["chunk_sessions"])
    if chunks < 1 or chunk_sessions < 1 or k < 0:
        raise ValueError("Chunk count and size must be positive")

    n = len(dates)
    test_block = (int(test_indices.min()), int(test_indices.max()) + 1)
    selected = []

    def remaining_capacity(blocked):
        cursor = k
        capacity = 0

        for left, right in sorted(blocked):
            left = max(left, k)
            right = min(right, n)

            if right <= cursor:
                continue
            if left > cursor:
                capacity += (left - cursor) // chunk_sessions
            cursor = max(cursor, right)

        if cursor < n:
            capacity += (n - cursor) // chunk_sessions

        return capacity

    for draw in range(chunks):
        available = []
        blocked = [test_block, *selected]

        for start in range(k, n - chunk_sessions + 1):
            end = start + chunk_sessions
            overlaps = any(
                start < right and end > left
                for left, right in blocked
            )
            if overlaps:
                continue

            if remaining_capacity([*blocked, (start, end)]) >= chunks - draw - 1:
                available.append((start, end))

        if not available:
            raise ValueError("Not enough non-overlapping chunks for random split")

        selected.append(rng.choice(available))

    return [
        dates[start:end].tolist()
        for start, end in sorted(selected)
    ]
class _ChunkCycleEnv(gym.Env):
    def __init__(self, envs):
        if not envs:
            raise ValueError("At least one chunk environment is required")

        self.envs = envs
        self.next_env = 0
        self.active_env = None
        self.action_space = envs[0].action_space
        self.observation_space = envs[0].observation_space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.active_env = self.envs[self.next_env]
        self.next_env = (self.next_env + 1) % len(self.envs)
        return self.active_env.reset(seed=seed, options={"position": 0})

    def step(self, action):
        if self.active_env is None:
            raise RuntimeError("Call reset() before step()")
        return self.active_env.step(action)

    def close(self):
        for env in self.envs:
            env.close()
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
    window, config, log_returns, *, train_agent, start_position=0, rng=None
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
            peek=config.get("break_it", {}).get("peek", config.get("peek", False)), 
        )

    break_it = config.get("break_it", {})
    random_split = break_it.get("random_split", config.get("random_split", False))

    if random_split:
        rules = break_it.get(
            "random_split_rules",
            config.get("random_split_rules", {}),
        )
        if rng is None:
            rng = random.Random(int(config["seed"]))
        chunks = _draw_random_split_chunks(
            returns.index, test_days, rules, k, rng
        )
        train_env = _ChunkCycleEnv([make_env(days) for days in chunks])
    else:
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
    rng = random.Random(int(config.get("seed", 0)))
    
    for window in windows:
        result = train_and_test_window(
            window,
            config,
            log_returns,
            train_agent=train_market_agent,
            start_position=position,
            rng=rng,
        )
        results.append(result)
        position = int(result["position"].iloc[-1])

    history = join_test_windows(results)
    if output_path is not None:
        history.to_csv(output_path, index=False)
    return history
