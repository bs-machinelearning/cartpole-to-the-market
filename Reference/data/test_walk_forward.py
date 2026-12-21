import pandas as pd
import pytest
import stable_baselines3
import random
from Reference.data.walk_forward import (
    run_walk_forward,
    _draw_random_split_chunks,
    train_and_test_window,
)


@pytest.mark.parametrize(("algorithm", "scale"), [("PPO", 100), ("DQN", 100), ("PPO", None)])
def test_training_reward_scale_preserves_test_accounting(monkeypatch, algorithm, scale):
    class AlwaysLongAgent:
        def __init__(self, policy, env, **kwargs):
            self.env = env

        def learn(self, total_timesteps):
            observation, _ = self.env.reset()
            assert observation.tolist() == pytest.approx([0.3, 0])
            _, reward, _, _, info = self.env.step(1)
            assert reward == pytest.approx((0.01 - 0.0002) * (scale or 1))
            assert info["net_return"] == pytest.approx(0.01 - 0.0002)

        def predict(self, observation, deterministic):
            assert deterministic
            assert observation.tolist() == pytest.approx([-2, 0])
            return 1, None

    monkeypatch.setattr(stable_baselines3, algorithm, AlwaysLongAgent)
    dates = pd.bdate_range("2008-01-02", periods=4)
    returns = pd.Series([0.003, 0.01, -0.02, 0.02], index=dates)
    window = {"train_days": [dates[1]], "gap_days": [dates[2]], "test_days": [dates[3]]}
    config = {"algorithm": algorithm, "budget": 1, "seed": 0, "k": 1, "cost_bps": 2}
    if scale is not None:
        config["reward_scale"] = scale

    history = run_walk_forward([window], config, returns)
    assert history["return"].tolist() == pytest.approx([0.02 - 0.0002])
    assert history["cost"].tolist() == pytest.approx([0.0002])
def test_random_split_chunks_follow_protocol():
    dates = pd.bdate_range("2000-01-03", periods=2000)
    test_days = dates[900:910]
    rules = {"chunks": 12, "chunk_sessions": 63}

    def draw():
        return _draw_random_split_chunks(
            dates, test_days, rules, 20, random.Random(7)
        )

    chunks = draw()
    assert chunks == draw()
    assert len(chunks) == 12

    positions = [
        set(dates.get_indexer(pd.DatetimeIndex(chunk)))
        for chunk in chunks
    ]
    assert all(len(chunk) == 63 for chunk in chunks)
    assert all(min(chunk_positions) >= 20 for chunk_positions in positions)

    test_positions = set(dates.get_indexer(test_days))
    assert all(not chunk_positions & test_positions for chunk_positions in positions)

    for i, first in enumerate(positions):
        for second in positions[i + 1:]:
            assert not first & second


def test_peek_is_passed_to_training_and_test_env(monkeypatch):
    import Reference.envs as envs

    received_peek = []

    class FakeEnv:
        def __init__(self, *args, **kwargs):
            received_peek.append(kwargs["peek"])

        def close(self):
            pass

    monkeypatch.setattr(envs, "TradingEnv", FakeEnv)
    monkeypatch.setattr(
        envs,
        "run_policy",
        lambda *args, **kwargs: [
            {"position": 0, "net_return": 0.0, "cost": 0.0},
            {"position": 0, "net_return": 0.0, "cost": 0.0},
        ],
    )

    dates = pd.bdate_range("2000-01-03", periods=40)
    returns = pd.Series(0.0, index=dates)
    window = {
        "train_days": dates[20:25].tolist(),
        "gap_days": dates[25:27].tolist(),
        "test_days": dates[27:29].tolist(),
    }

    train_and_test_window(
        window,
        {"k": 2, "cost_bps": 0, "peek": True},
        returns,
        train_agent=lambda env, config: object(),
    )

    assert received_peek == [True, True]