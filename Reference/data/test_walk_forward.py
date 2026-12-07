import pandas as pd
import pytest
import stable_baselines3

from Reference.data.walk_forward import run_walk_forward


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
