"""Run buy and hold and always flat on the development slice and log them. Owner: Eval.

From the repo root:

    uv run python "3. Honest Evaluation/run_dev_baselines.py"

Data on or after the config's development_end_exclusive (1 Jul 2009) is cut
off right after loading, so no test-period price is ever used. The test
windows come from the same walk-forward builder the agent runs use.
"""

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.data.daily_log_returns import daily_log_returns  # noqa: E402
from Reference.data.walk_forward import build_walk_forward_windows  # noqa: E402
from Reference.evaluation import scoring  # noqa: E402

CONFIG = Path(__file__).with_name("config_dev_baselines.json")


def main():
    cfg = json.loads(CONFIG.read_text())
    end = pd.Timestamp(cfg["development_end_exclusive"])
    if end > scoring.DEVELOPMENT_END:
        raise ValueError("The development slice must end by 1 Jul 2009 until the protocol is frozen")

    # 1. Load prices and T-bill quotes, and drop everything from the test period at once.
    prices = pd.read_csv(REPO_ROOT / cfg["prices"], index_col="Date", parse_dates=True)[cfg["etfs"]]
    prices = prices[prices.index < end]
    quotes = pd.read_csv(REPO_ROOT / cfg["risk_free_quotes"], index_col="Date", parse_dates=True).iloc[:, 0]
    quotes = quotes[quotes.index < end]

    # 2. Daily log returns and the walk-forward windows.
    returns = daily_log_returns(prices, prices.index[1], prices.index[-1])
    windows = build_walk_forward_windows(
        returns.index,
        first_test_start=cfg["first_test_start"],
        test_end_exclusive=cfg["development_end_exclusive"],
        train_sessions=cfg["train_sessions"],
        gap_sessions=cfg["gap_sessions"],
    )
    test_days = [d for w in windows for d in w["test_days"]]
    rf = scoring.risk_free_for_days(quotes, test_days)

    notes = {
        "slice": "development",
        "windows": len(windows),
        "train_sessions": cfg["train_sessions"],
        "gap_sessions": cfg["gap_sessions"],
        "k": cfg["k"],
        "cost_bps": cfg["cost_bps"],
    }
    config_path = CONFIG.relative_to(REPO_ROOT).as_posix()

    # 3. Buy and hold first: later agent runs pass its tables as buy_hold, for alpha measured sleeve by sleeve.
    for name in ("buy_hold", "flat"):
        histories = scoring.baseline_histories(name, returns, windows, k=cfg["k"], cost_bps=cfg["cost_bps"])
        rows, pooled = scoring.log_runs(
            {0: histories}, rf,
            algorithm=name, owner=cfg["owner"], config=config_path,
            environment=cfg["environment"], run_name="dev", notes=notes,
        )
        r = pooled
        print(
            f"{name:9s} {rows[0]['run_id']}\n"
            f"          days {r['n_days']}, daily Sharpe {r['sharpe_daily']:.4f} "
            f"(annualised {r['sharpe_annualised_display']:.2f}), annual return {r['annual_return']:.2%}, "
            f"max drawdown {r['max_drawdown']:.2%}, exposure {r['exposure']:.2f}"
        )


if __name__ == "__main__":
    main()
