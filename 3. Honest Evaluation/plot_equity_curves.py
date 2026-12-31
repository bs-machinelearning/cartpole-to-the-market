"""Out-of-sample equity curves: PPO, DQN and the baselines on one chart. Owner: Eval.

From the repo root:

    uv run --locked python "3. Honest Evaluation/plot_equity_curves.py"

Reads results/run_log.csv and the saved daily tables in results/returns/ (nothing is
retrained) and writes img/honest_equity_curves.png. Each line is the growth of 1 unit in
the protocol's headline series: the equal-weight portfolio of the four ETFs, averaged across
seeds for the agents, after costs, with cash interest on flat days.

Before drawing, the agents' annual return, volatility and maximum drawdown are checked
against results/honest_dsr.json; the script stops if they differ.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.evaluation import honest_results as hr  # noqa: E402
from Reference.evaluation import metrics  # noqa: E402

OUT = REPO_ROOT / "img" / "honest_equity_curves.png"
DSR_JSON = REPO_ROOT / "results" / "honest_dsr.json"
STYLES = {  # label: (colour, line style, line width)
    "Buy and hold": ("#191919", "-", 1.3),
    "PPO": ("#257de0", "-", 1.8),
    "DQN": ("#f47230", "-", 1.8),
    "Always flat (cash)": ("#8a8a8a", "--", 1.3),
}


def headline_returns():
    """{label: daily simple returns of the headline series}, all on the same test days."""
    rows = hr.read_log()
    checked = json.loads(DSR_JSON.read_text(encoding="utf-8"))["configs"]
    family = hr.search_family(rows)
    names = hr.config_names(list(family))
    out, dates = {}, None
    for key, runs in family.items():
        settings = dict(zip(hr.SETTINGS, key[3:]))
        hashes = {h: settings[h] for h in ("prices_sha256", "risk_free_quotes_sha256")}
        base = {b: hr.baseline_row(rows, b, cost_bps=settings["cost_bps"], hashes=hashes)
                for b in ("buy_hold", "flat")}
        tables = {b: hr.read_daily(r["returns_path"]) for b, r in base.items()}
        dates = tables["buy_hold"].index
        if not tables["flat"].index.equals(dates):
            raise ValueError("the baselines cover different test days")
        status, seed_rows, notes = hr.classify(runs, dates)
        if status != "complete":
            raise ValueError(f"{names[key]} is {status}: {notes}")
        summary, excess, _ = hr.pooled(list(seed_rows.values()), base["buy_hold"])
        returns = excess + tables["buy_hold"]["risk_free"]
        if key[1] in out:
            raise ValueError(f"more than one {key[1]} configuration: choose which one to draw")
        for name, value in (("annual_return", metrics.annual_return(returns)),
                            ("annual_volatility", metrics.annual_volatility(returns)),
                            ("max_drawdown", metrics.max_drawdown(returns))):
            if not np.isclose(value, checked[names[key]][name], rtol=0, atol=1e-10):
                raise ValueError(f"{names[key]}: {name} {value} differs from {DSR_JSON.name}")
        out[key[1]] = returns
        for label, b in (("Buy and hold", "buy_hold"), ("Always flat (cash)", "flat")):
            sleeves = list(hr._sleeves(tables[b]).values())
            out[label] = pd.Series(metrics.portfolio_returns(sleeves), index=dates)
    return {label: out[label] for label in STYLES}


def main():
    returns = headline_returns()
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "text.color": "#191919",
                         "axes.labelcolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444"})
    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    for label, r in returns.items():
        colour, style, width = STYLES[label]
        wealth = metrics.wealth_path(r)
        start = r.index[0] - pd.offsets.BDay(1)  # wealth is 1 at the close before the first day
        ax.plot(r.index.insert(0, start), np.concatenate([[1.0], wealth]),
                color=colour, linestyle=style, linewidth=width)
        ax.annotate(f"{label}  {wealth[-1]:.2f}", (r.index[-1], wealth[-1]), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8.5)
        print(f"{label:20s} final wealth {wealth[-1]:.4f}  annual return {metrics.annual_return(r):+.2%}  "
              f"max drawdown {metrics.max_drawdown(r):.2%}")
    ax.set_yscale("log")
    ticks = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_xlim(pd.Timestamp("2009-06-01"), pd.Timestamp("2025-12-31"))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2, month=1, day=1))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
