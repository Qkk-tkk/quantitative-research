"""Run from the repository root. All inputs are local, with no API credentials."""
from pathlib import Path
import pandas as pd
from research import quarterly_panel, evaluate, summarize

START = pd.Timestamp("2020-12-31")
END = pd.Timestamp("2025-12-31")
CODES = ("300059", "601398")


def run():
    result = Path("results")
    result.mkdir(exist_ok=True)
    panels = {code: quarterly_panel(Path("data") / code, END) for code in CODES}
    trades = {code: evaluate(panel, START) for code, panel in panels.items()}
    common = set.intersection(*(set(t.quarter) for t in trades.values()))
    summaries = []
    for code, panel in panels.items():
        t = trades[code]
        assert (t.last_training_label <= t.decision).all()
        assert (panel.latest_notice.isna() | (panel.latest_notice <= panel.decision)).all()
        assert (t.entry > t.decision).all()
        assert (t.exit_date <= END).all()
        assert t.groupby("quarter").size().eq(6).all()
        panel.to_csv(result / f"{code}_panel.csv")
        t.to_csv(result / f"{code}_decisions.csv", index=False)
        for scope, sample in [("available", t), ("common", t[t.quarter.isin(common)])]:
            summaries.append(summarize(sample).assign(code=code, scope=scope))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(result / "summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
