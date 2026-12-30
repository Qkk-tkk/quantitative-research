"""人工构造输入，仅验证时间边界、信息泄漏和成本核算。"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from research import FEATURES, quarterly_panel, evaluate


class ResearchTests(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rng = np.random.default_rng(19)
            dates = pd.bdate_range("2010-01-01", "2024-12-31")
            price = 100 * np.exp(rng.normal(0, .012, len(dates)).cumsum())
            bars = pd.DataFrame(dict(date=dates, open=price * .999, close=price))
            bars.to_csv(path / "bars.csv", index=False)
            ends = pd.date_range("2010-03-31", "2024-09-30", freq="QE")
            finance = pd.DataFrame(dict(period_end=ends, notice_date=ends + pd.Timedelta(days=45),
                                        roe=rng.normal(size=len(ends)), revenue_growth=rng.normal(size=len(ends)),
                                        profit_growth=rng.random(len(ends))))
            finance.to_csv(path / "financials.csv", index=False)
            news = pd.DataFrame(dict(event_id=range(len(ends)), published=ends, score=rng.uniform(0, 1, len(ends))))
            news.to_csv(path / "sentiment.csv", index=False)
            end = pd.Timestamp("2024-12-31")
            panel = quarterly_panel(path, end)
            start = pd.Timestamp("2016-01-01")
            trades = evaluate(panel, start)
            self.assertTrue((trades.last_training_label <= trades.decision).all())
            market = trades[trades.method == "market"]
            np.testing.assert_allclose(market.net, (1 + market.gross) * .9997 / 1.0003 - 1)
            cutoff = pd.Timestamp("2020-12-31")
            finance.loc[finance.notice_date > cutoff, "roe"] += 1000
            finance.to_csv(path / "financials.csv", index=False)
            news.loc[news.published > cutoff, "score"] = 0
            news.to_csv(path / "sentiment.csv", index=False)
            bars.loc[bars.date > cutoff, "close"] *= 3
            bars.to_csv(path / "bars.csv", index=False)
            modified = quarterly_panel(path, end)
            pd.testing.assert_frame_equal(panel.loc[:'2020Q4', FEATURES], modified.loc[:'2020Q4', FEATURES])
            compare = evaluate(modified, start)
            mask = trades.decision <= cutoff
            np.testing.assert_allclose(trades.loc[mask, "score"], compare.loc[mask, "score"])


if __name__ == "__main__":
    unittest.main()
