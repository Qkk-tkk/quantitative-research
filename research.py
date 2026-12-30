"""单标的季度研究。所有特征截至季度末，标签使用下一季度首开至末收。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["technical", "fundamental", "sentiment"]


def read_table(folder, name, dates, numbers):
    table = pd.read_csv(folder / (name + ".csv"))
    for key in dates:
        table[key] = pd.to_datetime(table[key], errors="raise")
        if table[key].isna().any():
            raise ValueError(f"{name}.{key} 日期缺失")
    for key in numbers:
        table[key] = pd.to_numeric(table[key], errors="raise")
        if not np.isfinite(table[key]).all():
            raise ValueError(f"{name}.{key} 存在非有限值")
    return table


def past_rank(series, minimum):
    """只与此前可观察值比较，并对相同值给予中间秩。"""
    history = []
    result = []
    for value in series:
        score = np.nan
        if np.isfinite(value):
            if len(history) >= minimum:
                past = np.asarray(history)
                score = 2 * ((past < value).mean() + 0.5 * (past == value).mean()) - 1
            history.append(value)
        result.append(score)
    return pd.Series(result, index=series.index)


def quarterly_panel(folder, asof):
    bars = read_table(folder, "bars", ["date"], ["open", "close"]).sort_values("date")
    bars = bars.loc[bars.date <= asof].copy()
    if bars.date.duplicated().any() or (bars[["open", "close"]] <= 0).any().any():
        raise ValueError("行情必须按单标的逐日唯一，价格必须为正")
    bars["quarter"] = bars.date.dt.to_period("Q")
    groups = bars.groupby("quarter")
    panel = groups.agg(entry=("date", "first"), exit_date=("date", "last"),
                       first_open=("open", "first"), last_close=("close", "last"))
    calendar = pd.period_range(panel.index.min(), panel.index.max(), freq="Q")
    panel = panel.reindex(calendar)
    panel.index.name = "quarter"
    panel["decision"] = panel.index.to_timestamp(how="end").normalize()
    panel = panel.loc[panel.decision <= asof].copy()
    # 去除价格历史不足的动量观察值。每季使用最后一个交易日的信号。
    momentum = bars.close.pct_change(60)
    bars["technical"] = past_rank(momentum, 60)
    panel["technical"] = bars.groupby("quarter").technical.last()

    financial = read_table(folder, "financials", ["notice_date", "period_end"],
                           ["roe", "revenue_growth", "profit_growth"])
    if (financial.period_end > financial.notice_date).any():
        raise ValueError("报告期晚于披露日")
    if financial.duplicated(["notice_date", "period_end"]).any():
        raise ValueError("同一披露日同一报告期存在多个版本")
    # 每个决策日重新选择当时最新报告期及当时可见的最近修订。
    # 历史基准只取此前报告期，避免低频指标被逐日重复计权。
    fund = []
    dates = []
    periods = []
    for day in panel.decision:
        available = financial.loc[financial.notice_date <= day].sort_values(
            ["period_end", "notice_date"]).drop_duplicates("period_end", keep="last")
        dates.append(available.notice_date.max())
        periods.append(available.period_end.max())
        if len(available) < 5:
            fund.append(np.nan)
            continue
        # 累计 ROE 只与历年同一报告期比较，避免季节性差异。
        same_period = available[available.period_end.dt.month == available.period_end.iloc[-1].month]
        if len(same_period) < 3:
            fund.append(np.nan)
            continue
        oriented = same_period[["roe", "revenue_growth", "profit_growth"]]
        last, past = oriented.iloc[-1], oriented.iloc[:-1]
        fund.append((2 * (past.lt(last).mean() + .5 * past.eq(last).mean()) - 1).mean())
    panel["fundamental"] = fund
    panel["latest_notice"] = dates
    panel["latest_period"] = periods

    news = read_table(folder, "sentiment", ["published"], [])
    news["score"] = pd.to_numeric(news.score, errors="raise")
    if "rating" in news:
        expected = news.rating.map({"买入": 1., "增持": 0.})
        if not expected.equals(news.score.astype(float)):
            raise ValueError("评级编码不一致")
    if news.score.dropna().lt(0).any():
        raise ValueError("评分应在 0 到 1 之间")
    if news.event_id.isna().any() or news.event_id.duplicated().any() or (news.score.abs() > 1).any():
        raise ValueError("研报事件须有唯一编号，评分须在 [-1,1]")
    # 同一机构一季内多次发布评级，只保留最后一条。
    news["quarter"] = news.published.dt.to_period("Q")
    news = news.dropna(subset=["score"]).sort_values(["published", "event_id"])
    if "institution" in news:
        news = news.drop_duplicates(["quarter", "institution"], keep="last")
    panel["rating_count"] = news.groupby("quarter").size().reindex(panel.index, fill_value=0)
    panel["sentiment"] = 2 * news.groupby("quarter").score.mean() - 1
    panel["next_return"] = (panel.last_close / panel.first_open - 1).shift(-1)
    panel["label_available"] = panel.exit_date.shift(-1)
    panel["next_entry"] = panel.entry.shift(-1)
    return panel


def evaluate(panel, start, fee_bp=3, penalty=1.0):
    """扩展窗口岭回归。仓位在下一季度开盘前确定，只允许做多或持币。"""
    rows = []
    for quarter, current in panel.iterrows():
        if current.decision < start or current[FEATURES].isna().any() or pd.isna(current.next_return):
            continue
        known = panel.loc[(panel.decision < current.decision) &
                          (panel.label_available <= current.decision)].dropna(
                              subset=FEATURES + ["next_return"])
        if len(known) < 8:
            continue
        scores = {"market": 1., "technical": current.technical,
                  "fixed": current[FEATURES].to_numpy(float) @ [.4, .3, .3]}
        for name, columns in [("ridge", FEATURES), ("ridge_no_news", FEATURES[:2]),
                              ("ridge_technical", FEATURES[:1])]:
            x = known[columns].to_numpy(float)
            y = known.next_return.to_numpy(float)
            mean, std = x.mean(axis=0), x.std(axis=0)
            std[std < 1e-10] = 1
            x = (x - mean) / std
            beta = np.linalg.solve(x.T @ x + penalty * np.eye(len(columns)), x.T @ (y - y.mean()))
            scores[name] = y.mean() + ((current[columns].to_numpy(float) - mean) / std) @ beta
        for method, score in scores.items():
            position = int(score > 0)
            gross = position * current.next_return
            fee = fee_bp / 10000
            net = (1 + gross) * (1 - fee) / (1 + fee) - 1 if position else 0.
            rows.append(dict(quarter=str(quarter), method=method, decision=current.decision,
                             last_training_label=known.label_available.max(), train_count=len(known),
                             score=score, target=current.next_return, position=position, gross=gross, net=net,
                             entry=current.next_entry, exit_date=current.label_available,
                             latest_notice=current.latest_notice, rating_count=current.rating_count))
    if not rows:
        raise ValueError("没有共同可评估季度，请核对日期、覆盖率和至少 8 条已兑现训练标签")
    return pd.DataFrame(rows)


def summarize(trades):
    records = []
    for method, block in trades.groupby("method"):
        wealth = np.r_[1., (1 + block.net).cumprod()]
        records.append(dict(method=method, quarters=len(block), active=int(block.position.sum()),
                            mae=(block.score - block.target).abs().mean() if method.startswith("ridge") else np.nan,
                            cumulative_return=wealth[-1] - 1,
                            max_drawdown=np.min(wealth / np.maximum.accumulate(wealth) - 1)))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--asof", required=True, type=pd.Timestamp)
    parser.add_argument("--start", required=True, type=pd.Timestamp)
    args = parser.parse_args()
    panel = quarterly_panel(args.data, args.asof)
    trades = evaluate(panel, args.start)
    args.output.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.output / "panel.csv")
    trades.to_csv(args.output / "decisions.csv", index=False)
    summarize(trades).to_csv(args.output / "summary.csv", index=False)
