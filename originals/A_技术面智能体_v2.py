# -*- coding: utf-8 -*-
"""
============================================================
同学A - 阶段2 技术面智能体（修正版 v2）
============================================================
5个核心技术指标：
  1. MA20/MA60 金叉死叉（趋势）
  2. RSI(14) 超买超卖（动量，Wilder标准算法）
  3. MACD(12,26,9) 趋势动量
  4. KDJ(9,3,3) 超买超卖（有OHLC用完整计算，无OHLC用close近似）
  5. 布林带(20,2σ) 波动通道

信号映射：
  每个指标生成子信号(-1/0/1)，等权求和得到综合分(-5~+5)
  综合分≥2→买入(1)，≤-2→卖出(-1)，其余→观望(0)

季度降频：
  取季度内综合分均值，min-max归一化到0~1作为factor_value
  分位数法映射信号（前30%买入，后30%卖出）

使用方法：
  1. 将日度K线数据放在脚本同目录，命名为 tech_daily.csv
     支持格式：含OHLC 或 仅close（自动识别列名）
  2. pip install pandas numpy
  3. python A_技术面智能体_v2.py

输出（脚本同目录）：
  tech_signal_quarter.csv       季度信号（date,stock_code,factor_value,signal）
  tech_indicators_daily.csv     日度指标明细（调试用）
============================================================
"""

import os
import pandas as pd
import numpy as np

# ============================================================
# 配置区
# ============================================================
STOCK_CODE = "300059"
STOCK_NAME = "东方财富"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "tech_daily.csv")

# 指标参数
PARAMS = {
    'ma_short': 20,
    'ma_long': 60,
    'rsi_period': 14,
    'rsi_oversold': 30,
    'rsi_overbought': 70,
    'macd_fast': 12,
    'macd_slow': 26,
    'macd_signal': 9,
    'kdj_n': 9,
    'kdj_m1': 3,
    'kdj_m2': 3,
    'boll_period': 20,
    'boll_std': 2.0,
}

SIGNAL_FILE = os.path.join(BASE_DIR, "tech_signal_quarter.csv")
DAILY_FILE = os.path.join(BASE_DIR, "tech_indicators_daily.csv")


# ============================================================
# 技术指标计算函数（独立函数，便于单元测试）
# ============================================================
def calc_ma(close, short=20, long=60):
    """MA短/长期 + 金叉死叉 + 趋势方向"""
    ma_s = close.rolling(short).mean()
    ma_l = close.rolling(long).mean()
    # 金叉：当日短>长 且 前一日短≤长
    cross = np.where(
        (ma_s > ma_l) & (ma_s.shift(1) <= ma_l.shift(1)), 1,
        np.where((ma_s < ma_l) & (ma_s.shift(1) >= ma_l.shift(1)), -1, 0)
    )
    # 趋势方向：多头排列+1，空头排列-1
    trend = np.where(ma_s > ma_l, 1, np.where(ma_s < ma_l, -1, 0))
    return ma_s, ma_l, pd.Series(cross, index=close.index), pd.Series(trend, index=close.index)


def calc_rsi(close, period=14):
    """
    RSI - Wilder标准算法（与通达信/东方财富一致）
    使用EMA平滑，alpha = 1/period
    """
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    # Wilder平滑 = EMA with alpha=1/period
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calc_macd(close, fast=12, slow=26, signal=9):
    """MACD - 标准EMA算法"""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd_bar = 2 * (dif - dea)
    cross = np.where(
        (dif > dea) & (dif.shift(1) <= dea.shift(1)), 1,
        np.where((dif < dea) & (dif.shift(1) >= dea.shift(1)), -1, 0)
    )
    return dif, dea, macd_bar, pd.Series(cross, index=close.index)


def calc_kdj(high, low, close, n=9, m1=3, m2=3):
    """KDJ - 标准算法（需high/low）"""
    lowest_low = low.rolling(n).min()
    highest_high = high.rolling(n).max()
    rsv = (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan) * 100
    k = rsv.ewm(com=m1 - 1, adjust=False).mean()
    d = k.ewm(com=m2 - 1, adjust=False).mean()
    j = 3 * k - 2 * d
    cross = np.where(
        (k > d) & (k.shift(1) <= d.shift(1)), 1,
        np.where((k < d) & (k.shift(1) >= d.shift(1)), -1, 0)
    )
    return k, d, j, pd.Series(cross, index=close.index)


def calc_kdj_from_close(close, n=9, m1=3, m2=3):
    """
    KDJ - 仅用close的近似算法（无high/low时使用）
    用close的rolling max/min代替真实high/low
    """
    highest = close.rolling(n).max()
    lowest = close.rolling(n).min()
    rsv = (close - lowest) / (highest - lowest).replace(0, np.nan) * 100
    k = rsv.ewm(com=m1 - 1, adjust=False).mean()
    d = k.ewm(com=m2 - 1, adjust=False).mean()
    j = 3 * k - 2 * d
    cross = np.where(
        (k > d) & (k.shift(1) <= d.shift(1)), 1,
        np.where((k < d) & (k.shift(1) >= d.shift(1)), -1, 0)
    )
    return k, d, j, pd.Series(cross, index=close.index)


def calc_boll(close, period=20, std_mult=2.0):
    """布林带"""
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    bandwidth = (upper - lower) / mid.replace(0, np.nan) * 100
    position = (close - lower) / (upper - lower).replace(0, np.nan)
    touch = np.where(
        close <= lower * 1.01, 1,
        np.where(close >= upper * 0.99, -1, 0)
    )
    return upper, mid, lower, bandwidth, position, pd.Series(touch, index=close.index)


# ============================================================
# 技术面智能体（类封装）
# ============================================================
class TechnicalAgent:
    """
    技术面智能体
    5个指标：MA、RSI、MACD、KDJ、布林带
    标准输出: date, stock_code, factor_value, signal
    """

    def __init__(self, stock_code=STOCK_CODE, params=None):
        self.stock_code = stock_code
        self.params = params or PARAMS
        self.raw_data = None
        self.indicator_data = None
        self.daily_signal = None
        self.quarter_signal = None
        self.has_ohlc = False

    def load_data(self, file_path=None):
        """① 接入日度技术面数据（自动识别列名）"""
        file_path = file_path or INPUT_FILE
        print(f"\n{'=' * 60}")
        print(f"  技术面智能体 v2 [{self.stock_code}]")
        print(f"{'=' * 60}")
        print(f"\n[① 加载数据] {file_path}")

        if not os.path.exists(file_path):
            print(f"  ❌ 文件不存在: {file_path}")
            return None

        df = pd.read_csv(file_path, encoding='utf-8-sig')

        # 自动识别列名
        col_map = {}
        for c in df.columns:
            cl = c.lower().strip()
            if cl in ['date', 'trade_date', 'report_date', '日期', '交易日期']:
                col_map['date'] = c
            elif cl in ['open', '开盘价', '开盘']:
                col_map['open'] = c
            elif cl in ['high', '最高价', '最高']:
                col_map['high'] = c
            elif cl in ['low', '最低价', '最低']:
                col_map['low'] = c
            elif cl in ['close', '收盘价', '收盘']:
                col_map['close'] = c
            elif cl in ['volume', 'vol', '成交量']:
                col_map['volume'] = c
            elif cl in ['rsi_value', 'rsi']:
                col_map['rsi_value'] = c
            elif cl in ['ma_cross']:
                col_map['ma_cross'] = c
            elif cl in ['kdj_cross']:
                col_map['kdj_cross'] = c

        if 'date' not in col_map or 'close' not in col_map:
            print(f"  ❌ 缺少必要列(date/close)，当前列: {list(df.columns)}")
            return None

        df = df.rename(columns={v: k for k, v in col_map.items()})
        df['date'] = pd.to_datetime(df['date'], format='mixed')
        df = df.sort_values('date').reset_index(drop=True)

        self.raw_data = df
        self.has_ohlc = all(c in df.columns for c in ['open', 'high', 'low'])

        print(f"  加载成功: {len(df)} 条日度数据")
        print(f"  时间范围: {df['date'].min().date()} ~ {df['date'].max().date()}")
        print(f"  数据类型: {'OHLC完整' if self.has_ohlc else '仅收盘价(KDJ用close近似计算)'}")
        return df

    def calc_indicators(self):
        """① 计算5个技术指标（封装为类方法）"""
        if self.raw_data is None:
            print("  ❌ 请先加载数据")
            return None

        print(f"\n[① 计算技术指标]")
        p = self.params
        df = self.raw_data.copy()
        close = df['close']

        # 1. MA20/MA60
        df['ma20'], df['ma60'], df['ma_cross'], df['ma_trend'] = calc_ma(
            close, p['ma_short'], p['ma_long'])

        # 2. RSI（Wilder标准算法）
        df['rsi'] = calc_rsi(close, p['rsi_period'])

        # 3. MACD
        df['macd_dif'], df['macd_dea'], df['macd_bar'], df['macd_cross'] = calc_macd(
            close, p['macd_fast'], p['macd_slow'], p['macd_signal'])

        # 4. KDJ
        if self.has_ohlc:
            df['kdj_k'], df['kdj_d'], df['kdj_j'], df['kdj_cross'] = calc_kdj(
                df['high'], df['low'], close, p['kdj_n'], p['kdj_m1'], p['kdj_m2'])
            print(f"  KDJ: 基于OHLC完整计算")
        else:
            # 无high/low时，用close的rolling max/min近似计算（比单纯复用cross标记更完整）
            df['kdj_k'], df['kdj_d'], df['kdj_j'], df['kdj_cross'] = calc_kdj_from_close(
                close, p['kdj_n'], p['kdj_m1'], p['kdj_m2'])
            print(f"  KDJ: 无high/low，用close近似计算（K/D/J值为近似值）")

        # 5. 布林带
        df['boll_upper'], df['boll_mid'], df['boll_lower'], df['boll_bandwidth'], \
            df['boll_position'], df['boll_touch'] = calc_boll(
                close, p['boll_period'], p['boll_std'])

        self.indicator_data = df

        # 指标统计
        print(f"\n  指标统计:")
        print(f"    MA: 金叉{(df['ma_cross'] == 1).sum()}次, 死叉{(df['ma_cross'] == -1).sum()}次")
        print(f"    RSI: 均值{df['rsi'].mean():.1f}, 超卖(<{p['rsi_oversold']}){(df['rsi'] < p['rsi_oversold']).sum()}次, "
              f"超买(>{p['rsi_overbought']}){(df['rsi'] > p['rsi_overbought']).sum()}次")
        print(f"    MACD: 金叉{(df['macd_cross'] == 1).sum()}次, 死叉{(df['macd_cross'] == -1).sum()}次")
        print(f"    KDJ: 金叉{(df['kdj_cross'] == 1).sum()}次, 死叉{(df['kdj_cross'] == -1).sum()}次")
        print(f"    布林带: 触下轨{(df['boll_touch'] == 1).sum()}次, 触上轨{(df['boll_touch'] == -1).sum()}次, "
              f"带宽均值{df['boll_bandwidth'].mean():.1f}%")
        return df

    def generate_daily_signal(self, method='composite'):
        """② 生成日度综合信号"""
        if self.indicator_data is None:
            print("  ❌ 请先计算指标")
            return None

        print(f"\n[② 生成日度信号] 方法: {method}")
        df = self.indicator_data.copy()
        p = self.params

        # --- 5个指标的子信号（-1/0/1）---
        # MA：趋势方向
        df['sig_ma'] = df['ma_trend'].fillna(0).astype(int)

        # RSI：超卖+1，超买-1
        df['sig_rsi'] = np.where(
            df['rsi'] < p['rsi_oversold'], 1,
            np.where(df['rsi'] > p['rsi_overbought'], -1, 0)
        ).astype(int)

        # MACD：DIF>DEA→+1，反之→-1
        df['sig_macd'] = np.where(
            df['macd_dif'] > df['macd_dea'], 1,
            np.where(df['macd_dif'] < df['macd_dea'], -1, 0)
        ).astype(int)

        # KDJ：K>D→+1，K<D→-1（用完整K/D值，比仅交叉日更稳定）
        df['sig_kdj'] = np.where(
            df['kdj_k'] > df['kdj_d'], 1,
            np.where(df['kdj_k'] < df['kdj_d'], -1, 0)
        ).astype(int)
        # K/D为NaN时（前n天）置0
        df.loc[df['kdj_k'].isna() | df['kdj_d'].isna(), 'sig_kdj'] = 0

        # 布林带：触下轨+1，触上轨-1，中间用位置判断
        df['sig_boll'] = df['boll_touch'].fillna(0).astype(int)
        mid_mask = df['sig_boll'] == 0
        df.loc[mid_mask, 'sig_boll'] = np.where(
            df.loc[mid_mask, 'boll_position'] < 0.3, 1,
            np.where(df.loc[mid_mask, 'boll_position'] > 0.7, -1, 0)
        )

        # --- 综合信号 ---
        if method == 'rule':
            # 方案原文规则：MA金叉+RSI<70→买；MA死叉+RSI>30→卖
            df['composite_score'] = 0
            buy_mask = (df['ma_cross'] == 1) & (df['rsi'] < 70)
            sell_mask = (df['ma_cross'] == -1) & (df['rsi'] > 30)
            df.loc[buy_mask, 'composite_score'] = 2
            df.loc[sell_mask, 'composite_score'] = -2
            df['signal'] = np.where(
                df['composite_score'] > 0, 1,
                np.where(df['composite_score'] < 0, -1, 0)
            ).astype(int)
        else:
            # 综合打分法：5个子信号等权求和
            df['composite_score'] = (
                df['sig_ma'] + df['sig_rsi'] + df['sig_macd'] +
                df['sig_kdj'] + df['sig_boll']
            )
            df['signal'] = np.where(
                df['composite_score'] >= 2, 1,
                np.where(df['composite_score'] <= -2, -1, 0)
            ).astype(int)

        # factor_value：综合分归一化到0~1（固定范围[-5,+5]，保证跨期可比）
        df['factor_value'] = ((df['composite_score'] + 5) / 10).round(4)

        self.daily_signal = df

        print(f"\n  日度信号分布:")
        for val, label in [(1, '买入'), (0, '观望'), (-1, '卖出')]:
            cnt = (df['signal'] == val).sum()
            print(f"    {label}({val}): {cnt}天 ({cnt / len(df) * 100:.1f}%)")
        print(f"  综合分范围: {df['composite_score'].min():.0f} ~ {df['composite_score'].max():.0f}, "
              f"均值{df['composite_score'].mean():.2f}")

        df.to_csv(DAILY_FILE, index=False, encoding='utf-8-sig')
        print(f"\n  日度指标明细已保存: {DAILY_FILE}")
        return df

    def resample_quarter(self):
        """季度降频：取季度内综合分均值，再分位数映射"""
        if self.daily_signal is None:
            print("  ❌ 请先生成日度信号")
            return None

        print(f"\n[② 季度降频] 取季度内综合分均值 → 分位数映射")
        df = self.daily_signal.copy()
        df['quarter'] = df['date'].dt.to_period('Q')

        quarterly = df.groupby('quarter').agg(
            composite_score=('composite_score', 'mean'),
            close=('close', 'last'),
            date=('date', 'last'),
        ).reset_index()
        quarterly['date'] = quarterly['date'].dt.strftime('%Y-%m-%d')
        quarterly['stock_code'] = self.stock_code

        # factor_value：季度综合分均值 min-max归一化到0~1
        cs = quarterly['composite_score']
        cs_min, cs_max = cs.min(), cs.max()
        if cs_max > cs_min:
            quarterly['factor_value'] = ((cs - cs_min) / (cs_max - cs_min)).round(4)
        else:
            quarterly['factor_value'] = 0.5

        # 分位数法映射信号
        buy_t = quarterly['factor_value'].quantile(0.7)
        sell_t = quarterly['factor_value'].quantile(0.3)
        quarterly['signal'] = np.where(
            quarterly['factor_value'] >= buy_t, 1,
            np.where(quarterly['factor_value'] <= sell_t, -1, 0)
        ).astype(int)

        result = quarterly[['date', 'stock_code', 'factor_value', 'signal']].copy()
        result = result.sort_values('date').reset_index(drop=True)
        self.quarter_signal = result
        result.to_csv(SIGNAL_FILE, index=False, encoding='utf-8-sig')

        print(f"  季度信号: {len(result)} 个季度")
        print(f"  时间范围: {result['date'].iloc[0]} ~ {result['date'].iloc[-1]}")
        print(f"  综合分均值范围: {cs.min():.2f} ~ {cs.max():.2f}")
        print(f"  分位数阈值: 买入≥{buy_t:.4f}, 卖出≤{sell_t:.4f}")
        print(f"\n  季度信号分布:")
        for val, label in [(1, '买入'), (0, '观望'), (-1, '卖出')]:
            cnt = (result['signal'] == val).sum()
            print(f"    {label}({val}): {cnt}季 ({cnt / len(result) * 100:.1f}%)")
        print(f"\n  季度信号已保存: {SIGNAL_FILE}")
        return result

    def run(self, file_path=None, signal_method='composite'):
        """主流程"""
        self.load_data(file_path)
        if self.raw_data is None:
            return None
        self.calc_indicators()
        self.generate_daily_signal(method=signal_method)
        self.resample_quarter()

        print(f"\n{'=' * 60}")
        print(f"  技术面智能体 v2 运行完成")
        print(f"{'=' * 60}")
        print(f"  输入: {len(self.raw_data)} 条日度数据")
        print(f"  输出: {len(self.quarter_signal)} 个季度信号")
        print(f"  文件: {SIGNAL_FILE}")
        return self.quarter_signal


# ============================================================
# 主入口
# ============================================================
def main():
    print("=" * 60)
    print(f"  同学A - 技术面智能体 v2（修正版）")
    print(f"  标的: {STOCK_NAME}({STOCK_CODE})")
    print(f"  指标: MA20/60 | RSI(14,Wilder) | MACD(12,26,9) | KDJ(9,3,3) | 布林带(20,2σ)")
    print("=" * 60)

    while True:
        print("\n请选择操作:")
        print("  1. 运行智能体（综合打分法，推荐）")
        print("  2. 运行智能体（方案原文规则法）")
        print("  3. 查看季度信号预览")
        print("  4. 查看日度指标预览（最近10天）")
        print("  0. 退出")
        choice = input("输入选项: ").strip()

        if choice == '0':
            print("再见！")
            break
        elif choice == '1':
            TechnicalAgent().run(signal_method='composite')
        elif choice == '2':
            TechnicalAgent().run(signal_method='rule')
        elif choice == '3':
            if os.path.exists(SIGNAL_FILE):
                print(pd.read_csv(SIGNAL_FILE, encoding='utf-8-sig').to_string())
            else:
                print("  未找到信号文件，请先运行选项1或2")
        elif choice == '4':
            if os.path.exists(DAILY_FILE):
                df = pd.read_csv(DAILY_FILE, encoding='utf-8-sig')
                cols = ['date', 'close', 'ma20', 'rsi', 'macd_dif', 'kdj_k', 'kdj_d',
                        'boll_upper', 'boll_lower', 'composite_score', 'signal']
                cols = [c for c in cols if c in df.columns]
                print(df[cols].tail(10).to_string())
            else:
                print("  未找到日度指标文件")
        else:
            print("无效选项")


if __name__ == '__main__':
    main()
