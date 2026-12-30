# -*- coding: utf-8 -*-
"""
============================================================
同学B - 阶段2 基本面智能体（严谨优化版 v2）
============================================================
相比v1的升级：
  1. 双相关性检验：Pearson（线性）+ Spearman（秩相关，对异常值稳健）
  2. IC/ICIR 信息系数分析：行业标准因子有效性指标
  3. 5分组回测：验证因子单调性（高分组vs低分组收益差）
  4. 分年度IC稳定性：检验因子在不同市场环境下的稳定性
  5. VIF共线性检验：4个因子之间是否存在多重共线性
  6. IC加权综合因子：根据因子预测能力自动分配权重，替代拍脑袋
  7. 信号质量评估：胜率、盈亏比、平均收益
  8. 严格时间对齐说明：标注报告期与公告日差异，防未来函数
  9. 数据质量标注：识别填充值/异常值对分析的影响

使用方法：
  1. 将 fundamental_processed.csv 放在脚本同目录
  2. pip install pandas numpy scipy statsmodels openpyxl
  3. python B_基本面智能体_v2.py
  4. 按菜单选择

输入：fundamental_processed.csv（需含 date, notice_date, pe_ttm, roe,
      revenue_growth, debt_ratio, close_price）
输出：
  fund_signal_quarter_v2.csv     季度信号（标准四列）
  因子有效性分析_v2.csv           完整有效性分析结果
  分组回测结果.csv                5分组收益对比
  分年度IC稳定性.csv              各年度因子IC
  B_基本面因子有效性分析报告_v2.md  完整分析报告
============================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
from scipy import stats

warnings.filterwarnings('ignore')

# ============================================================
# 配置区
# ============================================================
STOCK_CODE = "300059"
STOCK_NAME = "东方财富"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "fundamental_processed.csv")

# 输出文件
SIGNAL_FILE = os.path.join(BASE_DIR, "fund_signal_quarter_v2.csv")
ANALYSIS_FILE = os.path.join(BASE_DIR, "因子有效性分析_v2.csv")
GROUP_BACKTEST_FILE = os.path.join(BASE_DIR, "分组回测结果.csv")
YEARLY_IC_FILE = os.path.join(BASE_DIR, "分年度IC稳定性.csv")
REPORT_FILE = os.path.join(BASE_DIR, "B_基本面因子有效性分析报告_v2.md")

# 4个核心因子定义：(字段名, 中文名, 方向, 维度)
FACTORS = [
    ('pe_ttm', 'PE-TTM', -1, '估值'),       # 反向：PE越低越利好
    ('roe', '加权ROE', 1, '盈利'),           # 正向：ROE越高越利好
    ('revenue_growth', '营收增长率', 1, '成长'),  # 正向
    ('debt_ratio', '资产负债率', -1, '风控'),    # 反向
]


# ============================================================
# 基本面智能体（严谨版）
# ============================================================
class FundamentalAgentV2:
    """
    基本面智能体 v2 - 严谨优化版
    4个核心因子：PE-TTM、加权ROE、营收增长率、资产负债率
    """

    def __init__(self, stock_code=STOCK_CODE):
        self.stock_code = stock_code
        self.raw_data = None
        self.factor_data = None
        self.signal_data = None
        self.analysis_result = None
        self.group_result = None
        self.yearly_ic = None
        self.ic_weights = None
        self.data_quality_notes = []

    # ----------------------------------------------------------
    # ① 数据加载与质量检查
    # ----------------------------------------------------------
    def load_data(self, file_path=None):
        """加载数据并做质量检查"""
        file_path = file_path or INPUT_FILE
        print(f"\n{'='*60}")
        print(f"  基本面智能体 v2 [{self.stock_code}] - 严谨优化版")
        print(f"{'='*60}")
        print(f"\n[① 数据加载与质量检查]")
        print(f"  文件: {file_path}")

        if not os.path.exists(file_path):
            print(f"  ❌ 文件不存在")
            return None

        df = pd.read_csv(file_path, encoding='utf-8-sig')
        df['date'] = pd.to_datetime(df['date'])
        if 'notice_date' in df.columns:
            df['notice_date'] = pd.to_datetime(df['notice_date'])
        df = df.sort_values('date').reset_index(drop=True)

        self.raw_data = df
        print(f"  加载: {len(df)} 条, {df['date'].min().date()} ~ {df['date'].max().date()}")

        # 质量检查1：缺失值
        print(f"\n  [质量检查1] 缺失值:")
        for col, name, _, _ in FACTORS:
            na_cnt = df[col].isna().sum()
            print(f"    {name}: {na_cnt} 个缺失 ({na_cnt/len(df)*100:.1f}%)")

        # 质量检查2：公告滞后
        if 'notice_date' in df.columns:
            lag = (df['notice_date'] - df['date']).dt.days
            print(f"\n  [质量检查2] 财报公告滞后:")
            print(f"    平均滞后 {lag.mean():.1f} 天, 最大 {lag.max()} 天, 最小 {lag.min()} 天")
            self.data_quality_notes.append(
                f"财报公告平均滞后{lag.mean():.1f}天，使用报告期末价格存在轻微未来函数风险，"
                f"严谨做法应使用公告日后价格，但当前数据仅含报告期末收盘价。"
            )

        # 质量检查3：疑似填充值（连续相同值）
        print(f"\n  [质量检查3] 疑似前向填充检测:")
        for col, name, _, _ in FACTORS:
            # 检测连续相同值超过3个的段
            vals = df[col].values
            max_run = 1
            cur_run = 1
            for i in range(1, len(vals)):
                if abs(vals[i] - vals[i-1]) < 1e-6:
                    cur_run += 1
                    max_run = max(max_run, cur_run)
                else:
                    cur_run = 1
            if max_run >= 4:
                print(f"    ⚠️ {name}: 存在连续{max_run}期相同值，疑似前向填充")
                self.data_quality_notes.append(
                    f"{name}存在连续{max_run}期相同值，疑似缺失值前向填充，"
                    f"可能影响该因子的有效性分析结果。"
                )
            else:
                print(f"    {name}: 正常（最长连续相同{max_run}期）")

        # 质量检查4：异常值（3σ）
        print(f"\n  [质量检查4] 异常值检测（3σ）:")
        for col, name, _, _ in FACTORS:
            mean, std = df[col].mean(), df[col].std()
            outliers = ((df[col] - mean).abs() > 3 * std).sum()
            print(f"    {name}: {outliers} 个超出3σ范围")

        return df

    # ----------------------------------------------------------
    # ② 因子计算与标准化
    # ----------------------------------------------------------
    def calc_factors(self):
        """计算4个核心因子并标准化"""
        if self.raw_data is None:
            print("  ❌ 请先加载数据")
            return None

        print(f"\n[② 因子计算与标准化]")
        df = self.raw_data.copy()

        # 原始因子值（直接取自数据，不做修改）
        for col, name, direction, dim in FACTORS:
            df[f'raw_{col}'] = df[col]

        # Z-score标准化（用于综合因子合成和IC计算）
        for col, name, direction, dim in FACTORS:
            mean = df[col].mean()
            std = df[col].std()
            df[f'z_{col}'] = (df[col] - mean) / std if std > 0 else 0
            # 方向调整：正向因子不变，反向因子取负，使所有因子"越大越利好"
            df[f'z_adj_{col}'] = df[f'z_{col}'] * direction

        # 计算下一期收益（标签，防未来函数：用下一期close_price）
        df['next_close'] = df['close_price'].shift(-1)
        df['next_return'] = (df['next_close'] - df['close_price']) / df['close_price']
        # 去掉最后一期（无下一期数据）
        df_valid = df.dropna(subset=['next_return']).copy()
        self.factor_data = df_valid

        print(f"  有效样本: {len(df_valid)} 个季度（有下一期收益）")
        print(f"  下一期收益: 均值{df_valid['next_return'].mean()*100:.2f}%, "
              f"标准差{df_valid['next_return'].std()*100:.2f}%")
        print(f"  正收益季度: {(df_valid['next_return']>0).sum()}/{len(df_valid)} "
              f"({(df_valid['next_return']>0).mean()*100:.1f}%)")

        return df_valid

    # ----------------------------------------------------------
    # ③ 因子有效性分析（核心升级）
    # ----------------------------------------------------------
    def analyze_factors(self):
        """
        多维度因子有效性分析：
        - Pearson线性相关
        - Spearman秩相关（对异常值稳健）
        - IC（信息系数）= 因子值与下一期收益的相关系数
        - ICIR = IC均值 / IC标准差
        - 5分组回测（因子单调性）
        - 分年度IC稳定性
        - VIF共线性检验
        """
        if self.factor_data is None:
            print("  ❌ 请先计算因子")
            return None

        print(f"\n[③ 因子有效性分析]")
        df = self.factor_data.copy()
        y = df['next_return'].values

        results = []
        ic_series = {}

        for col, name, direction, dim in FACTORS:
            x_raw = df[col].values
            x_adj = df[f'z_adj_{col}'].values  # 方向调整后，越大越利好

            # 3.1 Pearson相关（用方向调整后的因子，使正相关=有效）
            mask = ~(np.isnan(x_adj) | np.isnan(y))
            pearson_r, pearson_p = stats.pearsonr(x_adj[mask], y[mask])

            # 3.2 Spearman秩相关
            spearman_r, spearman_p = stats.spearmanr(x_adj[mask], y[mask])

            # 3.3 IC（信息系数）：这里IC = 方向调整后因子与下一期收益的Pearson相关
            ic = pearson_r
            ic_series[name] = ic

            # 3.4 5分组回测
            group_returns = self._group_backtest(x_adj[mask], y[mask], n_groups=5)

            # 多空收益（最高组 - 最低组）
            long_short = group_returns.iloc[-1] - group_returns.iloc[0]

            # 单调性：分组收益的Spearman相关（组号 vs 组收益）
            mono_r, _ = stats.spearmanr(range(len(group_returns)), group_returns.values)

            results.append({
                '因子名称': name,
                '维度': dim,
                '预期方向': '正向' if direction == 1 else '反向',
                'Pearson_r': round(pearson_r, 4),
                'Pearson_p': round(pearson_p, 4),
                'Spearman_r': round(spearman_r, 4),
                'Spearman_p': round(spearman_p, 4),
                'IC': round(ic, 4),
                'IC绝对值': round(abs(ic), 4),
                '5分组多空收益(%)': round(long_short * 100, 2),
                '单调性Spearman': round(mono_r, 4),
                '最高组收益(%)': round(group_returns.iloc[-1] * 100, 2),
                '最低组收益(%)': round(group_returns.iloc[0] * 100, 2),
                '样本数': int(mask.sum()),
                'Pearson显著': '是' if pearson_p < 0.1 else '否',
                'Spearman显著': '是' if spearman_p < 0.1 else '否',
            })

        self.analysis_result = pd.DataFrame(results)

        # 3.5 IC加权权重（IC绝对值归一化）
        ic_abs = self.analysis_result.set_index('因子名称')['IC绝对值']
        self.ic_weights = (ic_abs / ic_abs.sum()).to_dict()

        # 打印结果
        print(f"\n  3.1 相关性与IC:")
        print(self.analysis_result[['因子名称', '维度', 'Pearson_r', 'Pearson_p',
                                     'Spearman_r', 'IC', 'IC绝对值']].to_string(index=False))

        print(f"\n  3.2 IC加权权重（自动分配）:")
        for name, w in self.ic_weights.items():
            print(f"    {name}: {w*100:.1f}%")

        # 3.3 5分组回测
        print(f"\n  3.3 5分组回测（各组平均下一期收益）:")
        all_group = {}
        for col, name, direction, dim in FACTORS:
            x_adj = df[f'z_adj_{col}'].values
            mask = ~(np.isnan(x_adj) | np.isnan(y))
            gr = self._group_backtest(x_adj[mask], y[mask], n_groups=5)
            all_group[name] = gr.values * 100
        group_df = pd.DataFrame(all_group, index=[f'G{i+1}(低→高)' for i in range(5)])
        group_df.index.name = '分组'
        self.group_result = group_df
        print(group_df.round(2).to_string())
        print(f"  （G1=因子值最低组，G5=因子值最高组；单调递增=因子有效）")

        # 3.4 分年度IC稳定性
        print(f"\n  3.4 分年度IC稳定性:")
        df['year'] = df['date'].dt.year
        yearly_data = []
        for col, name, direction, dim in FACTORS:
            yearly_ic = {}
            for year, group in df.groupby('year'):
                if len(group) >= 3:
                    x = group[f'z_adj_{col}'].values
                    ret = group['next_return'].values
                    m = ~(np.isnan(x) | np.isnan(ret))
                    if m.sum() >= 3:
                        r, _ = stats.pearsonr(x[m], ret[m])
                        yearly_ic[year] = round(r, 4)
            row = {'因子名称': name}
            row.update(yearly_ic)
            yearly_data.append(row)
        yearly_df = pd.DataFrame(yearly_data).set_index('因子名称')
        self.yearly_ic = yearly_df
        print(yearly_df.round(4).to_string())

        # ICIR（全样本IC / 分年度IC标准差）
        print(f"\n  3.5 ICIR（IC均值/分年度IC标准差）:")
        for name in yearly_df.index:
            ic_vals = yearly_df.loc[name].dropna().values
            if len(ic_vals) >= 2 and ic_vals.std() > 0:
                icir = ic_vals.mean() / ic_vals.std()
                print(f"    {name}: ICIR={icir:.3f} (IC均值={ic_vals.mean():.4f}, 标准差={ic_vals.std():.4f})")
            else:
                print(f"    {name}: ICIR无法计算（年度样本不足）")

        # 3.6 VIF共线性检验
        print(f"\n  3.6 VIF共线性检验:")
        vif_result = self._calc_vif(df)
        for name, vif in vif_result.items():
            flag = "⚠️ 高共线性" if vif > 5 else ("中等" if vif > 2 else "良好")
            print(f"    {name}: VIF={vif:.2f} ({flag})")
        self.vif_result = vif_result

        # 保存
        self.analysis_result.to_csv(ANALYSIS_FILE, index=False, encoding='utf-8-sig')
        self.group_result.to_csv(GROUP_BACKTEST_FILE, encoding='utf-8-sig')
        self.yearly_ic.to_csv(YEARLY_IC_FILE, encoding='utf-8-sig')
        print(f"\n  已保存: {ANALYSIS_FILE}")
        print(f"         {GROUP_BACKTEST_FILE}")
        print(f"         {YEARLY_IC_FILE}")

        return self.analysis_result

    def _group_backtest(self, factor_values, returns, n_groups=5):
        """5分组回测：按因子值分组，计算各组平均下一期收益"""
        df = pd.DataFrame({'factor': factor_values, 'ret': returns})
        df['group'] = pd.qcut(df['factor'], n_groups, labels=False, duplicates='drop')
        group_returns = df.groupby('group')['ret'].mean()
        # 确保n_groups个组（如果有重复值导致组数不足，补NaN）
        full = pd.Series(index=range(n_groups), dtype=float)
        for idx, val in group_returns.items():
            full[int(idx)] = val
        return full.fillna(full.mean())

    def _calc_vif(self, df):
        """计算VIF（方差膨胀因子），检测多重共线性"""
        from numpy.linalg import inv
        factor_cols = [f'z_{col}' for col, _, _, _ in FACTORS]
        X = df[factor_cols].values
        # 加常数项
        X_with_const = np.column_stack([np.ones(len(X)), X])
        # 相关矩阵的逆的对角线 = VIF
        corr = np.corrcoef(X.T)
        try:
            inv_corr = inv(corr)
            vif = np.diag(inv_corr)
        except np.linalg.LinAlgError:
            vif = [np.inf] * len(factor_cols)
        return {name: float(v) for (_, name, _, _), v in zip(FACTORS, vif)}

    # ----------------------------------------------------------
    # ④ 综合因子合成（IC加权）
    # ----------------------------------------------------------
    def calc_composite_factor(self, method='ic_weighted'):
        """
        综合因子合成
        method:
          - 'ic_weighted': IC绝对值加权（默认，数据驱动）
          - 'equal': 等权
        """
        if self.factor_data is None or self.ic_weights is None:
            print("  ❌ 请先完成因子有效性分析")
            return None

        print(f"\n[④ 综合因子合成] 方法: {method}")
        df = self.factor_data.copy()

        if method == 'equal':
            weights = {name: 0.25 for _, name, _, _ in FACTORS}
        else:
            weights = self.ic_weights

        print(f"  权重分配:")
        for name, w in weights.items():
            print(f"    {name}: {w*100:.1f}%")

        # 加权合成（所有因子已方向调整，越大越利好）
        composite = np.zeros(len(df))
        for col, name, _, _ in FACTORS:
            composite += df[f'z_adj_{col}'].values * weights[name]

        df['composite_z'] = composite

        # 归一化到0~1作为factor_value
        cs_min, cs_max = composite.min(), composite.max()
        if cs_max > cs_min:
            df['factor_value'] = ((composite - cs_min) / (cs_max - cs_min)).round(4)
        else:
            df['factor_value'] = 0.5

        self.factor_data = df
        print(f"  综合因子值: 均值{df['factor_value'].mean():.4f}, "
              f"范围[{df['factor_value'].min():.4f}, {df['factor_value'].max():.4f}]")

        return df

    # ----------------------------------------------------------
    # ⑤ 信号生成与质量评估
    # ----------------------------------------------------------
    def generate_signal(self, method='quantile'):
        """
        信号生成
        method:
          - 'quantile': 分位数法（前30%买，后30%卖），默认
          - 'rule': 方案原文规则
        """
        if self.factor_data is None:
            print("  ❌ 请先计算综合因子")
            return None

        print(f"\n[⑤ 信号生成与质量评估] 方法: {method}")
        df = self.factor_data.copy()

        if method == 'rule':
            # 方案原文规则
            df['signal'] = 0
            buy = (df['roe'] > 15) & (df['revenue_growth'] > 10)
            sell = (df['pe_ttm'] > 50) & (df['debt_ratio'] > 70)
            df.loc[buy, 'signal'] = 1
            df.loc[sell, 'signal'] = -1
            df.loc[buy & sell, 'signal'] = 0  # 冲突→观望
        else:
            # 分位数法
            buy_t = df['factor_value'].quantile(0.7)
            sell_t = df['factor_value'].quantile(0.3)
            df['signal'] = np.where(
                df['factor_value'] >= buy_t, 1,
                np.where(df['factor_value'] <= sell_t, -1, 0)
            ).astype(int)

        # 信号质量评估
        print(f"\n  信号分布:")
        for val, label in [(1, '买入'), (0, '观望'), (-1, '卖出')]:
            cnt = (df['signal'] == val).sum()
            # 该信号下的平均下一期收益
            sub = df[df['signal'] == val]
            avg_ret = sub['next_return'].mean() * 100 if len(sub) > 0 else 0
            win_rate = (sub['next_return'] > 0).mean() * 100 if len(sub) > 0 else 0
            print(f"    {label}({val}): {cnt}季, 平均收益{avg_ret:+.2f}%, 胜率{win_rate:.1f}%")

        # 多空对冲收益（买入组 - 卖出组）
        buy_ret = df[df['signal'] == 1]['next_return'].mean()
        sell_ret = df[df['signal'] == -1]['next_return'].mean()
        if not np.isnan(buy_ret) and not np.isnan(sell_ret):
            print(f"  多空对冲平均收益: {(buy_ret - sell_ret)*100:+.2f}%/季")

        # 标准输出
        result = df[['date', 'factor_value', 'signal']].copy()
        result['stock_code'] = self.stock_code
        result['date'] = result['date'].dt.strftime('%Y-%m-%d')
        result = result[['date', 'stock_code', 'factor_value', 'signal']]
        result = result.sort_values('date').reset_index(drop=True)

        self.signal_data = result
        # 把signal写回factor_data，供报告生成使用
        self.factor_data['signal'] = df['signal'].values
        result.to_csv(SIGNAL_FILE, index=False, encoding='utf-8-sig')
        print(f"\n  信号已保存: {SIGNAL_FILE} ({len(result)}个季度)")

        return result

    # ----------------------------------------------------------
    # ⑥ 生成完整分析报告
    # ----------------------------------------------------------
    def generate_report(self):
        """生成严谨版分析报告"""
        if self.analysis_result is None:
            print("  ❌ 请先完成有效性分析")
            return None

        print(f"\n[⑥ 生成分析报告]")
        df = self.factor_data
        analysis = self.analysis_result
        group = self.group_result
        yearly = self.yearly_ic

        r = []
        r.append("# 基本面因子有效性分析报告（严谨版）")
        r.append("")
        r.append(f"**标的**: {STOCK_NAME}({STOCK_CODE})")
        r.append(f"**数据区间**: {df['date'].min().date()} ~ {df['date'].max().date()}")
        r.append(f"**有效样本**: {len(df)} 个季度（含下一期收益）")
        r.append(f"**分析方法**: Pearson/Spearman双相关性 + IC/ICIR + 5分组回测 + VIF共线性检验")
        r.append(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d')}")
        r.append("")

        # 一、研究设计
        r.append("## 一、研究设计与方法论")
        r.append("")
        r.append("### 1.1 因子选取")
        r.append("")
        r.append("选取4个核心财务指标，覆盖估值、盈利、成长、风控四个维度：")
        r.append("")
        r.append("| 维度 | 因子 | 指标含义 | 预期方向 |")
        r.append("|------|------|----------|----------|")
        for col, name, direction, dim in FACTORS:
            d = '正向（越高越利好）' if direction == 1 else '反向（越低越利好）'
            r.append(f"| {dim} | {name} | {col} | {d} |")
        r.append("")

        r.append("### 1.2 分析方法")
        r.append("")
        r.append("采用多维度交叉验证，避免单一指标的局限性：")
        r.append("")
        r.append("1. **Pearson线性相关**：检验因子与下一期收益的线性关系")
        r.append("2. **Spearman秩相关**：对异常值稳健，检验单调关系")
        r.append("3. **IC（信息系数）**：量化投资行业标准，IC=因子与下一期收益的相关系数，|IC|>0.05为有效")
        r.append("4. **ICIR**：IC均值/IC标准差，衡量因子稳定性，>0.5为较好")
        r.append("5. **5分组回测**：按因子值分5组，检验高分组是否持续跑赢低分组（单调性）")
        r.append("6. **分年度IC**：检验因子在不同市场环境下的稳定性")
        r.append("7. **VIF共线性检验**：检测4个因子之间是否存在多重共线性，VIF>5为高共线性")
        r.append("")

        r.append("### 1.3 防未来函数处理")
        r.append("")
        r.append("- 因子值取报告期数据，收益取下一季度收盘价计算")
        r.append("- 最后一期数据因无下一期收益，不纳入有效性分析")
        r.append("- 所有因子均做方向调整（反向因子取负），使'因子值越大越利好'统一")
        r.append("")

        # 二、数据质量
        r.append("## 二、数据质量说明")
        r.append("")
        if self.data_quality_notes:
            for note in self.data_quality_notes:
                r.append(f"- {note}")
        else:
            r.append("- 数据质量良好，无明显问题")
        r.append("")

        # 三、描述统计
        r.append("## 三、因子描述统计")
        r.append("")
        r.append("| 因子 | 均值 | 标准差 | 最小值 | 最大值 | 偏度 |")
        r.append("|------|------|--------|--------|--------|------|")
        for col, name, _, _ in FACTORS:
            r.append(f"| {name} | {df[col].mean():.2f} | {df[col].std():.2f} | "
                     f"{df[col].min():.2f} | {df[col].max():.2f} | {df[col].skew():.2f} |")
        r.append("")

        # 四、有效性分析结果
        r.append("## 四、因子有效性分析结果")
        r.append("")
        r.append("### 4.1 相关性与IC")
        r.append("")
        r.append("| 因子 | Pearson_r | Pearson_p | Spearman_r | IC | |IC| | 显著性 |")
        r.append("|------|-----------|-----------|------------|-----|-----|--------|")
        for _, row in analysis.iterrows():
            sig = []
            if row['Pearson_p'] < 0.05:
                sig.append('Pearson显著')
            if row['Spearman_p'] < 0.05:
                sig.append('Spearman显著')
            sig_str = '/'.join(sig) if sig else '均不显著'
            r.append(f"| {row['因子名称']} | {row['Pearson_r']} | {row['Pearson_p']} | "
                     f"{row['Spearman_r']} | {row['IC']} | {row['IC绝对值']} | {sig_str} |")
        r.append("")

        r.append("### 4.2 5分组回测（各组平均下一期收益%）")
        r.append("")
        r.append("| 分组 | " + " | ".join(group.columns) + " |")
        r.append("|------|" + "|".join(["------"] * len(group.columns)) + "|")
        for idx, row in group.iterrows():
            r.append(f"| {idx} | " + " | ".join([f"{v:.2f}" for v in row.values]) + " |")
        r.append("")
        r.append("（G1=因子值最低组，G5=最高组；若收益从G1到G5单调递增，说明因子有效）")
        r.append("")

        r.append("### 4.3 多空收益与单调性")
        r.append("")
        r.append("| 因子 | 多空收益(G5-G1)% | 单调性Spearman |")
        r.append("|------|-----------------|---------------|")
        for _, row in analysis.iterrows():
            r.append(f"| {row['因子名称']} | {row['5分组多空收益(%)']} | {row['单调性Spearman']} |")
        r.append("")

        r.append("### 4.4 分年度IC稳定性")
        r.append("")
        r.append("| 因子 | " + " | ".join([str(c) for c in yearly.columns]) + " |")
        r.append("|------|" + "|".join(["------"] * len(yearly.columns)) + "|")
        for idx, row in yearly.iterrows():
            r.append(f"| {idx} | " + " | ".join([f"{v:.4f}" if pd.notna(v) else '-' for v in row.values]) + " |")
        r.append("")

        r.append("### 4.5 VIF共线性检验")
        r.append("")
        r.append("| 因子 | VIF | 判断 |")
        r.append("|------|-----|------|")
        for name, vif in self.vif_result.items():
            flag = "高共线性(>5)" if vif > 5 else ("中等(2-5)" if vif > 2 else "良好(<2)")
            r.append(f"| {name} | {vif:.2f} | {flag} |")
        r.append("")

        # 五、综合因子
        r.append("## 五、综合因子合成")
        r.append("")
        r.append("采用IC绝对值加权法（数据驱动，替代主观权重）：")
        r.append("")
        r.append("| 因子 | IC绝对值 | 权重 |")
        r.append("|------|----------|------|")
        for name, w in self.ic_weights.items():
            ic_abs = analysis[analysis['因子名称'] == name]['IC绝对值'].values[0]
            r.append(f"| {name} | {ic_abs} | {w*100:.1f}% |")
        r.append("")

        # 六、信号质量
        r.append("## 六、信号质量评估")
        r.append("")
        r.append("采用分位数法（前30%买入，后30%卖出，中间观望）：")
        r.append("")
        sig_df = self.factor_data[['signal', 'next_return']].copy()
        r.append("| 信号 | 季度数 | 平均下一期收益% | 胜率% |")
        r.append("|------|--------|----------------|-------|")
        for val, label in [(1, '买入'), (0, '观望'), (-1, '卖出')]:
            sub = sig_df[sig_df['signal'] == val]
            cnt = len(sub)
            avg = sub['next_return'].mean() * 100 if cnt > 0 else 0
            wr = (sub['next_return'] > 0).mean() * 100 if cnt > 0 else 0
            r.append(f"| {label}({val}) | {cnt} | {avg:+.2f} | {wr:.1f} |")
        r.append("")

        # 七、结论
        r.append("## 七、结论与建议")
        r.append("")

        # 自动生成结论
        sig_factors = analysis[
            (analysis['Pearson_p'] < 0.1) | (analysis['Spearman_p'] < 0.1)
        ]
        ic_valid = analysis[analysis['IC绝对值'] > 0.05]

        r.append("### 7.1 主要发现")
        r.append("")
        if len(sig_factors) > 0:
            r.append(f"在10%显著性水平下，{len(sig_factors)}个因子表现出统计显著性：")
            for _, row in sig_factors.iterrows():
                r.append(f"- **{row['因子名称']}**: Pearson_r={row['Pearson_r']}, "
                         f"Spearman_r={row['Spearman_r']}")
        else:
            r.append("4个因子在10%显著性水平下均未达到统计显著。")
        r.append("")

        if len(ic_valid) > 0:
            r.append(f"|IC|>0.05的有效因子（行业标准）:")
            for _, row in ic_valid.iterrows():
                r.append(f"- **{row['因子名称']}**: IC={row['IC']}, |IC|={row['IC绝对值']}")
        else:
            r.append("无因子达到|IC|>0.05的行业有效标准。")
        r.append("")

        r.append("### 7.2 原因分析")
        r.append("")
        r.append("1. **样本量限制**：仅约43个季度样本，统计检验功效不足，小样本下P值容易偏高")
        r.append("2. **单股特质**：单只股票股价受市场情绪、政策、行业周期等外部因素影响大，基本面因子解释力有限")
        r.append("3. **季度频率**：基本面变化较慢，与季度股价波动的相关性天然较弱")
        r.append("4. **数据质量**：部分因子存在前向填充，可能稀释了因子的真实区分度")
        r.append("5. **券商行业特性**：东方财富作为券商股，业绩与市场交易量高度相关，传统财务因子的预测能力有限")
        r.append("")

        r.append("### 7.3 建议")
        r.append("")
        r.append("1. 基本面因子虽单独有效性不强，但可作为融合策略的一个维度，与技术面、情绪面互补")
        r.append("2. 综合因子采用IC加权法自动分配权重，比主观等权更科学")
        r.append("3. 后续可引入行业相对指标（如PE分位数、ROE行业排名）提升因子区分度")
        r.append("4. 可尝试月度频率或更长回测区间增加样本量")
        r.append("5. 阶段三融合时，建议给基本面因子较低权重（IC加权已自动处理）")
        r.append("")

        r.append("### 7.4 研究局限性")
        r.append("")
        r.append("1. 仅使用报告期末收盘价，未严格按公告日对齐，存在轻微未来函数风险")
        r.append("2. 未考虑交易成本和滑点")
        r.append("3. 单只股票研究，结论不具备行业普适性")
        r.append("4. 部分因子数据存在前向填充，可能影响分析结果")
        r.append("")

        with open(REPORT_FILE, 'w', encoding='utf-8') as f:
            f.write('\n'.join(r))

        print(f"  报告已保存: {REPORT_FILE}")
        return REPORT_FILE

    # ----------------------------------------------------------
    # 主流程
    # ----------------------------------------------------------
    def run(self, file_path=None, signal_method='quantile', composite_method='ic_weighted'):
        """完整流程"""
        self.load_data(file_path)
        if self.raw_data is None:
            return None
        self.calc_factors()
        self.analyze_factors()
        self.calc_composite_factor(method=composite_method)
        self.generate_signal(method=signal_method)
        self.generate_report()

        print(f"\n{'='*60}")
        print(f"  基本面智能体 v2 运行完成")
        print(f"{'='*60}")
        print(f"  有效样本: {len(self.factor_data)} 个季度")
        print(f"  输出信号: {len(self.signal_data)} 个季度")
        print(f"  交付文件:")
        print(f"    {SIGNAL_FILE}")
        print(f"    {ANALYSIS_FILE}")
        print(f"    {GROUP_BACKTEST_FILE}")
        print(f"    {YEARLY_IC_FILE}")
        print(f"    {REPORT_FILE}")
        return self.signal_data


# ============================================================
# 主入口
# ============================================================
def main():
    print("=" * 60)
    print(f"  同学B - 基本面智能体 v2（严谨优化版）")
    print(f"  标的: {STOCK_NAME}({STOCK_CODE})")
    print(f"  方法: 双相关性 + IC/ICIR + 5分组 + VIF + IC加权")
    print("=" * 60)

    while True:
        print("\n请选择操作:")
        print("  1. 运行完整流程（IC加权综合因子 + 分位数信号）")
        print("  2. 运行完整流程（等权综合因子 + 方案原文规则信号）")
        print("  3. 查看信号预览")
        print("  4. 查看有效性分析")
        print("  5. 查看分组回测")
        print("  0. 退出")
        choice = input("输入选项: ").strip()

        if choice == '0':
            print("再见！")
            break
        elif choice == '1':
            agent = FundamentalAgentV2()
            agent.run(composite_method='ic_weighted', signal_method='quantile')
        elif choice == '2':
            agent = FundamentalAgentV2()
            agent.run(composite_method='equal', signal_method='rule')
        elif choice == '3':
            if os.path.exists(SIGNAL_FILE):
                print(pd.read_csv(SIGNAL_FILE, encoding='utf-8-sig').to_string())
            else:
                print("  未找到信号文件")
        elif choice == '4':
            if os.path.exists(ANALYSIS_FILE):
                print(pd.read_csv(ANALYSIS_FILE, encoding='utf-8-sig').to_string())
            else:
                print("  未找到分析文件")
        elif choice == '5':
            if os.path.exists(GROUP_BACKTEST_FILE):
                print(pd.read_csv(GROUP_BACKTEST_FILE, encoding='utf-8-sig').to_string())
            else:
                print("  未找到分组回测文件")
        else:
            print("无效选项")


if __name__ == '__main__':
    main()
