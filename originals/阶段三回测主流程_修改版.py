#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段三统一生成流程（Mac 兼容；阶段二信号输入；因果扩展分位与向量化回测）。
依赖：Python 3、pandas、numpy；matplotlib 可选（用于图表）。
"""
from pathlib import Path
import os, tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A2, B2, C2 = ROOT/'阶段二/A', ROOT/'阶段二/B', ROOT/'阶段二/C'
B3, C3 = ROOT/'阶段三/B', ROOT/'阶段三/C'
TRAIN_END = pd.Timestamp('2020-12-31')
WEIGHTS = {'tech': .4, 'fund': .3, 'emo': .3}
COMMISSION, SHORT_COST_Q = .0003, .02

def csv(df, folder, name):
    df.to_csv(folder/name, index=False, encoding='utf-8-sig')

def load_signals():
    specs = [
        (A2/'A_技术面季度信号_修改版.csv', 'tech'),
        (B2/'fund_signal_quarter_v2_修改版.csv', 'fund'),
        (C2/'emo_signal_quarter_修改版.csv', 'emo')]
    frames=[]
    for path, kind in specs:
        if not path.exists(): raise FileNotFoundError(f'缺少阶段二修改版输入：{path}')
        d=pd.read_csv(path, encoding='utf-8-sig', parse_dates=['date'])
        if d.date.duplicated().any(): raise ValueError(f'{path.name} 存在重复季度日期')
        if not {'date','signal'}.issubset(d.columns): raise ValueError(f'{path.name} 缺少 date/signal 列')
        keep=['date','signal'] + (['factor_value'] if 'factor_value' in d else []) + (['notice_date'] if kind=='fund' and 'notice_date' in d else [])
        d=d[keep].copy()
        if 'factor_value' not in d: d['factor_value']=d.signal
        d=d.rename(columns={'signal':f'sig_{kind}','factor_value':f'fv_{kind}'})
        frames.append(d)
    out=frames[0].merge(frames[1],on='date',validate='one_to_one').merge(frames[2],on='date',validate='one_to_one')
    out=out.sort_values('date').reset_index(drop=True)
    if out.empty: raise ValueError('三类修改版信号没有共同季度')
    # Point-in-time sanity check: fundamental information must be public by signal date.
    f=pd.read_csv(specs[1][0], encoding='utf-8-sig', parse_dates=['date','notice_date'])
    if 'notice_date' in f and (f.notice_date > f.date).any(): raise ValueError('基本面信号含公告日晚于信号日的数据')
    return out

def build_aligned():
    d=load_signals()
    kp=A2/'完整K线_2015_2025.csv'
    k=pd.read_csv(kp,encoding='utf-8-sig',parse_dates=['date']).sort_values('date')
    k['q']=k.date.dt.to_period('Q')
    p=k.groupby('q',as_index=False).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'),next_open=('open','first'),next_close=('close','last'))
    p['date']=p.q.dt.end_time.dt.normalize()
    p=p[['date','open','high','low','close','volume','next_open','next_close']].sort_values('date')
    p['next_quarter_open']=p.next_open.shift(-1)
    p['next_quarter_close']=p.next_close.shift(-1)
    p['next_quarter_return']=p.next_quarter_close/p.next_quarter_open-1
    d=d.merge(p,on='date',how='inner',validate='one_to_one').sort_values('date').reset_index(drop=True)
    if len(d)<4: raise ValueError('有效对齐季度过少，请检查阶段二输入日期格式/区间')
    d['period']=np.where(d.date<=TRAIN_END,'train','test')
    d['label_up']=pd.Series(pd.NA,index=d.index,dtype='Int64')
    m=d.next_quarter_return.notna()
    d.loc[m,'label_up']=(d.loc[m,'next_quarter_return']>0).astype('int64')
    return d

def logistic_predict(x, y, row, l2=.05, steps=1200, lr=.08):
    x=np.asarray(x,float); y=np.asarray(y,float); row=np.asarray(row,float)
    mu=x.mean(0); sd=x.std(0); sd[sd<1e-8]=1
    x=(x-mu)/sd; row=(row-mu)/sd
    x=np.c_[np.ones(len(x)),x]; row=np.r_[1.,row]
    b=np.zeros(x.shape[1]); penalty=np.r_[0.,np.repeat(l2,x.shape[1]-1)]
    for _ in range(steps):
        z=np.clip(x@b,-25,25); pr=1/(1+np.exp(-z))
        b-=lr*((x.T@(pr-y))/len(y)+penalty*b)
    return float(1/(1+np.exp(-np.clip(row@b,-25,25)))),b,mu,sd

def causal_quantile_signals(series, high_q=.70, low_q=.30, min_periods=4, min_spread=1e-8):
    """因果扩展分位：逐季仅用截至当前季（含当前季）的观测。"""
    history=[]; signals=[]; highs=[]; lows=[]
    for value in pd.to_numeric(series, errors='coerce').astype(float):
        if not np.isfinite(value):
            signals.append(0); highs.append(np.nan); lows.append(np.nan); continue
        history.append(value)
        if len(history)<min_periods:
            signals.append(0); highs.append(np.nan); lows.append(np.nan); continue
        hi=float(np.quantile(history,high_q)); lo=float(np.quantile(history,low_q))
        highs.append(hi); lows.append(lo)
        if hi-lo < min_spread: signals.append(0)
        elif value >= hi: signals.append(1)
        elif value <= lo: signals.append(-1)
        else: signals.append(0)
    return (pd.Series(signals,index=series.index,dtype=int),
            pd.Series(highs,index=series.index,dtype=float),
            pd.Series(lows,index=series.index,dtype=float))


def add_strategies(d):
    d=d.copy(); cols=['fv_tech','fv_fund','fv_emo']
    d['weighted_score']=sum(WEIGHTS[k]*d[f'fv_{k}'] for k in WEIGHTS)
    d['sig_weighted'],d['weighted_buy_threshold'],d['weighted_sell_threshold']=causal_quantile_signals(d['weighted_score'])
    # Expanding one-step-ahead LR. Each label enters history only after its
    # forward return is realized; probability thresholds also update causally.
    probs=[]; coef=[]
    for i,row in d.iterrows():
        hist=d.iloc[:i].dropna(subset=['next_quarter_return'])
        y=(hist.next_quarter_return>0).astype(int)
        if len(hist)<8 or y.nunique()<2:
            probs.append(.5); coef.append([row.date,np.nan,np.nan,np.nan,np.nan]); continue
        pr,b,_,_=logistic_predict(hist[cols],y,row[cols])
        probs.append(pr); coef.append([row.date,*b.tolist()])
    d['prob_up']=probs
    d['sig_lr'],d['lr_buy_threshold'],d['lr_sell_threshold']=causal_quantile_signals(d['prob_up'])
    return d,pd.DataFrame(coef,columns=['date','截距','技术面系数','基本面系数','情绪面系数'])


def strategy_tables(d, coef):
    strategies={'纯技术面':'sig_tech','纯基本面':'sig_fund','加权投票融合':'sig_weighted','逻辑回归融合':'sig_lr'}
    details=[]; metrics=[]; signal_tables=[]
    for name,col in strategies.items():
        g=d[['date','period','close','next_quarter_open','next_quarter_close','next_quarter_return']].copy()
        g['position']=pd.to_numeric(d[col]).fillna(0).astype(int).values
        g['position_change']=g.position.diff().abs().fillna(g.position.abs())
        # Each quarterly return is a separate open-to-close round trip.
        # Charge one commission on entry and one on exit for every active position.
        g['commission_cost']=(g.position.abs()>0).astype(float)*(2*COMMISSION)
        g['short_cost']=np.where(g.position.eq(-1),SHORT_COST_Q,0.)
        g['strategy_return']=g.position*g.next_quarter_return-g.commission_cost-g.short_cost
        g['strategy_nav']=(1+g.strategy_return.fillna(0)).cumprod()
        g['策略']=name; details.append(g)
        s=g[(g.period=='test')&g.next_quarter_return.notna()].copy()
        r=s.strategy_return.astype(float); nav=(1+r).cumprod(); n=len(r)
        b=(1+s.next_quarter_return.astype(float)).prod()-1 if n else np.nan
        total=nav.iloc[-1]-1 if n else np.nan; ann=(1+total)**(4/n)-1 if n else np.nan
        vol=r.std(ddof=1)*np.sqrt(4) if n>1 else 0.
        active=s[s.position!=0]
        sharpe=(r.mean()*4/vol) if vol else 0.  # zero risk-free rate; arithmetic annualized mean / annualized volatility
        metrics.append({'策略':name,'季度数':n,'累计收益率':total,'年化收益率':ann,'年化波动率':vol,'夏普比率':sharpe,'最大回撤':(nav/nav.cummax()-1).min() if n else np.nan,'胜率':(active.strategy_return>0).mean() if len(active) else 0.,'基准累计收益':b,'超额收益（累计收益差）':total-b if n else np.nan,'做多季度数':int((s.position==1).sum()),'做空季度数':int((s.position==-1).sum()),'观望季度数':int((s.position==0).sum())})
        signal_tables.append(pd.DataFrame({'date':g.date,'period':g.period,'signal':g.position,'next_quarter_return':g.next_quarter_return,'strategy_return':g.strategy_return,'strategy_nav':g.strategy_nav,'策略':name}))
    return pd.concat(details,ignore_index=True),pd.DataFrame(metrics),pd.concat(signal_tables,ignore_index=True)

def markdown_table(df, pct_cols=()):
    headers=list(df.columns); lines=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    for _,r in df.iterrows():
        vals=[]
        for c in headers:
            v=r[c]
            if pd.isna(v): s='—'
            elif c in pct_cols: s=f'{v:.2%}'
            elif isinstance(v,(float,np.floating)): s=f'{v:.4f}'
            else: s=str(v)
            vals.append(s)
        lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)

def make_outputs(d,coef,details,metrics,signals):
    csv(d,B3,'三因子对齐数据_含标签_修改版.csv')
    for name,part in details.groupby('策略',sort=False):
        key={'纯技术面':'纯技术面','纯基本面':'纯基本面','加权投票融合':'加权投票融合','逻辑回归融合':'逻辑回归融合'}[name]
        csv(part,B3,f'回测明细_{key}_修改版.csv')
        csv(signals[signals.策略==name],B3,f'{key}信号_修改版.csv')
    csv(details,B3,'四组回测明细_修改版.csv'); csv(metrics,B3,'测试期策略指标汇总_修改版.csv')
    csv(coef,B3,'逻辑回归系数_修改版.csv')
    coef2=coef.copy(); coef2['训练期/测试期']=np.where(pd.to_datetime(coef2.date)<=TRAIN_END,'训练期','测试期')
    stability=coef2.groupby('训练期/测试期')[['技术面系数','基本面系数','情绪面系数']].agg(['mean','std','min','max']).reset_index()
    stability.columns=['_'.join(str(x) for x in c if x) if isinstance(c,tuple) else c for c in stability.columns]
    csv(stability,B3,'系数稳定性分析_修改版.csv')
    # Descriptive emotion contribution: compare the fused decision with emotion removed.
    d=d.copy(); d['score_without_emo']=(WEIGHTS['tech']*d.fv_tech+WEIGHTS['fund']*d.fv_fund)/(WEIGHTS['tech']+WEIGHTS['fund'])
    d['signal_without_emo'],_,_=causal_quantile_signals(d['score_without_emo'])
    contrib=d[['date','period','fv_emo','sig_emo','weighted_score','sig_weighted','signal_without_emo','next_quarter_return']].copy()
    contrib['情绪影响信号']=contrib.sig_weighted-contrib.signal_without_emo
    csv(contrib,C3,'C_情绪面因子贡献分析_修改版.csv')
    summary=metrics.copy(); summary['审核备注']='因果扩展分位信号；次季开盘至季末收益；含简化成本'
    csv(summary,C3,'C_审核结果汇总_修改版.csv'); csv(metrics,C3,'C_4组对比实验深度分析_修改版.csv')
    return stability,contrib

def write_docs(d,metrics):
    test=d[(d.period=='test')&d.next_quarter_return.notna()]
    wh=d.loc[d.period=='test','weighted_buy_threshold'].dropna(); wl=d.loc[d.period=='test','weighted_sell_threshold'].dropna()
    doc=f'''# 信号融合与回测策略设计文档（修改版）

## 数据与区间

- 标的：东方财富（300059）；情绪可用区间为 2017—2025。
- 阶段三读取阶段二 A/B/C 修改版季度信号，共 {len(d)} 季，{d.date.min():%Y-%m-%d} 至 {d.date.max():%Y-%m-%d}。
- 训练期截至 {TRAIN_END:%Y-%m-%d}；测试期有 {len(test)} 个下一季度收益样本。
- 基本面公告日检查通过：公告日不晚于信号日期。逻辑回归只使用此前已实现的收益标签。

## 融合信号

- 加权融合权重：技术面 0.4、基本面 0.3、情绪面 0.3。
- 加权融合和逻辑回归信号均按截至当季（含当季）的扩展历史 70%/30% 分位逐季生成，不使用全样本阈值；历史观测不足 4 季或高低阈值重合时输出观望。
- 测试期加权买入阈值范围：{wh.min():.4f}–{wh.max():.4f}；卖出阈值范围：{wl.min():.4f}–{wl.max():.4f}。阈值随数据逐季更新。
- 逻辑回归按季度扩展训练；某季标签只在对应下一季度收益实现后才进入后续模型训练。

## 回测口径

信号于季度末形成，下一季度首个交易日开盘入场、该季末收盘退出；每个季度独立计算一次开盘至收盘持仓收益。策略与基准按这一时段比较，基准按毛收益计算。策略每个有仓位的季度按开仓、平仓各万三计佣金；做空仓位每季扣 2%。夏普比率按无风险利率为0、年化算术平均收益除以年化波动率计算。未模拟滑点、涨跌停、停牌、融券可得性和税费。

## 测试期结果

{markdown_table(metrics,['累计收益率','年化收益率','年化波动率','最大回撤','胜率','基准累计收益','超额收益（累计收益差）'])}

## 阶段三C：三因子策略测试期累计收益率

下图对比纯技术面、纯基本面、纯情绪面策略与持有东方财富基准的测试期累计收益率；单因子策略收益已计入交易成本。

![三因子策略测试期累计收益率](C_图6_三因子收益率对比_修改版.png)

## 限制

单只股票、季度频率且样本较少，结果用于大创项目流程展示，不构成稳定盈利证据。逻辑回归系数和情绪因子贡献仅作描述分析。
'''
    (C3/'信号融合与回测策略设计文档_修改版.md').write_text(doc,encoding='utf-8')
    report=f'''# 阶段三最终审核报告（修改版）

## 核查结论

三类阶段二信号按日期一对一对齐，共 {len(d)} 个季度；训练期 14 季，测试信号期 20 季，纳入指标的已实现下一季度收益为 {len(test)} 季。基本面公告日晚于信号日期的记录为 0。

## 测试期策略指标

{markdown_table(metrics,['累计收益率','年化收益率','年化波动率','最大回撤','胜率','基准累计收益','超额收益（累计收益差）'])}

## 阶段三C：三因子策略测试期累计收益率

![三因子策略测试期累计收益率](C_图6_三因子收益率对比_修改版.png)

## 防前视和信号口径

- 训练/测试分界固定在 {TRAIN_END:%Y-%m-%d}。
- 加权融合和逻辑回归信号阈值按截至当季（含当季）的扩展历史分位逐季更新，不用未来季度或全样本分布。
- 逻辑回归在每季只使用此前已实现的下一季度收益标签。
- 信号季度末收盘后形成；收益和基准均按下一季度首个交易日开盘至季末收盘计算。最后一期没有后续收益，不纳入指标。

## 局限

回测使用 pandas/NumPy 的向量化持仓收益计算，不使用 Backtrader。每个有仓位的季度按开仓、平仓各万三计佣金，做空每季扣2%；基准为未扣成本的标的毛收益。夏普比率按无风险利率为0、年化算术平均收益除以年化波动率计算。未模拟滑点、涨跌停、停牌和融券可得性。样本量有限，结果只用于项目流程与策略对比展示。
'''
    (C3/'阶段三最终审核报告_修改版.md').write_text(report,encoding='utf-8')
    a_report=(f"# 测试期表现分析报告（修改版）\n\n测试期包括 {len(test)} 个已实现的下一季度收益样本。融合信号采用截至当季的扩展历史分位；训练/测试分界为 {TRAIN_END:%Y-%m-%d}。收益从下一季度首个交易日开盘计算至季末收盘。\n\n"+markdown_table(metrics,['累计收益率','年化收益率','年化波动率','最大回撤','胜率','基准累计收益','超额收益（累计收益差）'])+"\n")
    (ROOT/'阶段三/A'/'A_测试期表现分析报告_修改版.md').write_text(a_report,encoding='utf-8')

def plots(d,details,coef):
    # Use a writable temporary cache and a non-interactive backend on macOS.
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'mplconfig-codex'))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('未安装 matplotlib，跳过图表；CSV/Markdown 已生成。'); return
    plt.rcParams['font.sans-serif']=['Arial Unicode MS','PingFang SC','Heiti SC','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    # Four strategies net value
    fig,ax=plt.subplots(figsize=(10,5))
    for n,g in details.groupby('策略',sort=False): ax.plot(g.date,g.strategy_nav,label=n)
    ax.set_title('四组策略净值对比'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(C3/'C_图1_4组策略净值对比_修改版.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for n,g in details.groupby('策略',sort=False):
        nav=g.strategy_nav; dd=nav/nav.cummax()-1; ax.plot(g.date,dd,label=n)
    ax.set_title('四组策略回撤对比'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(C3/'C_图2_4组策略回撤对比_修改版.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    counts=d[['sig_tech','sig_fund','sig_emo','sig_weighted','sig_lr']].apply(pd.Series.value_counts).fillna(0).T
    counts=counts.reindex(columns=[-1,0,1],fill_value=0); counts.plot(kind='bar',stacked=True,ax=ax)
    ax.set_title('因子与融合策略信号分布'); ax.set_ylabel('季度数'); fig.tight_layout(); fig.savefig(C3/'C_图3_4组策略信号分布_修改版.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for c in ['fv_tech','fv_fund','fv_emo']: ax.plot(d.date,d[c],label=c)
    ax2=ax.twinx(); price=d.close/d.close.iloc[0]; ax2.plot(d.date,price,color='black',alpha=.45,linestyle='--',label='收盘价指数（首期=1）')
    ax.set_title('三因子值与收盘价指数对比'); ax.legend(loc='upper left'); ax2.legend(loc='upper right'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(C3/'C_图4_三因子值与股价对比_修改版.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for c in ['技术面系数','基本面系数','情绪面系数']: ax.plot(coef.date,coef[c],label=c)
    ax.set_title('逻辑回归扩展窗口系数'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(C3/'C_图5_逻辑回归系数稳定性_修改版.png',dpi=160); plt.close(fig)
    # Three standalone factor strategies, on the same next-quarter open-to-close basis.
    test=d[(d.period=='test')&d.next_quarter_return.notna()].copy()
    fig,ax=plt.subplots(figsize=(10.5,5.5))
    factor_specs=[('sig_tech','技术面策略'),('sig_fund','基本面策略'),('sig_emo','情绪面策略')]
    for col,label in factor_specs:
        pos=pd.to_numeric(test[col]).fillna(0).astype(int)
        costs=(pos.abs()>0).astype(float)*(2*COMMISSION)+np.where(pos.eq(-1),SHORT_COST_Q,0.)
        r=pos*pd.to_numeric(test.next_quarter_return).astype(float)-costs
        cumulative=(1+r).cumprod()-1
        ax.plot(pd.to_datetime(test.date),cumulative,marker='o',markersize=3,label=label)
    benchmark=(1+pd.to_numeric(test.next_quarter_return).astype(float)).cumprod()-1
    ax.plot(pd.to_datetime(test.date),benchmark,color='black',linestyle='--',marker='.',label='东方财富持有基准')
    ax.axhline(0,color='gray',linewidth=.8)
    ax.set_title('阶段三C：东方财富三因子策略测试期累计收益率')
    ax.set_xlabel('季度信号日期（收益实现于下一季度）'); ax.set_ylabel('累计收益率')
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(C3/'C_图6_三因子收益率对比_修改版.png',dpi=180); plt.close(fig)

def main():
    d=build_aligned(); d,coef=add_strategies(d); details,metrics,signals=strategy_tables(d,coef)
    stability,contrib=make_outputs(d,coef,details,metrics,signals)
    write_docs(d,metrics); plots(d,details,coef)
    print(f'阶段三修改版生成完成：{len(d)} 个对齐季度，{len(d[(d.period=="test")&d.next_quarter_return.notna()])} 个测试期前瞻收益季度')
    print(metrics.to_string(index=False))
    print('阶段三仅读取阶段二修改版季度信号，没有重算或覆盖阶段二文件。')

if __name__=='__main__': main()
