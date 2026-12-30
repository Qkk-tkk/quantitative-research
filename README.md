# 量化研究

在价格动量之外，财务指标与研报情绪能否提供增量信息？

[查看在线作品](https://vwap-execution-study-fmq.ingeniousmeringue16.chatgpt.site/quarterly-research.html)

## 做了什么

新版按披露日重建季度特征，用已兑现标签逐季训练岭回归。对照市场、技术、固定权重、三信号岭回归与去情绪模型，控制样本与费用口径。

## 文件与运行

安装 requirements.txt，运行 python -m unittest -v。完整数据格式及运行命令见《研究设计与运行说明.md》。originals 保存历史版本，新版入口为 research.py。

## 结果边界

新版自动测试使用构造数据，真实样本业绩尚待完整输入验证。

新增研究代码使用 AI 辅助开发。
