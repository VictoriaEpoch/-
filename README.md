<<<<<<< HEAD
# -
过控实验一二三代码，包括对象整定，连续pid与离散pidt控制
=======
# 实验数据处理

这个仓库整理了一组围绕实验流量数据的分析脚本，主要包含以下几条线：

- 原始数据读取与稳态识别
- 对象建模与逐段验证
- PID 整定与超调优化
- 平均曲线对比与模型拟合

## 目录说明

- `processing.py`：读取原始 Excel 数据，并构造后续脚本共用的数据段。
- `func_find_data.py`：基于局部斜率和流量阈值自动识别稳态区间。
- `step3.py`：对象建模的最终版脚本，保留最终流程和结果汇总。
- `pid整定.py`：PID 整定分析脚本。
- `pid超调优化.py`：PID 超调优化脚本。
- `阀门特性.py`：阀门特性数据绘图脚本。
- `原始数据/`：实验原始 Excel 数据。
- `output/`：原始找数据脚本输出图。
- `PID整定结果图/`：PID 整定结果图。
- `PID超调优化结果/`：PID 超调优化结果。

## 运行前提

- Python 3.13
- 常用依赖：`numpy`、`pandas`、`matplotlib`、`scipy`、`control`、`openpyxl`

## 使用方式

一般先运行 `processing.py` 或直接调用 `func_find_data.py` 获取原始分段与稳态识别结果，再运行 `step3.py`、`pid整定.py`、`pid超调优化.py` 等脚本生成对应结果。

## 说明

本仓库当前保留的是整理后的最终版脚本和结果目录，适合继续补充实验分析、整理报告或扩展新的建模实验。
>>>>>>> cd74b5b (Add experiment data processing project)
