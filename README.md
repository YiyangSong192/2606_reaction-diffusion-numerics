# Gray-Scott反应-扩散方程数值方法比较

这是一个本科数值方法课程项目。项目以二维Gray-Scott反应-扩散模型为测试问题，比较Forward Euler、Classical RK4和IMEX Euler三种时间推进方法在误差、稳定性、运行时间和图案可信度方面的表现。

## 研究问题

二维反应-扩散方程经过空间离散后会形成大规模常微分方程组。显式方法实现简单，但时间步长过大时可能产生浓度爆炸、非物理负值或错误斑图；步长过小则会增加计算时间。本项目研究如何在结果可信、数值稳定和计算成本之间选择合适的方法与时间步长。

## 数值方法

- 二维五点差分Laplacian，周期边界条件；
- Forward Euler：一阶显式基线方法；
- Classical RK4：四阶显式方法；
- IMEX Euler：反应项显式、扩散项隐式，周期边界下使用FFT求解隐式扩散步骤；
- 小步长RK4作为数值参考解，而不是解析真解。

模型参数固定为：

```text
Du = 0.16, Dv = 0.08, F = 0.029, k = 0.057, dx = 1.0
```

所有实验使用固定随机种子，以便复现相同初始扰动。

## 项目结构

```text
reaction-diffusion-numerics/
├── run_all.py              # 一键运行主要实验
├── src/
│   ├── config.py           # 模型参数与实验设置
│   ├── model.py            # Gray-Scott模型和五点差分
│   ├── solvers.py          # Euler、RK4和IMEX Euler
│   ├── metrics.py          # RMSE、稳定性和斑图指标
│   ├── experiments.py      # 实验组织与输出检查
│   ├── plotting.py         # 绘图函数
│   └── io_utils.py         # CSV和输出路径工具
├── results/
│   ├── figures/            # 报告主要图像
│   └── tables/             # CSV实验结果
└── docs/
    └── method_notes.md     # 方法与实验说明
```

最终课程报告以单独提交的PDF为准，没有复制进GitHub项目目录。

## 环境依赖

建议使用Python 3.10或更高版本。

```bash
python -m venv .venv
```

Windows：

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS或Linux：

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

核心实验只依赖NumPy和Matplotlib，不需要GPU。

## 运行方法

在项目根目录执行：

```bash
python run_all.py
```

脚本会重新生成报告使用的主要图表和CSV，并在结束时检查关键输出是否存在。默认网格规模为`64×64`或`96×96`，适合普通笔记本运行。

运行核心数值测试：

```bash
python -m unittest
```

## 主要输出

主要图像包括：

- `baseline_snapshots.png`
- `accuracy_vs_dt.png`
- `accuracy_vs_dt_loglog.png`
- `stability_heatmap.png`
- `unstable_example.png`
- `mean_concentration_diagnostics.png`
- `dt_max_comparison.png`
- `runtime_vs_dt.png`
- `efficiency_tradeoff.png`
- `best_method_by_tolerance.png`
- `pattern_comparison.png`

主要表格包括：

- `accuracy_vs_dt.csv`
- `stability_scan.csv`
- `best_method_by_tolerance.csv`
- `reference_convergence.csv`
- `loglog_error_slopes.csv`
- `stability_criteria.csv`
- `mean_concentration_diagnostics.csv`
- `runtime_environment.csv`

## 结果概览

当前实验中，Euler、RK4和IMEX Euler在扫描范围内的最大稳定时间步长分别为`1.5`、`2.0`和`8.0`。Euler单步成本低，但较大步长容易失稳；RK4在小步长下误差较小，但仍受显式稳定性限制；IMEX Euler扩大了可稳定使用的步长，但它仍是一阶方法，并非在所有精度要求下都最优。

参考解收敛性检查比较了RK4的`dt=0.125`和`dt=0.0625`结果。该检查只能说明参考解在当前设置下对进一步减小时间步长不敏感，不能替代解析解或严格收敛证明。

## 注意事项与局限

- Gray-Scott模型是简化的无量纲模型，不能直接等同于真实生物组织。
- 运行时间只适合在同一机器和环境下做相对比较。
- 平均浓度曲线是稳定性诊断，不是质量守恒检验。
- `64×64`和`128×128`实验保持`dx=1`，因此属于网格规模敏感性检查，不是固定物理区域下的严格网格加密。
- 当`T/dt`不是整数时，程序使用最接近的整数步数。CSV同时记录`requested_final_time`和`actual_final_time`，便于区分计划与实际终止时刻。

## 说明

本项目为本科数值方法课程加分工程。代码在AI辅助下进行了结构整理，数值模型、实验设置、图表和报告结论由本人检查确认。
