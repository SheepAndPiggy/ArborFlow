# 压驱湍流通道

本例把近壁重构、WALE、粗细面和可核查的动量负载放在同一个试验中。与[稳态抛物线](design.md#周期控制体合力)分开使用。求解、瞬时平面求积与时间窗内原始矩累加在 GPU 完成。按时间窗只下载一维统计和状态，Python 只用于事后与外部数据比较。

## 物理设置

- 周期单位盒，y=1/4 和 3/4 为静止平板，δ=1/4。外层时间 tₒ=t uτ/δ，uτ=0.05 是由压降给定的目标摩阻速度。gₓ=uτ²/δ=0.01，ν=uτ δ/182.088。实际统计仍须检验平均合力是否等于 2uτ²。
- 参考为 Lee 与 Moser，[Direct numerical simulation of turbulent channel flow up to Reτ = 5200](https://doi.org/10.1017/jfm.2015.268) 的标称 180 档 [均速](https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0180_mean_prof.dat) 和 [速度协方差](https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0180_vel_fluc_prof.dat)。这组数据的实测 Reτ 为 182.088。DNS 为 8πδ × 2δ × 3πδ，当前流体盒为 4δ × 2δ × 4δ。长波容纳能力和统计时长会影响比较。
- 参考 [ExaDG](https://github.com/exadg/exadg/blob/c72fc5e292b06781d8277b6eddef71ffe45cbeeb/applications/incompressible_navier_stokes/turbulent_channel/application.h) 的六次幂型扰动初值和 [Krank 等的 DG 通道研究](https://arxiv.org/abs/1607.01323)。本例使用确定性的周期正弦速度模态，以及由流函数生成的横向扰动。没有向流场注入参考 DNS 数据。
- `stationaryBoundary=true` 是外部网格调用者对边界回调作出的承诺。除显式重映射、重置外，几何、核矩、预条件权重、压力矩阵保持不变。相同坐标允许复用几何，DG 速度依旧逐迹保存。回调必须为静态且不得传入动作。设置 `--no-cache` 可以逐步重算作对照。此选项与动体模式冻结网格的 `adaptEvery=0` 语义不同。

## 执行和对照

将两份参考文件原样放入目录 DNS，脚本会检查 SHA-256。以下命令使用粗分辨率，便于核对数据流程。将根数、层数和步长作收敛研究后才适合判断精度。

```bash
build/diffibm_channel --roots 8 --level 3 --layers 2 --dt .0025 --steps 16000 \
  --sample-every 10 --report-every 200 --history output/ch32.csv
python3 tools/compare_channel.py DNS output/ch32.csv --start 4 --profile output/profile.csv
```

每个时间窗内等间隔采样。y 向剖面间距为最细叶边长的一半，在较大叶内按实际 Q2 多项式求值，x、z 用本叶 GLL 权重。共面两迹各占一半，反射上半通道时法向速度取反。中心面奇对称分量设为零。每次输出验证各平面的物理求积面积。脚本按完整时间窗长度加权，从原始矩计算波动和协方差，先做时空平均再开平方。参考数据未包含中心面，均速与方差取最近样点，雷诺剪切取零。相对误差为剖面上梯形积分的 L² 范数比。

CSV 中 u,v,w 及二阶矩已用 uτ 和 uτ² 无量纲化。load_ratio 为该窗单位密度合力除以 2uτ²。bulk_plus 来自窗末混合场的动量，脚本输出的 bulk_plus 则由窗内 W 均值剖面求积。两者在核带、采样时刻和积分规则上均有差别。首次施加浸入约束的脉冲、初始扰动和过渡过程须从统计中排除。报告多个相邻时间窗的偏差，单次输出和单一网格均不足以证明已统计收敛。

## 平板平均应力修正

`--wall-model` 仅用于本算例的静止、上下平行、周期均匀、与细叶面重合的壁面，要求 n≥32，每面固体侧至少三层、流体侧至少两层连续最细叶。启动时 GPU 构造两侧列索引并核对覆盖。其他形状没有使用这个假设。

[Spalding 关系](https://cpp.openfoam.org/v12/nutUSpaldingWallFunctionFvPatchScalarField_8H_source.html)连接黏性底层和对数层。采用 κ=0.41、E=9.8。在固定物理高度 d=δ/4 取局部 Q2 切向速度，按 [UMD 的代数应力模型说明](https://wmles.umd.edu/wall-stress-models/wall-model-algebraic/) 求解 u⁺ Y(u⁺)=|u|d/ν。Y 是 Spalding 给出的 y⁺。通过该标量方程隐式求导。流体对壁面的剪切是 (|u|/u⁺)² u/|u|，零速用 νu/d 极限。局部平衡假设对分离、强加速和压力梯度流有局限。

参考 [Mao 等 2026 年预印本式 (37)–(42)](https://arxiv.org/abs/2607.07443)，切向浸入冲量的积分须与壁面应力相容。本文保留 DG 的两级 BDIM 和法向约束。对每个压力投影前的流体候选 F 和浸入候选 B，测量

    J = ∫_column [(B−F) + (Wⁿ−Uⁿ) + Δt (1−μ₀)g]ₜ dy

下标 t 表示切向分量。积分取壁内 3h 到流体侧 2h 的各 DG 迹。单独扣掉每张平板的水平面积平均 J，同时加入局部应力的负冲量。用 sin²(πd/(2h))/h 将两项分配在距壁面 0 到 2h 的流体节点上，GLL 积分为 1。局部法向不变，位置脉动仍受 BDIM 约束。有限积分区、压力投影和固体内极小压力流动会造成模型应力和最终整体动量之间的差异。这个模型没有使用 DNS 给出的阻力或速度修正系数。求解器的 `wallShear()` 依然是由速度恢复的分子剪切，和这里的模型剪切有不同含义。

首次实验逐点消掉全部浸入反馈，引起过强的短波放大。参照 [Yang 等对壁面平行滤波的研究](https://doi.org/10.1103/PhysRevFluids.2.104601)，在 3×3 叶片上施加局部滤波，仍出现失稳。两版分别在第 800、1400 步报告非有限值，保留[失败记录](data/channel-rejected.txt)。最终只替换两张平板各自的均值，利用水平方向统计均匀性。保留每点局部应力。该处理是本项目的实验性设计，未移植到曲面或运动边界。

## 首次配对结果

[不作修正](data/channel32.csv)与[平均冲量修正](data/channel32-mean.csv)在 18432 叶、1024 个粗细交界面、n=32 的同一布局各运行 16000 步。第二个命令增加 `--wall-model` 即可复测。首节点 y⁺=11.38，属于明显欠分辨对照。参考场未作为初始解。剔除前 4 个外层时间单位后，40 个时间窗、800 个时刻得到以下[相对剖面误差](data/channel-comparison.txt)，雷诺剪切与波动 RMS 需要更长时间统计。

| tₒ∈[4,8] | U | u′ RMS | v′ RMS | w′ RMS | −〈u′v′〉 | 平均阻力比 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 BDIM + WALE | 18.33% | 33.57% | 28.75% | 38.26% | 56.80% | 1.374 |
| 增加平均冲量修正 | 6.78% | 24.67% | 10.23% | 14.68% | 37.98% | 1.058 |
