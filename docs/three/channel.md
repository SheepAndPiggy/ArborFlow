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
