# 周期脱涡与壁面时间序列

[DFG 2D-2](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html)使用与[稳态圆柱](sharp-cylinder.md)相同的几何、黏度和出口牵引。平均入口速度为 1，直径为 0.1，Re=100。此处仍在三维八叉树上沿展向周期挤出，使用恒定黏度的拉普拉斯扩散，关闭 SGS。用于核对层流分离和周期载荷。不能据此推断高雷诺数壁面解析 LES 的精度。

## 可复现输入

以下命令选相同的物理终点 t=27 和采样间距 0.002。每档都将最后 1000 帧逐面站位保存在文件中。选择 `--wall-reports` 的值时需要覆盖欲分析的完整周期。若省略该选项，`--wall` 仍只保存原格式的最后一帧。

```sh
build/arborflow_cylinder --re 100 --rows 6 --levels 2 --support .45 --depth .007 --cubic-band --dt .00008 --steps 337500 --report 25 --wall-reports 1000 --wall D.wall > D.out
build/arborflow_cylinder --re 100 --rows 8 --levels 2 --support .45 --depth .005 --cubic-band --dt .00005 --steps 540000 --report 40 --wall-reports 1000 --wall E.wall > E.out
build/arborflow_cylinder --re 100 --rows 12 --levels 2 --support .45 --depth .0035 --cubic-band --dt .000025 --steps 1080000 --report 80 --wall-reports 1000 --wall F.wall > F.out
python3 tools/compare_cycle.py D.out --wall D.wall --reference 20141124_dfg_bench2_official.zip
python3 tests/verify_cylinder.py 20141124_dfg_bench2_official.zip
```

[程序](../../apps/sharp/channel_cylinder.cu)使用当前离散速度的展向积分，`probe_v` 给出 (0.5,0.2) 的横向速度。报告文件仍区分物面牵引与离散反力。多帧壁面表在原 720 个角度站位前增加 step 和 time。压力使用出口基准，剪切取逆时针方向为正。积分和采样都在 GPU，CSV 写出和计算完成后的信号分析不在时间推进内。输出间隔不等于求解时间步。

## 周期的定义

[离线工具](../../tools/compare_cycle.py)按相邻升力极小值定义一个周期。取 t≥25 开始的所有完整周期，至少需要两个来核对漂移。每个极值用相邻三点二次插值，周期 T 对应 St=0.1/T。按基准的约定 mid 为极大和极小的中点，range 为峰峰值。按各自升力最小值对齐，每个周期取 256 个相位，核对阻力、升力、前后压差和横向速度的均方根差。相位误差与周期差分开报告。相邻周期变化大时不能称为稳定周期。分析工具不执行额外滤波或对齐拟合。

`--wall` 输入须是完整报告的连续末段。工具逐帧核对时刻、周向坐标、动压换算、组号和前后压差。在最后一个完整周期的半开区间内，分别检验上下半圆的有向 Cf 从正到负的变号。仅当一个半圆只有一个候选且区间两端属于同一连续迹时才报告角度。跨组、多候选和缺失的帧计入 unresolved。瞬时壁面剪切零点不等同于非定常流的物质分离线。

## 独立参考与自检

[FeatFlow 提供的高阶力积分数据](https://wwwold.mathematik.tu-dortmund.de/~featflow/media/dfg_bench2new_2d/20141124_dfg_bench2_official.zip)中选择 lv6_dt4 的 bdforces 和 pointvalues。以物理时间对齐，文件内局部步号每 160 点重新计数。参考探针行的纵坐标为 0.199999，和求解器中心线相差 10⁻⁶。[分析记录](data/sharp-cycle-check.txt)给出原包校验和与最后一段完整参考周期。t≈9.66091 至 9.99221，T≈0.331300，St≈0.301841。这些数值来自参考文件，未用作边界条件。

独立检查还覆盖合成信号的周期、剪切变号、跨缝、精确落在采样点的周期端点、缺帧、缺行、错误的雷诺数及非零净流量。两个架构上对比相同的 4 步计算，单帧文件与多帧最后一次输出的八个站位字段逐字节相同。另各核对一次 Re=100 的 400 步、四帧短算，短算仅检验观察量与文件格式。
