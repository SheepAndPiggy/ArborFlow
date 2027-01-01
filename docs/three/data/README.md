# 三维验证数据索引

[回到求解器](../../../README.md) · [结果摘要](../validation.md) · [算法和算例设置](../design.md) · [分阶段记录](../../../PROGRESS.md)

本目录保存原始输出、独立读回和配对计时。表中优先列出仍可通过现有程序复测的算例。文件来自不同开发阶段，同一物理方案的等价 CUDA 改写也会改变浮点运算顺序。精确重现时先固定生成器、编译架构、积分步长、物理参数与统计窗。

[编译器、版本和全套回归](release-check.txt)记录了三维默认构建与开启二维参考的构建所运行的测试名称。两套构建包含重复的三维测试。

## 解析与近壁

- [有限板](sharp-plate.txt)及[满展向振荡](sharp-plate-motion.txt)核对双侧压力、开口通量和[极小流体片](sharp-plate-roundoff.txt)。[尖端](sharp-tip.txt)和[随动转移](sharp-tip-motion.txt)有历史反例，[柱体求积](sharp-tip-integration.txt)列出新旧计时与逐次换树的结果。
- [六条切向三次带轨迹](sharp-cylinder-band.txt)和[三档非定常脱涡](sharp-cycle.txt)分别对应 DFG 2D-1 和 2D-2，见[周期与相位约定](../sharp-cycle.md)。

尖锐物面分支的对照记录包括[曲壁质量、收支和方向导数](sharp-frame.txt)、[未通过的局部空间](sharp-vortex-rejected.txt)、[轴向体积分和整步耗时](sharp-column.txt)、[圆柱外流 Re=20](sharp-cylinder-20.txt)和[压力辅助空间](sharp-auxiliary.txt)。各自的试验条件见[圆环解析涡](../sharp-rings.md)、[圆柱基准](../sharp-cylinder.md)和[联合投影](../sharp-motion.md#聚合单元常数模态的辅助压力空间)。

| 需要验证的量 | 数据和解释 | 程序 |
|---|---|---|
| 光滑速度、压力与时间阶 | [ABC 加密序列](abc-refinement.txt) · [误差定义](../design.md#光滑解析速度与压力) | [accuracy.cu](../../../tests/three/accuracy.cu) |
| 近壁速度和剪切 | [短时层流](nearwall-close.txt) · [旋转 90°](annulus-quarter.txt) · [非稳态振荡](oscillation-quarter.txt) | [nearwall.cu](../../../tests/three/nearwall.cu) · [oscillating.cu](../../../tests/three/oscillating.cu) |
| 体压力和单侧壁压 | [体压力](pressure-accuracy.txt) · [壁压与冲量](wall-pressure.txt) · [方向差分](wall-trace-gradient.txt) | [压力说明和复测](../pressure.md) |
| 膜片穿透、有效厚度 | [变正则化活塞](piston-scaled.txt) · [625 步薄板](membrane-scaled.csv) · [适用条件](../membrane.md) | [piston.cu](../../../tests/three/piston.cu) · [membrane.cu](../../../tests/three/membrane.cu) |
| 运动三角面上的力和力矩 | [球阵列启动](facet-sphere.txt) · [载荷切线](facet-gradient.txt) · [输出切线](surface-vtu-gradient.txt) · [同窗受力](force-windows.csv) | [压力、剪切和动量三项比较](../pressure.md#运动翼同窗合力比较) |
| 黏性球面取样 | [无限域解析场](stokes-field.txt) · [曲率恢复](../stokes.md) · [周期稳态阻力](drag32-both.csv) | [stokes.cu](../../../tests/three/stokes.cu) · [周期球阵列](../../../tests/three/bench_drag.cu) |

## 动态八叉树与控制

[21f764e 联合复测](trajectory-release.txt)覆盖下表的跨 401 次换网格切线、柔性翼五档扰动、两个 GPU 后端和两种训练策略。下表还链接各模块开发时的独立记录。

| 任务 | 主要证据 | 解释 |
|---|---|---|
| 动态椭球 | [2200 步](motion-close.csv) · [同拓扑差分](ordered-motion.txt) · [扰动导致的换树](geometry-step-sweep.txt) | [大位移切线](../design.md#穿过周期缝的长期形变导数) |
| 有限翼与弯曲 | [尾迹加密](flexible-facets.csv) · [几何和场回读](flexible-facets-audit.txt) · [五档差分](bend-fan.txt) | [材料模态](../design.md#从顶点模态到展向弯曲) |
| 周期三角面 | [两次跨缝](crossing.csv) · [回读](crossing-readback.txt) · [三向平移等价性](periodic-translation.txt) · [2∶1 修复](seam-balance.txt) | [周期窗口](../periodic.md) |
| 加密判据 | [平移涡](wake-vortex.txt) · [形变导数](wake-derivatives.txt) | [涡量驱动](../design.md#随流场移动的加密区) |
| GPU 动作与观测 | [双动作](control-close.txt) · [随物面压力反馈](wall-feedback.txt) · [控制频率](control-bench.txt) | [设备与接口](../control.md) |
| 短时训练 | [JVP](controller-jvp-close.txt) · [REINFORCE](controller-reinforce-close.txt) | [留出工况](../control.md#最近探针的复验) |

## 湍流与性能

[固定通道长窗](../resolved-validation.md#两档雷诺数的长时间对照)分为 [180](resolved-wall-long-180.csv) 和 [550](resolved-wall-long-550.csv)。相同短窗的加密对照见 [180](resolved-refinement-180.csv) 和 [550](resolved-refinement-550.csv)。四分片[启动失稳](resolved-stability-550.txt)和[黏性模态增益](resolved-diffusion-550.txt)单独保存。

- 固定壁面三维通道先看[当前投影和守恒](../resolved-channel.md#r2-法向相容与联合动量)。[初版压力](resolved-pressure.txt)、[约束后复测](resolved-orthogonal.txt)、[非节点精度](resolved-refinement.txt)、[整步收支](resolved-step.txt)、[壁面冲量](resolved-impulse.txt)和[同卡耗时](resolved-speed.txt)采用不同测试，计时范围见各节。
- Taylor–Green 涡的[各代试验](dns-comparison.txt)包含早期方案。比较当前 WALE 设计时按[六条记录表](../validation.md#taylorgreen-涡)选择所需配置，同时查看[能量收支](energy-budget.txt)。参照文件和校验方式见 [compare_tgv.py](../../../tools/compare_tgv.py)。
- 槽道的[分窗统计](channel-comparison.txt)包含相邻半窗和整段。原始文件按 n 和处理方法区分。例如 [64 档平均冲量](channel64-close.csv)和[64 档平均梯度](channel64-mean-gradient.csv)都用间距 1。对照前使用 [compare_channel.py](../../../tools/compare_channel.py) 验证外部参考文件及时间窗。各列定义见[槽道说明](../channel.md)。
- 完整步和局部算子计时用途不同。按[计时边界](../validation.md#gpu-性能与计时边界)阅读[完整步](flow-ordered.txt)、[大网格](flow-large.txt)、[Nsight](nsys-ordered.txt)、[静止缓存调用计数](static-reuse.txt)、[动量优化](momentum-screen.txt)及[压力校正](projection-operators.txt)。硬件计时取决于显卡、功耗、驱动与共享负载。带跟踪或共享计算的记录不能直接和空闲 GPU 的事件时间相除。
- 图像复测见 [validation_plots.py](../../../tools/validation_plots.py)。[两面切片](wing-planes.npz)和[跨缝切片](crossing-plane.npz)均保留叶起点、边长和 9 个面节点值，来源是 [wing_sections.py](../../../tools/wing_sections.py) 读取的真实 VTU。

## 失败对照

[失稳的局部应力强制](channel-rejected.txt)、[法向分支翻转](bend-before-normal.txt)、[壁压零点及等距投影问题](wall-trace-before.txt)、[膜片假力](membrane-spurious.csv)及[失败的 BPX 权重](gpu-followup.txt)用于定位问题。它们记录历史或独立候选，不应当作最终可用参数。
