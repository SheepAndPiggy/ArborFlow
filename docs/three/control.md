# 设备端控制和探针

## 使用方式

编译目标 arborflow_control 生成 libarborflow_control.so。仅 C++ 求解器不需要 Python。Python 示例需要当前设备可用的 GPU 版 PyTorch 或 CuPy，不要求两者同时安装。默认从仓库的 build 目录加载，可用 ARBORFLOW_LIBRARY 指定绝对路径。

```bash
cmake --build build --target arborflow_control
export PYTHONPATH="$PWD/python"
export ARBORFLOW_LIBRARY="$PWD/build/libarborflow_control.so"
python tests/control_python.py torch
python examples/train_spin.py
```

```python
import torch
from arborflow import FlowEnv

xyz = torch.tensor([[.65, .52, .505]], dtype=torch.float64, device="cuda")
with FlowEnv(xyz, steps_per_action=4) as env:
    obs = env.reset()
    for _ in range(20):
        command = (-.3 * obs[0, 1:2]).detach()
        obs = env.step(command)
    print(env.report())
```

- 一个实例维护一条轨迹。每个动作是相对基准角速度的增量，单位为弧度/无量纲时间。角度按动作历史积分，作用持续指定子步。下一次调用若改变速度，不会改变此前已积累的角度。reset 恢复物面、八叉树、流场、压力统计及动作历史。参考 [HydroGym 的动作区间说明](https://dynamicslab.github.io/hydrogym/docs/concepts/actions/)，此处选择区间内常值。
- 坐标是单位盒中固定的世界坐标。输出为 N×5 的 [u,v,w,修正压力,有效标志]。速度采用连续加权的局部 Q2 插值，压力取所在叶 Q1 的值，落在间断面时采用正侧迹。压力没有物理压力恢复。探针位置无效、所在单元受核带污染、无可用流体支撑或压力失败时输出全零，必须读取最后一列。特别注意初始投影的压力不能作稳态压力。
- directional=True 时输入是 [动作,方向种子]，输出为 N×5×2，最后一维为 [主值,切线]。每一步都会从前一步的状态切线继续传播。非光滑的拓扑、探针有效性和最近特征切换不包含在导数内。输入必须为连续、同一 GPU 上的 float64 张量且不要求 PyTorch 自动求导。此接口直接给出前向方向导数，未实现 PyTorch 反向伴随。
- 底层通过 [C ABI](../../include/arborflow/three/control.h) 接受设备指针。采用 [PyTorch CUDA 流的生命周期规则](https://docs.pytorch.org/docs/main/notes/cuda.html) 和 [CuPy 的设备互操作规则](https://docs.cupy.dev/en/stable/user_guide/interoperability.html)。在调用方流和求解器默认流间记录、等待 CUDA 事件。探针由调用方持有且不能在运行中调整大小。返回的观测由调用方独立分配，后续推进不覆盖。单独调用 report 会同步并下载健康标量。生成器及压力布局仍有少量尺寸和状态同步，不在每步回传场变量。多实例不代表融合的向量化环境。
- 同一实例支持 surface 参数加载 STL/VTU，相同的角速度增量会进入 GPU 顶点运动。传入物面时请按几何位置设置 pivot，并控制运动包络。若需要跨越周期缝，设置 periodic_surface=True 并满足[区域边距](periodic.md#适用范围)。

### 核对离散网格轨迹

`FlowEnv.leaf_layout()` 按求解器的叶序返回独立的 N×2 CUDA int64 数组，两列是 Morton 编码和八叉树层级。PyTorch 和 CuPy 都使用调用方的当前流。无论是否带方向，网格布局均无切线列。底层 `arborflow_leaf_layout` 用空输出和 count=0 查询所需行数，传入正确容量时复制并返回相同行数，失败返回 −1。C++ 可直接用 `grid().codes` 与 `grid().levels` 的借用设备指针。

- 在相同根格、编码分辨率及坐标约定下比较全体叶。此方法可以发现单元数量相同、局部位置不同的改动。采样之后的换树不会覆盖已有快照。
- 要核对每个子步，取 steps_per_action=1，从初始化开始保存快照。同一个动作要按原来的时长保持。例如每四步反馈一次时，连续调用四次 `step(action)` 并取快照，然后才用最后一个观测更新动作。中间再次读取探针并不改变压力历史或载荷时间窗。
- 一个快照占 16N 字节。默认推进不保留历史。短轨迹检查可逐帧存下，长轨迹可将两条轨迹同步推进并立即在设备上比较。即使所有布局一致，还要检查可见性、最近特征、采样有效标志和动作跳变。

## 随物体运动的单侧测点

积分会把薄膜两侧的压力相减、黏性载荷相加。要分辨各侧，使用 `Solver::sampleSurface` 或 `FlowEnv.sample_surface`，直接访问任意数量的原始三角面。位置用材料坐标固定在三角形上，无须逐帧查找最近面，也不依赖 LBVH 排序。求解器用同一条物面法向重构压力和黏性应力，剔除后者的法向分量得到切应力。切向投影可对照 [SU2 的实现](https://github.com/su2code/SU2/blob/f2ebfbeda3a0a95a0ea42bb530d495ff732b698c/SU2_CFD/src/solvers/CNSSolver.cpp#L914-L917)。本接口保留有符号向量，法向从物体指向流体，应力为流体作用在壁面上的力。

```python
# 沿用 GPU 上的 xyz，板的第 0 个面按 (0,2,1) 排列
sites = xyz.new_tensor([[0, .2, .3, 1], [0, .2, .3, -1]])
with FlowEnv(xyz, surface="examples/plate.vtu", pivot=(.475,.49375,.5),
             membrane=True, membrane_shift=True, probe_gap=2.5,
             layers=3, speed=.4, heave=.015, spin=.83, background=.25) as env:
    obs = env.step(xyz.new_tensor([.03]))
    sensor = env.sample_surface(sites)
    jump = sensor[0, 0]-sensor[1, 0]
    valid = sensor[:, 11].prod()
```

输入为连续 FP64 设备数组 [N,4]。一行依次是从 0 开始的原始面序号、第二和第三顶点的权重 b、c 及侧别。第一顶点权重为 1−b−c，每项需非负。侧别 +1 沿原始面法向，仅膜片允许 −1。上例的初始材料位置为 (.395,.49375,.398)。共边和尖角处沿指定面采样，不跨面平均。输出 [N,13] 的列从零起编号。

| 列 | 量 |
|---|---|
| 0 | [单侧壁压](pressure.md)，已减 μ₀ 加权流体平均压力 |
| 1–3 | 切应力的三个世界坐标分量，分子黏性项 |
| 4–6 | 面向采样侧的单位法向 |
| 7–9 | 当前材料点位置。有效壁模式的实际采样面沿法向偏移 a，中面模式无偏移 |
| 10 | 减去的平均压力。第 0 列加此值与固定探针同压力零点，二者的空间重构不同 |
| 11、12 | 压力和剪切有效标志 |

有形变时测点随三个顶点共同移动。方向模式输出 [N,13,2]，固定面号、重心权重和侧别，传播位置、朝向、应力和参考压力的导数。动作突变帧、遮挡、非法输入行或近壁支撑不足返回全零。启动瞬间仅有冲量除以 Δt，不能报告稳态压力或剪切。压力零点须和基准压力对齐。

[解析应力测试](../../tests/three/surface_load.cu)同时扰动三角形宽度、压力参考和运动黏度，逐量核对单侧值和切线。[窄缝测试](../../tests/three/visibility.cu)分别核对内外侧有效性。[双库测试](../../tests/control_python.py)在非默认流上比较四段动作历史后的中央差分，取 h=1e−5。两种薄板处理和柔性翼六组结果中，压力、剪切、法向和位置的最大相对差分别为 9.41e−7、1.52e−7、8.45e−6 和 3.06e−8。测试网格的变化次数和末帧叶数与对应差分一致。该结果用于检验设备接口和采样导数。

## 截面系数与剪切变号

[CUDA 截面接口](../../include/arborflow/three/section.cuh)接收一条从上游到下游有序的开放测线。上下表面各传一条，切勿穿过尖锐后缘将两条拼在一起。s 取固定的材料标号，例如初始 x/c。坐标点由当前物面提供，非等距内点按 s 做三点二次微分，端点取单侧割线。方向投影到当前面的切平面并归一得到 t。输入位置为连续物面坐标，不能在邻接测点之间人为折回周期盒。

    Cp = (p_wall + p_mean − p_ref) / q_ref
    Cf = τ_wall · t / q_ref                    q_ref = ρ U_ref² / 2

单位密度。p_ref 与固定体场探针同压力零点，p_wall 已经减过 p_mean。q_ref 由使用者给出，不从局部速度或运动壁速推定。参考压力失效时 Cp 无效，切应力仍可独立使用。非正动压使两个系数都无效。这里采用[壁压重构](pressure.md)和分子剪切，测量精度仍受空间离散与 LES 近壁分辨率限制。

```python
# 单侧 sites 按 reference_x_c 的严格递增顺序排列，均为 CUDA FP64 张量。
obs = env.step(command)
wall = env.sample_surface(sites)
ref = obs.new_tensor([0., .5*.25**2, 0.])
ref[0], ref[2] = obs[0, 3], obs[0, 4]
c = env.section(wall, reference_x_c, ref)
z = env.friction_zeros(c, reference_x_c)
```

c 的四列为 Cp、Cf、压力有效、剪切有效。可先对每个材料点作时间平均，平均时保持方向一致，任一无支撑样本都不应当作有效零值。z 的四列为零点位置、括区斜率、方向、可用切线标记。每次返回 N 行，无须将点数回传 CPU。严格翻号时把根放在左端行，方向 −1 是正到负，+1 是负到正。没有翻号的行为 0。孤立精确零在两邻点符号相反时只记录一次，此时不报告切线。零平台、端点的零和无效区间不补根。对于倾斜或过平的弱信号，应单独检查方向、噪声和斜率。

在稳态二维流动中，上述负向和正向翻号可用于判定分离与再附。对严格括区，在离散直线上求根并对分式直接求导，与 [Boujo 与 Gallaire 的式 (4.9)–(4.10)](https://arxiv.org/pdf/1411.2388#page=7) 所用隐式关系 δs=−δCf/∂ₛCf 一致，分母很小时位置极敏感。对非定常或三维流动只报告指定截面的剪切变号，参考[非定常物质分离理论](https://www.georgehaller.com/reprints/flowsep.pdf#page=2)。多次翻号全部保留，测线的选择或括区改变不求导。

[运动制造解](sheet.md) n=32 的两侧共得到 4 个严格括区。分别扰动振幅 ±1e−6 后，零点位置的切线与中心差分最大绝对差为 1.34e−8。该值衡量导数实现，正面零点与解析位置的最大偏差另为 0.00380 个波长。非默认流上的 PyTorch 与 CuPy 测试还包括非等距弯曲测线、参考动压切线、无效区和连续零。实际运动薄板的 Cp 和带符号 Cf 切线对差分的相对差分别小于 1.20e−8 和 3.21e−10。

[有限翼示例](../../examples/wing_section.py)读入生成器标准 NACA 0012。z=0.505，沿每侧 64 个弦向面段分别取中点，p_ref 取 (0.12,0.5,0.5)，U_ref=0.25，ν=0.0000625，Re_c=1600。以 625 步走到 t=0.25，输出 t=0.20 至 0.25 六帧的梯形平均和末帧值。输出位置为初始 x/c。该短窗仅用于启动和测线核验。

```bash
python examples/wing.py "$output/wing"
python examples/wing_section.py "$output/wing" "$output/section128.csv" --level 5
```

## 短训练实验

[train_spin.py](../../examples/train_spin.py) 参考 [Vanilla Policy Gradient](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)，用 REINFORCE 的余下回报和相同情景的无控制基线。策略参数只有一个增益，均值由探针 y 速度乘增益给出，使用一对正负高斯扰动，经 tanh 限制为 ±2。策略梯度只通过策略分布计算。每段回报为 −(v/0.02)²−0.01(ΔΩ/2)²，训练目标是抑制局部横向运动同时约束控制幅度。时间步长 0.0015，每 5 个子步改变一次动作，共 10 个动作。训练平移速度为 0.15，升沉幅度 ±0.022。留出速度 0.19，升沉幅度 ±0.015，两种正负工况互为镜像，不代表两个独立统计样本。

[训练记录](data/feedback.txt)来自固定随机种子 41、10 次 Adam 更新，比较确定性策略与无控制。仅是短时闭环和训练接口检验。该体内探针在仿真中可用，真实系统需要单独建立传感器可观测性。没有验证减阻、成本最优、长时控制或更广泛的泛化。

## 合力作为奖励

在 reset 后调用一次 `env.load()` 建立参考动量。然后每次调用返回上次采样以来的平均 [Fx, Fy, Fz, Δt, valid]。切线版形状为 (5,2)，首列主值，次列导数。输出和探针一样保留在调用者的 GPU 上。首帧以及投影失败时 valid 为零，区间数据不可用。report 和 observe 不会重置该区间。同一时刻多次采样返回同一个结果。

```python
obs = env.reset()
env.load()
obs = env.step(command)
fx, fy, fz, interval, valid = env.load()  # directional=False
reward = -fx * valid
```

此例假设固定世界轴上的正 x 合力为希望减小的方向。若存在来流方向变化，须先投影到实际阻力方向。训练时应将失败轨迹单独终止或屏蔽。物理假设和精度见[动量平衡](design.md#周期控制体合力)。

## 同时控制转速和弯曲

先按 [README](../../README.md) 用 `--flexible` 生成参考翼和缩放后的 `bend.disp`。带有弯曲模态的环境动作改为 [转速增量, 模态系数的附加速率]。第二项按时间积分并叠加到规定的正弦幅值。角度和位移两种状态都跨动作保留。reset 同时清零，动作变化不会回改上一时刻的形状。Python 的 bend 默认为零，表示只有控制输入引起弯曲。命令行有模态且省略 --bend 时会播放单位振幅的规定运动。

```python
import torch
from arborflow import FlowEnv

xyz = torch.tensor([[.54, .608, .578]], dtype=torch.float64, device="cuda")
with FlowEnv(xyz, surface="build/flexible/wing.vtu", bend_mode="build/flexible/bend.disp",
             pivot=(.45, .5, .5), speed=0., spin=.8, heave=.005, stretch=.04, bend=.85,
             dt=.0004, nu=.0000625, roots=8, level=4, background=.25, drive=.01,
             directional=True) as env:
    env.load()
    action = xyz.new_tensor([[.02, .5], [.35, 1.]])
    obs = env.step(action)
    force = env.load()  # [5,2], Fx/Fy/Fz/dt/valid with directional derivatives
```

常规动作形状为 (2,)，方向模式为 (2,2)，每行的第二列都是该通道的种子。未提供模态时，原单通道 API 的形状不变。C 接口 `arborflow_create_case` 用独立的 ArborFlowCase 扩展场景，保留原有 ArborFlowConfig 和创建函数。

`python tests/control_python.py torch build/flexible` 和 CuPy 同一用例对四个时变动作做整段中心差分。[非默认流结果](data/control-flexible.txt)中方向模式与相同输入复位结果一致。16 个子步的速度和合力导数相对差分别约 6.23e-6 和 1.31e-5。一阶前向导数对拓扑跳变、接触和执行器饱和不作光滑保证。动作必须自行限制在几何包络内。

[三点重构版本的 REINFORCE 复测](data/feedback-cubic.txt)仍用 10 次 Adam 更新和固定种子 41。留出工况的横向速度 RMS 为 0.01251505 和 0.01213820，下降 3.01%。上下镜像并不增加独立样本数。该实验使用单一转速控制，双动作接口另外用导数和复位检验。

## 流动加密

外部策略可在创建 `FlowEnv` 时给出 `wake_tol` 和 `adapt_every`。底层新入口 arborflow_create_adaptive 按独立参数传入阈值，保留之前两个创建函数和配置结构体的布局。[测试记录](data/control-wake.txt)中 `wake_tol=.02`，每 4 步更新一次。有限翼 4 个动作后由 8492 叶变为 9738 叶。注意这条回归只核验加密和设备接口。动作切线的整段有限差分另以几何加密验证，额外的流场加密切线验算见[跨接缝与弯曲试验](data/wake-derivatives.txt)。

## 用 CFD 切线直接更新策略

[WaterLily 的可微分浸入边界示例](https://arxiv.org/abs/2407.16032)展示了通过离散流体演化获取目标函数导数。本例把前向方向导数接入一个可核验的标量闭环策略。记 q=v/0.02，a=tanh(g q)，实际角速度增量为 2a。增益 g 的种子为 1，每个动作的导数为 2(1−a²)(q+g q′)，q′ 来自上一步流场。费用包括归一化横向探针速度平方和动作平方。轨迹回报及其导数都在 CUDA 上累加，Adam 也显式使用设备步数状态。每段结束同步健康信息。每轮打印更新后增益和更新前回报。JVP 模式为确定性目标优化，REINFORCE 模式对带噪策略采样。两者训练中的回报并不等价，最终对照统一使用无噪策略。

```bash
export PYTHONPATH="$PWD/python"
export ARBORFLOW_LIBRARY="$PWD/build/libarborflow_control.so"
python examples/train_spin.py --method reinforce --updates 10 --seed 41
python examples/train_spin.py --method jvp --updates 10 --seed 41
```

下表采用包含法向重构的同一物理配置，策略在留出速度和升沉幅度上不再更新。单个情景有 10 个动作、50 个求解步。原始两种正负升沉为镜像。

| 方案 | 最终增益 | 无噪留出回报 | 留出横向 RMS | 相对下降 |
|---|---:|---:|---:|---:|
| 无控制 | 0 | −3.94354 | 0.01255953 | — |
| [REINFORCE](data/controller-reinforce.txt) | 1.23680 | −3.74207 | 0.01217461 | 3.06% |
| [闭环 JVP](data/controller-jvp.txt) | 1.40260 | −3.72803 | 0.01214047 | 3.34% |

闭环 JVP 对比增益扰动 ±1e-5 下的原始求解器回报中心差分。零增益时相对差 4.97e-9，训练后非零增益时为 3.05e-10。这里没有为任意参数量的 PyTorch 模型实现反向传播。单次训练和单一留出速度仅说明短时控制链可工作，不能据此比较两类方法的普遍优劣。

## 最近探针的复验

上面的历史对照使用 R=3h。主程序采用 R=2h 之后，用相同种子 41、两个训练情景、学习率 0.15、10 次 Adam 更新重新执行。两次训练都采用确定性策略在同一留出情景上评估。

| 方案 | 最终增益 | 无噪留出回报 | 留出横向 RMS | 相对下降 |
|---|---:|---:|---:|---:|
| 无控制 | 0 | −3.37547 | 0.01161976 | — |
| [REINFORCE](data/controller-reinforce-close.txt) | 1.23311 | −3.20508 | 0.01126475 | 3.06% |
| [闭环 JVP](data/controller-jvp-close.txt) | 1.40820 | −3.19220 | 0.01122987 | 3.36% |

初始和最终增益的整段回报导数相对中心差分误差分别为 3.08e-9 和 1.51e-9。不同取样间隔影响数值基线，不能跨两张表比较控制收益。柔性翼双动作复验见[设备数组结果](data/control-close.txt)。PyTorch、CuPy 非默认流均通过，探针和合力方向误差约为 1.11e-5 和 1.30e-5。另一个开启流动加密的轨迹从 8492 增至 9710 叶。

## 零厚度膜片控制

使用 [BDIM-σ 中面接口](membrane.md)时，无模态的膜片保留单一转速动作。未指定 stretch 时膜片取零，实体保持 0.1。所有薄膜均要求零伸缩。新入口 arborflow_create_wall 在原场景参数外接收 wake_tolerance、probe_gap 和 membrane，旧 C 入口保留原有签名。使用同一版编译的 Python 模块与动态库。

```python
import torch
from arborflow import FlowEnv

x = torch.tensor([[.535,.67,.52], [.72,.64,.57]], device="cuda", dtype=torch.float64)
with FlowEnv(x, membrane=True, surface="examples/plate.vtu", probe_gap=2.5,
             layers=3, pivot=(.475,.49375,.5), speed=.4, spin=.83, heave=.015,
             background=.25, dt=.0006, nu=.0000625,
             steps_per_action=10, directional=True) as env:
    env.reset()
    env.load()
    obs = env.step(x.new_tensor([.1, .4]))
    force = env.load()
```

真实中面模式可用 `membrane=True, membrane_moment=True` 或 `membrane=True, membrane_shift=True`，配合 `surface` 和 `bend_mode` 路径。转速与弯曲速率的动作布局与[柔性翼](#同时控制转速和弯曲)一致。需要通过频繁的通量过零过程时，可加入 [smooth_upwind=True](design.md#面通量过零时的切线)。C++ 设 Options::smoothUpwind，C 接口在 wall_type 中并入 ARBORFLOW_SMOOTH_UPWIND。计算中心差分时两个扰动也须用相同开关。可按 [README](../../README.md#运行示例) 生成示例，再用两个设备数组后端独立复验。

```bash
PYTHONPATH=python python3 tests/control_python.py torch --flexible-sheet output/flexible-sheet
PYTHONPATH=python python3 tests/control_python.py cupy --flexible-sheet output/flexible-sheet
```

在非默认流上执行四个双分量动作共 16 个子步。两种后端的末步探针与区间合力方向导数相对差分别为 2.40e−10 和 5.59e−10，八个双侧材料样本均有效。再启用尾迹加密与周期窗口，叶数从 3,228 增至 8,170。这部分检查设备回放与形状控制接口。

[实际交互记录](data/control-membrane.txt)覆盖 4 个动作、40 个子步和 2 次重映射。膜片总力按物理排水体积为零处理。请留意两侧的流体和有限数值厚度对近壁取样的影响。

## 闭环吞吐量

[bench_control.py](../../examples/bench_control.py)直接调用训练示例中的 episode 和 trajectory_jvp，固定增益为 1，使用非默认 CUDA 流。每次复位后有 10 个动作、每个动作 5 个求解子步，包含探针、策略、代价、复位以及整段健康检查。没有把创建对象、更新优化器和输出 VTU 计入。参考 [PyTorch CUDA 计时说明](https://docs.pytorch.org/docs/stable/notes/cuda.html)，每个配置预热一轮，分开记录 CUDA 事件及以同步为终点的墙钟时间，取 5 轮中位数。带切线和主值的回报在同一更新周期下要相符。

```bash
export PYTHONPATH="$PWD/python"
export ARBORFLOW_LIBRARY="$PWD/build/libarborflow_control.so"
python examples/bench_control.py
```

[本机 RTX 5070 Ti 记录](data/control-bench.txt)采用 CUDA 13.4 Release 求解库和 CUDA 12.8 版 PyTorch 2.8.0。单环境、FP64，6 根、最高层级 3，dt=0.0015，末帧 1322 叶、3 次网格变化。两种模式都计算相同的 WALE 和 BDIM。两档加密间隔均每步重算物面。

| 请求调整八叉树的间隔 | 主值整段墙钟 | 主值动作/秒 | 带切线整段墙钟 | 切线动作/秒 |
|---:|---:|---:|---:|---:|
| 1 步 | 185.14 ms | 54.0 | 362.33 ms | 27.6 |
| 5 步 | 168.53 ms | 59.3 | 343.56 ms | 29.1 |

两档主值总回报分别为 −6.401025 和 −6.400993。加密间隔改变了轨迹，不能把动作频率的差全部归为等价加速。快速运动或临界小间隙下要重新检查覆盖。这里是给定小规模轨迹的环境交互时长，未测多环境并发或真实训练的样本效率。

## 随物面运动的压力传感器

导入三角网格后，`total, faces = env.surface_load()` 返回当前时刻原始面序的一组 GPU 数组。PyTorch 与 CuPy 继续使用调用方的当前流。每次调用按需在 GPU 做[实际物面积分](pressure.md#真实运动三角面上的力与力矩)。只有主动读取时才有这笔计算和输出缓冲的成本。调用不会推进时间、取走 `env.load()` 的动量窗口或改变物体姿态。

| 输出 | 主值形状 | 按 Python 索引的内容 |
|---|---|---|
| total | (12,) | 0:3 压力合力，3:6 黏性合力，6:9 关于当前枢轴的力矩，9 面积，10 完整覆盖比例，11 全体有效标记 |
| faces | (N,12) | 0 壁压或薄膜压差，1:4 黏性牵引，4:7 单位法向，7 面积，8:11 该面的力矩积分，11 覆盖比例 |

N 为原始三角面数。`directional=True` 时两者均增加长度 2 的末维，依次为主值和切线。对覆盖和有效性不传播导数。闭合实体的压力零点是流体体积均值，压差传感器可避免零点漂移。物面没有独立的着色面重新编号。几何改变后保留同一材料三角形的索引。只有 faces[:,11]==1 的行具有完整应力数据。全体结果要求 total[11]==1。解析椭球没有三角面编号，调用此接口会报错。

在动作变化的第一个子步，壁面瞬时加速度不连续，表面法将该时刻标为无效。若每步都改变动作，请使用区间动量奖励。控制间隔允许多个子步时，可以在末步读取连续动作下的应力。初始投影只用于诊断压力冲量。压差是数值有效面上的量，实际压力孔位置、面积、信号带宽和噪声仍需单独建模。

下面演示一条四次决策的设备端反馈链。它检验数据路径，增益没有针对减阻训练。

```python
import torch
from arborflow import FlowEnv

xyz = torch.tensor([[.535, .67, .52]], device="cuda", dtype=torch.float64)
with FlowEnv(xyz, surface="examples/plate.vtu", membrane=True, probe_gap=2.5,
             layers=3, pivot=(.475, .49375, .5), speed=.4, heave=.015, spin=.83,
             dt=.0006, nu=.0000625, background=.25, steps_per_action=4) as env:
    env.reset()
    env.load()
    omega = xyz.new_tensor([.03])
    for _ in range(4):
        obs = env.step(omega)
        total, faces = env.surface_load()
        omega = (.08 * (faces[1, 0] - faces[0, 0]) * total[11]).reshape(1)
    interval_load = env.load()
```

低层 C 接口通过 `arborflow_facet_count` 取得几何输入面数，再调用 `arborflow_surface_load`，传入不重叠的两个设备输出及调用者流。方向模式下用户缓冲均按两个连续双精度数存一个值。流间用 CUDA Event 保序，Python 的张量由调用者持有，遵守 [PyTorch 的 record_stream 规则](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html)和 [CuPy Stream 接口](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.Stream.html)。

[非默认 CUDA 流测试记录](data/wall-feedback.txt)中两种后端都核对了上面的压差反馈。算例让初次角速度增量带单位方向导数，四次动作后合力导数相对整段中心差分偏差均为 1.77e−8。另在 4352 面弯曲翼上同时扰动四段角速度和弯曲速率。记录里每行七个相对差依次为压力合力、黏性合力、力矩、面压力、面黏性牵引、法向和面力矩，按各自最大绝对分量归一。最大偏差 2.73e−5 来自逐面法向。只有一个子步的跳变动作被标为无效，保持同一动作后恢复可采样。该测试检验离散灵敏度与流间依赖，没有将数值传感器当作实测硬件。
