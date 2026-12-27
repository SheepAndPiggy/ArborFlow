# 参考顶点的设计位移与方向导数

将一个外形参数 α 映射为参考顶点坐标。在动态轨迹开始前，对第 i 个顶点使用

    X_i(α) = X_i,ref + ΔX_i(α)
    Ẋ_i = (∂ΔX_i / ∂α)·δα

点号在这里表示设计方向导数。运动壁速仍由时间导数决定。两者不会相加。接口形式参考 [pyGeo 的 totalSensitivityProd](https://github.com/mdolab/pygeo/blob/main/pygeo/parameterization/DVGeo.py#L2459-L2487)。输入可以来自形状基函数、参数化 CAD、GPU 张量运算或手工选定的方向。求解器不依赖 pyGeo。

## 输入和运动

[SurfaceDesign](../../include/diffibm/three/solver.cuh) 含 displacement、direction 两个可选数组。每项为当前 CUDA 设备上的 Point，按输入几何的顶点顺序排列，与 Morton 叶或 BVH 三角形编号无关。单位与未变形的世界坐标相同。初始化时复制，允许随后复用输入内存。重置轨迹保留当前设计。更换设计点时重新构造求解器。无方向时沿用原运动及流动控制参数的导数。

```cpp
using namespace diffibm::three;
// delta 和 seed 为当前设备上的 N 个 Point。先在默认 CUDA 流准备数据。
SurfaceDesign design{{delta, N}, {seed, N}};
DifferentiableFlow q(options, wall, nullptr, spanMode, design);
q.sampleLoad();
q.advance(20);
auto force = q.sampleLoad();     // 设备指针，force->force[j].d
auto stress = q.surfaceLoad();   // stress.total 和 stress.facets 在设备上
```

- 设计位移先于平移、旋转、保体积伸缩和展向弯曲。可令方向改变不同轨迹的初始体积。每条轨迹内的运动仍须保持体积。无展向弯曲时 x、y、z 均可变化。输入弯曲模态时，其分段函数以参考 z 站位定义，故设计位移和方向的 z 分量都必须为零。可以改变各站的弯度、厚度、截面形状与平面内位置。
- 设备端积分带方向的有向四面体体积与关于枢轴的一阶矩。弯曲模态的体积分由三角形上的二次乘积直接积分。这样[动量法](design.md#周期控制体合力)同时传播排开体积、偏心质心与内部变形动量的变化。开放中面的排开体积为零。[物面应力与力矩](pressure.md#真实运动三角面上的力与力矩)还包含面元面积、单位法向、材料点位置与壁面速度的变化。
- 对恰好保持接触的棱边和顶点，角点法向来自相邻面的角度加权和。根据边邻接遍历扇形，传播角度、面法向和归一化的导数。开放扇形沿两侧走到自由边。这个导数描述持续接触的情形。点从一个光滑面进入另一个面、从实体一侧穿越尖端、重分网或改变面元求积分段数时，都可能没有唯一的导数。
- 设计输入必须保持有效三角剖分、原始拓扑和顶点索引。检查了维数、设备、有限值、模态站位、退化面以及闭合体积符号。不会检测所有自交、局部翻折或几何拓扑变化。位移跨越周期面时仍要满足[活动窗口](periodic.md)要求。

## PyTorch 与 CuPy

[FlowEnv](../../python/diffibm.py) 关键字为 vertex_offset、vertex_direction。两者均为 N×3 连续 FP64 设备数组，与探针使用同一库和设备。指定方向时必须开启 directional=True。C 接口 [diffibm_create_design](../../include/diffibm/three/control.h) 通过 CUDA 事件接收调用方当前流上的输入。原有构造函数及 C 配置结构兼容。不要给 PyTorch 张量开启 requires_grad。一次调用计算一个 Jacobian 向量积，无反向传播图。

```python
# D 是在参考顶点上生成的设计方向，alpha 是当前设计参数
with FlowEnv(probes, surface=wing, pivot=(.45, .5, .5), directional=True,
             vertex_offset=alpha*D, vertex_direction=D, smooth_upwind=True,
             background=.25, speed=0., heave=.005, spin=.8, dt=.0004) as env:
    env.reset()
    env.load()
    for action in actions:  # 每个动作为 [转速增量, 该增量的方向导数]
        probe = env.step(action)
    interval_force = env.load()
    total, faces = env.surface_load()
    # 先检查 interval_force[4, 0] 和 total[11, 0] 有效
    dFy = interval_force[1, 1]
    dMz = total[8, 1]
```

设计参数、运动参数和控制历史同时有非零种子时，输出为联合方向上的导数。只检查形状时把各个动作种子设为零。使用弯曲模态时按照[双通道动作](control.md)提供 2×2 的动作与方向。

## 核验与失效情形

[封闭变截面算例](../../tests/three/bending.cu)同时改变截面宽度、后掠及偏心。先用解析体积和四个积分矩核对，再直接增减输入坐标作独立中心差分。步长 1e−6，60 步经历 29 次换树，所有 20 个三角面载荷完整。对照单帧应力积分和整段动量差。双精度下压力合力、黏性合力、力矩、动能、区间合力导数的相对差依次为 1.16e−8、6.09e−10、6.85e−9、6.07e−10、2.98e−9 以内。[接触回归](../../tests/three/surface.cu)绕固定顶点和固定棱边中点施加微小旋转，法向切线等于旋转轴与原法向的叉积。

[张量测试](../../tests/vertex_design.py)在非默认流运行，覆盖弯曲翼、参考展长变化的翼和双侧开放片。修改输入数组后重置并复算，再对压力、剪切、运动位置、法向、面积和载荷作差分。以下输入目录按 README 中的示例生成。可将 torch 换成 cupy。

```sh
export PYTHONPATH="$PWD/python"
export DIFFIBM_LIBRARY="$PWD/build/libdiffibm_control.so"
build/test_3d_bending --shape
python3 tests/vertex_design.py torch build/flexible
python3 tests/vertex_design.py torch build/flexible --case rigid
```

**先判断轨迹是否可比。** 叶数和换树次数相同只能作为初筛。对困难点另外逐步核对 Morton 码、层级、最近几何特征与采样支撑。尤其要比较第零步。原翼后缘位于 x=0.75、y=0.5，若从该位置沿 x 移动尖端，独立的正负扰动在初始化就可产生不同的切割与加密。数步之后计数可能再次相同。跨越这样的离散事件，中心差分不再代表当前路径的方向导数。应分别报告单侧响应与网格变化，或重新选取网格相位，不能把两侧差商用于验证光滑梯度。

即使拓扑不变，在很薄的封闭实体内部，最近面也可能从上表面切到下表面。原始单射线延拓在这种切换处不连续。测试翼的弯曲和刚性版本在给定参考点、1e−6 与 3e−6 扰动下通过 1e−4 门槛，但部分 1e−5 扰动会触发大误差。形状优化不能只看单个差分步长。

## 闭合薄实体的竞争投影

对输入的闭合三角面，CUDA 选项为 Options::smoothSolid，命令行用 `--smooth-solid`，Python 用 `smooth_solid=True`。C 接口在 wall_type 中并入 DIFFIBM_SMOOTH_SOLID。默认关闭。开放薄膜仍用[弯曲中面单独的几何处理](membrane.md)。如果同时有输运速度过零，另加 `--smooth-upwind` 或 `smooth_upwind=True`。必须在主值、扰动和方向求解中用相同设置。

### 方法与边界条件

薄实体内一个 GLL 点可能距离上下表面几乎一样近。对着相反壁面的两个外推方向会在中轴发生跳变。另一个问题是平滑弯曲处的多个同侧三角面，各自的投影可以在面内、边、顶点之间切换。[Madan 和 Levin 的光滑距离约束](https://arxiv.org/abs/2108.10480)与[方向性 ghost cell 的讨论](https://www.sciencedirect.com/science/article/pii/S0021999108000144)启发了处理方法。以下权重、方向判别和固体侧矩修正是本项目的数值选择。

[设备端实现](../../src/three/solid_projection.cuh)复用 ArborMesh 当前 LBVH 和父索引。令 d 为有向最近距离，流体为正。对距离不超过 1.04|d| 的候选三角片，取同号投影距离 dᵢ（边与顶点的符号沿用最近面的内外判定）、投影射线法向 rᵢ、平面法向 mᵢ。边和顶点投影也参与。相对权重 wᵢ=(d/dᵢ)¹⁰²⁴，截断处低于 4e−18。下式 S(x) 在 [0,1] 内为 x³(10−15x+6x²)，两侧延续为常数 0 和 1。r 为原最近法向。|d|≤1e−10 的接触邻域沿用原投影。

    aᵢ = S((rᵢ·r − 0.5)/0.25)
    gᵢ = S((|dᵢ|/|d| − 1)/(1/32))
    c  = ∏ᵢ [aᵢ + (1−aᵢ)gᵢ]
    d* = d + (1−c)(Σ wᵢdᵢ / Σ wᵢ − d)

1. 只在固体内使用 c、d*。方向相容或距离明显不同的候选不削弱原有支撑。相对的两面精确等距时 c=0。用全部候选的乘积可以避免只选第二近面又引入一次跳变。零阶矩在 d* 取值，一阶矩在 d* 取值后乘 c，ghost 延拓也乘 c。此时 d*≤d<0，不会把强制压力权重向流体侧提高。保存的物理距离仍为 d。歧义处既不平均两侧流体取样，也不把相反的压力拉成相同。
2. 同侧射线使用按 wᵢ 和角度加权的平面法向。外侧另用 wᵢ⁶⁴ 对相容的近等距真实投影取方向，作为锐边附近的径向参考。角度可信度使用各三角面与自身投影的夹角，避免两侧面交替成为最近面时改变所有权重。遇到显著不同的外法向，且没有足够对齐的面，则保留径向投影。棱边转向与跨面截断见实现中的点积区间。
3. 正则化作用在背景节点，实际三角面、边邻接、网格加密几何、材料采样位置和积分面积都不变。在保持接触的顶点和边使用真实伪法向的切线。闭合翼与开放膜的数值厚度和恢复规则仍需区别。该算法并不承诺任意拓扑变化、薄隙闭合或非流形输入上的连续可微性。

### 误差和成本

[中轴单元测试](../../tests/three/surface.cu)把一块薄板移过 GLL 点，核矩、方向支撑的对称性和中轴导数都有单独的判据。[翼形测试](../../tests/vertex_design.py)中每 4 步取一次载荷和 12 个材料点。--aligned 取 α=0，保留前后缘的弦向坐标。去掉它取 α=0.115，包含改变弦长的方向。--case rigid 表示去掉弯曲模态，仍有随时间的伸缩和转动。

```sh
python3 tests/vertex_design.py torch build/flexible --case wing --smooth-solid \
  --aligned --actions 15 --increments 1e-5 3e-6 1e-6
build/bench_3d_flow wing 8 5 0 8 build/wing/wing.vtu --smooth-solid
```

1. 取 16 和 60 步、两种形变、两种基准形状、三个差分步长，在 PyTorch、CuPy 下共 48 组。按每个量的全序列最大绝对误差除以该量切线的最大绝对值，压力合力最大 1.79e−5，黏性合力 5.94e−8，力矩 1.19e−5，测点压力 5.98e−6，剪切 9.45e−7。两种张量后端使用同一 CUDA 内核。
2. 单独逐步检查固定弦端的弯曲翼，差分步长 1e−6。动作速率跳变所在的首个子步无有效压力。其后 59 步的压力合力导数误差由试验版的 3.28e−4 降至 5.68e−8。试验版的角度权重依赖唯一的最近面，第 21 步发生切换。反过来，固定弦端的非弯曲翼在 3e−5 差分下仍有 1.61e−4 的误差，缩至 1e−5 后为 1.79e−5。两档差分用 (9D(h)−D(3h))/8 外推后为 1.43e−7 以内。
3. 60 步四条轨迹，开关该选项对主值也有影响。按同类峰值归一化，压力合力、黏性合力、材料点压力、材料点剪切和流场探针的变化分别不超过 0.381%、0.038%、1.35%、0.396% 和 3.08%。仅说明改动幅度。导数一致性不能判断哪一个物理压力更准。

RTX 5070 Ti，ArborMesh 1ee029d，封闭运动翼主值，按步检查重划分，预热 3 步、5 批 CUDA 事件中位数。斜线两侧为正序和反序各一次，单位为 ms/步。构造、回传报告和写文件不在计时内。

| 叶数变化（换树次数） | 每批步数 | 默认 | 打开 smooth-solid |
| ---: | ---: | ---: | ---: |
| 8,170（0） | 16 | 10.857 / 10.873 | 13.397 / 13.371 |
| 31,228 → 31,564（2） | 8 | 33.930 / 33.892 | 38.714 / 38.849 |
| 128,248 → 128,668（3） | 6 | 145.086 / 144.890 | 154.201 / 154.713 |

开销来自额外的候选三角形遍历和局部归约。即使关闭它，固体侧 ghost 可见性仍会[排除取样途中穿过另一片壁面的延拓](../../src/three/visibility.cuh)。
