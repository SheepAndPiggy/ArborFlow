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
