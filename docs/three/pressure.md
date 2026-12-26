# 流体侧壁压与方向导数

用在 [DG–BDIM 求解器](../../README.md)的按需诊断。`wallPressure` 给出每条带内 DG 迹所对应截点上的估计。`sampleWallPressure` 接收独立的 GPU 截点数组，适合对指定曲面做求积。两者均使用最近一次物理投影。求解器推进、压力算子、PCG 初值、体场 `p_modified_q2` 和周期平均合力 `sampleLoad` 均不依赖这一步。

## 依据和用途

- [Maertens 与 Weymouth 的 BDIM 方程，式 (31)–(32)](https://doi.org/10.1016/j.cma.2014.09.007)涉及修正压力与物理压力的差别。局部 Q2 后处理改善体压力分辨率，无法自动消除核带影响，见[制造场验证](design.md#压力的局部恢复)。
- [Cai 等，Coupling of turbulence wall models and immersed boundaries on Cartesian grids，PDF 第 18 页](https://hal.science/hal-03597064/file/1-s2.0-S0021999120307695-main.pdf#page=18)讨论从流体侧参考点沿法向重建物面压力，以及近场和远场受力计算。[Yildiran 等，Pressure boundary conditions for immersed-boundary methods，作者稿 PDF 第 5、10–11 页](https://doi.org/10.1016/j.jcp.2024.113057)分析了投影中固体与流体压力的耦合，并构造压力跳跃处理。本项目保留 BDIM 变系数投影，另在输出时做单侧三次 Hermite 延拓。以下公式属于该离散设计。
- 一个压力零点只适用于连通的流体域。当存在隔离腔体时，两腔之间的绝对压差不可靠。薄实体若缺少内侧纯固体压力支撑，外侧延拓也无法纠正投影中的穿透，需同时检查 [inward_mu0](design.md#薄壁内侧支撑检查)。

## 算法

单位法向 n 指向流体。令 h 为最细叶宽，r=ε+gap·h。沿 n 在 r、r+h、r+2h 处取修正压力的 Q2 流体侧样本 p、q、s。每次用 8 个 CUDA 线程寻找实际八叉树叶，用叶内张量多项式与连续权重求值。只有全部节点在带外的叶可贡献。各支撑权重和低于 1e−8 时拒绝该点。

在法向坐标 t=d/h 中拟合 P(t)=c₀+δt+c₂t²+c₃t³。给定 G=∂ₙp，记 δ=hG，l=r/h。无需逐点矩阵求逆。

    D  = s − 2q + p
    c₃ = [(2l+1)D/2 − (q−p−δ)] / (3l²+6l+2)
    c₀ = p − lδ − l²D/2 + l²(2l+3)c₃

零点采用[压力零均值约定](https://webs.um.es/eliseo/um/uploads/Main/Larson_Bengzon_The_Finite_Element_Method_Theory_Implementation_and_Applications_Springer_2013.pdf#page=304)的流体体积加权形式。以与能量一致的逐叶 GLL 权重 wᵢ，计算

    V    = Σ wᵢ μ₀ᵢ
    p̄    = Σ wᵢ μ₀ᵢ p̃ᵢ / V
    dp̄   = Σ wᵢ [μ₀ᵢ dp̃ᵢ + dμ₀ᵢ (p̃ᵢ−p̄)] / V
    p_w  = c₀ − p̄

GPU 两次规约计算零点及其切线。`p̃` 是现有的 `p_modified_q2`，后者保留全域零均值。低流动性固体内部的常数偏移会影响全域压力参考。取流体均值可减少这种影响，压差不受全域常数平移影响。VTU 在 FieldData 写入 `p_wall_reference` 和切线 `d_p_wall_reference`。需要与体场共用原零点时，给有效壁压加回相应参考值。

### 法向导数

1. 指定截点时，调用方提供 `PressureSite<T>` 中的位置、单位法向与法向压力梯度，方向导数应包含点的运动。法向切线应与法向正交。点允许在单位盒或邻接的周期像内，调用方负责几何一致性。
2. 均匀初速发生冲量启动时取 Δt G=(U₀−V_b)·n，见 [Lauber 等，薄膜运动，PDF 第 6 页](https://arxiv.org/pdf/2110.06535#page=6)。此时应解释 Δt p_w 的冲量。
3. 其余光滑时刻用法向动量方程估计 G=n·(g−a_b)+2νb₂。g 是体加速度，a_b 由材料映射在固定材料坐标下二次求导得到，包含升沉、旋转、对数伸缩与展向弯曲。静止欧拉回调使用给定壁面延拓 V 的对流加速度 (V·∇)V。
4. 对无滑移、无穿透、局部无散的速度和局部仿射的无散延拓，相对法向速度的常数项和一次项均为零。用 r 与 r+h 处流体速度估计 (U−V)·n=b₂d²+b₃d³ 的 b₂。采用光滑无滑移极限下 WALE 应力在壁面的衰减，未另建任意曲面湍流壁面律。展向折线、尖角、分离和欠分辨黏性层可能破坏这些假设。

`p_wall_valid=1` 仅表示支撑和所需输入有效。自动路径在压力求解失败、非均匀初值启动、纯重映射投影、动作速率跳变的子步、非稳态自定义回调和专用平板应力模型下不给出估计。显式梯度路径允许用户提供独立的边界条件，仍拒绝失败求解和纯重映射。无效项归零，必须读取标记。膜片截点在 σ 有效壁上。多个 DG 迹可以对应同一位置，不能把它们当成等面积表面网格。

## 解析与独立复核

[原始记录](data/wall-pressure.txt)包含所有粗档、对照和偏置。以下测量均用 GPU 双精度。

### 旋转圆环

rᵢ=0.2，rₒ=0.4，Ωᵢ=1，Ωₒ=0，ν=0.002。按[旋转圆环解](design.md#旋转圆环的长期保持)令 C=(rᵢ⁻²−rₒ⁻²)⁻¹，则

    p(r)=C² [r²/(2rₒ⁴) − 2 log(r)/rₒ² − 1/(2r²)] + 常数

解析压差 p(rₒ)−p(rᵢ)=0.008688100247。在解析初值上推进 40 步至 t=0.005。每个流体侧带内有效内壁迹与每个有效外壁迹配对，以压差的偏差平方加两侧方差再开方，除以解析压差。直接取值也使用 Q2 和相同空间插值，不排除带内叶，不约束法向梯度。此对照量化同一流场上壁压读取的差异。

| n | 叶数 | 有效迹 | 直接取值相对 RMS | 重构相对 RMS | 重构平均压差 |
|---:|---:|---:|---:|---:|---:|
| 32 | 24,928 | 103,296 | 337.09% | 6.00% | 0.00915418 |
| 48 | 57,168 | 233,280 | 149.94% | 4.89% | 0.00857500 |
| 64 | 108,256 | 420,864 | 98.40% | 2.09% | 0.00862634 |
| 96 | 245,328 | 938,880 | 37.99% | 1.34% | 0.00866592 |

### 启动冲量

- [周期薄膜活塞](membrane.md)用四种法向和五种偏移。间距 L=1/‖(X,1,Z)‖，单位速度启动后两侧有效壁的压力冲量跳跃应为 L−2a，a 是数值半厚度。`probeGap=2.5`。n=32、64、128 各 20 个算例的最大相对误差为 2.65e−7、6.98e−8、1.79e−8。有效表面迹覆盖率均为 100%。这是平面一维解析极限。
- [球阵列](design.md#三维球阵列启动冲量)用 192×192 个等面积中点沿球面求 ∫Δt p_w nₓ dA。切线包含积分点移动和面积变化。与稀相近似比，偏置球 n=128、32 根、8 层时，压力冲量和半径导数的相对偏差为 0.115% 和 0.283%。同为 n=128，8 根、2 层时分别为 1.18% 和 3.72%。16 根、6 层时，居中球导数偏差 3.15%，偏置球 0.675%。这些数据不能给任意物面受力提供误差上界。

### 可微性

[独立制造场与差分](data/wall-trace-gradient.txt)包含运动截点、压力零点和掩膜同时变化的情形。20 步跨周期缝的无黏性椭球用独立长双精度材料轨迹二阶差分核对法向加速度，最大差 4.31e−9。固定相同 Morton 序列下，壁压方向导数相对差 2.02e−8。

补充的 VTU 检验逐点核对末帧位置、连通、时间、有效集，直接比较输出导数和中心差分。下表取 1e−5、3e−6 两档扰动中较大的相对 L² 差，不对误差去均值。此前[薄膜与翼型的失败记录](data/wall-trace-before.txt)中的 rmMean 仅用于诊断常数偏移。薄膜的偏移与参考压力选择有关，翼型主要受[对称棱边切换](design.md#从顶点模态到展向弯曲)影响。末帧布局一致仍不保证此前每一步的拓扑相同。

| 方向 | 步数 | 有效迹 | 壁压 | 壁面剪切 |
|---|---:|---:|---:|---:|
| 椭球对数伸缩 | 20 | 6,353 | 1.86e−7 | 1.56e−7 |
| 薄膜角速度 | 80 | 41,490 | 1.05e−5 | 1.73e−7 |
| 柔性翼弯曲 | 20 | 60,782 | 1.49e−7 | 1.26e−7 |

### 复测

```bash
build/test_3d_pressure_trace
build/test_3d_nearwall annulus 8 3 40
build/test_3d_nearwall annulus 6 4 40
build/test_3d_nearwall annulus 8 4 40
build/test_3d_nearwall annulus 12 4 40
build/test_3d_impulse 32 3 8 .012345
build/test_3d_piston 32
pvpython tests/verify_vtu.py output/ellipsoid.vtu output/ellipsoid.csv
```

独立压力检查从 VTU 的单元连通、参数坐标和积分权重计算压力零点及切线。抽样位置用 NumPy 独立求解 4×4 多项式系统。以下给出椭球差分的完整例子，薄膜和柔性翼使用 [README](../../README.md#运行示例) 中的运动参数，分别改成 80 步与 20 步，翼型最高层改为 4 并关闭尾迹加密。

```bash
check_wall_body() {
    build/diffibm_les --roots 6 --level 3 --pivot .996 .477 .513 --speed .48 --spin .7 \
      --heave .012 --drive .012 --nu .001 --dt .001 --steps 20 --stretch "$2" \
      --seed "$3" --history "build/body-$1.csv" --vtu "build/body-$1.vtu"
}
check_wall_body ref .093 stretch
check_wall_body lo .092997 none
check_wall_body hi .093003 none
pvpython tests/verify_wall_gradient.py build/body-ref.vtu build/body-lo.vtu build/body-hi.vtu 3e-6
```
