# 三维设计、数值依据和数据路径

## 生成器接入

基线为相邻的 MeshRefineCUDA 主线 3eca28f。通过其 CMake 的 arbormesh 静态库构建，未把文件拷进求解器。三维主路径保留全部 IBM 背景叶，包括 CUT 和固体，以连续核函数施加边界。它使用该生成器的轴对齐**局部加密八叉树**，存储量按叶数而非最细级均匀网格分配。早期二维均匀网格只用于对照。

- 初始化用 OcTreeData 的根层和单位坐标规则。GPU 上建立以六个立方体面为参数域的球面三角片层次，按物体运动和保体积形变更新顶点。周期方向纳入最近镜像。该三角化只控制加密，BDIM 物面和导数用连续几何计算，防止用平面片法向替代解析曲面法向。
- 调用生成器自己的 surface::refitTriangles、AdaptiveLayout3D::update 及 LocalPartition::indexFaces。与 IbmMotion3D 的动网格同源，允许解析形变以及只在显存中保存的时刻。对生成器没有覆盖的周期接缝单独检查层差，细侧标记粗侧，调用 splitLeaves 和 balance 直至没有违规面。
- 生成器对动态布局换缓冲区，update 后旧指针不再可靠。Topology 保存设备端副本，导入 DeviceMesh3D 的 0–4 个邻居及层级，将 z−、y−、x+、y+、x−、z+ 变为按轴排列的六个面。较大面四个子面的编号按切向坐标升序，第一轴占低位。只接受完整、无挖孔、周期接缝满足 2:1 的单位立方体叶分区。外部输入可使用生成器的 AdaptiveMotion3D。tests/three/forest.cu 同时验证了两条路径。
- 生成器代码在更新期间将循环前沿长度、溢出状态和新叶总数等控制标量读回主机。求解器不下载树作 CPU 连通性、排序或重映射。初始化、控制和报告的传输与流场计算分开分析。GPU 操作使用默认流，跨流调用方须先建立事件依赖。

## 节点和转移

每个六面体有独立的 27 个 Q2 GLL 节点，x 优先，局部坐标为 0、1/2、1，单元平均的一维权重为 (1,4,1)/6。面到子面用 Q2 插值，数值通量的逆向提升用其面积质量加权转置，一维包含 1/2 的尺寸因子。这个离散面算子和拓扑变化的体投影用途不同。

转移时用 Morton 闭区间的两个端点寻找相交旧叶。相同空间叶直接拷贝，细化在原多项式上求值，粗化对所有覆盖旧叶逐一作精确 L² 体积分，不限于正好八个同层兄弟。归一化到 [0,1]，第 i 个新节点的对偶基为

    Kᵢ(s) = Σₖ₌₀² (2k+1) Pₖ(2sᵢ−1) Pₖ(2s−1)

在每个来源区间限制 Kᵢ，与旧节点基作精确质量内积，按来源与目标长度比缩放，最后张量积。主值和方向导数应用相同线性算子。积分守恒不等同于任意不连续高阶场的动能也严格守恒。离散分裂/合并决策没有经典导数，形状导数在拓扑序列固定的意义下定义。

## 查阅依据

- Wang 等，[An efficient GPU-based h-adaptation framework via linear trees for the flux reconstruction method](https://arxiv.org/abs/2306.06744)，本地 RAG PDF 第 10–12 页，式 (8)–(13)、算法 7。使用细化插值和粗化 L² 投影，额外处理一次更新跨越多级的情况。
- Friedrich 等，[An entropy stable h/p non-conforming discontinuous Galerkin method with the summation-by-parts property](https://arxiv.org/abs/1712.10234)，RAG PDF 第 19 页，式 (2.53)–(2.57)。面质量相容关系是守恒耦合依据，仅采用相容投影不意味着任意非线性通量都自动满足熵稳定性。
- [Trixi.jl 的投影算子](https://github.com/trixi-framework/Trixi.jl/blob/b69b8e16bc536ba49abeabcaef848e2fed96bf38/src/solvers/dgsem/l2projection.jl)和[三维自适应转移](https://github.com/trixi-framework/Trixi.jl/blob/b69b8e16bc536ba49abeabcaef848e2fed96bf38/src/callbacks_step/amr_dg3d.jl)，用于对照面映射和八子树体投影。
- [ExaDG 湍流模型](https://github.com/exadg/exadg/blob/c72fc5e292b06781d8277b6eddef71ffe45cbeeb/include/exadg/incompressible_navier_stokes/spatial_discretization/turbulence_model.cpp)的滤宽和 WALE 分支，[WaterLily 的动量更新](https://github.com/WaterLily-jl/WaterLily.jl/blob/eef2e64b31d4172deb95ef09b4b988b3d8606935/src/Flow.jl)及 [libCEED 的 CUDA 算子生成](https://github.com/CEED/libCEED/blob/e7b706ffe6cc3bf9bc18eb88397780e90754333b/backends/cuda-gen/ceed-cuda-gen-operator-build.cpp)用作算法和执行路径参照。仓库在本机临时目录只读研究，不作为运行依赖。

## 3D 混合压力和质量通量

采用 Q2 GLL 速度与每单元 8 个 Q1 正交模态压力，基为 1 和 √3 ξ 的三维张量积。每个面的法向穿越量由同一通量决定。等层取中央迹。2:1 交界在细子面上取粗压力迹、细速度迹。可以理解为一对交替方向的 LDG 数值迹，面配对原理参考 [Higher-order temporal integration for the incompressible Navier–Stokes equations in bounded domains](https://www.sciencedirect.com/science/article/pii/S0021999118305874)。仅在粗细交界这样选向是本实现的设计。细侧压力梯度包含全部跳跃，粗侧弱散度包含四个细面经质量转置回送的法向速度矩。单位盒下全局积分为各单元平均值乘 h³ 的和。

令 G 是离散梯度，M 为 GLL 质量，B=GᵀM 为负弱散度，w 为节点压力流动性。压力冲量 q=Δt p̃ 满足

    A q = B u*,   A = B w G,   U = u* − w G q.

使用按 h³ 加权的零均值规范。体积雅可比、导数尺度和粗细面面积比不可抵消成统一常数。A 的实对称性和非负性来自配对定义。每个单元中心的压力梯度为各方向线性模态的导数，常数以外的模态受其约束。相邻常数之差由端点提升约束。连通、正权重时零模仅含全局常数。切线问题使用相同的系数矩阵，右端为 B(δu*−δw Gq)，在同一拓扑上核对。重建的 RT1 法向通量在等层面点值相等，在粗面约束四个双线性矩，不能把不同分辨率的多项式称为逐点相同。真正跨界输运采用细分面共享通量。

压力初始基线使用显式的每叶 8×8 模态对角和面块，在 2:1 交界存储于细侧，粗侧乘其转置。分块 Jacobi 的小矩阵求逆和 PCG 都在 GPU 计算，利用协作组常驻网格完成收敛判定。独立参考路径先执行 G，再乘权重，再执行 B。迭代优化以这条参考路径和原始加权残差作为正确性约束。

参考 [Fehn 等混合多重网格](https://doi.org/10.1016/j.jcp.2020.109538) 本地 RAG PDF 第 10 页，区分多项式、网格和连续性三种粗化，并以延拓的转置限制残差。论文该部分未处理悬挂节点。另查 [Fortunato 等 LDG 算子粗化](https://arxiv.org/abs/1808.05320)，避免将细层一般椭圆算子直接当作各层最优粗化。上述结果不直接构成本项目变系数系统的收敛保证。

## 压力加速第一轮

[BPX 三维局部加密研究](https://ccom.ucsd.edu/~mholst/pubs/dist/ABH04.pdf) PDF 第 3 页式 (4)–(5)给出加性层次校正和局部空间思路。[Karakus 等 GPU 不可压 DG 求解器](https://arxiv.org/abs/1801.00246) PDF 第 9–10 页讨论压力 AMG 与混合多重网格。当前实现将连续 Q1 辅助空间与不连续压力块 Jacobi 相加。并未假定文中连续元或不同 DG 算子的收敛界也适用于本系统。

GPU 为每个新拓扑枚举 Morton 叶的唯一祖先，根数为偶数时继续按八兄弟分组，直到根数为奇数或 2。每个层级只激活八个邻域单元都存在的顶点，避免向悬挂结点注入不连续的粗校正。记 Pₗ 为该层连续三线性顶点值到叶上压力模态的延拓。局部重心节点残差通过转置映射上行，按固定八邻居顺序求和，按单元平均流动性乘 h/3 之和的倒数缩放，然后逐层向下插值。预条件为

    z = D_block⁻¹ r + β Σₗ Pₗ Dₗ⁻¹ Pₗᵀ r.

对称结构不要求内层收敛判断。层次拓扑可在新旧叶空间位置完全相同时复用，系数改变时仍在 GPU 更新权重。内外积用双精度。验收时统一以 Σₑ ‖rₑ‖²/hₑ³ 的平方根作为递推残差范数，绝对下限 1e-12。真实弱散度由最终速度另算。CPU 不轮询 PCG 收敛。

旧基线计时以预条件残差衡量，不能直接比较不同预条件。统一物理范数的原始记录为 [压力五档对照](data/pressure-bpx-physical.txt)。复现实例为 build-dev/bench_3d_pressure 12 5 0 和 build-dev/bench_3d_pressure 12 5 0.5，分别关闭和开启层次校正。单次预热后五次计时，setup 包含重建层次和压力矩阵，solve 包含右端、PCG、规范和校正，均不包含生成网格和下载核查。Nsight Compute 访问硬件计数器报 ERR_NVGPUCTRPERM，未修改驱动权限。Nsight Systems 的 24536 叶六次基准中原 PCG 总计 316.455 ms，组装 18.407 ms，逆对角块 4.725 ms。

## 动量和显式大涡模拟

WALE 参考 [Nicoud 与 Ducros](https://doi.org/10.1023/A:1009995426001) 及 [Nicoud 的 LES 讲义，PDF 第 12 页](https://imag.umontpellier.fr/~nicoud/PDF/notes_Nicoud_1and2.pdf)。按 ExaDG 的量级选择 Cw=0.5 和 Δ=h/(p+1)=h/3。记 G=∇W，S=sym G，D=dev sym(G G)，其中 G G 为矩阵平方。亚格子运动黏度为

    νₜ = (Cw Δ)² (D:D)^(3/2) / [(S:S)^(5/2) + (D:D)^(5/4)].

D:D=0 处设 νₜ=0，完全静止时应力及其切线为零。进入黏性算子的是 2(ν+μ₀νₜ) S，含完整交叉导数。空间梯度采用中心跳跃提升，散度采用配对的中心应力迹和正跳跃惩罚，即带惩罚的 BR1。分子和 SGS 耗散均以提升后的 S 计算。局部梯度和亚格子系数每个推进阶段重新计算。WALE 是显式亚格子闭合，不是壁面函数。

令 M 为投影后重构的 RT1 质量通量，W 为 Q2 动量模板。体积分使用

    −½ Σₐ [Dₐ(Mₐ W) + Mₐ DₐW + W DₐMₐ].

这种分裂处理的动机见 [Manzanero 等关于 GLL 混叠的讨论](https://arxiv.org/abs/1705.01503)。粗细面上用 I 把 9 个粗点延拓至 36 个子面点，R 为按面积归一的质量转置。粗细法向迹 mC、mF 在同一方向计量，它们在粗面 Q1 测试下相同，但 R mF 一般不逐点等于 mC。直接插值相乘不能同时保证自由流和能量收支。

本实现用秩一修正 δ=mC−R mF。在中央输运通量中，从细到粗耦合为 R(mF Wf)+δ〈Wf〉，从粗到细耦合为 mF I Wc+〈δ Wc〉，〈·〉为各自完整面积加权平均。两者按面积互为转置，且 〈δ〉=0。这样常值状态在两侧得到各自正确的法向通量，能量交叉项互相抵消。上风和黏性跳跃项在子面上计算并按 R 回送。该公式针对当前线性输运子问题推导，不能推及任意非线性系统。tests/three/momentum.cu 独立在主机上遍历细侧积分跳跃损失，在非均匀测试中检查动量和能量预算。不会将任何主机参考运算加入求解路径。

## 三维浸入与物面

GPU 计算按三个轴伸缩的周期椭球最近点。双数传播旋转、伸缩、平移和速度。沿用 [二维方法说明](../method.md) 中核矩与双场分工，几何用三维法向投影 I−nnᵀ 替代单一切向分量。伸缩率为 (+a,−a,0)，绕 z 轴的转动对称应变为零。体积源为零。距离乘子的导数由最近点约束隐式求得。对称应变修正不可省略。网格更新使用同一帧的外形而不对三角片距离求导。

三维近壁支撑采用相邻八个最细级虚拟中心定位 Morton 叶，在查询点上求值相应 Q2 多项式，不建立致密背景数组。每轴的两个系数为 1−S 和 S，S(r)=r²(3−2r)。每个叶根据 27 个节点离开核带的程度计算光滑支撑因子，任一节点落到核带内时该叶不参与流体采样。将有效插值系数重新归一化，避免因缺少某一个支撑就放弃整个截点。支撑和小于 1e-8 时回退至原速度，剪切标为无效。过薄间隙、跨越有效性门槛和变化的拓扑不保证导数连续。使用归一化局部多项式的思路参照 [Shepard 插值的逼近阶](https://www.inf.usi.ch/hormann/papers/DellAccio.2016.OTA.pdf)，这里实际采用三维紧支撑和 DG 多项式。

取 h 为最细层叶边长，三个流体侧探针位于 ε+2h、ε+3h、ε+4h。相对切向速度除以相应距离，用三个比值拟合二次多项式 q(d)，再用 d q(d) 构造经过壁面的三次切向延拓。用 q(d)+d q′(d) 计算同一多项式的一阶核矩贡献。第三点不可用时降为二次延拓，前两点缺失时保留原值。剪切恢复仍需全部三点。剪切为向量 ν(I−nnᵀ)[∂ₙ(U−V)+(∇V+∇Vᵀ)n]。固体一侧的辅助速度场在可达范围内延拓，绝不直接写入压力投影。测试中的球面二次场和半径导数有独立解析值。

## 推进与基准

以 U 表示平滑投影场，W 表示近壁修正速度，M 为 RT1 输运通量。每步先在当前布局上算 F=Wⁿ+Δt [R(Wⁿ,Mⁿ)+g]。更新目标姿态及局部八叉树。布局改变时将 Wⁿ 和 F 分别投影到新布局。然后按新姿态对 F 作 BDIM 和压力投影，得到 U₁。从 U₁ 恢复 W₁ 和 M₁，按新姿态对 Wⁿ+Δt [R(W₁,M₁)+g] 作同样处理得到 U₂，最后 Uⁿ⁺¹=(U₁+U₂)/2。自定义外部网格模式在步间由调用方提供帧，重映射后另投影一次。场指针会被后续推进、复位或拓扑变化覆盖。

核带边缘发生过一次真实故障。192 个节点在 d/ε≈−1 处的封闭式消去误差使零阶矩为 −3.47e-17。端点 |d/ε|>0.95 时，取 y=1−|d/ε|，将 (1−cos(πs))/2 乘以 1 或 1−s 之后在 [0,y] 上逐项积分，保留 5 个非零项。按核对称性得到 μ₀、μ₁，未截断导数。展开式见 [NIST DLMF 4.19](https://dlmf.nist.gov/4.19)。测试对所有节点检查非负性，并与解析 dμ₀、dμ₁/d d 比对。

### Taylor–Green 涡

对照 [Xcompact3d/Incompact3d 的 Re1600 文件](https://github.com/xcompact3d/Incompact3d/blob/abb010e615cff520f949a210278945346995966c/examples/TGV-Taylor-Green-vortex/TGV_Re1600.dat) 中的 512³ DNS 时间统计，原始数据论文为 Dairay、Lamballais、Laizet、Vassilicos，[Numerical dissipation vs. subgrid-scale modelling for large eddy simulation](https://doi.org/10.1016/j.jcp.2017.02.035)。该文件 SHA-256 为 b7dcbb5c963db0cc809eea6f101c8a324e1ecf095675c2eee99f4c9dd620f881。参考计算利用对称性，当前解使用完整三维周期单位立方体和非均匀八叉树，不假设对称面。

取 X=2πx，U₀=1，L=1/(2π)，ν=1/(2π·1600)，t*=2πt。初值为 (sin X cos Y cos Z, −cos X sin Y cos Z, 0)。三维仅初值精确。初始体积平均动能 1/8。历史记录的 rhs_power 为 ∫W·R dV，在无物体、W=U 时压力对弱无散场不做功，所以 −rhs_power/(2π) 给出半离散能量耗散率。molecular 和 sgs 为各自体积耗散，还需加上面通量和稳定化损失。与真实时间差分的耗散分开检查。

复现 0≤t*≤20 的固定局部加密序列时，把 N 换成根数。无物体时保留初始球面细化区域，仅作为非共形布局，不施加实体力。

```bash
build-dev/diffibm_les --case tgv --roots N --level 2 --dt 0.0015915494309189533 --steps 2000 --report-every 20 --history run.csv
python3 tools/compare_tgv.py /path/to/TGV_Re1600.dat run.csv
```

比较脚本按等时间间隔样点的欧几里得范数计算相对误差，参考曲线线性插值。数值峰值取报表采样时刻，参考峰值取原数据时刻。最初的三档解见 data/tgv-first-r*.csv。

## 投影之外的速度误差

最初 TGV 的质量通量已无散，但 W 的内部散度很大。参考 [Fehn 等，2018，式 (29)–(32)](https://arxiv.org/abs/1801.08103) 和 [Fehn 等，2019，图 8 附近的讨论](https://arxiv.org/abs/1905.00142)，在显式动量项中加入正半定的 grad-div 和法向连续惩罚。点值强散度以质量加权转置导数回送，局部系数为 ζ h‖W‖/3。面法向跳跃使用 ζ 乘两侧速度模的均方根。粗细面的实际跳跃在子面取值，按前述相容投影回送。沿用二维显式推进的 ζ=0.25，未对各 Reynolds 数和网格单独调参。它们不进入 WALE 涡黏度。独立能量测试增加两个非负项。相应 CFL 上限受限制。

### 平面与圆柱形物面的流动验证

tests/three/nearwall.cu 使用生成器的 SurfaceData、AdaptiveLayout3D 及 DeviceMesh3D。给定初始三角片，由生成器做局部加密。算例保持初始非均匀布局，运动边界的连续距离和速度每步由解析回调更新。动态重建另由 advance 测试覆盖。测试数据按 GLL 质量和各叶体积加权，核带误差在流体侧 0≤d<ε 上计算。剪切在有效探针对应的物面截点比较，报告相对误差向量范数的均方根及峰值，探针可能重复指向同一壁面点。不能代替表面积分。

平移通道为两张平面。Y=(y−0.25−Vt) mod 1，流体取 0<Y<1/2。U=(sin(2πY) exp(−4π²νt),V,0)，V=0.2，ν=0.002，壁面剪切向量为 (2πν exp(−4π²νt),0,0)。检验 WALE 在单向平行剪切的解析零值。

旋转圆环为两张沿 z 贯穿周期域的圆柱面。沿用 [Taylor–Couette 解析解](https://farside.ph.utexas.edu/teaching/336L/Fluidhtml/node137.html)，从解析稳态初值出发短时间推进，显式令 Cw=0。rᵢ=0.2、rₒ=0.4，Ωᵢ=1、Ωₒ=0，C=1/(rᵢ⁻²−rₒ⁻²)。法向指向流体，内壁为 +eᵣ、外壁为 −eᵣ。剪切向量内壁取 −2νC/rᵢ² eθ，外壁取 +2νC/rₒ² eθ。首次独立核对误把外壁沿用内壁方向，导致相对误差接近 2，已纠正测试参考。

复现实测序列，输入为算例名、每方向根数、最大层级、步数。默认 dt=0.000125，两层 CUT 邻域，h 为最细叶边长。

```bash
build-dev/test_3d_nearwall channel 6 3 125
build-dev/test_3d_nearwall channel 6 4 125
build-dev/test_3d_nearwall channel 8 4 125
build-dev/test_3d_nearwall annulus 6 4 40
build-dev/test_3d_nearwall annulus 8 4 40
```

## 压力加速第二轮

参考 [Algebraic Multigrid Using a Stencil–CSR Hybrid Format on GPUs](https://doi.org/10.1137/22M1480938) 的混合存储思想以及 [NVIDIA 全局内存访问说明](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)，按一个 warp 一个叶识别完全相等的系数。没有近似截断、舍入系数或降低精度。等层两侧节点系数都相同的面，切向归一化模态正交。其对面耦合每行只有两个非零值，法向模式的 2×2 块为 h w 乘以

    [ −3      2√3 s ]
    [ −2√3 s    3   ]

其中 s=±1 为本侧法向符号。若全部面都满足条件且本单元内 27 个系数也完全相同，局部对角块第 i 项等于 hw(18+12 popcount(i))。不满足的项仍采用完整矩阵，悬挂界面的密集块只存一次。GPU 生成紧凑索引，读回一个 32 位块数分配空间。报告 matrix_bytes 为本次实际使用的块及描述表字节，不包含工作区、缓存容量和驱动。用独立 Gᵀ M w G 验证全变系数、全常数、部分常数三种路径。

## 三角物面与顶点动网格

生成器更新到 1963d47 后增加了 GPU 顶点 API。此后的构建要求相邻库提供 octree::IbmMotion3D::updateVertices 和 VertexMemory::Device。固定对照使用 ea9b846，旧版 3eca28f 仅用于前述早期基准。直接使用本机当前源码时无需另外安装生成器。

求解器接收原始世界坐标的封闭、外向三角面，输入可为 MeshIR 的 Geometry 或生成器读取的 STL 和 VTU。文件读入、坐标解析、三角形输入打包由主机完成。GPU 对有向边进行排序配对，检查开放边、重复边和朝向，并计算总体有符号体积。此检查不能代替自交和嵌套壳体检验。要求单一外壳或同向且互不相交的封闭物体。

GPU 根据参考顶点、枢轴和时间产生变形后的绝对顶点。位姿为先沿局部 x、y 作互逆伸缩，再绕 z 转动、平移和升沉。体积与拓扑不变。物面尺寸使用输入坐标，不通过椭球半径缩放。相同的设备顶点传给 AdaptiveMotion3D::updateVertices 和带符号距离查询。生成器的公共动网格视图没有提供当前全部法向和最近点回调，因此保留原始三角片顺序对应的距离 BVH，由 SurfaceData 建立一次连接，每帧用同一库的 refitTriangles 更新包围盒。对未重新划分的帧也更新壁面距离和运动学。生成器读取设备顶点的分量界、有效性和队列计数等控制数据。

最近点由 SurfaceData.hpp 中的 nearestSurfacePoint 查询，按 [Bærentzen 和 Aanæs 的角度加权伪法向](https://backend.orbit.dtu.dk/ws/files/3977815/B%C3%A6rentzen.pdf) 判别特征内外。当前面、边、顶点法向由 GPU 按变形几何计算。切线区分面、线段和顶点三类最近特征，特征切换和中轴处不作可微性承诺。三角物面须始终位于单位盒内并预留核半宽，与内置连续椭球支持穿越周期缝的条件不同。运动包络越界时抛出异常，不继续消费失效的帧。

[有限展长翼测试输出](data/wing-vertex.csv)使用相邻仓库 examples/pitch3d.py 的 NACA0012 三角片，经 examples/wing.py 缩放为弦长 0.4、展长 0.32。初始均匀 x 速度 0.25，ν=6.25e-5，名义 Re=1600。周期盒中作转动、升沉和形变，非开放远场。此短算例只用于耦合检查。输入翼尾缘局部厚度小于平滑核宽，不据此评估翼型气动力。

## 输出

`--history FILE.csv` 输出报告时刻的数值，`--vtu FINAL.vtu` 单独输出最终帧。VTU 使用 [VTK XML UnstructuredGrid 的 appended raw 格式](https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html)，小端、UInt64 块长度、无压缩。每个叶独立对应一个 VTK_TRIQUADRATIC_HEXAHEDRON（29），27 个独立点。邻居即使位置相同也不能焊接节点，否则 DG 跳跃会丢失。GPU 分块完成重排、Q1 压力求值、速度导数和 Q=−tr((∇W)²)/2 计算，主机分块接收并顺序写文件。涡量与 Q 用单元内部多项式导数，不含跳跃提升。在 mu0<0.5 的固体侧包含虚拟值，物理解读需遮罩。refinement_cut 表示加密三角片而非物面解析相交标志。只有 shear_valid=1 时 wall_foot 和 wall_shear 有意义。band_distance 是核带距离数据，带外可截断。p_modified 是末次压力冲量除以 Δt，未执行真实物理压力恢复。

`pvpython tests/verify_vtu.py output/wing.vtu output/wing.csv` 用 VTK 自己的参数坐标校验全部单元节点与容积，按独立读取的质量积分复核报告。当前机器的系统 Python 模块 vtk 9.2.20220823 读取其官方写出的未压缩 appended raw VTU 也报 XML token 错误。ParaView 自带的 pvpython 可正确回读，结果见 [VTK 核对记录](data/vtu-audit.txt)。

## 相切单元与性能边界

初始代理球体与网格恰好相切时，24 根 L2 先生成 16568 叶，重复同一姿态后为 16624 叶。独立检查发现 8 个细单元在同一个闭合面上相交，而父单元的分离轴测试因中心及半宽的末位舍入拒绝了接触。仅将单位盒内的解析加密代理半轴保守地向外扩 32 个机器精度，连续物面和三角输入不变。现 12、24、48 根的同姿态重复测试及复位计时通过。相切点处的早期布局规模只适用于当时版本，后续对照必须保持网格一致。该修复不修改生成器本身的通用几何谓词。

性能入口 bench_3d_flow 的参数依次为 body、wing 或 tgv，每方向根数，最大层级，是否求导，计时步数，翼型时还需给出 VTU 路径。dt=0.0004，热身三步，每轮从初始状态重置再热身，重复五轮。报告墙钟含同步和动态拓扑的控制开销，事件包围同一批步骤。计时之外独立核对状态。尖峰分析可用以下命令，Nsight 只采集第一轮的推进，不包含初始化和报告。

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o build/body-profile build/bench_3d_flow body 8 4 0 16
python3 tools/profile_sqlite.py build/body-profile.sqlite
```

[首轮跟踪](data/nsys-initial.txt)的三组参数分别为 body 8 4 0 16、wing 8 5 0 5、tgv 48 2 0 4。API 墙钟中的阻塞复制会等待前面的 GPU 工作，不能再与 kernel 时间相加。mesh_other 包括设备端前缀和和其他未归类 kernel。

## 压力加速第三轮

参考 [Initial Guesses for Sequences of Linear Systems in a GPU-Accelerated Incompressible Flow Solver](https://doi.org/10.1137/20M1368677) 的最小二乘外推和 [ExaDG 的压力外推](https://github.com/exadg/exadg/blob/c72fc5e292b06781d8277b6eddef71ffe45cbeeb/include/exadg/incompressible_navier_stokes/time_integration/time_int_bdf_dual_splitting.cpp)。针对当前两次 Heun 投影，分别保存第一阶段压力冲量、第二与第一阶段之差的历史。满四个等距时间样本时用二次最小二乘，从新到旧的权重为 (9,−3,−5,3)/4。布局改变、重置时清空历史，第二阶段仍可直接用同一步的第一压力。切线压力有独立的历史。用当前矩阵检验候选初值的弱散度残差，若不比零初值小则弃用。停止阈值按原右端算，不能用候选初值的较小残差重新归一化。

## 共享物面采样

沿用生成器的整数坐标，用两倍 Morton 晶格表示最细单元的中点。相同坐标的 DG 节点选定正侧叶的对应 GLL 节点作为物面采样代表。若该处在较粗的正侧叶内不能表示为 GLL 节点，保留本侧独立查询。最外层盒边不合并物理坐标为 0 和 1 的点。映射在拓扑改变时由 GPU 重建，只回读代表数等控制状态。三角片最近点、解析距离、壁面法线和采样多项式可复用，但每个 DG 迹的投影速度和核带余项独立。自定义回调默认逐迹求值，因为各迹的定义可能不同。相同坐标的独立不连续测试对照见 tests/three/wall.cu。

## 低阶张量核

共享几何只合并物理采样点，面通量仍需要全部独立的 DG 迹。参考 [Trixi 的 GPU 三维 mortar 实现](https://github.com/trixi-framework/Trixi.jl/blob/b69b8e16bc536ba49abeabcaef848e2fed96bf38/src/solvers/dgsem_p4est/dg_3d_gpu.jl) 和 [libCEED 的共享内存张量核](https://github.com/CEED/libCEED/blob/e7b706ffe6cc3bf9bc18eb88397780e90754333b/include/ceed/jit-source/cuda/cuda-shared-basis-tensor.h)，将 36→9 的逆映射分解成 36→18→9 两个相同的一维运算。六列的一维矩阵来自质量相容关系，两个中点迹分别入算。Q2 导数矩阵可按列写为 2i−3、4(1−i)、2i−1，避免动态索引局部数组。对照测试直接对物理子面逐点积分耗散，不共享该实现。

## RT1 张量积执行方式

参考 [NVIDIA 的 warp 同步语义](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)。按 27 个有效 lane 组织一个单元。先在各方向设置法向端点迹，粗侧子面矩单独累加。用端点变化的反号之和乘 1/4 补偿中点，保持法向均值。再沿两个切向各作一次离散 P1 投影。子组内每个活跃线程执行相同的交换序列，参与掩码包含全部 27 个节点。实际测速仅 RT1 采用这种实现。无浸入边界的预测结果直接交换设备缓冲区。

## 周期控制体合力

参考 [Nangia 等的控制体动量平衡](https://arxiv.org/abs/1704.00239)，将外控制面选在整个周期盒的六个面。两两对应的外部动量、压力和黏性通量相消。对于单位密度、固定流体体积和均匀流体加速度 g，流体作用在全部浸入物体上的区间平均合力按下式估计。

    P_f(t) ≈ ∫_box U dV − ∫_body V dV
    F̄(t₀,t₁) = ½ [V_f(t₀) + V_f(t₁)] g − [P_f(t₁) − P_f(t₀)]/(t₁ − t₀)

两个时间级的流体右端均包含 g。报告的 rhs_power 仍仅为原空间算子的功率。P_f 使用混合投影场 U，和 Report.momentum 的 ∫μ₀U 以及包含外推值的 W 有不同含义。这里假设平滑前后混合动量积分一致。有限核宽、投影误差、初始浸入、几何离散及体积转移对该假设的影响需要用独立算例评估。结果仅给合力，不能分解各物体或给出阻力分量的黏性和压力来源。

内置椭球的内部动量为 4πR³V_center/3。封闭三角输入用[有向四面体积分](https://mattools.github.io/matGeom/api/matGeom/meshes3d/polyhedronCentroid.html)在设备上累加初始体积与关于枢轴的一阶矩。对于当前保体积仿射运动，用瞬时线性映射更新一阶矩，再计算相应转动和形变的内部动量，允许质心偏离枢轴。自定义边界回调使用 GLL 积分的 (1−μ₀)V 及 (1−μ₀) 估计内部动量与体积，要求在整个固体给出 V。

采样接口在 [load.cu](../../src/three/load.cu)。初次调用只记录参考状态，重复调用不会在同一步上除以零。复位清空参考。建议按控制周期平均，确保没有把起步脉冲或离散动作跳变当作稳态阻力。严格的开放外流、独立运动多体受力和力矩不适用该估计。

平行板位于 y=0.25 和 0.75，ν=0.002，解析初值 u=1−16(y−0.5)²，gₓ=32ν=0.064。每侧剪切 8ν=0.016，单位跨距两壁合计 0.032。测试先推进指定步数，再在等长区间取动量差。运行 `build/test_3d_nearwall force 8 3 192`。另外分别检查无物体均匀加速、随体匀流合力为零、偏心盒的一阶矩和时间相关动作的导数。

### 检查重复平滑

沿用 [Maertens 与 Weymouth 第 10 页式 (33)–(35)](https://doi.org/10.1016/j.cma.2014.09.007) 的核矩、压力投影和两级结构。开启近壁恢复时，以恢复流体侧切向的 Wⁿ 参与新一次浸入，避免对已经平滑的 Uⁿ 的同一剖面连续施加核矩。法向分量仍来自 Uⁿ，输运通量仍由 Uⁿ 构造。这个改动和三次速度延拓是本项目对原离散的修改。关闭恢复时 W=U。法向取样的依据可参阅 [Mittal 等的 ghost cell 方法](https://doi.org/10.1016/j.jcp.2008.01.028) 以及 [Seo 和 Mittal 的高阶边界讨论](https://engineering.jhu.edu/fsag/wp-content/uploads/2014/06/JCP_Seo_Mittal_2011_1.pdf)。完整执行三次延拓的成本比两点法高，欠分辨、狭小间隙和剧烈梯度时仍可能放大插值误差。

[压驱通道的亚单元偏移](data/loads-offsets.txt)在同一时间窗比较 0、1/8、1/4、3/8、1/2 个最细叶宽的上下壁平移。对齐二次解析解时达到舍入误差。非对齐情形下 [n=64、偏移 1/4](data/nearwall-cubic.txt) 的合力相对误差约 1.78e-7。这里的 n 是最细叶宽的倒数。用 `build/test_3d_nearwall force 16 3 32 .25` 复现。该测试检验稳态抛物线在重复浸入中的保持能力，既不约束一般非稳态受力误差，也不消除核带对绝对流体动量估计的偏差。

### 多层预条件器的张量积

八个相邻线程表示同一叶的八个模态或顶点。顶点函数展开的矩阵可以写成 H D，H 是三次二点 Hadamard 变换的张量积，D 的对角元为 (−1/√3)ᵏ/8，k 是模态编号的置位数。于是限制使用 H D，转置使用 D H。父元延拓在每一方向取原顶点值或二点平均，转置保留外侧端点并加两个内侧迹之和的一半。实现参考 [NVIDIA 的 warp 交换原语](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/) 和 [DG 张量积分解](https://arxiv.org/abs/1907.08492)。每组八个活跃线程以独立掩码交换，未使用隐式锁步假设。投影测试保留直接基函数作独立核对。

### 动网格间的压力初猜

参考 [deal.II 的多场转移](https://dealii.org/developer/doxygen/deal.II/classSolutionTransfer.html) 和 ExaDG 的解转移实现，自动适配时利用已有的 Morton 覆盖区间将最近一对压力历史传到新布局。新叶位于父叶内时，局部坐标 ξ_p = r ξ_c + b/√3，r 为边长比，一维模态变换是上三角矩阵 [[1,b],[0,r]]。反向采用其转置乘子区间比例，沿三个方向相乘并累加全部旧子叶。只转上一帧预测压力及两级之差，后续在新网格上再积累时间历史。外部手动更换布局、重置时清空历史。每次仍须通过真实右端残差检查，切线模式独立处理。

### 从顶点模态到展向弯曲

生成器 020ef77 起在 flexible_wings.py 中提供模态示例。本例使用同一参考翼、顶点顺序及 bend.disp。单个横向位移 φ(z) 在相邻展向截面间线性变化，超出两端后保持端值。在 GPU 上排序截面、合并完全重合的 z 坐标并检查位移兼容性。只接受同一截面 y 位移一致、没有 x 或 z 位移、每个三角形最多跨相邻两截面的输入。折点处采用左右斜率平均。输入不符合时抛出异常，不将一般三维变形误当作不可压运动。

对关于枢轴的材料坐标 (X,Y,Z)，先设置

    R = (a X, [Y + B φ(Z)] / a, Z)
    a = exp(A sin ωt),    B = b sin ωt

再绕 z 旋转并平移。该映射的行列式恒为 1，与生成器按参考位置叠加位移的顺序相同。采用 [WaterLily 的映射求壁速思路](https://github.com/WaterLily-jl/WaterLily.jl/blob/eef2e64b31d4172deb95ef09b4b988b3d8606935/src/AutoBody.jl)，直接对材料位置求时间导数。新增速度为 Rz eᵧ (dB/dt) φ/a，其空间梯度只增加 z 列。同步更新法向导数及对称应变。通过散度定理将体积分 ∫φ dV 写成 ∫Y φ nᵧ dS，三角片上采用精确二次矩。内部动量扣除包含质心移动与模态速度。用初始均匀背景流作为常量，在设备积分前移除，由于单位盒体积固定，两次动量相减时抵消。输出绝对动量时再恢复，减少小阻力的相消误差。

**最近面切换。** 有符号距离始终由生成器的最近三角片查询提供。相邻截面在对称弯折处可能舍入到不同的等距面，对兼容方向取对称极限。固体内部若有多张相近、同向的面，硬选一个法向会造成外推速度不连续。参照[平滑距离查询](https://arxiv.org/abs/2108.10480)的局部权重思路，这里保留精确距离及两个 BDIM 核矩，仅正则化固体侧延拓方向。在复用的 LBVH 内取最近距离 1.04 倍以内、投影在面内且与活动法向夹角小于 60° 的候选，法向按 (r_min/r_i)¹⁰²⁴ 加权归一化。用十次平方计算幂，1.04 倍处单个权重小于 4e-18。相对距离变化约千分之一时开始显著衰减。这个选择强调极窄的竞争区域，防止跨相反壁面混合。它不提供拓扑、相反法向、任意棱角及中轴上的全局可微保证。

在有限翼的第 19 步，(0.35546875,0.5,0.3515625) 处两张翼鼻面的距离仅差约 2.55e-9，方向差约 16°。弯曲振幅扰动 ±3e-5 使硬选择翻转。只施加对称等距处理时，[第 20 步产生的受力导数尖峰](data/bend-before-normal.txt)影响了整段轨迹。引入固体侧权重后，见[全部步长的中心差分](data/bend-gradient.txt)。检查包含 30 个独立步的能量和 Fx、Fy、最终值及均值。叶数、非共形面数和布局变化次数逐帧相同。另用单独几何检查逐叶比对了 3e-5、1e-5、1e-6 对应的 Morton 码及层级。不同几何应重复扰动区间分析。

## 离散动能收支

对无浸入质量权重的周期域，在设备端逐项累加体耗散和面耗散。CSV 的 budget_valid=1 时应满足

    rhs_power + molecular + sgs + upwind + jump + grad_div + normal = budget_error ≈ 0

四项离散损失分别是上风输运、含分子与涡黏度的速度跳跃惩罚、单元散度惩罚和法向连续惩罚。粗细交界用细侧求积，单个物理子面只计一次。额外的驱动力、时间离散和重映射不在这一瞬时空间等式内。存在 BDIM 核权重时，不能沿用全域消去关系，这四列和缺口列置零并标记 budget_valid=0。tests/three/momentum.cu 在 CPU 上独立积分随机场并核对设备报告。主程序还对非有限值和预算闭合异常报错。

[Re=1600 配对对照](data/energy-budget.txt)固定相同的 37248 叶布局、4000 步、每 20 步采样和 FP64 求解容差。t*∈[0,20]，各项时间积分使用梯形法，以总能量损失积分为分母。0.325 来自 [OpenFOAM WALE 的缺省系数](https://doc.openfoam.com/2312/tools/processing/models/turbulence/les/rtm/WALE/)，0.5 为当前基线。不同离散方法的有效滤宽和耗散不相同，不能直接等同比较。

| Cw | 分子 | SGS | 上风 | 速度跳跃 | 散度 | 法向 | 动能曲线误差 | 耗散曲线误差 | 峰值时刻 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 58.80% | 0 | 21.60% | 5.20% | 8.31% | 6.10% | 5.11% | 18.72% | 8.3 |
| 0.325 | 53.38% | 13.42% | 16.05% | 5.43% | 6.71% | 5.01% | 6.17% | 21.39% | 8.4 |
| 0.5 | 47.96% | 25.71% | 11.69% | 5.17% | 5.34% | 4.14% | 7.38% | 24.70% | 8.6 |

三条历史的瞬时闭合缺口均小于 1.5e-15。时间积分与能量首末差的相对偏差约 4.4e-5 到 6.1e-5，同时包含历史采样误差。关闭 SGS 后仍存在离散耗散，不能称为 DNS。这个网格上 Cw=0.5 把峰值时刻推近 DNS 的 8.98，代价是整体耗散曲线误差增大。在 924328 叶的 Cw=0.5 轨迹中，SGS 占比约 7.99%，余下离散项合计约 6.17%。后者来自旧记录的差额，没有分别记录四项。对照动机见 [Dairay 等](https://doi.org/10.1016/j.jcp.2017.02.035) 和 [Fehn 等](https://arxiv.org/abs/1801.08103)。不以粗网格单例拟合默认系数。

```bash
build/diffibm_les --case tgv --roots 32 --level 2 --wale .325 --dt 0.0007957747154594767 \
  --steps 4000 --report-every 20 --history output/budget.csv
python3 tools/compare_tgv.py /path/to/TGV_Re1600.dat output/budget.csv
```

### 复用常系数粗细面矩阵

参考 [MFEM 关于局部算子与存储量的权衡](https://mfem.org/performance/)。完全匹配的常系数行仍用解析表达式。其余单元只有在本叶 27 个系数均严格等于 1 或压力迁移率下限，且各个外部提升真正使用的权重也相同时才允许共享。细侧梯度提升仅依赖本叶权重。粗侧依赖四个子面的全部 36 个细侧系数，不能只检查相邻叶中的一个。

共享键包括层级、两种常系数相位、六个面的三进制连接类型，以及存在细接粗面时 Morton 码中的子八分体位。后者确定全部表面象限。单位立方体非 OverSet 网格保证等层等 h。GPU 先选择每类的一个所有者，仅由它装配并求逆，再通过独立 kernel 解析其他单元的地址。迭代过程直接用最终地址。矩阵字节数包括逐叶布局与实际使用的稠密块，临时索引区单独计量。所有权地址随 GPU 排程变化，但相同键对应完全相同的离散积分。

## 压力的局部恢复

装配的是 Q1 修正压力的冲量，输出时除以步长。后处理有两类不同问题。一是 [Maertens 与 Weymouth 式 (31)–(32)](https://doi.org/10.1016/j.cma.2014.09.007) 中物理压力与修正压力之差。二是如何从 DG 梯度恢复更精细的修正压力分布。把两者分别做了[制造场对照](data/pressure-comparison.txt)。直接用现有中心法向模板求 μ₁∂ₙG p̃，并另解一次变系数投影取 p̃−p₁，两个剖面的近壁误差均增大。最后采用第二种处理，不输出未经验证的真实壁压。

参考 [Cockburn 关于局部 Neumann 后处理的介绍](https://www.maths.dur.ac.uk/symposia/101/talks/0509cockburn.pdf) 的思路，在每个叶上保留 Q1 常数模态，令 Q2 压力的梯度在 GLL 内积中最接近混合算子给出的 G p̃，包含粗细面的提升。用 1、√3 ξ、√2(3ξ²−1)/2 在 GLL 质量下正交归一，参考区间 [0,1] 上的导数 Gram 对角为 0、12、24。三维张量基的非零分母为三个方向的对角值之和。每个叶用一个 CUDA block，主值和切线执行同一线性映射。这里没有套用 HDG 的超收敛结论。调用 `pressureField` 或写 VTU 时计算，主时间步和迭代历史均不改变。

独立测试用 y=1/4 与 3/4 两壁，单次投影的未浸入速度为 Δt ∇cos(2π(y−1/4))，对标量振幅求导。比较流体叶的体积加权相对 L² 误差和 0≤d<h 流体侧带内绝对 RMS。剖面均值由反对称性为零。首次保持一层 CUT 邻域，12→24 根时细化区域从 1/3 缩到 1/6，全域观测阶只有 1.41。改用 16 根一层和 32 根两层，细化区域均为总体积的 1/4。单元均值绝对差小于 4.5e-16，振幅切线误差小于 3e-12，恢复压力全域相对误差 0.01070→0.00290，近壁绝对 RMS 0.00254→0.000709。对应观测阶 1.88 和 1.84。 [原始数据](data/pressure-accuracy.txt)中另列宽度对照。此处只验证投影子问题，不能替代非定常气动力验证。
