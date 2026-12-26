# 离散设计与依据

## 网格和边界

检查的相邻 MeshRefineCUDA 工作区基于 4f88a4d，包含本地修改。本项目只读引用它。src/2D/QuadTreeData.cu 的根单元由 CUDA 生成、按 Morton 码排序，include/QuadTreeData.hpp 的 deviceView 提供设备指针。根数按 floor(extent/baseSize) 选取。取略小于 1/N 的请求尺寸并核实实际格数。网格适配层使用 cellBox 和 decode，在设备上构造逻辑编号到叶编号的逆映射。不能直接把叶编号当作行主序编号。

FixedMotion2D::initialize 会 download 再 makeMesh，prepare 会在主机遍历几何。AdaptiveMotion2D 支持叶级变化，但 FlowField2D 转移的是强度量单元平均值，未包含 DG 高阶矩。SurfaceData::queryGeometry 还需要下载线段并处理法向。本版使用完整均匀根层，不挖孔，不在每步重建网格或重置新暴露单元。动态边界采用设备端最近点与仿射速度。非共形自适应需要守恒子面和高阶重映射，目前不启用。

## 文献核对

- Weymouth & Yue, [Boundary data immersion method for Cartesian-grid simulations of fluid-body interaction problems](https://doi.org/10.1016/j.jcp.2011.04.022)，Zotero IL7L73YQ，RAG PDF 第 1 页。以卷积合并流体和物体方程。
- Maertens & Weymouth, [Accurate Cartesian-grid simulations of near-body flows at intermediate Reynolds numbers](https://doi.org/10.1016/j.cma.2014.09.007)，Zotero K7U4NZQE，RAG PDF 第 6、9–10、12 页。核矩和速度来自式 (15)–(17)，变系数投影与 Heun 来自式 (26)–(35)。流体侧距离为正。所选变形保持面积，故式 (29) 的体积源为零。原文使用交错网格，DG 耦合需独立检验。式 (32) 的物理压力修正、式 (36)–(37) 的力积分不在本版中。
- Fehn, Wall & Kronbichler, [On the stability of projection methods for the incompressible Navier–Stokes equations based on high-order discontinuous Galerkin discretizations](https://arxiv.org/abs/1706.09252)，Zotero CMUTB3Q7，RAG PDF 第 1、11 页，式 (44)–(50)。速度、压力分部积分及中心通量需配对。这里选择混合阶和周期边界。
- Weymouth & Font, [WaterLily.jl: A differentiable and backend-agnostic Julia solver for incompressible viscous flow around dynamic bodies](https://doi.org/10.1016/j.cpc.2025.109748)，RAG PDF 第 3、8 页。参考带符号距离、运动映射和前向微分思路。其有限体积结果不能作为本项目 DG 验证数据。

## DG 与投影

速度每单元有 3×3 个独立取值，坐标为 0、1/2、1。张量积质量 W 的一维权重为 (1,4,1)/6。对流是守恒形式的强 DGSEM，面通量使用对称的 Rusanov 波速上界。黏性采用 SIPG，惩罚系数 9/h。非线性体积分使用节点配点，存在混叠风险。压力每单元有 (1,ξ,η,ξη) 四个系数，ξ、η 在 [-1,1]。

令 G 为乘 h 后的中心通量 DG 梯度，B = Gᵀ W 为负弱散度乘 h。令 w = 0.0001 + 0.9999 μ₀，A = B w G。每次投影解 A q = B u*，更新 u = u* − w G q，其中 q = Δt p̃ / h，消除 q 的常数均值。G 和 B 都由面迹和体积分直接计算。分块 Jacobi 在每个单元计算 4×4 对角块，包含邻居的提升项，在 GPU 上执行 Cholesky 分解。PCG 全程设备归约，按预条件残差相对范数停止，有每单元 1e-15 的绝对均方根下限，迭代耗尽计为失败。原式的 μ₀ 在深固体中为零，正下限是本实现的压力正则化，会允许微量速度渗漏。

给定一个输入方向，速度和几何均保留双精度值和切线。对收敛的离散方程做隐式求导，解 A δq = B(δu* − δw Gq)，再减去 δw Gq + w Gδq。没有对迭代次数或残差停止分支求导。该导数需随压力容差一起检查。

## 局部散度控制

Fehn, Wall & Kronbichler, [Robust and efficient discontinuous Galerkin methods for under-resolved turbulent incompressible flows](https://arxiv.org/abs/1801.08103)，RAG PDF 第 9–10 页，式 (23)、(29)–(32)。弱约束不消除单元内部的全部散度模态。此处在显式动量残差中加入 grad-div 和面法向跳跃项。为减轻显式刚度，采用节点速度和两侧速度均方根，系数分别为 0.25 |u| h/3 和 0.25 U_face。速度模长在零处用 1e-20 的平方速度平滑。论文采用单元平均量，本实现的局部系数和显式时间步需另行验证。

## GPU 压力迭代

参考 [NVIDIA 多线程块 CG 示例](https://github.com/NVIDIA/cuda-samples/blob/master/cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu) 及 [CUDA 编程最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)，按设备占用上限启动协作网格。一个线程块含一个 warp。各线程块重复相同顺序的末级归约，交替用两组暂存区并在网格内同步。单个 CUDA 核函数完成一次 PCG 求解。面上的两侧梯度共享中心通量的提升项，直接在单元内合并 B w G，测试仍保留独立 G 和 B 的对照。每次求解的系数可变，单元几何固定。

Krank 等，A high-order semi-explicit discontinuous Galerkin solver for 3D incompressible flow with application to DNS and LES of turbulent channel flow，RAG PDF 第 17 页，讨论了压力外推和几何多重网格。此处压力系统由带核权重的混合算子构造，不能直接套用该文的迭代次数。当前块预条件没有消除迭代数随网格规模的增长。

## 动态边界和近壁处理

内置椭圆在局部坐标的半轴分别为 R exp(α sin ωt) 和 R exp(−α sin ωt)，绕中心以 Ω 旋转。中心沿 x 匀速，沿 y 做正弦运动。周期位移取最短镜像。壁速 V 包含平动、旋转和局部对角形变率 (+αω cos ωt, −αω cos ωt)，所以 div V=0。法向由最近点的椭圆梯度确定。最近点约束在核带内有唯一根，利用隐函数导数传播切线。内置检查要求 ε 小于全周期最小曲率半径 R exp(−3|α|)，且最大半轴加 ε 小于半个域长。

### 依据与改动

- [Mittal 等，JCP 2008，原文](https://engineering.jhu.edu/fsag/wp-content/uploads/2014/06/JCP_sharp_interface.pdf) 图 5、式 (14)–(21) 使用沿物面法向的边界截点与镜像点构造边界值。本文保留浸入区域的体积分耦合，不采用该文的挖孔和全套压力边界离散。
- [Maertens 与 Weymouth，CMAME 2015](https://doi.org/10.1016/j.cma.2014.09.007) RAG PDF 第 8 页图 4、式 (23)–(24) 区分包含和排除平滑区的误差，并考察网格偏移。本文的平移通道采用另一组解析初值和速度，另测固定物理内区和壁面导数。
- [Keys 的三次卷积插值](https://ncorr.com/download/publications/keysbicubic.pdf) 用于计算移过单元面的采样值。采用 a=−1/2 和 4×4 半单元节点，公共位置取 DG 各侧迹的算术平均。插值在支撑切换处具有连续的一阶导数。
- [Seo 与 Mittal，JCP 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3156558/) 讨论了运动浸入边界附近的质量和压力误差。这里使用双场区分投影和延拓，未实现其切割控制体积分。下文的核矩残差和双场组合属于本项目的数值设计，尚无通用精度证明。

### 求解路径

平滑投影场记为 U，DG 动量残差使用的速度记为 W。给定 W，先用对流、扩散、稳定项计算 F=Uⁿ+Δt R(W)，再按下一时刻的几何得到

    H(F) = V + μ₀(F−V) + μ₁ ∂ₙ(F−V).

∂ₙ 用相邻 ±h/2 的中心导数，面上平均两侧迹。以 Π 表示变系数压力投影，第一次求 U₁=ΠH(Uⁿ+Δt R(Wⁿ))，恢复 W₁，第二次求 U₂=ΠH(Uⁿ+Δt R(W₁))。最后 Uⁿ⁺¹=(U₁+U₂)/2，再由 Uⁿ⁺¹ 恢复 Wⁿ⁺¹。零时刻先进行浸入和投影。每步有两次主压力求解，每个非零方向再有两次切线压力求解。第一阶段的 W 使用上一时刻几何，第二阶段及步末使用新几何。CPU 负责启动固定数量的阶段，PCG 迭代和收敛判断均在 GPU 内。

取 n 指向流体，t=(−nᵧ,nₓ)。在边界截点外 r₁=ε+1.5h、r₂=ε+2.5h 采样。减去沿法向仿射延拓的壁速，在切向构造过壁面零值的二次多项式 g(d)=ad+bd²，满足 g(rᵢ)=t·(U(rᵢ)−V(rᵢ))。令 J=t·(U−V)，S(q)=q²(3−2q)。

- 流体带 0≤d<ε 内，t·(W−V)=g(d)+S(d/ε)[J−μ₀g(d)−μ₁g′(d)]。该式扣除了光滑核矩对解析壁面多项式的作用，保留剩余项。d=0 处切向满足无滑移，d=ε 处返回投影场。
- 固体侧在深度 L 内使用 J+S(clamp((L+d)/ε,0,1))[g(d)−J]。通常 L=2ε。内置椭圆在曲率半径不足时缩短延拓以避开中轴。深固体不变。
- 所有点的法向分量仍取 U。只对 U 强制离散弱散度约束。W 的固体侧是虚拟速度，不能用于固体内部受力或质量积分。诊断中另列 W 的弱散度及流体侧内部散度。

### 壁面剪切

在 r₁、r₂ 和 r₃=ε+3.5h 上，从投影场计算 mᵢ=t·(U−V)/rᵢ。以二次多项式外推 m(0)，等价于对相对速度作包含壁面零值的三次拟合。输出 τ=ν[m(0)+t·(∇V+∇Vᵀ)n]，密度为 1，符号依赖切向。旋转刚体的第二项为零，形变时必须保留。该量在每个核带节点对应的壁面截点上求值，多个节点可以对应同一截点，不能直接求和当作合力。关闭切向速度修正时仍采用同一个剪切估计器，以便比较。

自定义边界须提供两个核半宽以内的法向、速度及法向导数，支持沿法线仿射延拓且保体积的运动。对紧间隙检查每一个采样支撑节点的 μ₀。若支撑进入非纯流体区，动量重构退回投影速度，剪切以 shearValid=false 标记。跨越有效性分支、最近点非唯一、尖角及拓扑变化的切线不作保证。该校验不代替细薄壁面的线段相交检测。

## RT1 质量通量

对流项实际使用 div(W ⊗ M)，其中 M 由每阶段的投影场 U 进行局部 Raviart–Thomas 重构。黏性、散度和法向跳跃稳定项仍作用于 W。仅对流输运速度进入 RT 空间，不降低 Q2 动量未知量的多项式次数。参考 [Piatkowski 与 Bastian，A high-order discontinuous Galerkin pressure robust splitting scheme for incompressible flows](https://arxiv.org/abs/1912.10242) 第 9 页式 (19)–(20e) 的保散度重构。本项目的变系数投影和 BDIM 边界耦合需要独立验证，未沿用该论文完整的压力算法或误差证明。

对 x 分量取 Q(2,1)，y 分量取 Q(1,2)。沿每个面的切向把法向分量作 P1 投影。两侧法向通量取相邻投影的算术平均，对应离散弱散度中的数值迹。若原单元端点投影为 L、R，共享值为 A、B，法向中点在原 P1 投影上加 (L−A+R−B)/4。配合一维 (1,4,1)/6 权重正好保持常数和切向线性内部矩。对任意 Q1 压力测试函数，分部积分得到的 div M 与 U 的弱散度相同。由于 div M 本身属于 Q1，投影收敛时可在全部节点检查其点值。测试同时检查 M 法向迹和切线的跨面一致性。

质量通量连续只保证离散输运通量的性质，不能由此推断真实运动边界的无穿透误差、W 的逐点散度、压力或物面力均已收敛。
