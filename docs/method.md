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
