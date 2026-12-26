# 离散设计与依据

## 网格和边界

检查的相邻 MeshRefineCUDA 工作区基于 4f88a4d，包含本地修改。本项目只读引用它。src/2D/QuadTreeData.cu 的根单元由 CUDA 生成、按 Morton 码排序，include/QuadTreeData.hpp 的 deviceView 提供设备指针。根数按 floor(extent/baseSize) 选取。取略小于 1/N 的请求尺寸并核实实际格数。网格适配层使用 cellBox 和 decode，在设备上构造逻辑编号到叶编号的逆映射。不能直接把叶编号当作行主序编号。

FixedMotion2D::initialize 会 download 再 makeMesh，prepare 会在主机遍历几何。AdaptiveMotion2D 支持叶级变化，但 FlowField2D 转移的是强度量单元平均值，未包含 DG 高阶矩。SurfaceData::queryGeometry 还需要下载线段并处理法向。本版使用完整均匀根层，不挖孔，不在每步重建网格或重置新暴露单元。动态边界采用设备端最近点与仿射速度。非共形自适应需要守恒子面和高阶重映射，目前不启用。

## 文献核对

- Weymouth & Yue, [Boundary data immersion method for Cartesian-grid simulations of fluid-body interaction problems](https://doi.org/10.1016/j.jcp.2011.04.022)，Zotero IL7L73YQ，RAG PDF 第 1 页。以卷积合并流体和物体方程。
- Maertens & Weymouth, [Accurate Cartesian-grid simulations of near-body flows at intermediate Reynolds numbers](https://doi.org/10.1016/j.cma.2014.09.007)，Zotero K7U4NZQE，RAG PDF 第 6、9–10、12 页。核矩和速度来自式 (15)–(17)，变系数投影与 Heun 来自式 (26)–(35)。流体侧距离为正。所选变形保持面积，故式 (29) 的体积源为零。原文使用交错网格，DG 耦合需独立检验。式 (32) 的物理压力修正、式 (36)–(37) 的力积分不在本版中。
- Fehn, Wall & Kronbichler, [On the stability of projection methods for the incompressible Navier–Stokes equations based on high-order discontinuous Galerkin discretizations](https://arxiv.org/abs/1706.09252)，Zotero CMUTB3Q7，RAG PDF 第 1、11 页，式 (44)–(50)。速度、压力分部积分及中心通量需配对。这里选择混合阶和周期边界。
- Weymouth & Font, [WaterLily.jl: A differentiable and backend-agnostic Julia solver for incompressible viscous flow around dynamic bodies](https://doi.org/10.1016/j.cpc.2025.109748)，RAG PDF 第 3、8 页。参考带符号距离、运动映射和前向微分思路。其有限体积结果不能作为本项目 DG 验证数据。
