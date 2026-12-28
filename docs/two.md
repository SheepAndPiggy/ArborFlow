# 二维回归版 ArborFlow

此页记录 7ff6203 的二维实现。三维主线见 [README](../README.md)。以下命令从仓库根目录执行。

二维不可压缩动态浸入边界求解器。采用 CUDA C++20 和 FP64，在单位周期方域上求解密度为 1 的 Navier–Stokes 方程。当前提供保面积平移、转动、变形椭圆，以及自定义 CUDA 边界和初值接口。

DG-FEM 采用 Q2 节点速度、Q1 不连续模态压力、SIPG 黏性和 RT1 输运通量。BDIM 保留余弦核零阶及一阶矩。近壁重构作用于两次 Heun 动量计算。压力投影与近壁延拓各自保留独立数据。压力求解器在单个协作 CUDA kernel 内迭代。方向导数通过双数和压力方程隐式求导得到。

## 构建与运行

需要支持 cooperative launch 的 NVIDIA 显卡、CUDA Toolkit、CMake ≥ 3.24、C++20 编译器和相邻的 MeshRefineCUDA 源码。默认按本机 GPU 架构生成，可显式设置 CMAKE_CUDA_ARCHITECTURES。ArborMesh 在其他位置时，给配置命令追加 -DARBOR=/path/to/MeshRefineCUDA。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DARBORFLOW_BUILD_2D_REFERENCE=ON
cmake --build build -j 6
ctest --test-dir build --output-on-failure
build/arborflow_run --help
build/arborflow_run --n 24 --steps 200 --dt 0.0025 --seed stretch --csv build/ellipse.csv
```

示例中 h=1/24，ν=0.002，时间从 0 到 0.5。中心从 (0.83,0.5) 开始以速度 0.7 沿 x 移动，同时升沉、转动和周期形变。中心跨越周期边界，累计平移 0.35 个域长，转动 1 弧度。半轴比随时间变化，面积保持不变。该例用于检查运动、跨周期处理和导数，粗网格不适合估算实际气动力。

| 参数 | 含义 | 默认值 |
|---|---|---|
| --n、--steps、--dt | 每方向单元数、步数、显式步长 | 32、40、0.0015 |
| --nu、--background | 运动黏度和初始均匀 x 速度 | 0.002、0 |
| --radius、--speed | 参考半径和 x 平移速度 | 0.14、0.7 |
| --heave、--spin、--stretch | 升沉幅度、角速度、对数伸缩幅度 | 0.045、2、0.15 |
| --seed | stretch、speed、heave、spin、radius、nu 中的一个方向，none 关闭内置切线求解 | stretch |
| --csv | 写出最后一步的节点表，已有同名文件会被覆盖 | 无 |

显式离散要同时考虑对流、黏性、稳定项及运动速度。网格加密时应缩短时间步。内置算例在 24²、48²、96² 的加密对比使用 dt=0.0002。程序不自动调节 CFL。任何压力求解失败或出现非有限诊断，命令行会以非零状态退出。使用库接口时务必检查 diagnostics() 的 failures 和数值。

## 输出和可微接口

| 字段或接口 | 含义 |
|---|---|
| velocity()、u/v | DG 动量模板 W，含近壁修正。固体侧含虚拟值 |
| projected()、u_projected/v_projected | 压力投影后的平滑速度 U，受弱散度约束 |
| transportFlux() | 实际用于输运的 RT1 场 M，法向连续 |
| weak_div、interior_div | U 的弱散度和单元内部散度 RMS |
| stencil_weak_div、fluid_div | W 的全域弱散度和流体侧节点内部散度 RMS |
| flux_div、flux_jump | M 的单元内散度 RMS 和最大跨面法向跳跃 |
| energy、d_energy_d_* | 积分 ∫ μ₀ ‖U‖²/2 及方向导数 |
| solid_slip、band_slip | U 相对壁速的深固体 RMS 和 μ₀(1−μ₀) 核带加权 RMS。后者包含真实流体侧剪切 |
| p_modified | 最后一次投影的零均值修正压力，未作物理压力恢复 |
| shear_valid、wall_shear | 仅在有效标志为 1 时读取法向截点的有符号剪切。不要将重复截点直接相加求力 |

几何距离正向指向流体，μ₀ 在固体深处为 0，在流体远处为 1。每个单元输出 9 行，单元按 Morton 编号，单元内 x 优先。共享坐标的独立 DG 迹不能合并。以 d 开头的相应字段为方向导数。全部场在 GPU 上计算，主机负责分配、阶段调度及按需输出，独立测试使用主机参考解作比对。

```cpp
#include <arborflow/solver.cuh>

arborflow::Config config;
config.n = 48;
config.dt = 0.0002;
config.motion.stretch = {0.15, 1.0};
arborflow::Solver solver(config);
solver.advance(100);
auto report = solver.diagnostics();
```

双数的第一个量为参数值，第二个量为方向种子。同一次求解支持一个联合方向。完整多参数梯度需要多个方向，尚未实现反向伴随。自定义边界入口见 [平移通道](../tests/channel.cu)，自定义初值和曲壁入口见 [旋转圆环](../tests/couette.cu)。回调只提交默认流的 CUDA kernel。边界须提供有符号距离、指向流体的单位法向、无散壁速延拓及其法向导数和壁面应变，使用 moments() 计算核矩。自定义几何的可达范围和运动合法性由调用方保证。

## 实现与验证

| 文件 | 职责 |
|---|---|
| [solver.cuh](../include/arborflow/solver.cuh)、[solver.cu](../src/solver.cu) | 对外接口、显存生命周期、两阶段推进、诊断 |
| [mesh.cu](../src/mesh.cu)、[geometry.cu](../src/geometry.cu) | ArborMesh 设备视图、周期邻接、运动几何及导数 |
| [dg.cu](../src/dg.cu)、[wall.cu](../src/wall.cu) | DG 体积分和面通量、RT1、核混合、近壁速度与剪切 |
| [pressure.cuh](../src/pressure.cuh)、[pressure.cu](../src/pressure.cu) | 混合梯度、负弱散度、Schur 算子、分块 PCG 和切线 |

[算法和文献依据](method.md) · [阶段记录和失败复盘](../PROGRESS.md) · [验收原始数据](verification/cuda-regression.txt) · [设备传输和内存检查](verification/device.txt) · [计时原始数据](verification/solver-benchmark.txt)

本版使用固定均匀四叉树根层、周期外边界和单 GPU。未实现非共形 AMR、高阶重映射、三维、开放远场、体积变化源项、物理压力恢复或升阻力积分。尖角、薄体、极窄间隙及拓扑变化没有近壁精度或可微性保证。压力块预条件的迭代数仍随分辨率增长。网格、时间步及壁法向采样距离影响剪切，需要按目标工况独立验证。

## 已验证范围

以下为同一台 RTX 5070 Ti 的 FP64 合成算例。完整结果见 [数值验收](verification/cuda-regression.txt)，误差定义和未通过的早期试验见 [PROGRESS.md](../PROGRESS.md)。

| 验证项 | 观测结果 |
|---|---|
| 光滑周期 Taylor–Green 涡 | 32²→64² 速度 GLL 误差阶 2.66，64² 误差 1.45e-4 |
| 无物体正弦剪切流 | 固定网格，步长减半的时间自收敛阶 2.04 |
| 128² 移动通道，五种下壁相位 | 开启修正后，壁面速度绝对 RMS 4.95e-5，直接梯度相对 RMS 1.86%，重构剪切相对 RMS 0.458% |
| 96² 旋转圆环，解析初值推进 40 步 | 核带速度绝对 RMS 7.15e-5，内外壁剪切相对 RMS 0.177% 和 0.074% |
| 24² 动态椭圆，200 步 | 形变幅度对最终加权动能的导数与中心差分相对差 2.41e-8，RT1 散度 RMS 9.03e-14，最大法向跳跃为 0 |

多偏移样本是通过改变平移速度获得的，包含不同的运动 CFL。旋转圆环检验解析解的短时保持。对固定平移速度的通道，64²→128² 全流体速度 RMS 从 2.93e-4 降至 1.11e-4，观测阶约 1.40。动态椭圆的 [48² 和 96² 加密对比](verification/ellipse-refinement.txt) 仍有约 6.6% 的动能差异。未建立任意几何的近壁二阶精度、真实翼型载荷精度或高雷诺数湍流精度。

### 每步计算时间

```bash
build/arborflow_bench 64 0 12
build/arborflow_bench 64 1 12
```

三个参数分别为每方向单元数、是否求形变幅度方向导数、计时步数。内置运动椭圆，dt=0.0002，压力容差 1e-12，每次重新初始化并热身 3 步，再用 CUDA 事件测量整批 advance 的每步耗时。表中为 5 次中位数，包含运动几何、两次压力投影、DG、RT1、近壁速度恢复和所选切线，不含初始化、最后的剪切采样、诊断及导出。桌面显示服务正常运行，未同时运行其他计算任务。定时批次较短，不能外推长时或更大规模吞吐。

| 网格 | 每批步数 | 正向 ms/步 | 正向加一个方向导数 ms/步 |
|---|---:|---:|---:|
| 32² | 16 | 7.92 | 15.03 |
| 64² | 12 | 20.44 | 39.40 |
| 96² | 8 | 44.07 | 未测 |
| 128² | 5 | 81.18 | 未测 |

[设备跟踪](verification/device.txt) 的三步算例在首个 tick 到最终归约之间未出现 CUDA 显式内存拷贝，归约后下载 104 字节诊断信息。启用 CSV 会另外下载节点数据。该证据来自内置运动边界，调用方写入的自定义回调需另行核实。
