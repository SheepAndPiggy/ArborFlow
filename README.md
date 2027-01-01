# ArborFlow

三维 GPU 非共形八叉树 DG-FEM 浸入边界 LES 求解器，CUDA C++20、双精度，密度为 1。主程序 `arborflow_les` 使用动态 BDIM，默认启用局部加密、运动浸入边界、近壁重构和 WALE 亚格子模型。可在 GPU 上执行动作、观测与前向灵敏度传播。

[当前开发顺序](IMPLEMENTATION_PLAN.md#当前开发顺序)以[尖锐物面与随动近壁空间](docs/three/resolved-wall.md)为目标。固定通道用于验证离散和算法成本，通道的分层几何和傅里叶压力求解只用于此参考问题。目前还没有将解析带用于任意运动曲面。

[本阶段结果与限制](docs/three/stage-20261228.md) · [验证摘要与性能](docs/three/validation.md) · [数值设计与论文](docs/three/design.md) · [控制接口及训练](docs/three/control.md) · [验证数据索引](docs/three/data/README.md) · [开发和验证记录](PROGRESS.md) · [二维回归版](docs/two.md)

## 选择入口

- [圆柱外流](docs/three/sharp-cylinder.md)可用 `arborflow_cylinder` 导出周向压力和剪切。`--rotating-basis` 让速度基向量沿静止圆弧转向，强制壁面法向速度和它的法向导数为零。[同网格对照](docs/three/sharp-rings.md#随圆弧旋转的向量基)中不同局部量各有得失，默认保留原空间。可用 [Re=100 对照](docs/three/sharp-cycle.md)比较同一升力相位的 720 个周向站位。另有[跨格平移与形变圆环](docs/three/sharp-affine.md)的制造解检验。
- [有限薄板](docs/three/sharp-plate.md)允许压力在两侧不连续，板外保持连通。用 `test_sharp_plate_edge holdout` 比较[尖端富集](docs/three/sharp-tip.md)对反向剪切和压差的影响，`test_sharp_tip` 核对自由衰减、三种展向和方向导数。用 `test_sharp_tip_motion oscillate 24 20` 在动态八叉树上做[随动尖端的八次转移](docs/three/sharp-tip-integration.md)。该分支限单端、展向周期和恒定黏度。
- [固定通道长时间对照](docs/three/resolved-validation.md#两档雷诺数的长时间对照)覆盖标称 Reτ=180、550。应同时检查最近点与整个内层的脉动、雷诺剪切、压力和 Cf，四分片细网格还需留意[显式时间步](docs/three/resolved-validation.md#黏性模态和时间步)。
- [斜切平板](docs/three/sharp-slab.md)使用 ArborMesh 的 `FacePatches3D`、真实流体片和多层 DG 空间。用 `test_sharp_spatial duration recover` 检查非定常压力和壁面剪切，用 `test_sharp_spatial isolate recover` 检查纯梯度体力产生的虚假流动。去掉 `recover` 可比较原 Q1 压力。当前为单卡研究入口。
- 检验固定通道内壁带与核心的有限元耦合时，运行 [arborflow_resolved_channel](docs/three/resolved-channel.md)。壁带与核心共同求解三维非定常动量和压力，可在 GPU 上累计[两壁的冲量及方向导数](docs/three/resolved-channel.md#可微的壁面冲量)。这个平板通道算例使用真实无滑移边界，关闭经验壁面模型和自适应。
- 快速检查编译与动态网格可先直接运行 `build/arborflow_les`。需要真实物面和变形时用下面的[有限翼示例](#运行示例)。物面将越过周期缝时开启 [--periodic-surface](docs/three/periodic.md)。
- 评估近壁力时，先核对流体侧采样与内侧压力支撑，再对照[同一时间窗内的应力法和动量法](docs/three/pressure.md#运动翼同窗合力比较)。光滑低雷诺数球面另有 [Stokes 曲率恢复](docs/three/stokes.md)。使用 WALE 时还要检查局部壁面单位、SGS 耗散和网格敏感性。
- 刚性零厚度薄膜有[有效壁与真实中面两种恢复方式](docs/three/sheet.md)，后者使用 `--membrane-shift`。可另选 [--membrane-moment](docs/three/moments.md) 在投影中按 GLL 离散积分补偿数值膜层，并逐侧核对压力、剪切和导数。
- [arborflow_airfoil](docs/three/airfoil.md) 用 Re=1000 的闭合后缘 NACA 0012 检查瞬态双侧压力、摩擦、真实壁面速度与零点。
- [arborflow_hill](docs/three/hill.md) 用 Re=100 周期山丘核对有向摩擦、壁压、分离与再附。提供两种切向动量约束恢复及独立贴体对照。
- 湍流统计使用 [arborflow_channel](docs/three/channel.md) 或 [arborflow_hill_les](docs/three/hill_les.md)。后者给出周期山丘的三维速度和应力窗口统计，仍需检查近壁分辨率。
- 外形优化可用[参考顶点的设计位移与方向导数](docs/three/shape.md)。导入 GPU 上的设计位移后继续使用动态八叉树。[闭环翼形反求示例](docs/three/shape.md#运动翼的闭环反求)用两侧压差和有向摩擦反求弯度与厚度，包含换树诊断和跨分辨率反例。
- 策略训练和导数验证从 [FlowEnv](docs/three/control.md) 开始，支持设备上的观测、动作、奖励和随体压力传感器。

外部周期网格可[指定展向根数](docs/three/periodic.md#指定外部网格的展向周期)。使用短段前应验证展向重复性，湍流算例要独立确定展长。

## 代码入口

| 工作 | 主要位置 |
|---|---|
| CUDA 接口、状态推进与复位 | [solver.cuh](include/arborflow/three/solver.cuh)、[solver.cu](src/three/solver.cu) |
| 生成器接口、顶点与八叉树运动 | [surface.cu](src/three/surface.cu)、[forest.cu](src/three/forest.cu)、[周期窗口](src/three/window.cu)、[wake.cu](src/three/wake.cu)、[transfer.cu](src/three/transfer.cu) |
| 非共形 DG 传输、应力与 WALE | [momentum.cu](src/three/momentum.cu)、[mortar.cu](src/three/mortar.cu)、[les.cuh](src/three/les.cuh) |
| 混合投影与压力预条件 | [mixed.cuh](src/three/mixed.cuh)、[schur.cu](src/three/schur.cu)、[bpx.cu](src/three/bpx.cu)、[projection.cu](src/three/projection.cu) |
| BDIM 核、速度、剪切与壁压恢复 | [boundary.cuh](include/arborflow/three/boundary.cuh)、[ibm.cu](src/three/ibm.cu)、[wall.cu](src/three/wall.cu)、[pressure_trace.cu](src/three/pressure_trace.cu) |
| 观测、载荷与控制 | [report.cu](src/three/report.cu)、[probe.cu](src/three/probe.cu)、[周期合力](src/three/load.cu)、[物面积分](src/three/surface_load.cu)、[control.cu](src/three/control.cu)、[Python 环境](python/arborflow.py) |
| 应用和独立核验 | [LES](apps/les.cu)、[通道](apps/channel.cu)、[三维测试](tests/three/)、[VTU 回读](tests/verify_vtu.py) |

## 编译和自检

已有工作区升级时，请为 ArborFlow 选一个新的构建目录，例如 `build-arborflow`，以免复用旧路径的 CMake 缓存。下文命令中的 `build` 对应所选目录。Python 使用 `from arborflow import FlowEnv`，可通过 `ARBORFLOW_LIBRARY` 指向该目录下的 `libarborflow_control.so`。旧 Python 导入名和旧库环境变量仍可用。C/C++ 调用方需更新头文件路径、命名空间及函数前缀，再重新链接。

需要支持 CUDA cooperative launch 的 NVIDIA 显卡、CUDA Toolkit ≥ 12.3（CUB 原位选择）、CMake ≥ 3.24、C++20 编译器和相邻的 MeshRefineCUDA 源码。生成器应含 IbmMotion3D::updateVertices 和 VertexMemory::Device。建议使用生成器 991b259 或更新版，提供三角面[可见性检查](docs/three/sheet.md#不能跨过另一张物面取数)。ea9b846 和 1196ddd 的兼容构建没有这项检查。可用 -DARBOR=/path/to/MeshRefineCUDA 改变源码位置。默认使用本机 GPU 架构。RTX 5070 Ti 可显式指定 -DCMAKE_CUDA_ARCHITECTURES=120。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
ctest --test-dir build -R '^octree_' --output-on-failure
build/arborflow_les --help
```

默认只构建三维八叉树主路径。旧二维对照需显式加 `-DARBORFLOW_BUILD_2D_REFERENCE=ON`。只需 C++/CUDA 即可求解。可选 Python 绑定用 PyTorch 或 CuPy。VTU 独立回读检查使用 ParaView 的 pvpython 和 NumPy。构建目录中的程序须在有 GPU 访问权限的主机上运行。

需要缩减压力求解开销时，可单独配置 `-DARBORFLOW_FP32_BPX=ON`。[混合精度对照](docs/three/design.md#bpx-辅助向量的可选混合精度)列出了硬件、精度范围和实测时间。默认保持全双精度。

导入三角面还可通过 [--wall-band](docs/three/adaptation.md) 将真实几何距离带交给 ArborMesh 加密。与 `--wake-tol` 可同时使用。两项都不改变指定的最高层级。对换层处的瞬时壁压敏感时可用 [--commuting-transfer](docs/three/adaptation.md#换树时传递弱散度) 对比守散度转移与原 Q2 转移。

## 运行示例

**动态椭球**。在单位周期盒内进行平移、绕 z 转动、升沉和保体积伸缩，沿途可跨周期接缝。命令给出 2200 步的轨迹、最终场和形状方向导数。若只需小规模自检，可直接运行不带参数的主程序。

```bash
mkdir -p output
build/arborflow_les --roots 8 --level 3 --dt .00075 --steps 2200 --seed stretch \
  --report-every 40 --history output/ellipsoid.csv --vtu output/ellipsoid.vtu
pvpython tests/verify_vtu.py output/ellipsoid.vtu output/ellipsoid.csv
```

**生成器有限翼**。复用相邻工程的有限展长 NACA0012 示例，转成单位盒坐标，弦长 0.4、展长 0.32。直接读取原三角面连通，变形和升沉的顶点在 GPU 更新，适配网格和求解使用同一批坐标。默认模式下翼型须位于周期盒内并预留核带。该短例检验移动几何耦合，未与开放远场的升阻力数据校准。

```bash
python3 -B examples/wing.py build/wing
build/arborflow_les --surface build/wing/wing.vtu --pivot .45 .5 .5 \
  --speed 0 --heave .005 --spin .8 --stretch .04 --nu .0000625 --background .25 \
  --roots 8 --level 5 --layers 2 --dt .0004 --steps 100 --report-every 10 \
  --history output/wing.csv --vtu output/wing.vtu --wall-vtu output/wing-wall.vtu
pvpython tests/verify_surface_load.py output/wing-wall.vtu --volume output/wing.vtu
```

[单侧测点和截面示例](docs/three/control.md#截面系数与剪切变号)可在 GPU 上沿两条材料测线分别计算 Cp、带符号 Cf、剪切变号位置及其方向导数。

**柔性翼**。生成器 `020ef77` 及以上版本带有展向模态示例。使用它给出的顶点顺序和位移，按弦长同步缩放。弯曲、刚体运动和保体积伸缩可叠加。[三截面几何测试](tests/three/bending.cu)和[有限翼差分扫描](tests/wing_gradient.py)分别验证运动学和 30 步载荷。

```bash
python3 -B examples/wing.py build/flexible --flexible
build/arborflow_les --surface build/flexible/wing.vtu --bend-mode build/flexible/bend.disp \
  --bend .85 --seed bend --pivot .45 .5 .5 --speed 0 --heave .005 --spin .8 \
  --stretch .04 --nu .0000625 --background .25 --roots 8 --level 5 --dt .0004 \
  --wake-tol .08 --adapt-every 5 --steps 625 --report-every 25 \
  --history output/flexible.csv --vtu output/flexible.vtu --wall-vtu output/flexible-wall.vtu
pvpython tests/verify_vtu.py output/flexible.vtu output/flexible.csv
pvpython tests/verify_wing.py build/flexible output/flexible-wall.vtu output/flexible.csv
pvpython tests/verify_surface_load.py output/flexible-wall.vtu --volume output/flexible.vtu
pvpython tools/wing_sections.py output/flexible.vtu output/flexible-wall.vtu output/flexible.csv output/sections.npz
python3 tools/validation_plots.py wing --sections output/sections.npz
python3 -B tests/wing_gradient.py build/arborflow_les build/flexible build/bend-study
```

[末帧的中截面和展向剖面](docs/three/design.md#可视化与几何回读)使用实际八叉树叶边和导出的三角面。绘图需安装 NumPy 和 Matplotlib。

**跨周期缝的弯曲翼**。使用上面的 build/flexible 输入。几何和流场都可随运动更新，跨缝时保持完整的物面三角片。核带与窗口边距要求见[周期运动](docs/three/periodic.md)。

```bash
build/arborflow_les --surface build/flexible/wing.vtu --bend-mode build/flexible/bend.disp \
  --periodic-surface --bend .85 --seed bend --pivot .45 .5 .5 --speed 1.2 --spin .8 \
  --heave .005 --stretch .04 --nu .0000625 --background .25 --roots 8 --level 4 --layers 2 \
  --dt .0004 --wake-tol .08 --adapt-every 5 --steps 3250 --report-every 50 \
  --history output/crossing.csv --vtu output/crossing.vtu --wall-vtu output/crossing-wall.vtu
pvpython tests/verify_vtu.py output/crossing.vtu output/crossing.csv
pvpython tests/verify_wing.py build/flexible output/crossing-wall.vtu output/crossing.csv --speed 1.2
pvpython tests/verify_surface_load.py output/crossing-wall.vtu --volume output/crossing.vtu
pvpython tools/wing_sections.py output/crossing.vtu output/crossing-wall.vtu output/crossing.csv \
  output/crossing-plane.npz --periodic-midspan
python3 tools/validation_plots.py crossing --sections output/crossing-plane.npz
```

**刚性薄膜**。对零厚度中面启用 [BDIM-σ](docs/three/membrane.md)，可输入有开边的定向三角片。求解采用随网格缩小的数值厚度。文件和壁面运动保留真实中面。基础 `--membrane` 入口用于刚体运动。

```bash
build/arborflow_les --surface examples/plate.vtu --membrane --pivot .475 .49375 .5 \
  --speed .12 --heave .015 --spin .83 --dt .0004 --nu .0000625 --background .25 \
  --roots 8 --level 4 --layers 3 --probe-gap 2.5 --seed spin --steps 625 --report-every 25 \
  --history output/membrane.csv --vtu output/membrane.vtu --wall-vtu output/membrane-wall.vtu
pvpython tests/verify_plate.py output/membrane.vtu output/membrane-wall.vtu
pvpython tests/verify_surface_load.py output/membrane-wall.vtu --volume output/membrane.vtu
```

**跨缝弯曲薄片**。下面的[开放中面](docs/three/membrane.md#开放中面的展向弯曲)使用展向弯曲模态、真实中面及离散矩补偿。示例使用初始背景速度 0.25，计算轨迹与文档中的零背景差分试验不同。

```bash
python3 examples/flexible_sheet.py output/flexible-sheet
build/arborflow_les --surface output/flexible-sheet/sheet.vtu --bend-mode output/flexible-sheet/sheet.disp \
  --bend .85 --wall-band --commuting-transfer --smooth-upwind --membrane-moment --pivot .475 .49375 .5 \
  --speed 1.2 --heave .013 --spin .83 --nu .0000625 --background .25 --periodic-surface \
  --roots 8 --level 3 --layers 2 --dt .0006 --probe-gap 2.5 --steps 2400 --seed bend --report-every 40 \
  --history output/flex.csv --vtu output/flex.vtu --wall-vtu output/flex-wall.vtu
pvpython tests/verify_vtu.py output/flex.vtu output/flex.csv
pvpython tests/verify_surface_load.py output/flex-wall.vtu --volume output/flex.vtu
pvpython tests/verify_wing.py output/flexible-sheet output/flex-wall.vtu output/flex.csv --sheet --speed 1.2
```

**Taylor–Green 涡**。Re=1600 的无物体 LES，仍在静态局部加密的非共形八叉树上计算。无量纲时间 t*=2πt，黏度默认为 1/(2π·1600)。下例计算至 t*=20。对比脚本接受 [Incompact3d 的 DNS 数据文件](https://github.com/xcompact3d/Incompact3d/blob/abb010e615cff520f949a210278945346995966c/examples/TGV-Taylor-Green-vortex/TGV_Re1600.dat)，来源为 [Dairay 等，JCP 2017](https://doi.org/10.1016/j.jcp.2017.02.035)。

```bash
build/arborflow_les --case tgv --roots 24 --level 2 --dt .0015915494309189533 \
  --steps 2000 --report-every 20 --history output/tgv.csv
python3 tools/compare_tgv.py /path/to/TGV_Re1600.dat output/tgv.csv
```

| 选项 | 含义 |
|---|---|
| --roots N、--level L | 每轴根数和最大层级，最细边长 1/(N·2^(L−1))。根层为 1 |
| --layers K、--adapt-every J | CUT 邻域层数，每 J 步请求更新。J=0 保留初始布局，动体默认 J=1 |
| --wake-tol U | [涡量驱动的尾迹加密](docs/three/design.md#随流场移动的加密区)，默认关闭。正值时叠加在物面要求上，阈值有速度量纲 |
| --probe-gap H | 首个法向探针距核带外缘的最细叶宽数。通用求解及通道 --wall-gradient 默认 1，其他通道基准默认 2。见[振荡层对照](docs/three/design.md#振荡黏性层与探针距离) |
| --steps、--dt | 子步数和固定步长。显式离散须同时控制运动、对流、黏性和稳定项的步长约束 |
| --nu、--wale | 分子运动黏度和 WALE 系数。默认 Cw=0.5，设 0 可做光滑解析对照 |
| --pivot X Y Z、--speed、--spin、--heave | 初始中心或枢轴、x 平移速度、角速度、升沉振幅 |
| --radius、--stretch | 解析椭球参考半径和对数伸缩振幅。三角输入使用自身尺寸 |
| --drive | 均匀流体加速度的 x 分量，默认 0。CUDA 接口可设三分量 |
| --seed | 默认 none。可选 speed、heave、stretch、bend、spin、radius、nu、wale、drive 其中之一 |
| --bend-mode、--bend | 输入参考顶点顺序的 `0 dy 0` 位移文件和无量纲振幅因子，仅支持分段线性展向模态 |
| --surface | 一份连贯的三角 STL 或 VTU。实体要求闭合且外向。原始拓扑不变 |
| --periodic-surface | 为导入的紧凑三角面启用[整根平移窗口](docs/three/periodic.md)，允许跨越周期缝 |
| --membrane | 将 --surface 解释为零厚度中面，使用 BDIM-σ。实体翼型不要开启 |
| --membrane-shift、--membrane-moment | 真实中面恢复、附加离散矩补偿。两者都启用薄膜模式并允许弯曲 |
| --smooth-solid | 对闭合三角面启用[竞争投影与方向支撑修正](docs/three/shape.md#闭合薄实体的竞争投影)，用于薄实体中轴和变形棱边的形状导数，默认关闭 |
| --smooth-upwind | 迎风波速在过零处取 [C² 局部延拓](docs/three/design.md#面通量过零时的切线)，默认关闭。主值和方向计算应选相同设置 |
| --no-wall-reconstruction | 关闭切向及法向修正，便于在相同布局上对照，仍可输出流体侧剪切估计 |
| --wall-vtu | GPU 上的实际三角面、法向、[表面应力和力矩](docs/three/pressure.md#物面-vtu)，原始面序。要求 --surface |
| --history、--vtu | 指定历史 CSV 和末帧高阶 VTU。已有同名文件会被覆盖 |

**湍流通道**。另有 `build/arborflow_channel`，包含静止平板平均应力修正、GPU 剖面积分和 [Lee–Moser DNS 对照](docs/three/channel.md)。用 `--wall-gradient` 选用[平面平均切向梯度](docs/three/channel.md#同一探针距离下的梯度修正)，仅用于网格对齐、水平统计均匀的平行壁。

## 物理量和接口

每个叶有独立的 27 个 Q2 GLL 节点和 8 个 Q1 压力系数。相邻单元的重复坐标不可直接合并。不要把一个场的约束套到另一个场上。

| 字段 | 定义 |
|---|---|
| projected | BDIM 平滑投影速度 U。弱散度由变系数压力方程约束 |
| velocity | 用于 DG 动量算子的近壁重构速度 W。固体侧包括 ghost 值 |
| transport | RT1 输运速度 M。单元内散度对应 U 的弱散度，粗细面以四个双线性矩匹配 |
| whole_fluid_volume、div_l1、speed_l1、normal_jump_l1、normal_mean_l1 | [完整流体叶上的散度和法向跳跃积分](docs/three/design.md#速度的散度和法向跳跃)，用于按算例特征长度无量纲化 |
| energy、d_energy | ∫ μ₀‖U‖²/2 及其方向导数 |
| weak_div、flux_div、fluid_div | 依次为 U 的弱散度 RMS、M 的单元内散度 RMS、W 在流体侧的单元内散度 RMS |
| molecular、sgs、rhs_power | 分子和亚格子体耗散、动量右端功率。无物体时还要计算面和稳定项耗散才能闭合 |
| p_modified、p_modified_q2 | 最后一次投影的修正压力和[单元保均值的二次恢复](docs/three/design.md#压力的局部恢复)。两者均未验证为可直接积分的物理壁压 |
| p_wall_estimate、dp_dn_wall、p_wall_valid | [流体侧壁压估计与法向梯度](docs/three/pressure.md)。两者仅在有效标记为 1 时使用。壁压减去流体参考值，VTU 元数据含 p_wall_reference |
| fx、fy、fz、d_fx、d_fy、d_fz | [周期动量平衡](docs/three/design.md#周期控制体合力)估计的区间平均流体对物体总力及其切线。load_dt 是采样区间，load_valid=0 时不可用 |
| shear_valid、wall_shear、wall_foot | 有效标记为 1 时的物面切向剪切向量及截点。多个节点可以对应同一截点 |
| inward_mu0 | [内侧压力支撑检查](docs/three/design.md#薄壁内侧支撑检查)，正值表示该次内侧取样未命中纯固体，−1 表示不适用 |
| wall_y_plus、nodal_spacing_plus | [黏性壁面单位](docs/three/design.md#壁面单位和-vtu-时间)下的节点离壁距离和本叶轴向间距，−1 为无效。ν=0 时省略 |
| mu0、band_distance、level、refinement_cut | 核流体权重、带内有符号距离、叶层级、加密三角片的 CUT 标记 |

物面文件含逐面平均压力（膜片为压差）、黏性牵引、力矩及覆盖率。仅在 FieldData 的 surface_load_valid 为 1 时使用整体量。CUDA 接口 `surfaceLoad()` 直接返回设备指针，PyTorch/CuPy 可用 [env.surface_load() 读取随体压力和力矩](docs/three/control.md#随物面运动的压力传感器)，详见[真实物面求积](docs/three/pressure.md#真实运动三角面上的力与力矩)。非定常时刻的应力积分与 CSV 区间动量法有不同的采样含义。

[三维 CUDA 接口](include/arborflow/three/solver.cuh)提供 Flow 和 DifferentiableFlow。主值和切线在同一离散拓扑序列上传播，对压力方程隐式求导。支持一次一个联合方向。最近特征切换、插值支撑失效、端点和离散网格决策不具有通用光滑导数。未实现反向伴随。

```cpp
#include <arborflow/three/solver.cuh>
using namespace arborflow::three;

Options cfg;
cfg.body.stretch = {0.12, 1.0};
DifferentiableFlow solver(cfg);
solver.advance(100);
Report r = solver.report();
```

检查 r.finite、r.pressure.failures 和两种质量残差后再用结果。observe() 返回设备报告，report() 同步下载标量。传入自己生成的 DeviceMesh3D 和设备边界回调时，根数要与生成器一致，grid.level 要覆盖整个轨迹中最深叶的层级。使用完整 IBM 背景叶、单位周期盒和有效的借用设备指针。外部帧由调用方显式 regrid。示例见 [三维通道及曲面](tests/three/nearwall.cu) 和 [GPU 顶点运动](tests/three/surface.cu)。

## 验证边界

- 采用非共形高阶有限元、守恒 L² 转移、BDIM 两个核矩、流体侧连续插值和压力投影。几何、流场、投影、重映射、WALE 计算与切线在 GPU 执行。主机负责数据输入、分配、调度、控制量和可选输出。动态生成器及压力布局会回读队列长度、尺寸或有效性标量。没有将网格或流场下载到 CPU 求解。
- [三维近壁测试](docs/three/data/nearwall-close.txt)区分开关近壁恢复。通道和圆环采用解析初值和短时推进，不能据此外推任意几何或湍流壁面精度。
- [DNS 对照](docs/three/data/dns-comparison.txt)包含早期试验和修正后的 TGV 结果。早期与当前生成器的相切规则不同，复现时以实际叶数和版本为准。
- 当前默认单 GPU、单位立方体、周期外边界。只考虑保体积运动，不处理自交、拓扑变化的连续导数或任意薄壁。LES 不是壁面函数，分离层、尾迹和高 Reynolds 数近壁仍需独立分辨率与步长研究。
