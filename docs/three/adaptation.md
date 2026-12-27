# 随物面和流场更新的八叉树

[Forest](../../src/three/forest.cu)维护生成器的三维树，DG 网格视图保留叶序、各面邻居、非共形子面和独立迹。与基础 `--layers` 配合使用两类不同的要求。

## 以物面距离确定最细带

对导入的实体或中面，可用 `--wall-band`、`Options::wallBand` 或 `FlowEnv(..., wall_band=True)`。需要 ArborMesh 提供 DistanceBand3D。旧生成器仍可走原几何和流场加密路径，明确请求缺失的距离带功能会报错。

将恢复模板的实际作用范围提交给生成器。记 ε 为核半宽，a 为数值膜层半厚度，实体取 a=0，中面取 a=(1+√3)ε。恢复使用 d<2ε 的数值带，故对三角面两侧都提交世界长度 a+2ε，目标层级为指定最高层。生成器判断闭单元盒与距离带的相交，处理开片及倾斜面。换帧时使用当前姿态的 LBVH，同次更新合并几何要求和额外加密。只有真实相交单元标为 CUT。此思路与[界面附近保留细网格](https://pmc.ncbi.nlm.nih.gov/articles/PMC3366192/)一致。

距离带仅保证**布局更新时靠近壁面的恢复区域**。最远的流体探针还可能在粗叶上。只有同侧、可见、具有纯流体多项式支撑的测点才有效。实际流道比探针距离窄时仍会拒绝跨壁测量。大运动时应同时检查每次更新之间的壁面位移，`--adapt-every 0` 仍会冻结初始布局。网格离散决策不求导，方向导数在固定离散序列内解释。

## 同次提交尾迹和几何

[涡量判据](../../src/three/wake.cu)使用 h·max|curl u|、四倍滞回以及一次最多一层的目标。对生成器支持的有物体、无周期换窗路径，先用 Refinement3D::setLeafTargets 在设备端保存旧 Morton 区间，再用 AdaptiveLayout3D::update 合并下一帧请求。根单元要求用零表示，不强制保留无需的细化。一次提交后清除旧叶要求，距离带连续生效。速度和压力历史的转移继续使用 DG 插值及其质量相容限制。可对照 [Trixi 的 AMR 控制器](https://github.com/trixi-framework/Trixi.jl/blob/9e64c2b0aa5f3700fe1defae00aacf0d1e552b84/src/callbacks_step/amr.jl)。

当周期窗口改变根偏移时，旧世界区间和新计算窗口处在不同坐标系。保留原来的后置尾迹标记，先把旧区间下界映到新窗口。无物体的流场加密与初值迭代也沿用后置路径。几何和指示量在设备上计算，生成器仍需少量计数、分配和状态同步。

在有相同尾迹要求的柔性翼上，以 n=64 每步更新、n=128 每五步及每步更新作对照。三组都保持原叶数、变化次数及统计输出精度下的动能。报告中的平均力分量最大差小于 1.1e−15。整步时间差在 1% 以内，本次接入的主要收益是使用生成器共同维护请求区间和重新平衡。

## 近壁支撑和代价

使用 examples/plate.vtu，n=64，探针参数 1，启用[中面离散矩补偿](moments.md)。三组都从相同初值推进 625 步到 t=0.25。每组正反顺序各一次，RTX 5070 Ti，生成器 8cac37c。列出的时间只计 advance 和批末设备同步，初始化、读回、导出另计。表内样本为末帧 0≤d<ε 的 DG 流体侧迹，含相同坐标的多条迹。

| 加密方式 | 末叶数 | 末帧迹数 | 无效压力 / 剪切 | 平均 ms/步 |
|---|---:|---:|---:|---:|
| 2 层邻域 | 6,658 | 20,596 | 1,200 / 1,200 | 9.39 |
| 2 层及距离带 | 8,198 | 21,252 | 0 / 0 | 9.50 |
| 5 层邻域 | 17,074 | 21,252 | 0 / 0 | 12.83 |

[完整运动测试](../../tests/three/membrane.cu)每 25 步采样一次，含初始帧共 26 帧，66 次布局变化。带加密后 577,416 条迹的压力和剪切全有支撑，作用带内没有粗迹。[两层窄缝对照](../../tests/three/visibility.cu)开启距离带前后分别检查 4,864 条内侧、7,296 条外侧，错误分类均为 0。完整支撑不能代替壁压、摩擦的数值误差检验。

另将步长减为 0.0002，每档推进到相同物理时间，使用[五个窗口的合力比较](moments.md#有限运动膜片的同窗合力)。两层邻域、距离带和间距 1 的组合，在 n=64、128、256 时末叶数为 8,198、25,684、88,082，平均应力与动量法的向量差分别为 16.64%、8.78%、4.14%。从 128 到 256，动量法 Fy 仍下降约 21%。与三层、间距 2.5 的结果比较，同时改动了几何覆盖和物理探针距离，不据此单独归因。

[周期加上尾迹的平移对照](../../tests/three/periodic_surface.cu)中，两个独立的膜片在 80 步内各有 18 次网格变化，末帧各 2,127 叶。W 和方向导数最大绝对差分别为 5.84e−12 和 1.29e−12。五档柔性翼弯曲扰动的[30 步轨迹检查](../../tests/wing_gradient.py)中，动能及 Fx、Fy 切线相对差最大 2.78e−5。

```bash
build/test_3d_membrane --band
build/bench_3d_surface examples/plate.vtu --membrane-moment 16 5 2 1 1250 --wall-band
build/diffibm_les --surface examples/plate.vtu --membrane-moment --wall-band \
  --pivot .475 .49375 .5 --speed .12 --heave .015 --spin .83 --background .25 \
  --nu .0000625 --dt .0004 --roots 8 --level 4 --layers 2 --probe-gap 1 --steps 625
python3 tests/wing_gradient.py build/diffibm_les "$output/flex" "$output/gradient" --wall-band
python3 tests/control_python.py torch "$output/flex" --wall-band
```

最后两项假定已用 `examples/wing.py "$output/flex" --flexible` 生成输入，并按[控制接口](control.md)配置 Python 搜索路径和共享库。

## 把换网格当步的波动和窗口平均分开

用 `bench_3d_surface` 的 `--history` 在一次推进中逐步观测。与 `--wall-band` 同用时把 `--history` 放在最后。无此选项时仍只输出最后五个时间窗的积分对照。算例的平移、升沉、旋转、形变和黏性设置见[基准程序](../../tests/three/bench_surface.cu)。每步诊断包括额外的场观测，不作整步计时。

```bash
build/bench_3d_surface examples/plate.vtu --membrane-moment 8 4 2 1 625 --wall-band --history > plate.csv
build/bench_3d_surface build/flexible/wing.vtu build/flexible/bend.disp 8 4 2 1 625 --wall-band --history > flex.csv
```

[设备端测量](../../tests/three/surface_history.cuh)将每个输入三角形等分为 m² 个相似三角形，m=ceil(√(2048/面数))，在每个形心保留材料坐标。实体只取外侧，中面取两侧。示例薄板共 4,096 点，柔性翼 4,352 点。每个时刻都检查每一侧壁压、剪切、总积分、周期载荷及投影有效性。设备端保留三帧样本和各步摘要，末尾一次读回整个摘要。

- `p` 和 `tau` 分别为压力与剪切向量的面积加权 RMS，按当前三角面积归一。压力沿用物面观测的流体均压基准。
- `dp` 和 `dtau` 先在同一材料点计算与上一步的差，再按当前面积求 RMS。`ddp` 和 `ddtau` 对相邻的两个差再做一次差分。`max_dp` 和 `max_dtau` 是全部材料点的一阶变化幅度峰值。前一至两步没有足够帧的量记 NaN。各项均未除以时间步，也没有以动压归一。剪切用世界坐标向量，包含法向随动的影响。
- `fx,fy,fz` 是刚结束的时间步内的动量法平均力，`px,py,pz` 和 `vx,vy,vz` 是步末的压力及黏性积分。`changes` 与 `iterations` 是累计值。前后两步的 `changes` 不同才表示本步确有一次布局变化，叶总数相同也可能换网格。

在 bcb1cd7 的时间推进和 ArborMesh 8cac37c 上，上述两例的 625 步历史按与窗口法相同的区间重新积分。动量用步平均值，物面两项用梯形公式且包括窗口左端点。所有窗口、三个方向和三种力的最大绝对差为 3.18e−16。两例最大通量散度分别为 1.10e−12、1.93e−12。

选择这一诊断的动机来自 [Olshanskii 与 von Wahl 关于时变区域瞬时压力的分析](https://arxiv.org/pdf/2412.17657#page=11)。换网格时，旧速度不一定满足新离散的散度约束，压力中可能出现以时间步倒数放大的分量。这里还同时存在物面运动、同侧模板和局部阶次变化。二阶差包含实际非定常响应，只适合在匹配时间步、运动及测点的试验中比较波动，不能替代有外部参照的压力和摩擦误差。
