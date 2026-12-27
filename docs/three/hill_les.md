# 三维周期山丘 LES

[diffibm_hill_les](../../apps/hill_les.cu)把[低雷诺数山丘](hill.md)的几何、流量约束和壁面观测用于三维脉动流动。用于验证 WALE、平均速度、应力和回流区。当前仍按解析壁面、黏性无滑移及有限宽 BDIM 处理近壁。这里输出的三种摩擦估计不改变流场。网格没有解析到黏性底层时，这些估计可能严重偏差。

## 计算约定

- H=1/9，峰顶开口流速标度 U_b=1，Re_H=U_b H/ν，周期长度为 9H 和 4.5H，平顶位于 3.036H。网格含完整固体背景，壁面处局部八叉树加密。各方向最细叶等边长 Δ=1/n，n=R·2^(L−1)。x、y 方向各 R 个根，z 方向 R/2 个。R 必须为偶数。
- 网格代理、最近点、DG 运算、两阶段变系数压力投影、定流量反馈及所有剖面统计都在设备端。加密三角面只控制叶分布。定流量目标为 (3.036−1)H·L_z，按实际展长归一。每个时间窗末独立积分全截面 RT1 流量 bulk 和开口部分 open_bulk。grad 表示该窗各采样时刻的第二阶段驱动加速度均值，以 U_b²/H 归一。
- 使用同一 [WALE 和 DG 体面算子](design.md)，C_w=0.5，ε=0.5Δ。初态为局部通道高度归一的流函数剖面乘展向扰动，另加与 z 无关的展向速度。这样连续初态无散，计算初值还会经过混合压力投影。没有读入参考速度。没有对展向施加二维对称约束。
- 无量纲时间 T=tU_b/H。每单位时间推进 N 步，取 F 个等间隔右端点样本。N 须可被 F 整除。每个不重叠窗口长度为 W，包含 F·W 个时刻。W 须整除总时长。未写入样本的启动阶段也要完整推进。sampled_ms 包含推进、设备采样和窗口末同步，不含建树、主机回读和文件写入。每个窗口都有压力失败次数、RT1 散度、亚格子耗散和最大涡黏度。
- 下壁取 576 个等 x 站点。每个站点沿实际展长取 n 个中点，即每个最细叶宽 2 点。每个站点先平均单侧的压力和同一组探针，再用[切向动量展开](hill.md#壁面压力和有向剪切)计算 cf_balance 和 cf_compact。驱动、压力、壁面牵引和 r0…r3 为窗口均值。r0…r3 是距离 1.5、2、2.5、3.5Δ 处的 νu_t/d。cf 与 top 是下、上壁的三点外推 Cf。Cp=2(p−p_crest)。
- .profiles 在 x/H 为 0、1、2、3、4、5、6、8 的站点各取 96 个余弦分布的高度。速度使用动量模板 W，跨叶以光滑权重取值，包括靠近壁面的重构。uu、vv、ww、uv 为先乘后平均的原始二阶矩。合并窗口后才减去总平均速度的乘积。uv 存 ⟨uv⟩，比较时用 ⟨uv⟩−⟨u⟩⟨v⟩，不取负号。统计不含未解析应力。

## 运行与复算

```sh
out="$HOME/ymt_research_task/DiffIBM/hill"
mkdir -p "$out"
build/diffibm_hill_les --roots 48 --level 3 --layers 2 --re 10595 \
  --substeps 384 --duration 702 --window 9 --sample-rate 4 --history "$out/h192.csv"
build/diffibm_hill_les --roots 36 --level 3 --layers 2 --re 2800 \
  --substeps 288 --duration 702 --window 9 --sample-rate 4 --history "$out/d144.csv"
```

短时检查用 `build/diffibm_hill_les --roots 8 --substeps 64 --duration 1 --window 1`。默认命令只算一个 9H/U_b 的窗口，不足以得出湍流统计。上例取 N=2n。步长仍需检查。曾在 n=24、N=8 时第一个窗口内出现非有限值和 5 次压力失败，已作为失败算例排除。相同 n 用 N=48 的启动测试通过。

[Fröhlich 等，JFM 526](https://doi.org/10.1017/S0022112004002812)的展长、启动和平均时间为选择参照。[原文表 1](https://tu-dresden.de/ing/maschinenwesen/ism/psm/ressourcen/dateien/forschung/downloads/Froehlich_Mellen_Rodi_Temmerman_Leschziner_JFM_05.pdf?lang=en#page=10)给出的分离和再附位置在 WALE 与动态模型间有差别，比较时应同时看变号和完整分布。原文下壁首层中心 y⁺ 多数约为 0.5，上壁使用壁面函数，与这里双侧 BDIM 有差异。上例用 23 个流经周期启动和 55 个周期平均。此时长并不保证所有统计量收敛，需检查前后半窗及更长统计的变化。

将以下公开文件放在同一个参照目录下。它们只用于离线复核。

- [TMR Re_H=10595](https://tmbwg.github.io/turbmodels/Other_LES_Data/2dhill_periodic.html) 的网格和平均场压缩包分别保存为 grid.zip、les.zip，包内文件名为 hill_grid.dat、hill_LES_avgresults.dat。压力用第一排单元中心值，以峰顶为参考。壁面 Cf 用首排速度切向分量除以法向距离再乘 2/Re_H 估算。网站另附的摩擦曲线是粗略读图数据，不能作为逐点精确值。该处网格文件的高度实为 3.035714H。
- [TMR Re_H=2800](https://tmbwg.github.io/turbmodels/Other_DNS_Data/2dhill_periodic_compress.html) 的 CF.dat、CP.dat 与 profiles.dat，取下壁及六组平均剖面。DNS 为 Mach 0.2、平顶 3.035H，速度剖面的实际 x/H 与标称站位最大差 0.005。这些差异保留在对照中。
- [比较工具](../../tools/compare_hill_les.py)检查时间完整和等窗长、站点排列、压力规范及协方差可行性。对每条曲线按物理高度在重叠范围的节点并集上积分分段线性差值的平方。各站的平方和开方后除以参照范数。参考 LES 的竖直网格线弯曲，逐行横向插值后再作高度比较。壁面按等 x 站点取相对二范数，不平滑。所有跨零位置都报告，S 为正转负，R 为负转正。另报去均值后的压力差以区分整体偏置和分布偏差。

```sh
ref="$HOME/ymt_research_task/DiffIBM/reference/hill"
python3 tools/compare_hill_les.py "$out/h192.csv" "$ref" --re 10595 --discard 207
python3 tools/compare_hill_les.py "$out/d144.csv" "$ref" --re 2800 --discard 207
```

## 离散和统计回归

[窗口单元测试](../../tests/three/hill_window.cu)给定展向位置与时间都变化的仿射场，核对中心矩形成所需的乘积、控制器响应及切换时间窗时的清零。n=48 的实际算例分别输出两段 1H/U_b 和一段 2H/U_b。按 CSV 精度比较，壁面平均量最大差 1.0e−13，速度原始矩最大差 7.0e−14，中心矩最大差 1.91e−13。瞬时流量不参与该均值比较。改为 GPU 生成网格代理后，三组 Re_H=100 低速回归的壁面文件逐字节一致。
