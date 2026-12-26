# 验证记录

环境为 RTX 5070 Ti，CUDA Toolkit 13.4.59，GCC 13.3，CMake 3.28.3，Release，sm_120。

1. 运行 `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120`、`cmake --build build -j 6` 及 `ctest --test-dir build -V`。geometry 通过，23×23 周期网格，圆壁 16 个节点、椭圆近壁 328 个节点。检验了核矩、最近点、法向与形变导数、仿射壁速散度和法向导数。

2. geometry、operators 通过。13×13 随机不连续场的离散转置误差 5.11e-15，动量误差 1.06e-15，黏性功 −50.46。PCG 相对容差 1e-12 时，切线弱残差 1.149e-9 超过 1e-9 测试门槛。收紧至 1e-13 后投影主值和切线的 B 系数向量 RMS 为 1.41e-12、1.85e-10，最多迭代 146 次。人为限制为 1 次时失败计数按预期增加。
