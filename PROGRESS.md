# 验证记录

环境为 RTX 5070 Ti，CUDA Toolkit 13.4.59，GCC 13.3，CMake 3.28.3，Release，sm_120。

1. 运行 `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120`、`cmake --build build -j 6` 及 `ctest --test-dir build -V`。geometry 通过，23×23 周期网格，圆壁 16 个节点、椭圆近壁 328 个节点。检验了核矩、最近点、法向与形变导数、仿射壁速散度和法向导数。
