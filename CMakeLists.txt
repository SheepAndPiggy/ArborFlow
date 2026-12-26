cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(DiffIBM LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

set(ARBOR "${CMAKE_CURRENT_SOURCE_DIR}/../MeshRefineCUDA" CACHE PATH "ArborMesh source")
add_library(arbor2d STATIC
    ${ARBOR}/src/2D/QuadTreeData.cu
    ${ARBOR}/src/2D/SurfaceData2D.cu
    ${ARBOR}/src/2D/Geometry2D.cpp)
target_include_directories(arbor2d PUBLIC ${ARBOR}/include)
target_link_libraries(arbor2d PUBLIC CUDA::cudart)

add_library(diffibm STATIC src/mesh.cu src/geometry.cu src/dg.cu src/wall.cu src/pressure.cu src/solver.cu)
target_include_directories(diffibm PUBLIC include PRIVATE src)
target_link_libraries(diffibm PUBLIC arbor2d)
target_compile_options(diffibm PRIVATE -Xcompiler=-Wall,-Wextra -lineinfo)

add_executable(diffibm_run apps/run.cu)
target_link_libraries(diffibm_run PRIVATE diffibm)

include(CTest)
if(BUILD_TESTING)
    add_executable(diffibm_bench tests/benchmark.cu)
    target_link_libraries(diffibm_bench PRIVATE diffibm)
    foreach(name geometry operators convergence motion channel couette)
        add_executable(test_${name} tests/${name}.cu)
        target_include_directories(test_${name} PRIVATE src)
        target_link_libraries(test_${name} PRIVATE diffibm)
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
    add_test(NAME default_run COMMAND diffibm_run)
    add_test(NAME refined_run COMMAND diffibm_run --n 48 --steps 12 --dt 0.0005)
endif()
