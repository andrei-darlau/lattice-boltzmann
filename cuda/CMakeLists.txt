cmake_minimum_required(VERSION 3.22)
project(lbm_kokkos_cuda LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Build Kokkos as part of this project, with CUDA enabled. No installed
# Kokkos package or nvcc_wrapper path is needed. Kokkos handles the compiler
# launcher automatically for an ordinary supported host C++ compiler.
include(FetchContent)
set(LBM_KOKKOS_TAG "4.7.03" CACHE STRING "Kokkos release tag")
set(Kokkos_ENABLE_CUDA ON CACHE BOOL "Enable NVIDIA CUDA backend" FORCE)
set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "Enable host serial backend" FORCE)
set(Kokkos_ENABLE_OPENMP OFF CACHE BOOL "Disable OpenMP in CUDA build" FORCE)
set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "Disable Kokkos internal tests" FORCE)
FetchContent_Declare(kokkos
  GIT_REPOSITORY https://github.com/kokkos/kokkos.git
  GIT_TAG ${LBM_KOKKOS_TAG}
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(kokkos)

add_executable(lbm_kokkos lbm_kokkos.cpp)
target_compile_features(lbm_kokkos PRIVATE cxx_std_17)
target_link_libraries(lbm_kokkos PRIVATE Kokkos::kokkos)
