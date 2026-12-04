cmake_minimum_required(VERSION 3.22)
project(lbm_kokkos_cuda LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Build Kokkos with CUDA by default or HIP when LBM_USE_HIP is enabled.
include(FetchContent)
set(LBM_KOKKOS_TAG "4.7.03" CACHE STRING "Kokkos release tag")
option(LBM_USE_HIP "Use Kokkos HIP backend instead of CUDA" OFF)
if(LBM_USE_HIP)
  set(Kokkos_ENABLE_HIP ON CACHE BOOL "Enable AMD HIP backend" FORCE)
  set(Kokkos_ENABLE_CUDA OFF CACHE BOOL "Disable CUDA backend" FORCE)
else()
  set(Kokkos_ENABLE_CUDA ON CACHE BOOL "Enable NVIDIA CUDA backend" FORCE)
endif()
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
