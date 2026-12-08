cmake_minimum_required(VERSION 3.21)
project(lbm_cuda_openmp LANGUAGES CXX)
option(LBM_USE_HIP "Build with Kokkos HIP and OpenMP" OFF)
if(LBM_USE_HIP)
  include(FetchContent)
  set(Kokkos_ENABLE_HIP ON CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(kokkos
    GIT_REPOSITORY https://github.com/kokkos/kokkos.git
    GIT_TAG 4.7.03
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(kokkos)
else()
  find_package(Kokkos 4 CONFIG REQUIRED)
endif()
# The OpenMP-enabled Kokkos target supplies the host OpenMP flags/runtime.
add_executable(lbm_cuda_openmp lbm_cuda_openmp.cpp)
target_compile_features(lbm_cuda_openmp PRIVATE cxx_std_17)
target_link_libraries(lbm_cuda_openmp PRIVATE Kokkos::kokkos)
