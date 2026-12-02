cmake_minimum_required(VERSION 3.21)
project(lbm_cuda_openmp LANGUAGES CXX)
find_package(Kokkos 4 CONFIG REQUIRED)
# The OpenMP-enabled Kokkos target supplies the host OpenMP flags/runtime.
add_executable(lbm_cuda_openmp lbm_cuda_openmp.cpp)
target_compile_features(lbm_cuda_openmp PRIVATE cxx_std_17)
target_link_libraries(lbm_cuda_openmp PRIVATE Kokkos::kokkos)
