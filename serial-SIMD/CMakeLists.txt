cmake_minimum_required(VERSION 3.16)
project(lbm_serial_simd LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(LBM_KOKKOS_TAG "4.5.01" CACHE STRING "Kokkos git tag used when fetching")
include(FetchContent)
set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
FetchContent_Declare(kokkos
  GIT_REPOSITORY https://github.com/kokkos/kokkos.git
  GIT_TAG ${LBM_KOKKOS_TAG})
FetchContent_MakeAvailable(kokkos)

add_executable(lbm_3d ../openmp/lbm_3d_kokkos.cpp)
target_compile_features(lbm_3d PRIVATE cxx_std_17)
target_compile_definitions(lbm_3d PRIVATE LBM_SERIAL_EXECUTION)
target_link_libraries(lbm_3d PRIVATE Kokkos::kokkos)
