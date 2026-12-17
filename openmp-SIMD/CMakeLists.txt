# Modified for the parallel -SIMD project directory.
# Kokkos / OpenMP build of the same solver (source: lbm_3d_kokkos.cpp).
#
#   cmake -S openmp-SIMD -B build-openmp-SIMD -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-openmp-SIMD
#   ./build-openmp-SIMD/lbm_3d_openmp --kokkos-num-threads=8 ...
#
# Kokkos (>= 4.0, configured with -DKokkos_ENABLE_OPENMP=ON) is located with
# find_package; point CMake at an install with -DKokkos_ROOT=/path/to/install.
# If none is found, Kokkos is downloaded and built with OpenMP enabled via
# FetchContent (disable with -DLBM_FETCH_KOKKOS=OFF).
# To use a local Kokkos source tree instead of downloading:
#   -DFETCHCONTENT_SOURCE_DIR_KOKKOS=/path/to/kokkos
cmake_minimum_required(VERSION 3.16)
project(lbm_3d_openmp LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(LBM_FETCH_KOKKOS "Download and build Kokkos if find_package fails" ON)
set(LBM_KOKKOS_TAG "4.5.01" CACHE STRING "Kokkos git tag used when fetching")
option(LBM_PROFILE "Build with -g -fno-omit-frame-pointer for profilers" OFF)
option(LBM_ALLOW_INLINE "Allow inlining of the per-cell kernels" OFF)

find_package(Kokkos 4.0 QUIET)
if(Kokkos_FOUND)
  if(NOT "OPENMP" IN_LIST Kokkos_DEVICES)
    message(FATAL_ERROR
      "Installed Kokkos (${Kokkos_DEVICES}) was built without OpenMP. "
      "Rebuild it with -DKokkos_ENABLE_OPENMP=ON.")
  endif()
  foreach(dev CUDA HIP SYCL OPENMPTARGET)
    if(dev IN_LIST Kokkos_DEVICES)
      message(WARNING "This Kokkos install also enables ${dev}; the default "
        "execution space may not be OpenMP.")
    endif()
  endforeach()
  message(STATUS "Using installed Kokkos ${Kokkos_VERSION} (${Kokkos_DEVICES})")
elseif(LBM_FETCH_KOKKOS)
  message(STATUS "Kokkos >= 4.0 not found; fetching Kokkos ${LBM_KOKKOS_TAG}")
  include(FetchContent)
  set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
  FetchContent_Declare(kokkos
    GIT_REPOSITORY https://github.com/kokkos/kokkos.git
    GIT_TAG ${LBM_KOKKOS_TAG})
  FetchContent_MakeAvailable(kokkos)
else()
  message(FATAL_ERROR
    "Kokkos >= 4.0 with OpenMP not found. Set -DKokkos_ROOT=<install dir> "
    "or enable -DLBM_FETCH_KOKKOS=ON.")
endif()

add_executable(lbm_3d_openmp lbm_3d_kokkos.cpp)
target_compile_features(lbm_3d_openmp PRIVATE cxx_std_17)
target_link_libraries(lbm_3d_openmp PRIVATE Kokkos::kokkos)
if(MSVC)
  target_compile_options(lbm_3d_openmp PRIVATE /W4)
else()
  target_compile_options(lbm_3d_openmp PRIVATE -Wall -Wextra -Wpedantic)
  if(LBM_PROFILE)
    target_compile_options(lbm_3d_openmp PRIVATE -g -fno-omit-frame-pointer)
  endif()
endif()
if(LBM_ALLOW_INLINE)
  target_compile_definitions(lbm_3d_openmp PRIVATE LBM_ALLOW_INLINE)
endif()

enable_testing()
add_test(NAME lbm_3d_openmp_smoke
  COMMAND lbm_3d_openmp --nx 28 --ny 28 --nz 64 --steps 20 --every 20 --out smoke_output)
set_tests_properties(lbm_3d_openmp_smoke PROPERTIES ENVIRONMENT "OMP_PROC_BIND=false")

# Same optional VTK reader regression test as the serial build.
set(LBM_TEST_VTI "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_vti.py")
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND AND EXISTS "${LBM_TEST_VTI}")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "from vtkmodules.vtkIOXML import vtkXMLImageDataReader; from vtkmodules.vtkFiltersCore import vtkContourFilter"
    RESULT_VARIABLE VTK_PYTHON_IMPORT_RESULT OUTPUT_QUIET ERROR_QUIET)
  if(VTK_PYTHON_IMPORT_RESULT EQUAL 0)
    add_test(NAME lbm_3d_openmp_vti_reader
      COMMAND "${Python3_EXECUTABLE}" "${LBM_TEST_VTI}" $<TARGET_FILE:lbm_3d_openmp>)
    set_tests_properties(lbm_3d_openmp_vti_reader PROPERTIES ENVIRONMENT "OMP_PROC_BIND=false")
  else()
    message(STATUS "Python VTK modules not found; VTI reader test disabled")
  endif()
elseif(Python3_Interpreter_FOUND)
  message(STATUS "tests/test_vti.py not found; VTI reader test disabled")
endif()
