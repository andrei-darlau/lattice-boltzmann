cmake_minimum_required(VERSION 3.22)
project(HelloKokkos LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(FetchContent)
set(LBM_KOKKOS_TAG "4.7.03" CACHE STRING "Kokkos release tag")
FetchContent_Declare(kokkos
  GIT_REPOSITORY https://github.com/kokkos/kokkos.git
  GIT_TAG ${LBM_KOKKOS_TAG}
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(kokkos)

add_executable(HelloKokkos HelloKokkos.cpp)
target_compile_features(HelloKokkos PRIVATE cxx_std_17)
target_link_libraries(HelloKokkos PRIVATE Kokkos::kokkos)

enable_testing()
add_test(NAME hello_kokkos_smoke COMMAND HelloKokkos)
